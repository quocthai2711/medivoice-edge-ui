"""Exercise engine of the learning module: generation and grading, both on the server.

Pure functions over the curriculum (``learn_content.ContentData``) and one learner's
spaced-repetition state: no files, no audio, no clock. ``learn_adapter`` owns the sessions,
records the results in ``learn_progress`` and runs the microphone for the spoken kind.

Exercise kinds (``public["kind"]``)
-----------------------------------
``card``            presentation of a new phrase / word: text, romanisation, meaning, sound (not graded)
``listen_meaning``  hear the phrase -> pick its meaning
``listen_text``     hear the phrase -> pick the written phrase (sound <-> word)
``text_meaning``    read the phrase -> pick its meaning
``meaning_pick``    read the meaning -> pick the phrase
``order``           put the shuffled units in order (words for vi / en, pinyin-word groups shown
                    with their characters for zh, spaced words for ko)
``fill``            one unit of the sentence is blanked: ``mode`` "choose" (options) or "type"
``dictation``       hear the phrase -> type it (graded per token by the alignment scorer)
``match``           pair phrases with their meanings
``speak``           say the phrase (graded from the offline recogniser's text)
``line``            role-play: the other role's turn, spoken by the app (not graded)

Every exercise is a dict with ``public`` (what the client may see before answering), ``key``
(what grading needs; never sent) and ``solution`` (sent with the graded answer). Generation is
deterministic: the same seed, content and learner state give the same exercises, choices and
tile order. Distractors come from the same category first, nearest in length to the answer, and
never repeat the answer's text or meaning (or each other).

Session credit of one exercise (for the result of a lesson / test): 1 when correct, 0.5 when
"near" (typed answer 65-84), 0 otherwise or when skipped. Speaking uses the best attempt:
>= 85 -> 1, >= 65 -> 0.8, >= 40 -> 0.5. Lesson stars: >= 95 % -> 3, >= 80 % -> 2, >= 60 % -> 1;
a lesson is passed from 60 %, a unit test from 80 %.
"""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from src.web.learn_content import MY_PREFIX, ContentData, Item, meaning_lang_for
from src.web.learn_scoring import grade_typed
from src.web.learn_zh import align_pinyin, is_han

CHOICE_KINDS = ("listen_meaning", "listen_text", "text_meaning", "meaning_pick")
UNGRADED = ("card", "line")
MODES = ("lesson", "review", "quiz", "unit_test", "vocab", "placement", "roleplay", "my", "practice")
SKIPPABLE = ("speak", "listen", "type")
LESSON_PASS_PCT = 60
UNIT_TEST_PASS_PCT = 80
MAX_TYPED = 400

# XP of a counted correct answer ("near" earns half). A first run through a lesson of 7-8 new
# phrases comes to roughly the default daily goal (100 XP) with the spoken attempts and the bonus.
XP_BY_KIND = {
    "listen_meaning": 2, "listen_text": 2, "text_meaning": 2, "meaning_pick": 2,
    "order": 3, "fill:choose": 2, "fill:type": 3, "dictation": 4,
}
MATCH_PAIR_XP = 1
MATCH_ALL_BONUS_XP = 1

_EDGE = ".,!?;:()\"“”«»…。，？！、；："
_STOP = {
    "en": {"the", "a", "an", "to", "is", "are", "am", "do", "does", "you", "your", "i", "it", "of", "in", "on",
           "and", "or", "for", "my", "me", "we", "be", "have", "has", "with", "at", "this", "that", "any", "please"},
    "vi": {"là", "có", "bị", "và", "thì", "mà", "ạ", "ơi", "của", "cho", "ở", "đi", "anh", "chị", "tôi", "xin", "mời"},
}


def norm(text: str) -> str:
    """Comparison form of a displayed text: case, punctuation and spacing do not count."""
    text = unicodedata.normalize("NFC", text or "").casefold()
    return " ".join("".join(ch if (ch.isalnum() or ch in "'’") else " " for ch in text).split())


def find_word(sentence: str, word: str, lang: str) -> int:
    """Where ``word`` stands in ``sentence`` (NFC, case-insensitive), or -1. Vietnamese and
    English need whole words ("ear" is not in "hear"); Chinese and Korean are matched as written
    (a Korean noun keeps its particle: 머리 in 머리가)."""
    sentence = unicodedata.normalize("NFC", sentence or "")
    word = unicodedata.normalize("NFC", word or "").strip()
    low = sentence.casefold()
    if not word or len(low) != len(sentence):
        return -1
    if lang in ("zh", "ko"):
        return low.find(word.casefold())
    m = re.search(r"(?<!\w)" + re.escape(word.casefold()) + r"(?!\w)", low)
    return m.start() if m else -1


def skills_of(kind: str, mode: str = "") -> tuple[str, ...]:
    if kind in ("listen_meaning", "listen_text"):
        return ("listen",)
    if kind in ("text_meaning", "meaning_pick", "match"):
        return ("read",)
    if kind == "order":
        return ("write",)
    if kind == "fill":
        return ("write",) if mode == "type" else ("read",)
    if kind == "dictation":
        return ("listen", "write")
    if kind == "speak":
        return ("speak",)
    return ()


def is_production(kind: str, mode: str = "") -> bool:
    return kind in ("order", "dictation", "speak") or (kind == "fill" and mode == "type")


# --------------------------------------------------------------------------- environment
@dataclass
class Env:
    """What generation needs to know about the content and the learner."""

    data: ContentData
    lang: str
    meaning_pref: str = "en"
    state: dict[str, dict[str, Any]] = field(default_factory=dict)  # spaced-repetition state by ref
    my: dict[str, Item] = field(default_factory=dict)  # the learner's own phrases, by "my:<id>"
    tts: bool = True
    asr: bool = True
    skip: frozenset[str] = frozenset()
    _pool: dict[str, list[Item]] = field(default_factory=dict)
    _units: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def can_listen(self) -> bool:
        return self.tts and "listen" not in self.skip

    @property
    def can_speak(self) -> bool:
        return self.asr and "speak" not in self.skip

    @property
    def can_type(self) -> bool:
        return "type" not in self.skip

    def item(self, ref: str) -> Item | None:
        return self.my.get(ref) if ref.startswith(MY_PREFIX) else self.data.item(ref)

    def mlang(self, item: Item) -> str:
        return meaning_lang_for(item.texts, self.lang, self.meaning_pref)

    def meaning(self, item: Item) -> str:
        return item.text(self.mlang(item))

    def usable(self, item: Item | None) -> bool:
        return item is not None and item.has(self.lang) and bool(self.meaning(item).strip())

    def alternatives(self, item: Item) -> list[dict[str, str]]:
        """Other right answers when the learner is asked for ``item`` by its meaning: the
        meaning is a homonym (vi "năm" = "five" and "year"), so the translation of either word
        is accepted when said or typed."""
        mlang = self.mlang(item)
        out: list[dict[str, str]] = []
        for ref in sorted(self.data.homonym_partners(item.ref, (mlang,))):
            other = self.data.item(ref)
            if other is not None and other.has(self.lang) and norm(other.text(self.lang)) != norm(item.text(self.lang)):
                out.append({"ref": ref, "text": other.text(self.lang), "roman": other.roman.get(self.lang, "")})
        return out

    def is_new(self, ref: str) -> bool:
        return ref not in self.state

    def box(self, ref: str) -> int:
        return int(self.state[ref].get("box", 0)) if ref in self.state else -1

    def pool(self, item: Item) -> list[Item]:
        """Other items a distractor may come from: same type (own phrases also draw on the phrasebook)."""
        if item.type not in self._pool:
            if item.type == "word":
                refs = self.data.word_refs()
            elif item.type == "my":
                refs = sorted(self.my) + self.data.phrase_refs()
            else:
                refs = self.data.phrase_refs()
            self._pool[item.type] = [it for it in (self.item(r) for r in refs) if it is not None and it.has(self.lang)]
        return self._pool[item.type]

    def units(self, item: Item) -> list[dict[str, Any]]:
        if item.ref not in self._units:
            self._units[item.ref] = sentence_units(item, self.lang, self.data)
        return self._units[item.ref]


# --------------------------------------------------------------------------- units of a sentence
def _zh_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    run: int | None = None
    for i, ch in enumerate(text):
        if is_han(ch):
            if run is not None:
                spans.append((run, i))
                run = None
            spans.append((i, i + 1))
        elif ch.isalnum():
            if run is None:
                run = i
        elif run is not None:
            spans.append((run, i))
            run = None
    if run is not None:
        spans.append((run, len(text)))
    return spans


def _decap(word: str) -> str:
    return word[:1].lower() + word[1:] if word else word


def sentence_units(item: Item, lang: str, data: ContentData) -> list[dict[str, Any]]:
    """The units a learner arranges or fills in: ``{"t" shown, "n" comparison form, "roman",
    "start", "end"}`` (offsets into the NFC text). Words for vi / en, spaced words for ko;
    for zh the character group of each pinyin word (single characters when the sentence has no
    pinyin or the two do not line up)."""
    text = unicodedata.normalize("NFC", item.text(lang))
    out: list[dict[str, Any]] = []
    if lang == "zh":
        spans = _zh_spans(text)
        roman = item.roman.get("zh", "")
        aligned = align_pinyin(text, roman) if roman else None
        if aligned is not None and len(aligned["units"]) == len(spans):
            for i, w in enumerate(aligned["words"]):
                a, b = w["units"]
                out.append({
                    "t": w["t"], "n": w["t"].casefold(), "roman": _decap(w["roman"]) if i == 0 else w["roman"],
                    "start": spans[a][0], "end": spans[b - 1][1],
                })
        else:
            for s, e in spans:
                unit = text[s:e]
                out.append({"t": unit, "n": unit.casefold(), "roman": data.zh.roman(unit) if e - s == 1 else "", "start": s, "end": e})
        return out
    for m in re.finditer(r"\S+", text):
        raw = m.group(0)
        core = raw.strip(_EDGE)
        if not core or not any(ch.isalnum() for ch in core):
            continue
        start = m.start() + raw.index(core)
        out.append({"t": core, "n": norm(core), "roman": "", "start": start, "end": start + len(core)})
    if lang == "ko":
        rr = [w for w in (x.strip(_EDGE) for x in item.roman.get("ko", "").split()) if w]
        if len(rr) == len(out):
            for unit, r in zip(out, rr):
                unit["roman"] = r.casefold()
    return out


def _tile_text(unit: dict[str, Any], index: int, lang: str) -> str:
    """A sentence-initial capital would give the first tile away."""
    t = unit["t"]
    if index or lang not in ("vi", "en"):
        return t
    if lang == "en" and t.split("'")[0] == "I":
        return t
    return _decap(t) if t[:1].isupper() and t[1:] == t[1:].lower() else t


# --------------------------------------------------------------------------- distractors
def distractors(env: Env, item: Item, rng: random.Random, show: Callable[[Item], str], need: int = 3) -> list[Item]:
    """Plausible wrong options: same category first, nearest in displayed length; never an item
    with the answer's text or meaning, never two options that read the same."""
    mlang = env.mlang(item)
    answer_text, answer_meaning = norm(item.text(env.lang)), norm(item.text(mlang))
    target = len(show(item))
    seen = {norm(show(item))}
    same: list[Item] = []
    other: list[Item] = []
    twins = env.data.homonym_partners(item.ref)  # written the same in some language: never an option
    for cand in env.pool(item):
        if cand.ref == item.ref or cand.ref in twins or not cand.has(mlang):
            continue
        if norm(cand.text(env.lang)) == answer_text or norm(cand.text(mlang)) == answer_meaning:
            continue
        (same if cand.category == item.category and cand.type == item.type else other).append(cand)

    def pick(cands: list[Item], k: int) -> list[Item]:
        ranked = sorted(cands, key=lambda c: (abs(len(show(c)) - target), c.ref))
        window = ranked[: max(2 * k + 2, 6)]
        rng.shuffle(window)
        got: list[Item] = []
        for cand in window + ranked[len(window):]:
            shown = norm(show(cand))
            if not shown or shown in seen:
                continue
            seen.add(shown)
            got.append(cand)
            if len(got) == k:
                break
        return got

    chosen = pick(same, need)
    if len(chosen) < need:
        chosen += pick(other, need - len(chosen))
    return chosen


# --------------------------------------------------------------------------- exercise factories
def _exercise(kind: str, env: Env, item: Item, *, mode: str = "", speak_text: str | None = None, **public: Any) -> dict[str, Any]:
    mlang = env.mlang(item)
    return {
        "kind": kind,
        "mode": mode,
        "lang": env.lang,
        "refs": [item.ref],
        "record": kind not in UNGRADED,
        "speak_text": speak_text,
        "parts": {},
        "public": {
            "kind": kind,
            "skills": list(skills_of(kind, mode)),
            "lang": env.lang,
            "meaning_lang": mlang,
            "item": {"type": item.type, "category": item.category, "new": env.is_new(item.ref)},
            "audio": bool(speak_text) and env.tts,
            **public,
        },
        "key": {},
        "solution": _solution(env, item),
        "state": {"tries": 0, "first": None, "best": None, "credit": 0.0, "skipped": False, "verdict": None},
    }


def _solution(env: Env, item: Item) -> dict[str, Any]:
    mlang = env.mlang(item)
    out: dict[str, Any] = {
        "ref": item.ref,
        "text": item.text(env.lang),
        "roman": item.roman.get(env.lang, ""),
        "meaning": item.text(mlang),
        "meaning_lang": mlang,
        "audio": {"lang": env.lang, "ref": item.ref} if env.tts else None,
    }
    also = env.alternatives(item) if item.type == "word" else []
    if also:
        out["also"] = also  # the meaning is a homonym: these are right answers too
    return out


def make_card(env: Env, item: Item) -> dict[str, Any]:
    ex = _exercise(
        "card", env, item, speak_text=item.text(env.lang),
        ref=item.ref, text=item.text(env.lang), roman=item.roman.get(env.lang, ""),
        meaning=env.meaning(item), speaker=item.speaker,
    )
    return ex


def make_line(env: Env, item: Item, speaker: str) -> dict[str, Any]:
    return _exercise(
        "line", env, item, speak_text=item.text(env.lang),
        ref=item.ref, text=item.text(env.lang), roman=item.roman.get(env.lang, ""),
        meaning=env.meaning(item), speaker=speaker, autoplay=True,
    )


def make_choice(kind: str, env: Env, item: Item, rng: random.Random) -> dict[str, Any] | None:
    listening = kind.startswith("listen")
    if listening and not env.can_listen:
        return None
    mlang = env.mlang(item)
    by_meaning = kind in ("listen_meaning", "text_meaning")
    show: Callable[[Item], str] = (lambda c: c.text(mlang)) if by_meaning else (lambda c: c.text(env.lang))
    wrong = distractors(env, item, rng, show)
    if not wrong:
        return None
    options = [item, *wrong]
    rng.shuffle(options)
    choices = []
    for i, opt in enumerate(options):
        choice: dict[str, Any] = {"id": f"c{i}", "text": show(opt), "lang": mlang if by_meaning else env.lang}
        if not by_meaning and opt.roman.get(env.lang):
            choice["roman"] = opt.roman[env.lang]
        choices.append(choice)
    prompt = None
    if kind == "text_meaning":
        prompt = {"text": item.text(env.lang), "lang": env.lang, "roman": item.roman.get(env.lang, "")}
    elif kind == "meaning_pick":
        prompt = {"text": item.text(mlang), "lang": mlang}
    ex = _exercise(
        kind, env, item,
        speak_text=item.text(env.lang) if kind != "meaning_pick" else None,
        prompt=prompt, choices=choices, autoplay=listening,
    )
    ex["key"] = {"choice": f"c{options.index(item)}"}
    return ex


def make_order(env: Env, item: Item, rng: random.Random) -> dict[str, Any] | None:
    units = env.units(item)
    if not 3 <= len(units) <= 14 or len({u["n"] for u in units}) < 2:
        return None
    seq = [u["n"] for u in units]
    order = list(range(len(units)))
    for _ in range(12):
        rng.shuffle(order)
        if [seq[i] for i in order] != seq:
            break
    else:
        return None
    tiles = []
    for k, i in enumerate(order):
        tile: dict[str, Any] = {"id": f"t{k}", "text": _tile_text(units[i], i, env.lang)}
        if units[i]["roman"]:
            tile["roman"] = units[i]["roman"]
        tiles.append(tile)
    ex = _exercise(
        "order", env, item,
        prompt={"text": env.meaning(item), "lang": env.mlang(item)},
        tiles=tiles, joiner="" if env.lang == "zh" else " ",
    )
    ex["key"] = {
        "seq": seq,
        "tile": {f"t{k}": seq[i] for k, i in enumerate(order)},
        "order": [f"t{order.index(i)}" for i in range(len(units))],
    }
    return ex


def _blank_index(units: list[dict[str, Any]], lang: str, rng: random.Random) -> int:
    stop = _STOP.get(lang, set())
    cands = [i for i, u in enumerate(units) if u["n"] not in stop and len(u["n"]) >= (3 if lang == "en" else 2)]
    cands = cands or [i for i, u in enumerate(units) if u["n"] not in stop] or list(range(len(units)))
    cands.sort(key=lambda i: (-len(units[i]["n"]), i))
    return rng.choice(cands[:3])


def _unit_options(env: Env, item: Item, answer: dict[str, Any], sentence: set[str], rng: random.Random, need: int = 3) -> list[dict[str, Any]]:
    """Units of other sentences to offer beside the answer (same category first, similar length)."""
    stop = _STOP.get(env.lang, set())
    seen = set(sentence) | {answer["n"]}
    out: list[dict[str, Any]] = []
    for same in (True, False):
        cands: list[dict[str, Any]] = []
        for other in env.pool(item):
            if other.ref == item.ref or (other.category == item.category) != same:
                continue
            for u in env.units(other):
                if u["n"] and u["n"] not in seen and u["n"] not in stop:
                    cands.append(u)
        ranked = sorted(cands, key=lambda u: (abs(len(u["n"]) - len(answer["n"])), u["n"]))
        window = ranked[:10]
        rng.shuffle(window)
        for u in window + ranked[10:]:
            if u["n"] in seen:
                continue
            seen.add(u["n"])
            out.append(u)
            if len(out) == need:
                return out
    return out


def _fill_public(text: str, start: int, end: int) -> dict[str, Any]:
    return {"before": text[:start], "after": text[end:], "blank": {"chars": end - start}}


def make_fill(env: Env, item: Item, rng: random.Random, mode: str) -> dict[str, Any] | None:
    if mode == "type" and not env.can_type:
        return None
    units = env.units(item)
    if len(units) < 2:
        return None
    text = unicodedata.normalize("NFC", item.text(env.lang))
    answer = units[_blank_index(units, env.lang, rng)]
    public: dict[str, Any] = {
        "prompt": {"text": env.meaning(item), "lang": env.mlang(item)},
        **_fill_public(text, answer["start"], answer["end"]),
    }
    key: dict[str, Any] = {"answer": answer["t"], "roman": answer["roman"]}
    if mode == "choose":
        wrong = _unit_options(env, item, answer, {u["n"] for u in units}, rng)
        if not wrong:
            return None
        options = [answer, *wrong]
        rng.shuffle(options)
        # Every option is shown as it would read mid-sentence, so a capital gives nothing away.
        public["choices"] = [
            {"id": f"c{i}", "text": _tile_text(u, 0 if u["start"] == 0 else 1, env.lang),
             **({"roman": u["roman"]} if u["roman"] else {})}
            for i, u in enumerate(options)
        ]
        key["choice"] = f"c{next(i for i, u in enumerate(options) if u is answer)}"
    else:
        public["accepts"] = ["script", "roman"] if (env.lang in ("zh", "ko") and answer["roman"]) else ["script"]
    ex = _exercise("fill", env, item, mode=mode, **public)
    ex["public"]["mode"] = mode
    ex["key"] = key
    return ex


def make_word_fill(env: Env, word: Item, rng: random.Random, mode: str) -> dict[str, Any] | None:
    """Fill the vocabulary word into one of the phrases it occurs in."""
    if mode == "type" and not env.can_type:
        return None
    target = unicodedata.normalize("NFC", word.text(env.lang))
    if not target:
        return None
    for ref in word.examples:
        phrase = env.item(ref)
        if phrase is None or not env.usable(phrase):
            continue
        # A linked phrase need not contain the word in this language: look before using it.
        text = unicodedata.normalize("NFC", phrase.text(env.lang))
        at = find_word(text, target, env.lang)
        if at < 0:
            continue
        public: dict[str, Any] = {
            "prompt": {"text": env.meaning(phrase), "lang": env.mlang(phrase)},
            "hint": {"text": env.meaning(word), "lang": env.mlang(word)},
            **_fill_public(text, at, at + len(target)),
        }
        key: dict[str, Any] = {"answer": text[at : at + len(target)], "roman": word.roman.get(env.lang, ""), "alt": env.alternatives(word)}
        if mode == "choose":
            wrong = [w for w in distractors(env, word, rng, lambda c: c.text(env.lang)) if norm(w.text(env.lang)) not in norm(text)]
            if not wrong:
                return None
            options = [word, *wrong]
            rng.shuffle(options)
            public["choices"] = [
                {"id": f"c{i}", "text": o.text(env.lang), **({"roman": o.roman[env.lang]} if o.roman.get(env.lang) else {})}
                for i, o in enumerate(options)
            ]
            key["choice"] = f"c{options.index(word)}"
        else:
            public["accepts"] = ["script", "roman"] if (env.lang in ("zh", "ko") and key["roman"]) else ["script"]
        ex = _exercise("fill", env, word, mode=mode, **public)
        ex["public"]["mode"] = mode
        ex["public"]["context"] = {"type": "phrase", "ref": ref}
        ex["key"] = key
        return ex
    return None


def make_dictation(env: Env, item: Item) -> dict[str, Any] | None:
    if not env.can_listen or not env.can_type:
        return None
    roman = item.roman.get(env.lang, "")
    ex = _exercise(
        "dictation", env, item, speak_text=item.text(env.lang),
        meaning={"text": env.meaning(item), "lang": env.mlang(item)},
        accepts=["script", "roman"] if (env.lang in ("zh", "ko") and roman) else ["script"],
        units=len(env.units(item)), autoplay=True,
    )
    # No homonym alternatives here: the learner writes what was heard, and that is one word.
    ex["key"] = {"text": item.text(env.lang), "roman": roman}
    return ex


def make_match(env: Env, items: Iterable[Item], rng: random.Random, n: int = 5) -> dict[str, Any] | None:
    chosen: list[Item] = []
    texts: set[str] = set()
    meanings: set[str] = set()
    mlang = ""
    for it in items:
        if not env.usable(it):
            continue
        mlang = mlang or env.mlang(it)
        t, m = norm(it.text(env.lang)), norm(it.text(mlang))
        if not t or not m or t in texts or m in meanings or env.mlang(it) != mlang:
            continue
        if env.data.homonym_partners(it.ref) & {c.ref for c in chosen}:
            continue  # two homonyms would be two right partners for one tile
        texts.add(t)
        meanings.add(m)
        chosen.append(it)
    if len(chosen) < 3:
        return None
    if len(chosen) > n:
        chosen = sorted(rng.sample(chosen, n), key=lambda it: it.ref)
    left = list(range(len(chosen)))
    right = list(range(len(chosen)))
    rng.shuffle(left)
    rng.shuffle(right)
    ex = _exercise("match", env, chosen[0])
    ex["refs"] = [it.ref for it in chosen]
    ex["public"]["item"] = {"type": chosen[0].type, "category": "", "new": False}
    ex["public"]["audio"] = env.tts
    ex["public"]["left"] = [
        {"id": f"l{k}", "text": chosen[i].text(env.lang), "lang": env.lang,
         **({"roman": chosen[i].roman[env.lang]} if chosen[i].roman.get(env.lang) else {})}
        for k, i in enumerate(left)
    ]
    ex["public"]["right"] = [{"id": f"r{k}", "text": chosen[i].text(mlang), "lang": mlang} for k, i in enumerate(right)]
    ex["key"] = {
        "pairs": {f"l{k}": f"r{right.index(i)}" for k, i in enumerate(left)},
        "ref": {f"l{k}": chosen[i].ref for k, i in enumerate(left)},
    }
    ex["parts"] = {f"l{k}": chosen[i].text(env.lang) for k, i in enumerate(left)}
    ex["solution"] = {
        "pairs": [[lid, rid] for lid, rid in ex["key"]["pairs"].items()],
        "items": [_solution(env, it) for it in chosen],
    }
    return ex


def make_speak(env: Env, item: Item, *, reveal: str = "full", speaker: str = "") -> dict[str, Any] | None:
    if not env.can_speak:
        return None
    shown = reveal != "meaning"
    ex = _exercise(
        "speak", env, item, speak_text=item.text(env.lang),
        ref=item.ref,
        prompt={"text": env.meaning(item), "lang": env.mlang(item)},
        text=item.text(env.lang) if shown else None,
        roman=item.roman.get(env.lang, "") if shown else "",
        reveal="full" if shown else "meaning",
        speaker=speaker or item.speaker,
    )
    ex["key"] = {
        "text": item.text(env.lang), "roman": item.roman.get(env.lang, ""),
        "alt": env.alternatives(item) if item.type == "word" else [],
    }
    return ex


def make(kind: str, env: Env, item: Item, rng: random.Random) -> dict[str, Any] | None:
    if kind in CHOICE_KINDS:
        return make_choice(kind, env, item, rng)
    if kind == "order":
        return make_order(env, item, rng)
    if kind in ("fill_choose", "fill_type"):
        mode = kind.split("_")[1]
        made = make_word_fill(env, item, rng, mode) if item.type == "word" else None
        return made or (make_fill(env, item, rng, mode) if item.type != "word" else None)
    if kind == "dictation":
        return make_dictation(env, item)
    if kind == "speak":
        return make_speak(env, item)
    if kind == "card":
        return make_card(env, item)
    raise ValueError(f"Loại bài tập không hỗ trợ: {kind}")


_ANY = ("meaning_pick", "text_meaning", "order", "fill_choose", "listen_meaning", "dictation", "speak", "fill_type")


def first_possible(env: Env, item: Item, rng: random.Random, kinds: Iterable[str], used: set[tuple[str, str]] | None = None) -> dict[str, Any] | None:
    """The first kind of ``kinds`` that can be built for this item (then any other kind);
    a kind already used for the item in this session is tried last."""
    wanted = list(dict.fromkeys([*kinds, *_ANY]))
    if used is not None:
        wanted = [k for k in wanted if (item.ref, k) not in used] + [k for k in wanted if (item.ref, k) in used]
    for kind in wanted:
        ex = make(kind, env, item, rng)
        if ex is not None:
            if used is not None:
                used.add((item.ref, kind))
            return ex
    return None


# --------------------------------------------------------------------------- session builders
def _chunks(seq: list[Any], n: int) -> list[list[Any]]:
    return [seq[i : i + n] for i in range(0, len(seq), n)]


def _usable_items(env: Env, refs: Iterable[str]) -> list[Item]:
    out: list[Item] = []
    seen: set[str] = set()
    for ref in refs:
        it = env.item(ref)
        if it is not None and env.usable(it) and ref not in seen:
            seen.add(ref)
            out.append(it)
    return out


_RECOG = (("listen_meaning", "text_meaning"), ("text_meaning", "listen_meaning"))
_GUIDED = (("meaning_pick",), ("order", "fill_choose"), ("fill_choose", "order"), ("listen_text", "meaning_pick"))
_PROD = (
    ("speak", "dictation", "order"),
    ("dictation", "fill_type", "order", "speak"),
    ("order", "fill_type", "dictation", "speak"),
    ("speak", "order", "dictation"),
)


def build_lesson(env: Env, refs: Iterable[str], rng: random.Random, *, size: str = "normal") -> list[dict[str, Any]]:
    """A lesson: every new item is presented, then recognised (hear / read -> meaning), then
    handled with support (pick the phrase, order, fill), and only then produced (say, dictate,
    type). Items the learner already knows (box >= 2) skip the recognition step."""
    items = _usable_items(env, refs)
    out: list[dict[str, Any]] = []
    used: set[tuple[str, str]] = set()

    def add(ex: dict[str, Any] | None) -> None:
        if ex is not None:
            out.append(ex)

    for w, wave in enumerate(_chunks(items, 3)):
        for i, it in enumerate(wave):
            if env.is_new(it.ref):
                add(make_card(env, it))
            if env.box(it.ref) < 2:
                add(first_possible(env, it, rng, _RECOG[(w + i) % 2], used))
        if size != "short":
            later = list(wave)
            rng.shuffle(later)
            for i, it in enumerate(later):
                add(first_possible(env, it, rng, _GUIDED[(w * 3 + i) % len(_GUIDED)], used))
    add(make_match(env, items, rng))
    final = list(items)
    rng.shuffle(final)
    for i, it in enumerate(final):
        add(first_possible(env, it, rng, _PROD[i % len(_PROD)], used))
    return out


_BY_BOX = (
    (("listen_meaning", "meaning_pick", "text_meaning"), ("meaning_pick", "listen_meaning", "text_meaning")),  # box 0-1
    (("order", "fill_choose", "dictation"), ("fill_choose", "listen_text", "order"), ("dictation", "order", "speak")),  # box 2
    (("speak", "dictation", "fill_type"), ("dictation", "fill_type", "order"), ("fill_type", "order", "speak")),  # box 3-4
)


def build_review(env: Env, refs: Iterable[str], rng: random.Random) -> list[dict[str, Any]]:
    """One exercise per item, harder as the item's box rises (recognition -> production)."""
    out: list[dict[str, Any]] = []
    for i, it in enumerate(_usable_items(env, refs)):
        box = max(0, env.box(it.ref))
        table = _BY_BOX[0 if box <= 1 else 1 if box == 2 else 2]
        ex = first_possible(env, it, rng, table[i % len(table)])
        if ex is not None:
            out.append(ex)
    return out


_MIXED = (
    ("listen_meaning",), ("meaning_pick",), ("order", "fill_choose"), ("text_meaning",), ("dictation", "fill_type"),
    ("fill_choose", "order"), ("listen_text",), ("speak", "dictation"),
)


def build_mixed(env: Env, refs: Iterable[str], rng: random.Random, *, speak_max: int = 2) -> list[dict[str, Any]]:
    """A quiz / unit test: one exercise per item, kinds rotated; at most ``speak_max`` spoken."""
    out: list[dict[str, Any]] = []
    spoken = 0
    for i, it in enumerate(_usable_items(env, refs)):
        kinds = [k for k in _MIXED[i % len(_MIXED)] if k != "speak" or spoken < speak_max]
        ex = first_possible(env, it, rng, kinds or ("meaning_pick",))
        if ex is not None:
            spoken += ex["kind"] == "speak"
            out.append(ex)
    if len(out) >= 6:
        match = make_match(env, _usable_items(env, refs), rng, n=4)
        if match is not None:
            out.insert(len(out) // 2, match)
    return out


def build_vocab(env: Env, refs: Iterable[str], rng: random.Random) -> list[dict[str, Any]]:
    """Vocabulary cards: word <-> meaning <-> sound, then the word inside a phrase, then say it."""
    items = _usable_items(env, refs)
    out: list[dict[str, Any]] = []
    used: set[tuple[str, str]] = set()
    for w, wave in enumerate(_chunks(items, 4)):
        for i, it in enumerate(wave):
            if env.is_new(it.ref):
                out.append(make_card(env, it))
            ex = first_possible(env, it, rng, _RECOG[(w + i) % 2], used)
            if ex is not None:
                out.append(ex)
        later = list(wave)
        rng.shuffle(later)
        for i, it in enumerate(later):
            ex = first_possible(env, it, rng, (("meaning_pick",), ("listen_text", "meaning_pick"))[i % 2], used)
            if ex is not None:
                out.append(ex)
    match = make_match(env, items, rng)
    if match is not None:
        out.append(match)
    final = list(items)
    rng.shuffle(final)
    prod = (("fill_choose", "speak", "dictation"), ("speak", "dictation", "fill_type"), ("dictation", "fill_type", "speak"))
    for i, it in enumerate(final):
        ex = first_possible(env, it, rng, prod[i % len(prod)], used)
        if ex is not None:
            out.append(ex)
    return out


def placement_checkpoints(blocks: list[Any], count: int = 5) -> list[int]:
    """Indexes of the blocks a placement check samples: evenly spread, first and last included."""
    n = len(blocks)
    if n <= count:
        return list(range(n))
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def placement_blocks(units: list[dict[str, Any]], lessons: list[dict[str, Any]]) -> list[list[int]]:
    """The path cut into the steps a placement check can place a learner at: the units when
    there are at least three (lesson indexes per unit), otherwise every lesson on its own."""
    index = {x["id"]: i for i, x in enumerate(lessons)}
    blocks = [b for b in ([index[lid] for lid in u.get("lessons", []) if lid in index] for u in units) if b]
    if len(blocks) < 3 or sorted(i for b in blocks for i in b) != list(range(len(lessons))):
        return [[i] for i in range(len(lessons))]
    return blocks


def build_placement(env: Env, lessons: list[dict[str, Any]], rng: random.Random, blocks: list[list[int]] | None = None) -> list[dict[str, Any]]:
    """Two questions per sampled block (one recognition, one harder; for a unit they come from
    its first and its last lesson). Nothing is recorded."""
    blocks = blocks or [[i] for i in range(len(lessons))]
    by_unit = any(len(b) > 1 for b in blocks)
    out: list[dict[str, Any]] = []
    for b in placement_checkpoints(blocks, 6 if by_unit else 5):
        first = _usable_items(env, lessons[blocks[b][0]]["phrases"])
        last = _usable_items(env, lessons[blocks[b][-1]]["phrases"])
        if not first or not last:
            continue
        if len(blocks[b]) == 1:
            picks = rng.sample(first, k=min(2, len(first)))
        else:
            one = rng.choice(first)
            picks = [one, rng.choice([it for it in last if it.ref != one.ref] or last)]
        plans = (("text_meaning", "listen_meaning"), ("meaning_pick", "order", "fill_choose"))
        for it, kinds in zip(picks, plans):
            for kind in kinds:
                ex = make(kind, env, it, rng)
                if ex is not None:
                    ex["record"] = False
                    ex["checkpoint"] = b
                    out.append(ex)
                    break
    return out


def build_roleplay(env: Env, turns: list[dict[str, Any]], role: str, rng: random.Random, *, reveal: str = "full") -> list[dict[str, Any]]:
    """The app speaks the other role's turns (``line``); the learner says their own. Without a
    recogniser (or with speaking skipped) an own turn becomes "pick what to say" / "order it"."""
    out: list[dict[str, Any]] = []
    for turn_no, turn in enumerate(turns):
        it = env.item(turn["phrase_id"])
        if it is None or not env.usable(it):
            continue
        if turn["speaker"] != role:
            ex: dict[str, Any] | None = make_line(env, it, turn["speaker"])
        else:
            ex = make_speak(env, it, reveal=reveal, speaker=role) or make_choice("meaning_pick", env, it, rng) or make_order(env, it, rng)
            if ex is not None:
                ex["public"]["speaker"] = role
        if ex is not None:
            ex["public"]["turn"] = turn_no
            out.append(ex)
    return out


def number(exercises: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for i, ex in enumerate(exercises):
        ex["id"] = f"e{i + 1}"
        ex["public"] = {"id": ex["id"], "index": i, **ex["public"]}
    return exercises


# --------------------------------------------------------------------------- grading
def _text_answer(answer: dict[str, Any]) -> str:
    text = answer.get("text", "")
    if not isinstance(text, str):
        raise ValueError("Câu trả lời phải là chữ (text).")
    if len(text) > MAX_TYPED:
        raise ValueError(f"Câu trả lời quá dài (tối đa {MAX_TYPED} ký tự).")
    return text


def _lcs(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def _verdict(score: int) -> str:
    return "correct" if score >= 85 else "near" if score >= 65 else "wrong"


def grade(ex: dict[str, Any], answer: Any, zh: Any = None) -> dict[str, Any]:
    """Grade one answer (every kind except ``speak``, which needs the recogniser).

    Returns ``{"verdict": correct | near | wrong | seen, "correct", "score", "outcomes":
    [{"ref", "score", "missed"}], "detail": {...}}``. Raises ValueError (Vietnamese message) for
    an answer that does not fit the exercise."""
    if not isinstance(answer, dict):
        raise ValueError("Câu trả lời phải là một đối tượng JSON.")
    kind, key, ref = ex["kind"], ex["key"], ex["refs"][0]
    if kind in UNGRADED:
        return {"verdict": "seen", "correct": True, "score": 100, "outcomes": [], "detail": {}}
    if kind in CHOICE_KINDS or (kind == "fill" and ex["mode"] == "choose"):
        chosen = answer.get("choice")
        valid = {c["id"] for c in ex["public"]["choices"]}
        if chosen not in valid:
            raise ValueError("Lựa chọn không hợp lệ cho bài tập này.")
        ok = chosen == key["choice"]
        return {
            "verdict": "correct" if ok else "wrong", "correct": ok, "score": 100 if ok else 0,
            "outcomes": [{"ref": ref, "score": 100 if ok else 0, "missed": []}],
            "detail": {"chosen": chosen, "choice": key["choice"]},
        }
    if kind == "order":
        order = answer.get("order")
        tiles = key["tile"]
        if not isinstance(order, list) or sorted(map(str, order)) != sorted(tiles):
            raise ValueError("Thứ tự không hợp lệ: cần xếp đủ mọi ô, mỗi ô một lần.")
        seq = [tiles[str(t)] for t in order]
        ok = seq == key["seq"]
        score = 100 if ok else round(50 * _lcs(seq, key["seq"]) / len(key["seq"]))
        marks = [{"id": str(t), "ok": i < len(key["seq"]) and tiles[str(t)] == key["seq"][i]} for i, t in enumerate(order)]
        return {
            "verdict": "correct" if ok else "wrong", "correct": ok, "score": score,
            "outcomes": [{"ref": ref, "score": score, "missed": []}],
            "detail": {"tiles": marks, "order": key["order"]},
        }
    if kind == "fill" or kind == "dictation":
        typed = _text_answer(answer)
        expected = key["answer"] if kind == "fill" else key["text"]
        res = grade_typed(expected, typed, ex["lang"], roman=key.get("roman") or None, zh=zh)
        accepted_as = None
        for alt in key.get("alt") or ():  # the meaning is a homonym: the other word is right too
            other = grade_typed(alt["text"], typed, ex["lang"], roman=alt.get("roman") or None, zh=zh)
            if other["score"] > res["score"]:
                res, expected, accepted_as = other, alt["text"], alt["text"]
        score = int(res["score"])
        missed = [t["t"] for t in res["tokens"] if t["s"] != "ok"] if typed.strip() else []
        verdict = _verdict(score)
        kept = score
        if verdict == "wrong" and typed.strip() and res["tokens"] and not res["extra"] and all(t["s"] != "miss" for t in res["tokens"]):
            # Every unit is there, only tone marks / small spelling are off (a whole sentence typed
            # without Vietnamese tone marks scores 50): "near", and the item keeps its box.
            verdict, kept = "near", 65
        return {
            "verdict": verdict, "correct": score >= 85, "score": score,
            "outcomes": [{"ref": ref, "score": kept, "missed": missed}],
            "detail": {
                "typed": typed, "tokens": res["tokens"], "extra": res["extra"], "hint": res["hint"],
                "input_mode": res["mode"], "score_loose": res["score_loose"], "answer": expected,
                **({"accepted_as": accepted_as} if accepted_as else {}),
            },
        }
    if kind == "match":
        pairs = answer.get("pairs")
        if not isinstance(pairs, list):
            raise ValueError("Cần danh sách các cặp đã ghép (pairs).")
        want = key["pairs"]
        got: dict[str, str] = {}
        rights: set[str] = set()
        for pair in pairs:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                raise ValueError("Mỗi cặp ghép cần đúng hai mục: [trái, phải].")
            left, right = str(pair[0]), str(pair[1])
            if left not in want or right not in want.values() or left in got or right in rights:
                raise ValueError("Cặp ghép không hợp lệ hoặc bị lặp.")
            got[left] = right
            rights.add(right)
        results = [{"left": lid, "right": got.get(lid), "ok": got.get(lid) == rid} for lid, rid in want.items()]
        right_n = sum(1 for r in results if r["ok"])
        score = round(100 * right_n / len(want))
        ok = right_n == len(want)
        return {
            "verdict": "correct" if ok else "wrong", "correct": ok, "score": score,
            "outcomes": [{"ref": key["ref"][r["left"]], "score": 100 if r["ok"] else 0, "missed": []} for r in results],
            "detail": {"pairs": results, "right": right_n, "total": len(want)},
        }
    raise ValueError("Bài tập này cần trả lời bằng giọng nói.")


def grade_spoken(ex: dict[str, Any], attempt: dict[str, Any]) -> dict[str, Any]:
    """Turn a scored attempt (``learn_scoring.score_attempt`` fields) into a graded answer."""
    score = int(attempt.get("score", 0))
    missed = [t["t"] for t in attempt.get("tokens", []) if t.get("s") != "ok"]
    return {
        "verdict": _verdict(score), "correct": score >= 85, "score": score,
        "outcomes": [{"ref": ex["refs"][0], "score": score, "missed": missed}],
        "detail": {
            k: attempt.get(k)
            for k in ("heard", "tokens", "extra", "hint", "stars", "score_loose", "wrong_lang", "pace", "asr_ms", "accepted_as")
            if k in attempt
        },
    }


def credit_for(kind: str, score: int, verdict: str) -> float:
    if kind == "speak":
        return 1.0 if score >= 85 else 0.8 if score >= 65 else 0.5 if score >= 40 else 0.0
    if kind == "match":
        return round(score / 100, 2)
    return 1.0 if verdict == "correct" else 0.5 if verdict == "near" else 0.0


def xp_for(ex: dict[str, Any], graded: dict[str, Any]) -> int:
    """XP of a counted answer (speaking uses the spoken-attempt rule of learn_progress)."""
    kind = ex["kind"]
    if kind == "match":
        right = graded["detail"]["right"]
        return right * MATCH_PAIR_XP + (MATCH_ALL_BONUS_XP if graded["correct"] else 0)
    base = XP_BY_KIND.get(f"{kind}:{ex['mode']}" if kind == "fill" else kind, 0)
    if graded["verdict"] == "correct":
        return base
    return base // 2 if graded["verdict"] == "near" else 0


def note_answer(ex: dict[str, Any], graded: dict[str, Any]) -> dict[str, Any]:
    """Update the exercise's session state. Returns ``{"first_try", "counted"}``: whether this
    answer counts for spaced repetition and XP (the first answer; every spoken attempt)."""
    st = ex["state"]
    first = st["tries"] == 0 and not st["skipped"]
    st["tries"] += 1
    kind = ex["kind"]
    credit = credit_for(kind, graded["score"], graded["verdict"])
    if kind == "speak":
        if st["best"] is None or graded["score"] > st["best"]:
            st["best"], st["credit"], st["verdict"] = graded["score"], credit, graded["verdict"]
        counted = True
    else:
        if first:
            st["best"], st["credit"], st["verdict"] = graded["score"], credit, graded["verdict"]
        counted = first
    if st["first"] is None:
        st["first"] = {"verdict": graded["verdict"], "score": graded["score"]}
    return {"first_try": first, "counted": counted and ex["record"]}


def lesson_stars(pct: int) -> int:
    return 3 if pct >= 95 else 2 if pct >= 80 else 1 if pct >= LESSON_PASS_PCT else 0


def tally(exercises: list[dict[str, Any]]) -> dict[str, Any]:
    """Session totals over the graded exercises."""
    graded = [ex for ex in exercises if ex["kind"] not in UNGRADED]
    answered = [ex for ex in graded if ex["state"]["tries"] > 0]
    skipped = [ex for ex in graded if ex["state"]["skipped"] and ex["state"]["tries"] == 0]
    seen = sum(1 for ex in exercises if ex["kind"] in UNGRADED and ex["state"]["tries"] > 0)
    credit = sum(ex["state"]["credit"] for ex in graded)
    pct = round(100 * credit / len(graded)) if graded else 0
    completed = bool(graded) and len(answered) + len(skipped) == len(graded)
    return {
        "total": len(exercises),
        "graded": len(graded),
        "answered": len(answered),
        "skipped": len(skipped),
        "seen": seen,
        "correct": sum(1 for ex in graded if ex["state"]["credit"] >= 1.0),
        "pct": pct,
        "completed": completed,
        "perfect": completed and not skipped and all(ex["state"]["credit"] >= 1.0 for ex in graded),
        "stars": lesson_stars(pct) if completed else 0,
        "remaining": [ex["id"] for ex in exercises if ex["state"]["tries"] == 0 and not ex["state"]["skipped"]],
    }


def placement_result(exercises: list[dict[str, Any]], lessons: list[dict[str, Any]], blocks: list[list[int]] | None = None) -> dict[str, Any]:
    """Where to start on the path: at the first lesson of the block after the last sampled block
    answered without a mistake (blocks are read in path order and the first one with a mistake
    stops the walk; blocks that were not sampled are not skipped past a mistake)."""
    blocks = blocks or [[i] for i in range(len(lessons))]
    by_cp: dict[int, list[float]] = {}
    for ex in exercises:
        if "checkpoint" in ex:
            by_cp.setdefault(int(ex["checkpoint"]), []).append(ex["state"]["credit"] if ex["state"]["tries"] else 0.0)
    known: list[int] = []
    block = 0
    for b in sorted(by_cp):
        if all(c >= 1.0 for c in by_cp[b]):
            known.append(b)
            block = min(b + 1, len(blocks) - 1)
        else:
            block = (known[-1] + 1) if known else 0
            break
    all_known = bool(by_cp) and len(known) == len(by_cp)
    if all_known and blocks:
        block = len(blocks) - 1
    start = blocks[block][0] if blocks else 0
    lesson = lessons[start] if lessons else None
    if not lesson:
        message = "Chưa có bài học để xếp chỗ."
    elif start == 0:
        message = f"Nên bắt đầu từ bài đầu tiên: «{lesson['vi']}»."
    elif all_known:
        message = f"Bạn nắm được các bài đã kiểm tra. Có thể học từ «{lesson['vi']}» và dùng Ôn lại để giữ vững."
    else:
        message = f"Có thể bỏ qua {start} bài đầu và bắt đầu từ «{lesson['vi']}»."
    return {
        "lesson_id": lesson["id"] if lesson else None,
        "lesson_index": start,
        "lesson_vi": lesson["vi"] if lesson else "",
        "unit_id": lesson.get("unit") if lesson else None,
        "known_lessons": [lessons[i]["id"] for b in known for i in blocks[b]],
        "checked_lessons": [lessons[blocks[b][0]]["id"] for b in sorted(by_cp)],
        "skipped": start,
        "all_known": all_known,
        "message_vi": message,
    }
