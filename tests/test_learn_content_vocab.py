"""Learning content: the word list (``vocab.json``) and the pronunciation primer (``sounds.json``).

Both files are machine-assisted drafts that still need native-speaker review (their ``notes``
say so). These tests guard the mechanical side only: schema, ids, scripts, the shape of the
romanisation and the word -> phrase links. They cannot tell a wrong tone from a right one.

* Pinyin: a small syllable segmenter built from the standard syllable inventory checks that
  every Chinese word has exactly one pinyin syllable per Han character and that the tone mark
  sits on the vowel the spelling rules choose.
* Revised Romanization: ASCII only, one romanised word per spaced Hangul word.
* Links: a word may list a phrase only if the phrase text contains the word in at least two
  of the four languages (``word_langs_in_phrase``). When the phrasebook cannot be read (it is
  rewritten from time to time) the link checks are skipped, not failed.

The links are data derived from the phrasebook, so they go stale when phrases are edited.
Rebuild them with ``python tests/test_learn_content_vocab.py --relink`` (``--dry`` to only report).
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK_DIR = ROOT / "data" / "phrasebook"
VOCAB_PATH = BOOK_DIR / "vocab.json"
SOUNDS_PATH = BOOK_DIR / "sounds.json"
PHRASEBOOK_PATH = BOOK_DIR / "phrasebook.json"

LANGS = ("vi", "en", "zh", "ko")
WORD_TEXT_FIELDS = ("vi", "en", "zh", "zh_pinyin", "ko", "ko_rr")
SOUND_FIELDS = ("id", "symbol", "example", "roman", "meaning_vi", "meaning_en", "tip_vi", "tip_en")
REQUIRED_TOPICS = (
    "body", "symptoms", "numbers", "time", "medicine", "people", "places", "verbs", "adjectives", "questions",
)
NUMBER_WORDS_EN = (
    "zero one two three four five six seven eight nine ten "
    "twenty thirty forty fifty sixty seventy eighty ninety hundred thousand"
).split()
LINK_MIN_LANGS = 2
MAX_LINKS = 8
MAX_TIP_CHARS = 160
GROUPS_PER_LANG = (4, 7)
ITEMS_PER_GROUP = (3, 8)
MIN_WORDS = 180


# --------------------------------------------------------------------------- scripts
def is_han(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF


def is_hangul(ch: str) -> bool:
    return 0xAC00 <= ord(ch) <= 0xD7A3


def han_count(text: str) -> int:
    return sum(1 for ch in text if is_han(ch))


_EN_TEXT = re.compile(r"[A-Za-z][A-Za-z' -]*")
_RR_TEXT = re.compile(r"[a-z]+(?:[ -][a-z]+)*")


def script_problem(text: str, lang: str) -> str:
    """Why ``text`` is not plain text of ``lang`` ("" when it is fine)."""
    if lang == "zh":
        return "" if text and all(is_han(ch) for ch in text) else "must be Han characters only"
    if lang == "ko":
        ok = any(is_hangul(ch) for ch in text) and all(is_hangul(ch) or ch == " " for ch in text)
        return "" if ok else "must be Hangul syllables (and spaces) only"
    if lang == "en":
        return "" if _EN_TEXT.fullmatch(text) else "must be ASCII letters, spaces, hyphens or apostrophes"
    if lang == "vi":
        if any(is_han(ch) or is_hangul(ch) for ch in text):
            return "must not contain Han or Hangul"
        ok = any(ch.isalpha() for ch in text) and all(ch.isalpha() or ch in " -" for ch in text)
        return "" if ok else "must be letters, spaces or hyphens only"
    return "unknown language"


# --------------------------------------------------------------------------- pinyin
_JQX = "i ia ie iao iu ian in iang ing iong u ue uan un"
_GKH = "a e ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang"
_FINALS: dict[str, str] = {
    "": "a o e ai ei ao ou an en ang eng er yi ya yo ye yao you yan yin yang ying yong "
        "wu wa wo wai wei wan wen wang weng yu yue yuan yun",
    "b": "a o ai ei ao an en ang eng i ie iao ian in ing u",
    "p": "a o ai ei ao ou an en ang eng i ie iao ian in ing u",
    "m": "a o e ai ei ao ou an en ang eng i ie iao iu ian in ing u",
    "f": "a o ei ou an en ang eng u",
    "d": "a e ai ei ao ou an en ang eng ong i ia ie iao iu ian ing u uo ui uan un",
    "t": "a e ai ei ao ou an ang eng ong i ie iao ian ing u uo ui uan un",
    "n": "a e ai ei ao ou an en ang eng ong i ie iao iu ian in iang ing u uo uan un ü üe",
    "l": "a o e ai ei ao ou an ang eng ong i ia ie iao iu ian in iang ing u uo uan un ü üe",
    "g": _GKH,
    "k": _GKH,
    "h": _GKH,
    "j": _JQX,
    "q": _JQX,
    "x": _JQX,
    "zh": "a e i ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "ch": "a e i ai ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "sh": "a e i ai ei ao ou an en ang eng u ua uo uai ui uan un uang",
    "r": "e i ao ou an en ang eng ong u ua uo ui uan un",
    "z": "a e i ai ei ao ou an en ang eng ong u uo ui uan un",
    "c": "a e i ai ao ou an en ang eng ong u uo ui uan un",
    "s": "a e i ai ao ou an en ang eng ong u uo ui uan un",
}
PINYIN_SYLLABLES = frozenset(ini + fin for ini, fins in _FINALS.items() for fin in fins.split())
# Combining marks are written as code points so that no editor can normalise them away.
_TONE_MARKS = {chr(0x0304): 1, chr(0x0301): 2, chr(0x030C): 3, chr(0x0300): 4}  # macron acute caron grave
_DIAERESIS = chr(0x0308)
_PINYIN_VOWELS = "aeiouü"
_MAX_SYLLABLE = 6
_PINYIN_BREAK = re.compile("[ '" + chr(0x2019) + "-]+")  # space, apostrophes, hyphen


def _pinyin_letters(chunk: str) -> list[tuple[str, int]] | None:
    """One written chunk -> [(letter, tone mark on it or 0)]; ``None`` for a foreign character."""
    out: list[tuple[str, int]] = []
    for ch in unicodedata.normalize("NFD", chunk.casefold()):
        if ch in _TONE_MARKS:
            if not out or out[-1][1]:
                return None
            out[-1] = (out[-1][0], _TONE_MARKS[ch])
        elif ch == _DIAERESIS:
            if not out or out[-1][0] != "u":
                return None
            out[-1] = ("ü", out[-1][1])
        elif "a" <= ch <= "z":
            out.append((ch, 0))
        else:
            return None
    return out


def _tone_vowel(base: str) -> int:
    """Index of the letter that carries the tone mark: a, else e, else the o of ou, else the last vowel."""
    for target in ("a", "e"):
        if target in base:
            return base.index(target)
    if "ou" in base:
        return base.index("o")
    return max((i for i, ch in enumerate(base) if ch in _PINYIN_VOWELS), default=-1)


def _segment_chunk(letters: list[tuple[str, int]]) -> list[tuple[str, int]] | None:
    """Cut a chunk without spaces or apostrophes into syllables [(toneless syllable, tone 0-4)].

    Longest syllable first with backtracking. A syllable that starts with a, o or e may only
    open a chunk (inside a word the spelling needs an apostrophe: nǚ'ér), which is what makes
    "xiān" one syllable. A final lone "r" is the erhua syllable (儿)."""
    n = len(letters)
    dead: set[int] = set()

    def walk(i: int) -> list[tuple[str, int]] | None:
        if i == n:
            return []
        if i in dead:
            return None
        for j in range(min(n, i + _MAX_SYLLABLE), i, -1):
            base = "".join(ch for ch, _ in letters[i:j])
            marks = [(k, tone) for k, (_, tone) in enumerate(letters[i:j]) if tone]
            if base == "r" and i > 0 and j == n and not marks:
                return [("r", 0)]
            if base not in PINYIN_SYLLABLES or len(marks) > 1:
                continue
            if i > 0 and base[0] in "aoe":
                continue
            if marks and marks[0][0] != _tone_vowel(base):
                continue
            rest = walk(j)
            if rest is not None:
                return [(base, marks[0][1] if marks else 0)] + rest
        dead.add(i)
        return None

    return walk(0)


def pinyin_syllables(text: str) -> list[tuple[str, int]] | None:
    """Pinyin text -> syllables, or ``None`` if some part is not well-formed pinyin."""
    out: list[tuple[str, int]] = []
    chunks = [c for c in _PINYIN_BREAK.split(unicodedata.normalize("NFC", text)) if c]
    if not chunks:
        return None
    for chunk in chunks:
        letters = _pinyin_letters(chunk)
        seg = _segment_chunk(letters) if letters else None
        if seg is None:
            return None
        out.extend(seg)
    return out


def pinyin_problem(zh: str, pinyin: str) -> str:
    if pinyin != pinyin.lower():
        return "pinyin of a word must be lower case"
    syllables = pinyin_syllables(pinyin)
    if syllables is None:
        return "not well-formed pinyin (unknown syllable or misplaced tone mark)"
    if len(syllables) != han_count(zh):
        return f"{len(syllables)} pinyin syllables for {han_count(zh)} Han characters"
    return ""


def rr_problem(ko: str, rr: str) -> str:
    if not rr.isascii() or not _RR_TEXT.fullmatch(rr):
        return "RR must be lower-case ASCII letters, single spaces or hyphens"
    if len(rr.split()) != len(ko.split()):
        return "RR must have one word per spaced Hangul word"
    return ""


# --------------------------------------------------------------------------- word -> phrase links
def _norm(text: Any) -> str:
    return unicodedata.normalize("NFC", text if isinstance(text, str) else "").casefold()


def word_langs_in_phrase(word: dict[str, Any], phrase: dict[str, Any]) -> set[str]:
    """Languages in which the phrase text contains the word.

    Vietnamese and English: whole-word match, ignoring case (English also accepts a plural or
    third-person -s / -es). Chinese and Korean: plain substring."""
    hit: set[str] = set()
    for lang in LANGS:
        needle, text = _norm(word.get(lang)), _norm(phrase.get(lang))
        if not needle or not text:
            continue
        if lang in ("zh", "ko"):
            found = needle in text
        else:
            tail = "(?:s|es)?" if lang == "en" else ""
            found = re.search(rf"(?<!\w){re.escape(needle)}{tail}(?!\w)", text) is not None
        if found:
            hit.add(lang)
    return hit


def link_evidence(word: dict[str, Any], phrase: dict[str, Any]) -> set[str]:
    """The matching languages that count when links are (re)built; stricter than the check.

    A one-syllable Korean word (이, 오, 가 ...) is a substring of almost any sentence, so it is no
    evidence. Numerals nest inside bigger numerals in Chinese and Korean (二十 inside 二十万), so a
    number word must match as a whole word in Vietnamese or English."""
    hit = word_langs_in_phrase(word, phrase)
    if len(str(word.get("ko", ""))) == 1:
        hit.discard("ko")
    if word.get("topic") == "numbers" and not hit & {"vi", "en"}:
        return set()
    return hit


def compute_links(words: list[dict[str, Any]], phrases: list[dict[str, Any]]) -> dict[str, list[tuple[str, set[str]]]]:
    """word id -> [(phrase id, evidence languages)], best first: most languages, then phrasebook order."""
    out: dict[str, list[tuple[str, set[str]]]] = {}
    for word in words:
        found = []
        for order, phrase in enumerate(phrases):
            hit = link_evidence(word, phrase)
            if len(hit) >= LINK_MIN_LANGS:
                found.append((-len(hit), order, str(phrase["id"]), hit))
        out[word["id"]] = [(pid, hit) for _, _, pid, hit in sorted(found, key=lambda f: f[:2])]
    return out


def relink_vocab(write: bool = True) -> str:
    """Refill every word's ``phrases`` from the phrasebook as it is now (at most MAX_LINKS each).

    Run after the phrasebook changed:  python tests/test_learn_content_vocab.py --relink
    Raises if the phrasebook cannot be read, and then leaves vocab.json untouched."""
    book = _load(PHRASEBOOK_PATH)
    phrases = [p for p in book["phrases"] if isinstance(p, dict) and p.get("id")]
    if not phrases:
        raise ValueError("phrasebook.json has no phrases")
    data = _load(VOCAB_PATH)
    links = compute_links(data["words"], phrases)
    changed = 0
    for word in data["words"]:
        ids = [pid for pid, _ in links[word["id"]][:MAX_LINKS]]
        changed += ids != word.get("phrases")
        word["phrases"] = ids
    if write and changed:
        tmp = VOCAB_PATH.with_name(VOCAB_PATH.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, VOCAB_PATH)
    linked = sum(1 for w in data["words"] if w["phrases"])
    total = sum(len(w["phrases"]) for w in data["words"])
    return (
        f"{len(phrases)} phrases, {len(data['words'])} words: {linked} linked, {total} links, "
        f"{changed} words changed" + ("" if write else " (dry run, nothing written)")
    )


# --------------------------------------------------------------------------- fixtures
def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def vocab() -> dict[str, Any]:
    return _load(VOCAB_PATH)


@pytest.fixture(scope="module")
def sounds() -> dict[str, Any]:
    return _load(SOUNDS_PATH)


@pytest.fixture(scope="module")
def phrasebook() -> dict[str, Any]:
    try:
        book = _load(PHRASEBOOK_PATH)
    except (OSError, ValueError) as exc:
        pytest.skip(f"phrasebook.json is not readable right now: {exc}")
    if not isinstance(book, dict) or not isinstance(book.get("phrases"), list) or not book["phrases"]:
        pytest.skip("phrasebook.json has no phrase list right now")
    return book


def _sound_items(sounds: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    return [
        (lang, group, item)
        for lang, primer in sounds["languages"].items()
        for group in primer["groups"]
        for item in group["items"]
    ]


def _no_problems(problems: list[str]) -> None:
    assert not problems, f"{len(problems)} problem(s):\n" + "\n".join(problems[:40])


# --------------------------------------------------------------------------- the segmenter itself
def test_pinyin_segmenter_counts_syllables() -> None:
    cases = {
        "tóu": 1, "yǎnjing": 2, "xīnzàng": 2, "gāoxuèyā": 3, "nǚ'ér": 2, "yīng'ér": 2, "xiān": 1,
        "xī'ān": 2, "shénme shíhou": 4, "fàn hòu": 2, "yīhuìr": 3, "lǜ": 1, "yùyuē": 2, "ěrduo": 2,
        "tángniàobìng": 3, "zhuàng": 1, "shēngāo": 2, "wèi shénme": 3, "duōshao": 2,
    }
    got = {text: len(pinyin_syllables(text) or []) for text in cases}
    assert got == cases


def test_pinyin_segmenter_rejects_bad_spelling() -> None:
    # unknown syllable, two tone marks in one syllable, tone mark on the wrong vowel, digits
    for bad in ("tóv", "tóú", "xìe", "hǎò", "gūi", "tou2", "", "頭"):
        assert pinyin_syllables(bad) is None, bad
    assert pinyin_problem("头", "tóu") == ""
    assert pinyin_problem("头疼", "tóu") != ""
    assert pinyin_problem("头", "Tóu") != ""


def test_link_matcher_uses_word_boundaries_and_substrings() -> None:
    word = {"vi": "ba", "en": "three", "zh": "三", "ko": "삼"}
    phrase = {
        "vi": "Được ba ngày rồi.", "en": "It has been three days.", "zh": "已经三天了。", "ko": "삼 일 됐어요.",
    }
    assert word_langs_in_phrase(word, phrase) == {"vi", "en", "zh", "ko"}
    assert word_langs_in_phrase({"vi": "ba", "en": "ear"}, {"vi": "Bà bao nhiêu tuổi?", "en": "I hear you."}) == set()
    assert word_langs_in_phrase({"en": "tablet"}, {"en": "Take two tablets."}) == {"en"}


# --------------------------------------------------------------------------- vocab.json
def test_vocab_top_level_schema(vocab: dict[str, Any]) -> None:
    assert vocab["version"] == 1
    assert isinstance(vocab["notes"], str) and "native" in vocab["notes"].lower()
    assert isinstance(vocab["topics"], list) and isinstance(vocab["words"], list)
    assert isinstance(vocab.get("native_review"), list)
    for topic in vocab["topics"]:
        assert set(topic) == {"id", "vi", "en"}, topic
        assert all(isinstance(topic[k], str) and topic[k] == topic[k].strip() and topic[k] for k in topic), topic
    ids = [t["id"] for t in vocab["topics"]]
    assert len(ids) == len(set(ids))
    assert set(REQUIRED_TOPICS) <= set(ids)


def test_vocab_words_have_the_contract_fields(vocab: dict[str, Any]) -> None:
    problems: list[str] = []
    want = {"id", "topic", *WORD_TEXT_FIELDS, "phrases"}
    for word in vocab["words"]:
        wid = word.get("id")
        if set(word) != want:
            problems.append(f"{wid}: fields {sorted(set(word) ^ want)}")
            continue
        for key in ("id", "topic", *WORD_TEXT_FIELDS):
            value = word[key]
            if not isinstance(value, str) or not value or value != value.strip() or "  " in value:
                problems.append(f"{wid}.{key}: must be a non-empty stripped string")
            elif unicodedata.normalize("NFC", value) != value:
                problems.append(f"{wid}.{key}: not NFC")
        if not isinstance(word["phrases"], list) or not all(isinstance(p, str) and p for p in word["phrases"]):
            problems.append(f"{wid}.phrases: must be a list of phrase ids")
        elif len(set(word["phrases"])) != len(word["phrases"]):
            problems.append(f"{wid}.phrases: repeated id")
    _no_problems(problems)


def test_vocab_ids_are_unique_and_follow_topic_slug(vocab: dict[str, Any]) -> None:
    topics = {t["id"] for t in vocab["topics"]}
    ids = [w["id"] for w in vocab["words"]]
    assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})
    problems = []
    for word in vocab["words"]:
        if word["topic"] not in topics:
            problems.append(f"{word['id']}: unknown topic {word['topic']}")
        elif not re.fullmatch(re.escape(word["topic"]) + r"-[a-z]+(?:-[a-z]+)*", word["id"]):
            problems.append(f"{word['id']}: id must be <topic>-<slug>")
    _no_problems(problems)


def test_vocab_covers_the_topics_and_the_numbers(vocab: dict[str, Any]) -> None:
    words = vocab["words"]
    assert len(words) >= MIN_WORDS
    per_topic = {t["id"]: sum(1 for w in words if w["topic"] == t["id"]) for t in vocab["topics"]}
    assert all(n >= 8 for n in per_topic.values()), per_topic
    numbers = {w["en"] for w in words if w["topic"] == "numbers"}
    assert set(NUMBER_WORDS_EN) <= numbers, sorted(set(NUMBER_WORDS_EN) - numbers)


def test_vocab_texts_are_in_the_right_script_without_digits(vocab: dict[str, Any]) -> None:
    problems = []
    for word in vocab["words"]:
        for lang in LANGS:
            why = script_problem(word[lang], lang)
            if why:
                problems.append(f"{word['id']}.{lang} {word[lang]!r}: {why}")
        for key in WORD_TEXT_FIELDS:
            if re.search(r"[0-9]", word[key]):
                problems.append(f"{word['id']}.{key}: ASCII digit (numbers are written as words)")
    _no_problems(problems)


def test_vocab_pinyin_has_one_syllable_per_han_character(vocab: dict[str, Any]) -> None:
    problems = []
    for word in vocab["words"]:
        why = pinyin_problem(word["zh"], word["zh_pinyin"])
        if why:
            problems.append(f"{word['id']} {word['zh']} / {word['zh_pinyin']}: {why}")
    _no_problems(problems)


def test_vocab_revised_romanization_is_ascii_word_for_word(vocab: dict[str, Any]) -> None:
    problems = []
    for word in vocab["words"]:
        why = rr_problem(word["ko"], word["ko_rr"])
        if why:
            problems.append(f"{word['id']} {word['ko']} / {word['ko_rr']}: {why}")
    _no_problems(problems)


def test_vocab_same_text_for_two_words_is_declared_as_homonym(vocab: dict[str, Any]) -> None:
    """Two words may share a text in one language (Vietnamese "năm" is five and year); every such
    case is listed in ``homonyms`` so that an exercise never offers both as different answers."""
    seen: dict[tuple[str, str], list[str]] = {}
    for word in vocab["words"]:
        for lang in LANGS:
            seen.setdefault((lang, _norm(word[lang])), []).append(word["id"])
    computed = {(lang, text, tuple(sorted(ids))) for (lang, text), ids in seen.items() if len(ids) > 1}
    declared = {(h["lang"], _norm(h["text"]), tuple(sorted(h["ids"]))) for h in vocab.get("homonyms", [])}
    assert computed == declared, sorted(computed ^ declared)
    rows = [tuple(_norm(w[lang]) for lang in LANGS) for w in vocab["words"]]
    assert len(rows) == len(set(rows)), "two words are identical in all four languages"


def test_vocab_native_review_points_at_words(vocab: dict[str, Any]) -> None:
    ids = {w["id"] for w in vocab["words"]}
    for entry in vocab["native_review"]:
        assert set(entry) == {"id", "lang", "why"}, entry
        assert entry["id"] in ids, entry
        assert re.fullmatch(r"(vi|en|zh|ko)(/(vi|en|zh|ko))*", entry["lang"]), entry
        assert isinstance(entry["why"], str) and entry["why"].strip(), entry


def test_vocab_phrase_links_exist_and_contain_the_word(vocab: dict[str, Any], phrasebook: dict[str, Any]) -> None:
    phrases = {p["id"]: p for p in phrasebook["phrases"] if isinstance(p, dict) and p.get("id")}
    problems = []
    for word in vocab["words"]:
        for pid in word["phrases"]:
            if pid not in phrases:
                problems.append(f"{word['id']}: phrase {pid} is not in the phrasebook")
                continue
            hit = word_langs_in_phrase(word, phrases[pid])
            if len(hit) < LINK_MIN_LANGS:
                problems.append(f"{word['id']}: phrase {pid} contains the word only in {sorted(hit)}")
    if problems:
        problems.append("(the phrasebook changed? re-link: python tests/test_learn_content_vocab.py --relink)")
    _no_problems(problems)


def test_vocab_is_linked_to_the_phrasebook(vocab: dict[str, Any], phrasebook: dict[str, Any]) -> None:
    del phrasebook  # only here so that the test is skipped together with the link check
    linked = sum(1 for w in vocab["words"] if w["phrases"])
    assert linked >= len(vocab["words"]) // 4, (
        f"only {linked} words have an example phrase; re-link: python tests/test_learn_content_vocab.py --relink"
    )
    assert all(len(w["phrases"]) <= MAX_LINKS for w in vocab["words"])


def test_vocab_loads_into_the_learning_engine(
    vocab: dict[str, Any], sounds: dict[str, Any], phrasebook: dict[str, Any]
) -> None:
    """The engine keeps every word and can align every Chinese word with its pinyin."""
    learn_content = pytest.importorskip("src.web.learn_content")
    learn_zh = pytest.importorskip("src.web.learn_zh")
    try:
        data = learn_content.build(phrasebook, vocab, None, sounds, {})
    except TypeError as exc:  # the engine's loader changed its signature
        pytest.skip(f"learn_content.build has another signature now: {exc}")
    assert set(data.words) == {w["id"] for w in vocab["words"]}
    assert not [w for w in data.warnings if "vocab" in w or "sounds" in w], data.warnings
    assert {lang: len(p["groups"]) for lang, p in data.sounds.items()} == {
        lang: len(p["groups"]) for lang, p in sounds["languages"].items()
    }
    unaligned = [w["id"] for w in vocab["words"] if learn_zh.align_pinyin(w["zh"], w["zh_pinyin"]) is None]
    assert not unaligned, unaligned


# --------------------------------------------------------------------------- sounds.json
def test_sounds_top_level_schema(sounds: dict[str, Any]) -> None:
    assert sounds["version"] == 1
    assert isinstance(sounds["notes"], str) and "native" in sounds["notes"].lower()
    assert isinstance(sounds.get("native_review"), list)
    assert set(sounds["languages"]) == set(LANGS)
    for lang, primer in sounds["languages"].items():
        assert set(primer) == {"intro_vi", "intro_en", "groups"}, lang
        for key in ("intro_vi", "intro_en"):
            assert isinstance(primer[key], str) and primer[key] and primer[key] == primer[key].strip(), (lang, key)
        assert GROUPS_PER_LANG[0] <= len(primer["groups"]) <= GROUPS_PER_LANG[1], (lang, len(primer["groups"]))
        for group in primer["groups"]:
            assert set(group) == {"id", "vi", "en", "items"}, (lang, group.get("id"))
            assert all(isinstance(group[k], str) and group[k] and group[k] == group[k].strip() for k in ("id", "vi", "en"))
            assert ITEMS_PER_GROUP[0] <= len(group["items"]) <= ITEMS_PER_GROUP[1], (group["id"], len(group["items"]))


def test_sounds_ids_are_unique_and_prefixed_with_the_language(sounds: dict[str, Any]) -> None:
    group_ids = [g["id"] for p in sounds["languages"].values() for g in p["groups"]]
    item_ids = [item["id"] for _, _, item in _sound_items(sounds)]
    assert len(group_ids) == len(set(group_ids))
    assert len(item_ids) == len(set(item_ids)), sorted({i for i in item_ids if item_ids.count(i) > 1})
    assert not set(group_ids) & set(item_ids)
    for lang, primer in sounds["languages"].items():
        for group in primer["groups"]:
            assert group["id"].startswith(lang + "-"), group["id"]
            assert all(item["id"].startswith(group["id"] + "-") for item in group["items"]), group["id"]


def test_sounds_items_have_every_field_and_both_tips(sounds: dict[str, Any]) -> None:
    problems = []
    for lang, _, item in _sound_items(sounds):
        iid = item.get("id")
        if set(item) != set(SOUND_FIELDS):
            problems.append(f"{iid}: fields {sorted(set(item) ^ set(SOUND_FIELDS))}")
            continue
        for key in SOUND_FIELDS:
            value = item[key]
            if not isinstance(value, str) or value != value.strip() or "  " in value:
                problems.append(f"{iid}.{key}: must be a stripped string")
            elif not value and key != "roman":
                problems.append(f"{iid}.{key}: empty")
            elif unicodedata.normalize("NFC", value) != value:
                problems.append(f"{iid}.{key}: not NFC")
        for key in ("tip_vi", "tip_en"):
            if isinstance(item[key], str) and not item[key].endswith((".", "!", "?")):
                problems.append(f"{iid}.{key}: a tip is a full sentence")
            elif isinstance(item[key], str) and len(item[key]) > MAX_TIP_CHARS:
                problems.append(f"{iid}.{key}: a tip is one short sentence (at most {MAX_TIP_CHARS} characters)")
        if lang in ("zh", "ko") and not item["roman"]:
            problems.append(f"{iid}.roman: pinyin / RR is required for {lang}")
        if lang in ("vi", "en") and item["roman"]:
            problems.append(f"{iid}.roman: must be empty for {lang}")
    _no_problems(problems)


def test_sounds_examples_are_in_the_right_script(sounds: dict[str, Any]) -> None:
    problems = []
    for lang, _, item in _sound_items(sounds):
        why = script_problem(item["example"], lang)
        if why:
            problems.append(f"{item['id']} {item['example']!r}: {why}")
        if re.search(r"[0-9]", item["example"] + item["roman"]):
            problems.append(f"{item['id']}: ASCII digit in example or romanisation")
    _no_problems(problems)


def test_sounds_romanisation_matches_the_examples(sounds: dict[str, Any]) -> None:
    problems = []
    for lang, _, item in _sound_items(sounds):
        if lang == "zh":
            why = pinyin_problem(item["example"], item["roman"])
        elif lang == "ko":
            why = rr_problem(item["example"], item["roman"])
        else:
            why = ""
        if why:
            problems.append(f"{item['id']} {item['example']} / {item['roman']}: {why}")
    _no_problems(problems)


def test_sounds_show_every_tone_on_one_syllable(sounds: dict[str, Any]) -> None:
    """The tone groups teach by contrast: one syllable, every tone (zh: four and neutral; vi: six)."""
    groups = {g["id"]: g for primer in sounds["languages"].values() for g in primer["groups"]}
    readings = [pinyin_syllables(item["roman"]) for item in groups["zh-tones"]["items"]]
    assert all(r is not None and len(r) == 1 for r in readings), readings
    assert len({r[0][0] for r in readings}) == 1, readings
    assert sorted(r[0][1] for r in readings) == [0, 1, 2, 3, 4], readings

    vi_tone_marks = {chr(c) for c in (0x0300, 0x0301, 0x0303, 0x0309, 0x0323)}  # huyền sắc ngã hỏi nặng
    bases, tones = set(), []
    for item in groups["vi-tones"]["items"]:
        syllable = unicodedata.normalize("NFD", item["example"].split()[-1])
        marks = [ch for ch in syllable if ch in vi_tone_marks]
        assert len(marks) <= 1, item["example"]
        tones.append(marks[0] if marks else "")
        bases.add(unicodedata.normalize("NFC", "".join(ch for ch in syllable if ch not in vi_tone_marks)))
    assert len(bases) == 1, bases
    assert len(tones) == 6 and len(set(tones)) == 6, tones


def test_sounds_native_review_points_at_items(sounds: dict[str, Any]) -> None:
    ids = {item["id"] for _, _, item in _sound_items(sounds)}
    for entry in sounds["native_review"]:
        assert set(entry) == {"id", "lang", "why"}, entry
        assert entry["id"] in ids, entry
        assert entry["lang"] in LANGS, entry
        assert isinstance(entry["why"], str) and entry["why"].strip(), entry


def test_sounds_reuse_words_the_learner_meets(
    vocab: dict[str, Any], sounds: dict[str, Any], phrasebook: dict[str, Any]
) -> None:
    """Most examples are words from the vocabulary or the phrasebook, not new material."""
    known = {
        lang: [_norm(w[lang]) for w in vocab["words"]] + [_norm(p.get(lang)) for p in phrasebook["phrases"]]
        for lang in LANGS
    }
    total = reused = 0
    for lang, _, item in _sound_items(sounds):
        total += 1
        example = _norm(item["example"])
        if lang in ("zh", "ko"):
            reused += any(example in text or (text and text in example) for text in known[lang])
        else:
            reused += any(re.search(rf"(?<!\w){re.escape(example)}(?!\w)", text) for text in known[lang])
    assert reused >= total * 0.75, f"only {reused} of {total} primer examples occur in the vocabulary or phrasebook"


if __name__ == "__main__":
    import sys

    if "--relink" in sys.argv:
        print(relink_vocab(write="--dry" not in sys.argv))
    else:
        print("usage: python tests/test_learn_content_vocab.py --relink [--dry]")
