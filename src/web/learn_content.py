"""Curriculum content for the learning module: phrasebook, vocabulary, dialogues, sounds.

Files (``data/phrasebook/``; only the phrasebook is required, the others are optional):

* ``phrasebook.json``  phrases, lessons, optional units, categories
* ``vocab.json``       topics and words (a word lists phrases it is linked to, best first; a
                       linked phrase need not contain the word in every language) and
                       ``homonyms``: words written the same in one language
* ``dialogues.json``   short scripted conversations (each turn is a phrasebook phrase)
* ``sounds.json``      pronunciation primer per language

``Content`` loads them once, keeps the parsed result in memory and looks at the files' size and
modification time at most every ``CHECK_EVERY_S`` seconds: an edited file is picked up without a
restart ("reload-safe"). A file that turns unreadable or invalid while the app runs does not take
the lesson screens down: the last good version stays in use and the problem is listed in
``warnings``. Unknown fields are passed through untouched, missing optional fields get defaults
and entries that cannot be used (a lesson phrase that does not exist, a dialogue turn without a
phrase) are dropped with a warning.

Everything a learner studies is an ``Item`` addressed by a ``ref``:

* ``"pain-04"``  a phrasebook phrase (the plain id, as in the v1 progress file)
* ``"w:<id>"``   a vocabulary word
* ``"my:<id>"``  one of the learner's own saved phrases (lives in the progress file, not here)
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.web.learn_zh import ZhTable

LANGS = ("en", "zh", "ko", "vi")
ROMAN_FIELD = {"zh": "zh_pinyin", "ko": "ko_rr"}
SPEAKERS = ("staff", "patient", "both")
CHECK_EVERY_S = 2.0
WORD_PREFIX = "w:"
MY_PREFIX = "my:"
DEFAULT_UNIT = {"id": "co-ban", "vi": "Câu cơ bản ở phòng khám", "en": "Clinic basics"}
OTHER_UNIT = {"id": "bai-khac", "vi": "Bài khác", "en": "More lessons"}


@dataclass(frozen=True)
class Item:
    ref: str
    type: str  # "phrase" | "word" | "my"
    texts: dict[str, str]
    roman: dict[str, str] = field(default_factory=dict)
    category: str = ""
    speaker: str = ""
    examples: tuple[str, ...] = ()  # phrase refs a word occurs in

    def text(self, lang: str) -> str:
        return self.texts.get(lang, "")

    def has(self, lang: str) -> bool:
        return bool(self.texts.get(lang, "").strip())


def item_from_record(ref: str, kind: str, rec: dict[str, Any], *, category: str = "") -> Item:
    texts = {lang: str(rec[lang]).strip() for lang in LANGS if isinstance(rec.get(lang), str) and rec[lang].strip()}
    roman = {
        lang: str(rec[key]).strip()
        for lang, key in ROMAN_FIELD.items()
        if isinstance(rec.get(key), str) and rec[key].strip() and lang in texts
    }
    examples = tuple(str(p) for p in rec.get("phrases", []) if isinstance(p, str)) if kind == "word" else ()
    return Item(
        ref=ref,
        type=kind,
        texts=texts,
        roman=roman,
        category=category or str(rec.get("category") or rec.get("topic") or ""),
        speaker=str(rec.get("speaker") or ""),
        examples=examples,
    )


def meaning_lang_for(item_langs: Any, lang: str, preferred: str = "en") -> str:
    """The language a learner of ``lang`` reads the meaning in: Vietnamese for the foreign
    languages; for Vietnamese the learner's own choice (en / zh / ko). A saved phrase with only
    two languages uses the other one."""
    langs = [x for x in LANGS if x in item_langs and x != lang]
    if lang != "vi":
        return "vi" if "vi" in langs or not langs else langs[0]
    if preferred in langs:
        return preferred
    return next((x for x in ("en", "zh", "ko") if x in langs), preferred)


@dataclass
class ContentData:
    book: dict[str, Any]
    phrases: dict[str, dict[str, Any]]
    lessons: list[dict[str, Any]]
    units: list[dict[str, Any]]
    categories: list[dict[str, Any]]
    topics: list[dict[str, Any]]
    words: dict[str, dict[str, Any]]
    dialogues: list[dict[str, Any]]
    sounds: dict[str, Any]
    zh: ZhTable
    version: str
    warnings: list[str]
    files: dict[str, Any]
    # ref -> [(language the words share a spelling in, the other refs of that set)]
    homonyms: dict[str, list[tuple[str, frozenset[str]]]] = field(default_factory=dict)
    _items: dict[str, Item] = field(default_factory=dict)

    # -- lookups --------------------------------------------------------------
    def item(self, ref: str) -> Item | None:
        got = self._items.get(ref)
        if got is not None:
            return got
        if ref.startswith(WORD_PREFIX):
            rec = self.words.get(ref[len(WORD_PREFIX):])
            got = item_from_record(ref, "word", rec) if rec else None
        elif ref.startswith(MY_PREFIX):
            return None
        else:
            rec = self.phrases.get(ref)
            got = item_from_record(ref, "phrase", rec) if rec else None
        if got is not None:
            self._items[ref] = got
        return got

    def homonym_partners(self, ref: str, langs: Any = None) -> set[str]:
        """Other words written the same as ``ref`` in one of ``langs`` (any language when None):
        vi "năm" is both "five" and "year". They must never be offered as different answers."""
        out: set[str] = set()
        for lang, refs in self.homonyms.get(ref, ()):
            if langs is None or lang in langs:
                out |= refs
        return out

    def lesson(self, lesson_id: str) -> dict[str, Any] | None:
        return next((x for x in self.lessons if x["id"] == lesson_id), None)

    def unit(self, unit_id: str) -> dict[str, Any] | None:
        return next((u for u in self.units if u["id"] == unit_id), None)

    def unit_of(self, lesson_id: str) -> dict[str, Any] | None:
        return next((u for u in self.units if lesson_id in u["lessons"]), None)

    def dialogue(self, dialogue_id: str) -> dict[str, Any] | None:
        return next((d for d in self.dialogues if d["id"] == dialogue_id), None)

    def topic(self, topic_id: str) -> dict[str, Any] | None:
        return next((t for t in self.topics if t["id"] == topic_id), None)

    def topic_words(self, topic_id: str) -> list[str]:
        return [WORD_PREFIX + wid for wid, w in self.words.items() if w.get("topic") == topic_id]

    def path_lessons(self) -> list[dict[str, Any]]:
        """Lessons in learning order (unit by unit)."""
        by_id = {x["id"]: x for x in self.lessons}
        return [by_id[lid] for u in self.units for lid in u["lessons"] if lid in by_id]

    def phrase_refs(self) -> list[str]:
        return list(self.phrases)

    def word_refs(self) -> list[str]:
        return [WORD_PREFIX + wid for wid in self.words]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _named(rec: Any, fallback: str) -> dict[str, Any]:
    out = dict(rec) if isinstance(rec, dict) else {}
    out["id"] = str(out.get("id") or fallback)
    out["vi"] = str(out.get("vi") or out["id"])
    out["en"] = str(out.get("en") or out["vi"])
    return out


def build(book: dict[str, Any], vocab: Any, dialogues: Any, sounds: Any, files: dict[str, Any]) -> ContentData:
    warnings: list[str] = []
    if not isinstance(book, dict) or not isinstance(book.get("phrases"), list):
        raise ValueError("Sổ tay câu không đúng định dạng: thiếu danh sách \"phrases\".")
    phrases: dict[str, dict[str, Any]] = {}
    for p in book["phrases"]:
        if not isinstance(p, dict) or not p.get("id"):
            warnings.append("phrasebook: bỏ một câu không có id.")
            continue
        pid = str(p["id"])
        if pid.startswith((WORD_PREFIX, MY_PREFIX)) or pid in phrases:
            warnings.append(f"phrasebook: bỏ câu có id trùng hoặc không hợp lệ: {pid}.")
            continue
        phrases[pid] = p

    lessons: list[dict[str, Any]] = []
    seen_lessons: set[str] = set()
    for raw in book.get("lessons") or []:
        if not isinstance(raw, dict) or not raw.get("id") or str(raw["id"]) in seen_lessons:
            continue
        lesson = _named(raw, "")
        ids = [str(x) for x in raw.get("phrases") or [] if str(x) in phrases]
        dropped = len(raw.get("phrases") or []) - len(ids)
        if dropped:
            warnings.append(f"phrasebook: bài {lesson['id']} có {dropped} câu không tồn tại.")
        if not ids:
            continue
        lesson["phrases"] = ids
        lesson["icon"] = str(raw.get("icon") or "")
        lesson["use_vi"] = str(raw.get("use_vi") or "")
        try:
            lesson["level"] = min(3, max(1, int(raw.get("level", 1))))
        except (TypeError, ValueError):
            lesson["level"] = 1
        lesson["unit"] = str(raw.get("unit") or "")
        lessons.append(lesson)
        seen_lessons.add(lesson["id"])

    units: list[dict[str, Any]] = []
    placed: set[str] = set()
    for raw in book.get("units") or []:
        if not isinstance(raw, dict) or not raw.get("id"):
            continue
        unit = _named(raw, "")
        unit["lessons"] = [str(x) for x in raw.get("lessons") or [] if str(x) in seen_lessons and str(x) not in placed]
        if unit["lessons"]:
            placed.update(unit["lessons"])
            units.append(unit)
    by_field: dict[str, dict[str, Any]] = {}
    for lesson in lessons:
        if lesson["id"] in placed:
            continue
        key = lesson["unit"]
        if not key:
            continue
        known = next((u for u in units if u["id"] == key), None) or by_field.get(key)
        if known is None:
            known = {"id": key, "vi": key, "en": key, "lessons": []}
            by_field[key] = known
            units.append(known)
        known["lessons"].append(lesson["id"])
        placed.add(lesson["id"])
    rest = [x["id"] for x in lessons if x["id"] not in placed]
    if rest:
        units.append({**(OTHER_UNIT if units else DEFAULT_UNIT), "lessons": rest})
    for unit in units:
        for lid in unit["lessons"]:
            next(x for x in lessons if x["id"] == lid)["unit"] = unit["id"]

    categories = [_named(c, f"cat-{i}") for i, c in enumerate(book.get("categories") or []) if isinstance(c, dict)]

    topics: list[dict[str, Any]] = []
    words: dict[str, dict[str, Any]] = {}
    homonyms: dict[str, list[tuple[str, frozenset[str]]]] = {}
    if isinstance(vocab, dict):
        topics = [_named(t, f"topic-{i}") for i, t in enumerate(vocab.get("topics") or []) if isinstance(t, dict)]
        topic_ids = {t["id"] for t in topics}
        for w in vocab.get("words") or []:
            if not isinstance(w, dict) or not w.get("id") or str(w["id"]) in words:
                continue
            word = dict(w)
            word["id"] = str(w["id"])
            word["topic"] = str(w.get("topic") or "")
            if word["topic"] not in topic_ids:
                topics.append({"id": word["topic"] or "khac", "vi": word["topic"] or "Khác", "en": word["topic"] or "Other"})
                word["topic"] = topics[-1]["id"]
                topic_ids.add(word["topic"])
            word["phrases"] = [str(x) for x in w.get("phrases") or [] if str(x) in phrases]
            words[word["id"]] = word
        topics = [t for t in topics if any(w["topic"] == t["id"] for w in words.values())]
        for h in vocab.get("homonyms") or []:
            if not isinstance(h, dict) or h.get("lang") not in LANGS or not isinstance(h.get("ids"), list):
                continue
            refs = frozenset(WORD_PREFIX + str(i) for i in h["ids"] if str(i) in words)
            for ref in refs if len(refs) > 1 else ():
                homonyms.setdefault(ref, []).append((h["lang"], refs - {ref}))
    elif vocab is not None:
        warnings.append("vocab.json: không đúng định dạng, bỏ qua.")

    talks: list[dict[str, Any]] = []
    if isinstance(dialogues, dict):
        for raw in dialogues.get("dialogues") or []:
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            d = _named(raw, "")
            turns = []
            for t in raw.get("turns") or []:
                if isinstance(t, dict) and str(t.get("phrase_id")) in phrases and t.get("speaker") in ("staff", "patient"):
                    turns.append({"speaker": t["speaker"], "phrase_id": str(t["phrase_id"])})
            if len(turns) < 2 or len({t["speaker"] for t in turns}) < 2:
                warnings.append(f"dialogues: bỏ hội thoại {d['id']} (thiếu lượt nói hợp lệ của cả hai vai).")
                continue
            d["turns"] = turns
            d["icon"] = str(raw.get("icon") or "")
            d["use_vi"] = str(raw.get("use_vi") or "")
            try:
                d["level"] = min(3, max(1, int(raw.get("level", 1))))
            except (TypeError, ValueError):
                d["level"] = 1
            talks.append(d)
    elif dialogues is not None:
        warnings.append("dialogues.json: không đúng định dạng, bỏ qua.")

    primer: dict[str, Any] = {}
    if isinstance(sounds, dict) and isinstance(sounds.get("languages"), dict):
        for lang, raw in sounds["languages"].items():
            if lang not in LANGS or not isinstance(raw, dict):
                continue
            groups = []
            for gi, g in enumerate(raw.get("groups") or []):
                if not isinstance(g, dict):
                    continue
                group = _named(g, f"{lang}-g{gi}")
                group["items"] = [
                    {
                        "id": str(it.get("id") or f"{group['id']}-{ii}"),
                        **{k: str(it.get(k) or "") for k in ("symbol", "example", "roman", "meaning_vi", "meaning_en", "tip_vi", "tip_en")},
                    }
                    for ii, it in enumerate(g.get("items") or [])
                    if isinstance(it, dict)
                ]
                if group["items"]:
                    groups.append(group)
            primer[lang] = {
                "intro_vi": str(raw.get("intro_vi") or ""),
                "intro_en": str(raw.get("intro_en") or ""),
                "groups": groups,
            }
    elif sounds is not None:
        warnings.append("sounds.json: không đúng định dạng, bỏ qua.")

    zh = ZhTable.from_pairs(
        [(str(p.get("zh") or ""), str(p.get("zh_pinyin") or "")) for p in phrases.values()]
        + [(str(w.get("zh") or ""), str(w.get("zh_pinyin") or "")) for w in words.values()]
    )
    if zh.failed:
        warnings.append(f"pinyin: {zh.failed}/{zh.pairs} câu không khớp chữ với phiên âm (không dùng cho bảng âm).")
    digest = hashlib.sha1(json.dumps(files, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
    return ContentData(
        book=book, phrases=phrases, lessons=lessons, units=units, categories=categories,
        topics=topics, words=words, dialogues=talks, sounds=primer, zh=zh,
        version=digest, warnings=warnings, files=files, homonyms=homonyms,
    )


class Content:
    """Cached, reload-safe access to the curriculum files."""

    OPTIONAL = ("vocab.json", "dialogues.json", "sounds.json")

    def __init__(self, phrasebook_path: Path, directory: Path | None = None) -> None:
        self.phrasebook_path = Path(phrasebook_path)
        self.directory = Path(directory) if directory else self.phrasebook_path.parent
        self._lock = threading.Lock()
        self._data: ContentData | None = None
        self._sigs: dict[str, Any] = {}
        self._raw: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._checked = 0.0

    def _paths(self) -> dict[str, Path]:
        return {"phrasebook.json": self.phrasebook_path, **{n: self.directory / n for n in self.OPTIONAL}}

    def get(self, *, force: bool = False) -> ContentData:
        with self._lock:
            now = time.monotonic()
            if self._data is not None and not force and now - self._checked < CHECK_EVERY_S:
                return self._data
            self._checked = now
            paths = self._paths()
            sigs = {name: _sig(path) for name, path in paths.items()}
            if self._data is not None and not force and sigs == self._sigs:
                return self._data
            raw = dict(self._raw)
            errors: dict[str, str] = {}
            for name, path in paths.items():
                if sigs[name] is None:
                    if name == "phrasebook.json" and name not in raw:
                        raise FileNotFoundError(str(path))
                    if name != "phrasebook.json":
                        raw.pop(name, None)  # an optional file that was removed
                    continue
                if not force and name in raw and sigs[name] == self._sigs.get(name):
                    continue
                try:
                    raw[name] = _read(path)
                except (OSError, ValueError) as exc:
                    if name == "phrasebook.json" and name not in raw:
                        raise ValueError(f"Không đọc được sổ tay câu ({path.name}): {exc}") from exc
                    errors[name] = f"{name}: không đọc được ({type(exc).__name__}); đang dùng bản đã nạp trước đó."
            files = {name: list(sig) if sig else None for name, sig in sigs.items()}
            try:
                data = build(raw["phrasebook.json"], raw.get("vocab.json"), raw.get("dialogues.json"), raw.get("sounds.json"), files)
            except ValueError:
                if self._data is None:
                    raise
                errors["phrasebook.json"] = "phrasebook.json: nội dung không hợp lệ; đang dùng bản đã nạp trước đó."
                self._sigs = sigs
                self._errors = errors
                self._data.warnings = [w for w in self._data.warnings if not w.endswith("trước đó.")] + list(errors.values())
                return self._data
            data.warnings.extend(errors.values())
            self._raw, self._sigs, self._errors, self._data = raw, sigs, errors, data
            return data

    def reload(self) -> ContentData:
        return self.get(force=True)
