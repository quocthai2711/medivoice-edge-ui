"""Load the curated drug lexicon (configs/medical_terms/drug_lexicon.json).

The file is language-extensible: every entry holds spelling lists keyed by language
code ("vi", "en", "zh", "ko", ...) plus optional ``<lang>_spoken`` lists with the way a
speaker of that language pronounces the name, written as an ASR would emit it. The first
spelling of a language is the canonical one the pipeline writes.

A missing or malformed file never raises at runtime: ``load_lexicon`` returns an empty
lexicon and logs a warning, so ASR/MT keep working without term handling.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEXICON_PATH = ROOT / "configs" / "medical_terms" / "drug_lexicon.json"
MAX_LEXICON_BYTES = 2_000_000


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


@dataclass(frozen=True)
class TermEntry:
    id: str
    kind: str  # "generic" | "brand" | "phrase"
    spellings: Dict[str, Tuple[str, ...]]  # lang -> written forms, canonical first
    spoken: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    generic: Optional[str] = None
    drug_class: Optional[str] = None
    asr_correct: bool = True  # False: never used as a post-ASR correction target
    rerank: bool = True  # False: an everyday word ("gói" = parcel) that must not reorder n-best

    def canonical(self, lang: str) -> Optional[str]:
        forms = self.spellings.get(lang)
        return forms[0] if forms else None

    def forms(self, lang: str) -> Tuple[str, ...]:
        return self.spellings.get(lang, ())

    @property
    def is_brand(self) -> bool:
        return self.kind == "brand"


@dataclass
class DrugLexicon:
    drugs: List[TermEntry] = field(default_factory=list)
    phrases: List[TermEntry] = field(default_factory=list)
    path: Optional[Path] = None
    # Ordinary words/phrases that sound like a drug name ("tỷ lệ non" ~ Tylenol); ASR
    # correction never rewrites a span that touches one.
    asr_protected: Tuple[str, ...] = ()
    _patterns: Dict[Tuple[str, str, bool], List[Tuple[re.Pattern, TermEntry, str]]] = field(
        default_factory=dict, repr=False
    )

    @property
    def is_empty(self) -> bool:
        return not self.drugs

    def by_id(self, term_id: str) -> Optional[TermEntry]:
        for entry in self.drugs + self.phrases:
            if entry.id == term_id:
                return entry
        return None

    def written_patterns(
        self, lang: str, *, phrases: bool = False, prefix: bool = False
    ) -> List[Tuple[re.Pattern, TermEntry, str]]:
        """Regexes for every written form in ``lang``, longest first.

        ``prefix`` lets an English phrase match an inflected word ("eye drop" ->
        "eye drops"); drug names always need a full-word match.
        """
        key = (lang, "phrases" if phrases else "drugs", prefix)
        cached = self._patterns.get(key)
        if cached is not None:
            return cached
        rows: List[Tuple[re.Pattern, TermEntry, str]] = []
        for entry in self.phrases if phrases else self.drugs:
            for form in entry.forms(lang):
                words = [re.escape(word) for word in form.split()]
                if not words:
                    continue
                body = r"[\s-]+".join(words)
                tail = r"" if prefix and len(form) >= 5 else r"(?![\w])"
                rows.append((re.compile(rf"(?i)(?<![\w]){body}{tail}"), entry, form))
        rows.sort(key=lambda row: -len(row[2]))
        self._patterns[key] = rows
        return rows

    def find(
        self, text: str, lang: str, *, phrases: bool = False, prefix: bool = False,
        langs: Optional[Sequence[str]] = None,
    ) -> List[Tuple[int, int, TermEntry, str]]:
        """Non-overlapping written-form matches (start, end, entry, surface) in text order.

        One combined regex per (languages, kind, prefix): longest forms first, so
        "alpha chymotrypsin" wins over a shorter form at the same position.
        """
        value = nfc(text)
        if not value:
            return []
        pattern, lookup = self._combined(tuple(langs or (lang,)), phrases, prefix)
        if pattern is None:
            return []
        found: List[Tuple[int, int, TermEntry, str]] = []
        for match in pattern.finditer(value):
            entry = lookup.get(_surface_key(match.group(0)))
            if entry is not None:
                found.append((match.start(), match.end(), entry, match.group(0)))
        return found

    def _combined(self, langs: Tuple[str, ...], phrases: bool, prefix: bool):
        key = ("combined", langs, phrases, prefix)
        cached = self._patterns.get(key)
        if cached is not None:
            return cached
        rows: List[Tuple[str, str, TermEntry]] = []
        lookup: Dict[str, TermEntry] = {}
        for code in langs:
            for entry in self.phrases if phrases else self.drugs:
                for form in entry.forms(code):
                    words = [re.escape(word) for word in form.split()]
                    if not words:
                        continue
                    lookup.setdefault(_surface_key(form), entry)
                    tail = r"" if prefix and len(form) >= 5 else r"(?![\w])"
                    rows.append((form, r"[\s-]+".join(words) + tail, entry))
        if not rows:
            result = (None, {})
        else:
            rows.sort(key=lambda row: -len(row[0]))
            body = "|".join(f"(?:{alt})" for _, alt, _ in rows)
            result = (re.compile(rf"(?i)(?<![\w])(?:{body})"), lookup)
        self._patterns[key] = result
        return result


def _surface_key(text: str) -> str:
    return " ".join(re.split(r"[\s-]+", nfc(text).casefold().strip()))


def _as_forms(value: object) -> Tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    return tuple(nfc(item).strip() for item in value if isinstance(item, str) and item.strip())


def _parse_entry(raw: dict, kind_default: str) -> Optional[TermEntry]:
    term_id = raw.get("id")
    if not isinstance(term_id, str) or not term_id:
        return None
    spellings: Dict[str, Tuple[str, ...]] = {}
    spoken: Dict[str, Tuple[str, ...]] = {}
    for key, value in raw.items():
        if key in ("id", "kind", "generic", "class", "forms", "note", "asr", "rerank"):
            continue
        forms = _as_forms(value)
        if not forms:
            continue
        if key.endswith("_spoken"):
            spoken[key[: -len("_spoken")]] = forms
        elif re.fullmatch(r"[a-z]{2,3}", key):
            spellings[key] = forms
    if not spellings:
        return None
    return TermEntry(
        id=term_id,
        kind=str(raw.get("kind", kind_default)),
        spellings=spellings,
        spoken=spoken,
        generic=raw.get("generic") if isinstance(raw.get("generic"), str) else None,
        drug_class=raw.get("class") if isinstance(raw.get("class"), str) else None,
        asr_correct=raw.get("asr", True) is not False,
        rerank=raw.get("rerank", True) is not False,
    )


def parse_lexicon(data: object, path: Optional[Path] = None) -> DrugLexicon:
    if not isinstance(data, dict):
        raise ValueError("drug lexicon root must be an object")
    drugs = [e for e in (_parse_entry(r, "generic") for r in data.get("entries", []) if isinstance(r, dict)) if e]
    phrases = [e for e in (_parse_entry(r, "phrase") for r in data.get("phrases", []) if isinstance(r, dict)) if e]
    ids = [e.id for e in drugs + phrases]
    if len(ids) != len(set(ids)):
        raise ValueError("drug lexicon has duplicate ids")
    protected = _as_forms(data.get("asr_protected", []))
    return DrugLexicon(drugs=drugs, phrases=phrases, path=path, asr_protected=protected)


_CACHE: Dict[str, DrugLexicon] = {}
_CACHE_LOCK = threading.Lock()


def load_lexicon(path: Optional[Path | str] = None) -> DrugLexicon:
    """Load (and cache) the lexicon; an unreadable file yields an empty lexicon."""
    resolved = Path(path) if path is not None else DEFAULT_LEXICON_PATH
    key = str(resolved)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        try:
            if resolved.stat().st_size > MAX_LEXICON_BYTES:
                raise ValueError("drug lexicon is too large")
            lexicon = parse_lexicon(json.loads(resolved.read_text(encoding="utf-8")), resolved)
        except (OSError, ValueError) as exc:
            logger.warning("Drug lexicon unavailable (%s): %s", resolved, exc)
            lexicon = DrugLexicon(path=resolved)
        _CACHE[key] = lexicon
        return lexicon


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def iter_forms(entry: TermEntry, langs: Iterable[str]) -> Iterable[str]:
    for lang in langs:
        yield from entry.forms(lang)
