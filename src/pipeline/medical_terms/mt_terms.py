"""Drug names around machine translation.

VinAI Translate copies a drug name it does not know letter by letter, so the Vietnamese
spelling leaks into English ("amoxicilin", "omeprazol", "cetirizin", "ceftriaxon"), and
now and then it mangles or drops a name. Four tools, all driven by the lexicon:

* ``protect_drug_terms``: before MT, write each source drug name in the spelling the
  model knows best (the English INN), so "amoxicilin" is decoded as "amoxicillin".
* ``fix_drug_terms``: after MT, make sure every source drug appears in its canonical
  target spelling, replacing a leaked source spelling or a near-miss rendering.
* ``rank_hypotheses``: among beam n-best candidates prefer one that keeps every drug
  name and dosage-form/route phrase of the source (only reorders when top-1 loses one).
* ``drug_term_issues``: safety-gate check; a translation that drops a drug name, or
  names a drug the source does not mention (a swap), is flagged.

Everything degrades to a no-op when the lexicon is missing.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .lexicon import DrugLexicon, TermEntry, load_lexicon, nfc
from .phonetic import phonetic_key

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[^\W_]+(?:[-‐][^\W_]+)*", re.UNICODE)
NEAR_MISS_THRESHOLD = 0.75


def _langs(direction: str) -> Tuple[str, str]:
    source, _, target = direction.partition("_to_")
    return source, target


def _lexicon(lexicon: Optional[DrugLexicon]) -> Optional[DrugLexicon]:
    try:
        lex = lexicon if lexicon is not None else load_lexicon()
    except Exception:  # pragma: no cover - load_lexicon never raises
        return None
    return None if lex.is_empty else lex


def _source_langs(source_lang: str) -> List[str]:
    # A Vietnamese sentence may also write the English INN ("amlodipine").
    return [source_lang, "en"] if source_lang != "en" else ["en"]


def _accepted_target_langs(target_lang: str) -> List[str]:
    # A Vietnamese translation may keep the English INN; English needs English names.
    return [target_lang, "en"] if target_lang != "en" else ["en"]


def source_drugs(source: str, source_lang: str, lexicon: Optional[DrugLexicon] = None) -> List[TermEntry]:
    lex = _lexicon(lexicon)
    if lex is None or not source:
        return []
    seen: Dict[str, TermEntry] = {}
    for _, _, entry, _ in lex.find(source, source_lang, langs=_source_langs(source_lang)):
        seen.setdefault(entry.id, entry)
    return list(seen.values())


def _present(lex: DrugLexicon, text: str, entry: TermEntry, langs: Sequence[str]) -> bool:
    return any(e.id == entry.id for _, _, e, _ in lex.find(text, langs[0], langs=list(langs)))


def _canonical_target(entry: TermEntry, target_lang: str) -> Optional[str]:
    return entry.canonical(target_lang) or entry.canonical("en")


def _case_like(original: str, replacement: str, entry: TermEntry, at_start: bool) -> str:
    if entry.is_brand:
        return replacement
    if at_start or original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


# ----------------------------------------------------------------------------- protect
def protect_drug_terms(
    text: str, direction: str, lexicon: Optional[DrugLexicon] = None
) -> Tuple[str, Dict[str, str]]:
    """Rewrite source drug names to the spelling the MT model translates best.

    Returns ``(text, mapping)`` where mapping is {written-in-source: written-for-model}.
    VI->EN: Vietnamese pharmacopoeia spellings become the English INN
    ("amoxicilin" -> "amoxicillin", "omeprazol" -> "omeprazole"); EN->VI is unchanged
    (the English INN already is the form the model knows).
    """
    lex = _lexicon(lexicon)
    source_lang, target_lang = _langs(direction)
    if lex is None or not text or source_lang != "vi" or target_lang != "en":
        return text, {}
    value = nfc(text)
    mapping: Dict[str, str] = {}
    for start, end, entry, surface in reversed(lex.find(value, "vi", langs=["vi", "en"])):
        english = entry.canonical("en")
        if not english or surface.casefold() in (f.casefold() for f in entry.forms("en")):
            continue
        at_start = not value[:start].strip()
        replacement = _case_like(surface, english, entry, at_start)
        mapping[surface] = replacement
        value = value[:start] + replacement + value[end:]
    return (value, mapping) if mapping else (text, {})


def restore_drug_terms(text: str, mapping: Dict[str, str]) -> str:
    """Inverse of a placeholder mapping {placeholder: name} (kept for API symmetry)."""
    for placeholder, name in mapping.items():
        text = re.sub(rf"(?i)\b{re.escape(placeholder)}\b", lambda _m: name, text)
    return text


# ----------------------------------------------------------------------------- fix
def _near_miss_span(
    lex: DrugLexicon, output: str, entry: TermEntry, protected: List[Tuple[int, int]],
    source: str = "",
) -> Optional[Tuple[int, int, float]]:
    """Best 1-3 word span of ``output`` that sounds like ``entry`` (a mangled rendering)."""
    try:
        from rapidfuzz.distance import Levenshtein

        similarity = Levenshtein.normalized_similarity
    except ImportError:  # pragma: no cover
        import difflib

        similarity = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()  # noqa: E731
    keys = {phonetic_key(form) for lang in entry.spellings for form in entry.forms(lang)}
    keys |= {phonetic_key(form) for lang in entry.spoken for form in entry.spoken[lang]}
    keys = {key for key in keys if len(key) >= 5}
    if not keys:
        return None
    words = list(_WORD.finditer(output))
    best: Optional[Tuple[int, int, float]] = None
    for i in range(len(words)):
        for j in range(i + 1, min(i + 3, len(words)) + 1):
            start, end = words[i].start(), words[j - 1].end()
            if any(start < p_end and p_start < end for p_start, p_end in protected):
                break
            if j - i > 1 and not re.fullmatch(r"[\s\-‐]+", output[words[i].end():words[j - 1].start()] or " "):
                break
            key = phonetic_key(output[start:end])
            if len(key) < 5:
                continue
            # A word copied from the source (another drug, a name) is not a mangled one.
            if re.search(rf"(?i)(?<!\w){re.escape(output[start:end])}(?!\w)", source):
                continue
            score = max(similarity(key, k) for k in keys)
            if score >= NEAR_MISS_THRESHOLD and (best is None or score > best[2]):
                best = (start, end, score)
    return best


def fix_drug_terms(
    output: str, source: str, direction: str, lexicon: Optional[DrugLexicon] = None
) -> str:
    """Make every source drug name appear in its target spelling in ``output``."""
    lex = _lexicon(lexicon)
    if lex is None or not output or not source:
        return output
    source_lang, target_lang = _langs(direction)
    accepted = _accepted_target_langs(target_lang)
    value = output
    for entry in source_drugs(source, source_lang, lex):
        if _present(lex, value, entry, accepted):
            continue
        canonical = _canonical_target(entry, target_lang)
        if not canonical:
            continue
        # Other drugs already correct in the output must not be rewritten.
        protected = [(s, e) for s, e, other, _ in lex.find(value, accepted[0], langs=accepted + [source_lang])
                     if other.id != entry.id]
        leaked = [
            (s, e) for s, e, other, _ in lex.find(value, source_lang, langs=[source_lang] + list(entry.spellings))
            if other.id == entry.id
        ]
        if leaked:
            start, end = leaked[0]
        else:
            near = _near_miss_span(lex, value, entry, protected, source)
            if near is None:
                continue
            start, end, _score = near
        original = value[start:end]
        at_start = not value[:start].strip()
        value = value[:start] + _case_like(original, canonical, entry, at_start) + value[end:]
    return value


# ----------------------------------------------------------------------------- rank
def _coverage(lex: DrugLexicon, text: str, drugs: List[TermEntry], phrases: List[TermEntry], target_lang: str) -> int:
    accepted = _accepted_target_langs(target_lang)
    hits = sum(_present(lex, text, entry, accepted) for entry in drugs)
    if phrases:
        found = {e.id for _, _, e, _ in lex.find(text, target_lang, phrases=True, prefix=target_lang == "en")}
        hits += sum(entry.id in found for entry in phrases)
    return hits


def rank_hypotheses(
    hypotheses: Sequence[str], source: str, direction: str, lexicon: Optional[DrugLexicon] = None
) -> List[int]:
    """Order of n-best indices: model order, except that when the top hypothesis loses a
    source drug name or dosage-form/route phrase, the earliest hypothesis that keeps the
    most of them (after ``fix_drug_terms``) moves to the front."""
    order = list(range(len(hypotheses)))
    lex = _lexicon(lexicon)
    if lex is None or len(hypotheses) < 2 or not source:
        return order
    source_lang, target_lang = _langs(direction)
    drugs = source_drugs(source, source_lang, lex)
    found = lex.find(source, source_lang, phrases=True, prefix=source_lang == "en")
    phrases = list({e.id: e for _, _, e, _ in found if e.rerank}.values())
    if not drugs and not phrases:
        return order
    scores = [
        _coverage(lex, fix_drug_terms(h, source, direction, lex), drugs, phrases, target_lang)
        for h in hypotheses
    ]
    best = max(scores)
    if scores[0] == best:
        return order
    first = scores.index(best)
    return [first] + [i for i in order if i != first]


# ----------------------------------------------------------------------------- safety
def _same_drug(a: TermEntry, b: TermEntry) -> bool:
    return a.id == b.id or (a.generic or a.id) == (b.generic or b.id) or a.generic == b.id or b.generic == a.id


def drug_term_issues(
    source: str, target: str, source_lang: str, target_lang: str, lexicon: Optional[DrugLexicon] = None
) -> List[str]:
    """``drug_name_missing:<id>`` for a source drug absent from the translation and
    ``drug_name_unexpected:<id>`` for a drug the translation names but the source does not."""
    lex = _lexicon(lexicon)
    if lex is None or not source or not target or source_lang == target_lang:
        return []
    issues: List[str] = []
    in_source = source_drugs(source, source_lang, lex)
    accepted = _accepted_target_langs(target_lang)
    for entry in in_source:
        if not _present(lex, target, entry, accepted):
            issues.append(f"drug_name_missing:{entry.id}")
    in_target = {e.id: e for _, _, e, _ in lex.find(target, accepted[0], langs=accepted)}
    for entry in in_target.values():
        if not any(_same_drug(entry, other) for other in in_source):
            issues.append(f"drug_name_unexpected:{entry.id}")
    return issues
