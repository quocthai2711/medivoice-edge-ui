"""Conservative post-ASR correction of drug names.

``correct_asr_terms(text, lang)`` looks for word spans that sound like a lexicon drug
name but are not written like one ("a mốc xi xi lin", "mét phọc min", "amlo dipine")
and rewrites them to the canonical spelling of that language. It is built to leave
correct sentences alone:

* a span that already is a known written form is never touched;
* a fuzzy match needs a long key, high similarity, and a medication context in the same
  sentence (thuốc, uống, viên, mg, tablet, take, ...), or a non-Vietnamese Latin word;
* spans may not start or end on a common function word;
* sentences with no context word and no foreign-looking word return immediately.

Returns ``(text, corrections)``; each correction is a dict with ``start``/``end`` (in the
input), ``original``, ``replacement``, ``term_id``, ``score`` and ``method``.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from .lexicon import DrugLexicon, load_lexicon, nfc
from .phonetic import is_vietnamese_syllable, key_from_tokens, phonetic_key

logger = logging.getLogger(__name__)

MAX_SPAN_TOKENS = 6
MIN_EXACT_KEY = 6
MIN_FUZZY_KEY = 8
FUZZY_THRESHOLD = 0.86
# A span in a drug slot (right after "uống/tiêm/thuốc/take ..." or right before a dose)
# may match more loosely, if no other drug comes close.
SLOT_THRESHOLD = 0.77
SLOT_MARGIN = 0.10
MIN_SLOT_KEY = 6
EN_SLOT_THRESHOLD = 0.75
EN_MIN_SLOT_KEY = 7

_VI_TRIGGERS = {
    "uống", "dùng", "tiêm", "ngừng", "dừng", "thuốc", "xịt", "bôi", "ngậm", "kê", "truyền",
    "pha", "liều", "sang", "đổi", "tra", "nhỏ",
}
_VI_DOSE_NEXT = {
    "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười", "viên", "dạng",
    "mg", "miligam", "mi", "gói", "ống", "siro", "sủi",
}
_EN_TRIGGERS = {
    "take", "taking", "took", "give", "giving", "prescribed", "inject", "start", "stop",
    "stopping", "use", "using", "on", "of", "besides", "after", "while",
}
_EN_DOSE_NEXT = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twenty",
    "fifty", "hundred", "tablet", "tablets", "mg", "milligrams", "syrup", "cream",
}

_VI_CONTEXT = re.compile(
    r"(?i)\b(?:thuốc|uống|viên|tiêm|liều|miligam|mi li gam|mg|gam|ml|gói|ống|siro|xịt|bôi|"
    r"nhỏ|kê|đơn thuốc|dị ứng|kháng sinh|ngậm|dùng|ngừng|truyền|sủi|pha|hạ sốt|giảm đau)\b"
)
_EN_CONTEXT = re.compile(
    r"(?i)\b(?:take|took|taking|tablets?|pills?|capsules?|mg|milligrams?|micrograms?|grams?|"
    r"doses?|dosage|prescribed?|prescription|inject(?:ion)?|units?|syrup|cream|ointment|drops|"
    r"inhaler|puffs?|medicines?|medications?|drugs?|allergic|antibiotics?|stop|give|use|"
    r"sachets?|daily|twice|times a day)\b"
)
_VI_STOP = {
    "và", "là", "có", "không", "của", "cho", "thì", "mà", "với", "để", "khi", "nếu", "đã",
    "đang", "sẽ", "rồi", "này", "đó", "uống", "thuốc", "viên", "tiêm", "dùng", "mỗi", "ngày",
    "lần", "sau", "trước", "bác", "sĩ", "anh", "chị", "em", "ông", "bà", "bé", "tôi", "hay",
    "hoặc", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười", "gói",
    "ống", "siro", "miligam", "gam", "mg", "ml", "nhé", "ạ", "thêm", "ngừng", "bị", "được",
    "cũng", "vẫn", "các", "những", "người", "bệnh", "nhân", "sáng", "tối", "trưa", "chiều",
}
_EN_STOP = {
    "the", "a", "an", "of", "and", "or", "to", "take", "taking", "took", "tablet", "tablets",
    "pill", "pills", "capsule", "with", "for", "in", "on", "at", "is", "are", "you", "your",
    "i", "it", "do", "not", "no", "give", "use", "stop", "mg", "milligrams", "dose", "a",
    "day", "daily", "twice", "once", "times", "every", "after", "before", "one", "two",
    "three", "four", "five", "six", "seven", "eight", "nine", "ten", "hundred", "and",
    "units", "of", "be", "can", "should", "must", "if", "while", "when", "this", "that",
}
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


class _Index:
    """Phonetic keys of every written and spoken form, per language."""

    def __init__(self, lexicon: DrugLexicon, lang: str):
        self.lang = lang
        self.exact: Dict[str, Tuple[str, str]] = {}  # key -> (term_id, canonical)
        self.by_length: Dict[int, List[Tuple[str, str, str]]] = {}
        self.written: set[str] = set()
        other = "en" if lang == "vi" else "vi"
        self.protected: set[str] = {nfc(p).casefold() for p in lexicon.asr_protected}
        for entry in lexicon.drugs:
            canonical = entry.canonical(lang) or entry.canonical("en")
            if not canonical:
                continue
            if not entry.asr_correct:
                for form in list(entry.forms(lang)) + list(entry.forms(other)):
                    self.written.add(nfc(form).casefold())
                continue
            forms = list(entry.forms(lang)) + list(entry.forms(other))
            for form in forms:
                self.written.add(nfc(form).casefold())
            sources = forms + list(entry.spoken.get(lang, ())) + list(entry.spoken.get(other, ()))
            for form in sources:
                key = phonetic_key(nfc(form))
                if len(key) < 4:
                    continue
                if key in self.exact and self.exact[key][0] != entry.id:
                    # Two drugs share a sound key: ambiguous, never auto-correct to it.
                    self.exact[key] = ("", "")
                    continue
                self.exact.setdefault(key, (entry.id, canonical))
        for key, (term_id, canonical) in self.exact.items():
            if term_id:
                self.by_length.setdefault(len(key), []).append((key, term_id, canonical))
        self._choices: Dict[int, List[Tuple[str, str, str]]] = {}

    def choices_for(self, length: int) -> List[Tuple[str, str, str]]:
        cached = self._choices.get(length)
        if cached is None:
            low, high = int(length * 0.8), int(length * 1.25) + 1
            cached = [row for size in range(low, high + 1) for row in self.by_length.get(size, ())]
            self._choices[length] = cached
        return cached


@lru_cache(maxsize=8)
def _index_for(lexicon_id: int, lang: str) -> Optional[_Index]:
    lexicon = _LEXICONS.get(lexicon_id)
    if lexicon is None or lexicon.is_empty:
        return None
    return _Index(lexicon, lang)


_LEXICONS: Dict[int, DrugLexicon] = {}


def _get_index(lexicon: DrugLexicon, lang: str) -> Optional[_Index]:
    _LEXICONS[id(lexicon)] = lexicon
    return _index_for(id(lexicon), lang)


try:
    from rapidfuzz import process as _rf_process
    from rapidfuzz.distance import Levenshtein as _Levenshtein
except ImportError:  # pragma: no cover - rapidfuzz ships with the runtime
    _rf_process = None
    _Levenshtein = None


def _best_fuzzy(index: "_Index", key: str, cutoff: float = FUZZY_THRESHOLD):
    """(score, term_id, canonical, best score of any other drug) or None."""
    choices = index.choices_for(len(key))
    if not choices:
        return None
    if _rf_process is not None:
        hits = _rf_process.extract(
            key,
            [c[0] for c in choices],
            scorer=_Levenshtein.normalized_similarity,
            score_cutoff=min(cutoff, SLOT_THRESHOLD) - SLOT_MARGIN,
            limit=8,
        )
        scored = [(score, choices[pos][1], choices[pos][2]) for _, score, pos in hits]
    else:
        import difflib

        scored = [(difflib.SequenceMatcher(None, key, c[0]).ratio(), c[1], c[2]) for c in choices]
    scored.sort(key=lambda row: -row[0])
    if not scored or scored[0][0] < cutoff:
        return None
    best = scored[0]
    other = max((row[0] for row in scored if row[1] != best[1]), default=0.0)
    return best[0], best[1], best[2], other


def _is_foreign(token: str, lang: str) -> bool:
    """A Latin word that cannot be a Vietnamese syllable (or, in English, is not a stopword)."""
    if lang == "vi":
        return len(token) >= 4 and not is_vietnamese_syllable(token)
    return False


def _slot_span_ok(lang, words, folded, start, end, key, has_foreign, stop) -> bool:
    """Spans allowed into the looser drug-slot tier.

    Vietnamese: a name heard as three or more Vietnamese syllables ("phô rô sờ mít"), no
    Latin word (an unknown real drug such as "prednisone" stays as it is). English: one
    to three capitalised or non-dictionary-looking words in the slot ("Clopadogel",
    "Furoz mind"), never a stopword.
    """
    if len(key) < MIN_SLOT_KEY or any(w in stop for w in folded[start:end]):
        return False
    if not _in_drug_slot(folded, start, end, lang):
        return False
    if lang == "vi":
        return (
            end - start >= 3
            and not has_foreign
            and all(is_vietnamese_syllable(w) for w in words[start:end])
        )
    return end - start <= 3 and len(key) >= EN_MIN_SLOT_KEY and words[start][:1].isupper()


def _in_drug_slot(folded: List[str], start: int, end: int, lang: str) -> bool:
    triggers, dose_next = (_VI_TRIGGERS, _VI_DOSE_NEXT) if lang == "vi" else (_EN_TRIGGERS, _EN_DOSE_NEXT)
    after_trigger = start > 0 and folded[start - 1] in triggers
    before_dose = end < len(folded) and folded[end] in dose_next
    return after_trigger or before_dose


def _match_case(original: str, replacement: str, is_brand: bool) -> str:
    if is_brand or not original[:1].isupper():
        return replacement
    return replacement[:1].upper() + replacement[1:]


def correct_asr_terms(
    text: str, lang: str, lexicon: Optional[DrugLexicon] = None
) -> Tuple[str, List[dict]]:
    """Rewrite misrecognised drug names to their canonical spelling (see module doc)."""
    if not text or lang not in ("vi", "en"):
        return text, []
    try:
        lexicon = lexicon if lexicon is not None else load_lexicon()
        index = _get_index(lexicon, lang)
    except Exception:  # never break ASR because of the lexicon
        logger.exception("Drug lexicon index failed; ASR term correction disabled")
        return text, []
    if index is None:
        return text, []

    value = nfc(text)
    tokens = list(_WORD.finditer(value))
    if not tokens:
        return text, []
    context = (_VI_CONTEXT if lang == "vi" else _EN_CONTEXT).search(value) is not None
    foreign = [_is_foreign(t.group(0), lang) for t in tokens]
    if not context and not any(foreign):
        return text, []
    stop = _VI_STOP if lang == "vi" else _EN_STOP
    folded = [t.group(0).casefold() for t in tokens]
    words = tuple(t.group(0) for t in tokens)
    numeric = [any(ch.isdigit() for ch in w) for w in words]

    # Spans already written as a known form (one word or several) are protected.
    protected = [False] * len(tokens)
    for start in range(len(tokens)):
        for size in range(min(4, len(tokens) - start), 0, -1):
            joined = " ".join(folded[start : start + size])
            if joined in index.written or joined in index.protected:
                for k in range(start, start + size):
                    protected[k] = True
                break

    candidates: List[Tuple[float, int, int, int, str, str, str]] = []
    for start in range(len(tokens)):
        if protected[start] or folded[start] in stop or numeric[start]:
            continue
        for end in range(start + 1, min(start + MAX_SPAN_TOKENS, len(tokens)) + 1):
            if protected[end - 1] or numeric[end - 1]:
                break
            if folded[end - 1] in stop:
                continue
            # Only whitespace/hyphens may separate the words of one name.
            gap_ok = all(
                re.fullmatch(r"[\s\-‐]+", value[tokens[k].end() : tokens[k + 1].start()])
                for k in range(start, end - 1)
            )
            if not gap_ok:
                break
            key = key_from_tokens(words[start:end])
            if len(key) < MIN_EXACT_KEY:
                continue
            has_foreign = any(foreign[start:end])
            hit = index.exact.get(key)
            if hit and hit[0]:
                if context or has_foreign:
                    candidates.append((1.0, end - start, start, end, hit[0], hit[1], "phonetic_exact"))
                continue
            if not context:
                continue
            # A single ordinary Vietnamese word is never a drug name on its own.
            if end - start == 1 and not has_foreign and lang == "vi":
                continue
            if len(key) >= MIN_FUZZY_KEY:
                best = _best_fuzzy(index, key)
                if best is not None:
                    candidates.append((best[0], end - start, start, end, best[1], best[2], "phonetic_fuzzy"))
                    continue
            if not _slot_span_ok(lang, words, folded, start, end, key, has_foreign, stop):
                continue
            best = _best_fuzzy(index, key, SLOT_THRESHOLD if lang == "vi" else EN_SLOT_THRESHOLD)
            if best is not None and best[0] - best[3] >= SLOT_MARGIN:
                candidates.append((best[0], end - start, start, end, best[1], best[2], "phonetic_slot"))

    if not candidates:
        return text, []
    candidates.sort(key=lambda c: (-c[0], -c[1], c[2]))
    chosen: List[Tuple[float, int, int, int, str, str, str]] = []
    for cand in candidates:
        if any(cand[2] < other[3] and other[2] < cand[3] for other in chosen):
            continue
        chosen.append(cand)
    chosen.sort(key=lambda c: c[2])

    out: List[str] = []
    corrections: List[dict] = []
    cursor = 0
    for score, _size, start, end, term_id, canonical, method in chosen:
        span_start, span_end = tokens[start].start(), tokens[end - 1].end()
        original = value[span_start:span_end]
        entry = lexicon.by_id(term_id)
        replacement = _match_case(original, canonical, bool(entry and entry.is_brand))
        if replacement == original:
            continue
        out.append(value[cursor:span_start])
        out.append(replacement)
        cursor = span_end
        corrections.append(
            {
                "start": span_start,
                "end": span_end,
                "original": original,
                "replacement": replacement,
                "term_id": term_id,
                "score": round(score, 3),
                "method": method,
            }
        )
    if not corrections:
        return text, []
    out.append(value[cursor:])
    return "".join(out), corrections
