"""Emergency-phrase matcher for the red "Cảnh báo cấp cứu" alert.

The phrases live in ``configs/emergency_terms.json`` (curated, reviewable, per language with a
severity). A turn is checked on the spoken sentence and on its machine translation; the higher
level wins, so a translation that drops "không" cannot silence a real emergency and a
translation that invents one still alerts (better a false alarm than a missed one).

Levels:

* ``alert``  - an affirmative mention ("Tôi bị khó thở", "I can't breathe"): red banner,
  flashing border, the turn highlighted, "Đã xử lý" to acknowledge.
* ``notice`` - the same phrase negated in its clause ("không khó thở", "no chest pain",
  "没有胸痛", "가슴 통증은 없어요"), asked as a question ("Chị có khó thở không?") or stated as a
  condition ("Nếu đau ngực thì quay lại ngay", "come back if ..."): a small amber note on the
  turn, no banner. A negation that belongs to the phrase itself ("không thở được",
  "can't breathe") is not a negation of it.

Pure Python, no model. Matching: NFC + casefold; Latin scripts need whole words, Chinese and
Korean match substrings. Vietnamese typed without any diacritics ("kho tho") also matches the
stripped forms.
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TERMS_PATH = ROOT / "configs" / "emergency_terms.json"
LANGS = ("vi", "en", "zh", "ko")
ALERT_SEVERITIES = ("critical", "high")
_CJK = ("zh", "ko")

# Negation cues that, before the phrase in the same clause, make it a negated mention.
_NEG_BEFORE = {
    "vi": re.compile(
        r"(?<!\w)(?:không còn|không hề bị|không hề|không có|không bị|không thấy|không|chưa|chẳng|chả|"
        r"đừng|đã hết|hết bị|đỡ|bớt)(?!\w)"
    ),
    "en": re.compile(
        r"(?<![\w'])(?:no|not|never|without|denies|denied|deny|"
        r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|"
        r"do not|does not|did not|is not|are not|was not|has not|have not|"
        r"no longer|free of|no more|negative for|ruled out)(?![\w'])"
    ),
    "zh": re.compile(r"不|(?<!有)没有|没(?!有)|无|未|否认|并非"),  # "有没有" asks, it does not negate
    "ko": re.compile(r"(?<![가-힣])안(?=\s)|(?<![가-힣])못(?=\s)"),
}
# Korean negates after the predicate ("가슴 통증은 없어요", "아프지 않아요").
_NEG_AFTER_KO = re.compile(r"^[^.!?。！？,]{0,8}?(?:없|않|아니)")
_STILL = re.compile(r"(?<!\w)(?:vẫn|vẫn còn|lại|still|again|but)(?!\w)|还|仍|又|여전히|아직도")
_NEG_WINDOW_WORDS = 4  # vi/en: cue at most this many words before the phrase
_NEG_WINDOW_CHARS = 4  # zh/ko: cue at most this many characters before the phrase

_CONDITIONAL = {
    "vi": re.compile(r"(?<!\w)(?:nếu|lỡ|trường hợp|hễ|phòng khi|khi nào thấy|khi nào có)(?!\w)"),
    "en": re.compile(r"(?<![\w'])(?:if|in case|should you|whenever|unless)(?![\w'])"),
    "zh": re.compile(r"如果|要是|万一|假如|若|一旦"),
    "ko": re.compile(r"만약|만일|경우에"),
}
# Korean conditional ending right after the phrase ("가슴이 아프면", "숨이 차면").
_KO_COND_AFTER = re.compile(r"^\S{0,3}?(?:으면|면|거든)")

_QUESTION_END = re.compile(r"[?？]\s*$")
# "Chị có (bị) khó thở không" without a question mark (ASR may drop it).
_VI_QUESTION = re.compile(r"(?<!\w)có(?!\w).*(?<!\w)(?:không|chưa)\s*$")
_EN_QUESTION_START = re.compile(
    r"(?i)^\s*(?:do|does|did|are|is|was|were|have|has|had|any|can|could|will|would|"
    r"how|what|when|where|why|who)(?![\w'])"
)
_ZH_QUESTION = re.compile(r"(?:吗|么|呢|有没有|是不是|会不会)\s*[?？。]?\s*$|有没有|是否")
_KO_QUESTION = re.compile(r"(?:까|나요|가요|세요\?|어요\?|니)\s*[?？]?\s*$")

_CLAUSE_SPLIT = {
    "vi": re.compile(r"[,;:.!?…\n]+|(?<!\w)(?:nhưng mà|nhưng|tuy nhiên)(?!\w)"),
    "en": re.compile(r"[,;:.!?…\n]+|(?<![\w'])(?:but|however|although|though)(?![\w'])"),
    "zh": re.compile(r"[，,；;：:。！？!?…\n]+|但是|可是|不过"),
    "ko": re.compile(r"[,;:.!?…\n]+|하지만|그런데|그러나"),
}
_SENTENCE_SPLIT = re.compile(r"[.!?。！？\n]+")
_STANDALONE_FILLER = re.compile(
    r"(?i)^(?:please|oh|god|someone|somebody|làm ơn|ơi|trời ơi|bác sĩ ơi|ai đó|"
    r"请|快|医生|선생님|제발)?\s*"
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _fold(text: str) -> str:
    """Casefold with typographic apostrophes made ASCII (offset-preserving)."""
    return _nfc(text).casefold().translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'"}))


def strip_vi_diacritics(text: str) -> str:
    out = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", "".join(ch for ch in out if unicodedata.category(ch) != "Mn"))


_VI_MARKS = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]", re.I
)


@dataclass(frozen=True)
class Concept:
    id: str
    severity: str
    label_vi: str
    forms: dict[str, tuple[str, ...]]
    standalone: dict[str, tuple[str, ...]] = field(default_factory=dict)
    exclude: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def canonical(self, lang: str) -> str:
        forms = self.forms.get(lang) or self.standalone.get(lang) or ()
        return forms[0] if forms else ""


@dataclass
class EmergencyTerms:
    concepts: list[Concept]
    rule: str = ""
    path: Path | None = None
    _patterns: dict[tuple[str, bool], list[tuple[re.Pattern[str], Concept, str]]] = field(
        default_factory=dict, repr=False
    )

    @property
    def size(self) -> int:
        return sum(
            len(c.forms.get(lang, ())) + len(c.standalone.get(lang, ()))
            for c in self.concepts
            for lang in LANGS
        )

    def patterns(self, lang: str, stripped: bool = False) -> list[tuple[re.Pattern[str], Concept, str]]:
        key = (lang, stripped)
        if key in self._patterns:
            return self._patterns[key]
        rows: list[tuple[re.Pattern[str], Concept, str]] = []
        for concept in self.concepts:
            for form in concept.forms.get(lang, ()):
                surface = strip_vi_diacritics(form) if stripped else form
                rows.append((_form_regex(_fold(surface), lang), concept, form))
        rows.sort(key=lambda row: -len(row[2]))
        self._patterns[key] = rows
        return rows


def _form_regex(form: str, lang: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in form.split()]
    body = r"\s+".join(words)
    if lang in _CJK:
        return re.compile(body.replace(r"\s+", r"\s*") if lang == "zh" else body)
    return re.compile(rf"(?<![\w']){body}(?![\w'])")


def _as_forms(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    return tuple(_nfc(v).strip() for v in value if isinstance(v, str) and v.strip())


def parse_terms(data: Any, path: Path | None = None) -> EmergencyTerms:
    if not isinstance(data, dict) or not isinstance(data.get("terms"), list):
        raise ValueError("emergency terms: root must be an object with a 'terms' list")
    concepts: list[Concept] = []
    seen: set[str] = set()
    for raw in data["terms"]:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            continue
        cid = raw["id"]
        if cid in seen:
            raise ValueError(f"emergency terms: duplicate id {cid}")
        seen.add(cid)
        severity = str(raw.get("severity", "high"))
        if severity not in ALERT_SEVERITIES:
            raise ValueError(f"emergency terms: {cid} has unknown severity {severity}")
        excl = raw.get("exclude") if isinstance(raw.get("exclude"), dict) else {}
        concepts.append(
            Concept(
                id=cid,
                severity=severity,
                label_vi=str(raw.get("label_vi") or cid),
                forms={lang: _as_forms(raw.get(lang)) for lang in LANGS if _as_forms(raw.get(lang))},
                standalone={
                    lang: _as_forms(raw.get(f"{lang}_standalone"))
                    for lang in LANGS
                    if _as_forms(raw.get(f"{lang}_standalone"))
                },
                exclude={lang: _as_forms(excl.get(lang)) for lang in LANGS if _as_forms(excl.get(lang))},
            )
        )
    return EmergencyTerms(concepts=concepts, rule=str(data.get("rule", "")), path=path)


_CACHE: dict[str, EmergencyTerms] = {}
_LOCK = threading.Lock()


def load_terms(path: Path | str | None = None) -> EmergencyTerms:
    resolved = Path(path) if path else DEFAULT_TERMS_PATH
    key = str(resolved.resolve())
    with _LOCK:
        if key not in _CACHE:
            try:
                _CACHE[key] = parse_terms(json.loads(resolved.read_text(encoding="utf-8")), resolved)
            except (OSError, ValueError) as exc:
                # Never crash the interpreter over the list; the UI simply shows no alerts.
                import logging  # noqa: PLC0415

                logging.getLogger(__name__).warning("Emergency terms unavailable (%s): %s", resolved, exc)
                _CACHE[key] = EmergencyTerms(concepts=[], path=resolved)
        return _CACHE[key]


# ------------------------------------------------------------------------- matching
@dataclass(frozen=True)
class Mention:
    concept: Concept
    lang: str
    surface: str  # as written in the text
    start: int
    end: int
    level: str  # "alert" | "notice"
    reason: str  # "" | "negated" | "question" | "conditional"


def _span(spans: list[tuple[int, int]], pos: int) -> tuple[int, int]:
    for start, end in spans:
        if start <= pos < end:
            return start, end
    return (0, 0)


def _segments(text: str, splitter: re.Pattern[str]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = 0
    for m in splitter.finditer(text):
        if m.start() > start:
            out.append((start, m.start()))
        start = m.end()
    if start < len(text):
        out.append((start, len(text)))
    return out or [(0, len(text))]


def _is_question(
    text: str, lang: str, clause: tuple[int, int], sentence: tuple[int, int], start: int
) -> bool:
    """Is the phrase asked about, not stated? Judged on the phrase's own clause, so
    "Tôi khó thở, có sao không?" / "I have chest pain, is it serious?" still alert."""
    clause_text = text[clause[0] : clause[1]].strip()
    if not clause_text:
        return False
    after = text[clause[1] : clause[1] + 2]
    clause_q = "?" in after or "？" in after or bool(_QUESTION_END.search(clause_text))
    sent_after = text[sentence[1] : sentence[1] + 2]
    sentence_q = "?" in sent_after or "？" in sent_after
    before = text[clause[0] : start]
    if lang == "vi":
        # "Chị có (bị) đau ngực, khó thở không?": "có" before the phrase in its clause.
        has_co = bool(re.search(r"(?<!\w)có(?!\w)", before))
        return clause_q or bool(_VI_QUESTION.search(clause_text)) or (has_co and (sentence_q or bool(
            _VI_QUESTION.search(text[sentence[0] : sentence[1]]))))
    if lang == "en":
        opener = bool(_EN_QUESTION_START.search(clause_text) or re.match(r"\s*(?:or|any)\b", clause_text))
        return clause_q or (opener and (sentence_q or not re.search(r"[.!]", text[sentence[1] : sentence[1] + 1])))
    if lang == "zh":
        return clause_q or bool(_ZH_QUESTION.search(clause_text))
    if lang == "ko":
        return clause_q or bool(_KO_QUESTION.search(clause_text))
    return clause_q


def _negated(text: str, lang: str, clause: tuple[int, int], start: int, end: int) -> bool:
    before = text[clause[0] : start]
    pattern = _NEG_BEFORE.get(lang)
    if pattern is not None:
        cues = list(pattern.finditer(before))
        if cues:
            cue = cues[-1]
            gap = before[cue.end() :]
            if _STILL.search(gap):  # "không ngủ được mà vẫn khó thở": still breathless
                return False
            if lang in _CJK:
                if len(gap.replace(" ", "")) <= _NEG_WINDOW_CHARS:
                    return True
            elif len(gap.split()) <= _NEG_WINDOW_WORDS:
                return True
    if lang == "ko" and _NEG_AFTER_KO.search(text[end : clause[1]]):
        return True
    return False


def _conditional(text: str, lang: str, sentence: tuple[int, int], start: int, end: int) -> bool:
    pattern = _CONDITIONAL.get(lang)
    if pattern is not None and pattern.search(text[sentence[0] : start]):
        return True
    if lang == "ko" and _KO_COND_AFTER.search(text[end : sentence[1]]):
        return True
    return False


def find_mentions(text: str, lang: str, terms: EmergencyTerms | None = None) -> list[Mention]:
    """Every emergency phrase in ``text`` (one language), with its level and reason."""
    terms = terms or load_terms()
    if lang not in LANGS or not text or not terms.concepts:
        return []
    raw = _nfc(text)
    folded = _fold(raw)
    variants = [(folded, False)]
    if lang == "vi" and not _VI_MARKS.search(raw):
        variants = [(_fold(strip_vi_diacritics(raw)), True)]
    clauses = _segments(folded, _CLAUSE_SPLIT.get(lang, _CLAUSE_SPLIT["en"]))
    sentences = _segments(folded, _SENTENCE_SPLIT)
    found: list[Mention] = []
    taken: list[tuple[int, int]] = []
    for value, stripped in variants:
        excluded = [
            (m.start(), m.end())
            for concept in terms.concepts
            for form in concept.exclude.get(lang, ())
            for m in _form_regex(_fold(strip_vi_diacritics(form) if stripped else form), lang).finditer(value)
        ]
        for pattern, concept, form in terms.patterns(lang, stripped):
            for m in pattern.finditer(value):
                s, e = m.start(), m.end()
                if any(s < te and ts < e for ts, te in taken):
                    continue
                if any(xs <= s and e <= xe for xs, xe in excluded):
                    continue
                taken.append((s, e))
                found.append(_classify(raw, value, lang, concept, s, e, clauses, sentences))
        # Stand-alone cries ("Help!", "Cứu với!") only when they are the whole clause.
        for concept in terms.concepts:
            for form in concept.standalone.get(lang, ()):
                target = _fold(strip_vi_diacritics(form) if stripped else form)
                for cs, ce in clauses:
                    clause_text = value[cs:ce].strip()
                    rest = _STANDALONE_FILLER.sub("", clause_text).strip()
                    rest = re.sub(r"(?i)\s*(?:ơi|với|please|now|đi)$", "", rest).strip() or rest
                    if rest == target or clause_text == target:
                        s = cs + value[cs:ce].find(clause_text)
                        e = s + len(clause_text)
                        if any(s < te and ts < e for ts, te in taken):
                            continue
                        taken.append((s, e))
                        found.append(_classify(raw, value, lang, concept, s, e, clauses, sentences))
    found.sort(key=lambda m: m.start)
    return found


def _classify(
    raw: str,
    value: str,
    lang: str,
    concept: Concept,
    s: int,
    e: int,
    clauses: list[tuple[int, int]],
    sentences: list[tuple[int, int]],
) -> Mention:
    clause = _span(clauses, s)
    sentence = _span(sentences, s)
    reason = ""
    if _negated(value, lang, clause, s, e):
        reason = "negated"
    elif _conditional(value, lang, sentence, s, e):
        reason = "conditional"
    elif _is_question(value, lang, clause, sentence, s):
        reason = "question"
    return Mention(
        concept=concept,
        lang=lang,
        surface=raw[s:e] if len(raw) == len(value) else value[s:e],
        start=s,
        end=e,
        level="notice" if reason else "alert",
        reason=reason,
    )


REASON_VI = {
    "negated": "nhắc đến ở dạng phủ định",
    "question": "nhắc đến trong câu hỏi",
    "conditional": "nhắc đến như một điều kiện (nếu…)",
}
SEVERITY_VI = {"critical": "Nguy kịch", "high": "Khẩn"}


def match_turn(
    source_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
    terms: EmergencyTerms | None = None,
) -> dict[str, Any] | None:
    """Emergency result for one turn, or None. ``translated_text`` may be empty (a blocked
    turn: only the spoken sentence is checked, the hidden translation never is)."""
    terms = terms or load_terms()
    src = find_mentions(source_text, source_lang, terms)
    tgt = find_mentions(translated_text, target_lang, terms) if translated_text else []
    if not src and not tgt:
        return None
    rank = {"alert": 2, "notice": 1}
    sev_rank = {"critical": 2, "high": 1}
    both = {m.concept.id for m in src} & {m.concept.id for m in tgt}
    # Highest level, then severity, then a phrase found in both languages, then a specific
    # sign ("khó thở") over the generic cry ("Cứu với").
    best = max(
        src + tgt,
        key=lambda m: (rank[m.level], sev_rank[m.concept.severity], m.concept.id in both, m.concept.id != "emergency"),
    )
    src_m = next((m for m in src if m.concept.id == best.concept.id), None)
    tgt_m = next((m for m in tgt if m.concept.id == best.concept.id), None)
    concepts = []
    for m in src + tgt:
        if m.concept.id not in concepts:
            concepts.append(m.concept.id)
    return {
        "level": best.level,
        "severity": best.concept.severity,
        "severity_label": SEVERITY_VI.get(best.concept.severity, best.concept.severity),
        "concept": best.concept.id,
        "label": best.concept.label_vi,
        "concepts": concepts,
        "labels": [
            next(m.concept.label_vi for m in src + tgt if m.concept.id == cid) for cid in concepts
        ],
        "reason": best.reason,
        "reason_label": REASON_VI.get(best.reason, ""),
        # The triggering phrase in both languages of the pair: as spoken / as translated when
        # found there, otherwise the reviewed form from configs/emergency_terms.json.
        "phrase_source": src_m.surface if src_m else best.concept.canonical(source_lang),
        "phrase_target": tgt_m.surface if tgt_m else best.concept.canonical(target_lang),
        "phrase_source_from_list": src_m is None,
        "phrase_target_from_list": tgt_m is None,
        "found_in": sorted({"source" for _ in src} | {"translation" for _ in tgt}),
    }
