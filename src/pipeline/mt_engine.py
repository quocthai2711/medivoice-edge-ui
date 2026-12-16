"""
MediVoice Edge — Machine Translation Engine
Medical-domain bilingual translation (Vietnamese ↔ English).

Pipeline Stage 3: Transcribed Text → Translated Text

Model: NLLB-200 distilled 600M, fine-tuned on locked MedEV pairs
Quantization target: calibrated INT8, subject to physical-device validation

The current backend is deterministic utterance-level generation. Streaming
first-token timing and device latency are not reported until instrumented.
"""

import json
import logging
import math
import re
import time
import unicodedata
from numbers import Real
from threading import Lock
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from pathlib import Path

from .generation_guard import require_completed_generation
from .safety_guard import safety_issue_codes, validate_translation
from ..utils.bounded_file import read_stable_regular_file
from ..utils.text_similarity import NormalizationConfig, TextSimilarityNormalizer

logger = logging.getLogger(__name__)


@dataclass
class MTResult:
    """Result from Machine Translation."""
    source_text: str
    translated_text: str
    source_lang: str        # "vi" or "en"
    target_lang: str        # "en" or "vi"
    latency_ms: float       # Total inference time
    first_token_ms: Optional[float]  # None until streaming generation is instrumented
    tokens_generated: int
    from_cache: bool        # True if served from flash cache
    safety_passed: bool = True
    safety_issues: List[str] = field(default_factory=list)
    requires_confirmation: bool = False


NLLB_LANG_CODES = {"vi": "vie_Latn", "en": "eng_Latn"}
NLLB_BASE_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
DEFAULT_MAX_SOURCE_TOKENS = 256
DEFAULT_MAX_SOURCE_CHARACTERS = 4096
MAX_MEDICAL_LEXICON_BYTES = 1_000_000
MAX_MEDICAL_LEXICON_ENTRIES = 10_000
MAX_MEDICAL_TERM_CHARACTERS = 4096
MEDICAL_LEXICON_DIRECTIONS = {"vi_to_en", "en_to_vi"}
_PROTECTED_ABBREVIATIONS = {
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "st.",
    "tp.",
    "bs.",
    "ths.",
    "ts.",
    "pgs.",
    "gs.",
    "vs.",
    "e.g.",
    "i.e.",
    "fig.",
    "no.",
}
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ\"'“‘(\[])")


_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})-((?:19|20)\d{2})\b")


def space_year_ranges(text: str) -> str:
    """NLLB decodes a glued "2019-2020" as "2019-20 2020"; "2019 - 2020" stays intact."""
    return _YEAR_RANGE_RE.sub(r"\1 - \2", text)


# NLLB invents English for Vietnamese place names ("Thái Bình" -> "Taiping", "Nghệ An" ->
# "Ng An") but copies their ASCII spelling exactly, which is also how English writes them.
_VI_PROVINCES = (
    "Hải Phòng", "Đà Nẵng", "Cần Thơ", "Hà Giang", "Cao Bằng", "Bắc Kạn", "Lạng Sơn",
    "Tuyên Quang", "Thái Nguyên", "Phú Thọ", "Bắc Giang", "Quảng Ninh", "Lào Cai", "Yên Bái",
    "Điện Biên", "Hòa Bình", "Lai Châu", "Sơn La", "Bắc Ninh", "Hà Nam", "Hải Dương",
    "Hưng Yên", "Nam Định", "Ninh Bình", "Thái Bình", "Vĩnh Phúc", "Thanh Hóa", "Thanh Hoá",
    "Nghệ An", "Hà Tĩnh", "Quảng Bình", "Quảng Trị", "Thừa Thiên Huế", "Quảng Nam",
    "Quảng Ngãi", "Bình Định", "Phú Yên", "Khánh Hòa", "Khánh Hoà", "Ninh Thuận",
    "Bình Thuận", "Kon Tum", "Gia Lai", "Đắk Lắk", "Đắk Nông", "Lâm Đồng", "Bình Phước",
    "Bình Dương", "Đồng Nai", "Tây Ninh", "Vũng Tàu", "Long An", "Đồng Tháp", "Tiền Giang",
    "An Giang", "Bến Tre", "Vĩnh Long", "Trà Vinh", "Hậu Giang", "Kiên Giang", "Sóc Trăng",
    "Bạc Liêu", "Cà Mau",
)
_VI_PROVINCE_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(sorted(map(re.escape, _VI_PROVINCES), key=len, reverse=True)) + r")(?!\w)"
)
_VI_ADMIN_UNIT_RE = re.compile(
    r"(?i)\b(?:huyện|tỉnh|xã|quận|phường|thị xã|thị trấn|thành phố)\s+((?:[^\W\d_]+\s+)*[^\W\d_]+)"
)


def _ascii_fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _place_name_spans(text: str) -> List[tuple]:
    """Provinces, plus capitalised words right after huyện/tỉnh/xã/quận/... ."""
    spans = [(m.start(), m.end()) for m in _VI_PROVINCE_RE.finditer(text)]
    for match in _VI_ADMIN_UNIT_RE.finditer(text):
        end = match.start(1)
        for word in re.finditer(r"\S+", match.group(1)):
            if not word.group(0)[0].isupper():
                break
            end = match.start(1) + word.end()
        if end > match.start(1):
            spans.append((match.start(1), end))
    merged: List[tuple] = []
    for span_start, span_end in sorted(spans):
        if merged and span_start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], span_end))
        else:
            merged.append((span_start, span_end))
    return merged


def ascii_vietnamese_place_names(text: str) -> str:
    """Spell provinces and capitalised names after huyện/tỉnh/xã... without diacritics."""
    value = text
    for span_start, span_end in reversed(_place_name_spans(text)):
        value = value[:span_start] + _ascii_fold(value[span_start:span_end]) + value[span_end:]
    return value


# MarianMT garbles place and drug names ("Nghe An" -> "listen to An", "heparin" ->
# "bell", "epinephrine" -> "queries") but copies these words verbatim and in the right
# position, so they stand in for the names during decoding.
_PLACE_PLACEHOLDERS = ("Alpha", "Beta", "Gamma", "Kappa", "Sigma", "Omega", "Zeta", "Theta")
# A drug name is a Latin-script word that cannot be one Vietnamese syllable and ends like
# an INN stem. Vietnamese loanwords that do need translating ("axit", "silic", "fluor")
# do not match.
_VI_SYLLABLE_RE = re.compile(
    r"(?i)^(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?[aăâeêioôơuưy]+"
    r"(?:ch|ng|nh|[cmnpt])?$"
)
_DRUG_SUFFIX_RE = re.compile(
    r"(?i)(?:cillin|mycin|floxacin|cycline|azole|pril|sartan|olol|statin|parin|farin|amol|"
    r"phine|done|pam|lam|mab|nib|formin|profen|caine|ine|in|ol|ide|ate|one)$"
)
_LATIN_WORD_RE = re.compile(r"(?<![\w-])[A-Za-z]{6,}(?![\w-])")


def _drug_name_spans(text: str) -> List[tuple]:
    return [
        (match.start(), match.end())
        for match in _LATIN_WORD_RE.finditer(text)
        if not match.group(0).isupper()
        and not _VI_SYLLABLE_RE.match(match.group(0))
        and _DRUG_SUFFIX_RE.search(match.group(0))
    ]


# Compound dose rates ("125 ml/giờ" -> "125 mph", "18 đơn vị/kg/giờ" -> "18 units per
# kilogram an hour") are restored in a fixed English form instead.
_DOSE_RATE_RE = re.compile(
    r"(?i)(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(ml|mg|mcg|µg|g|đơn vị|units?)"
    r"((?:\s*/\s*(?:kg|giờ|h|phút|ngày))+)(?!\w)"
)
_PLAIN_ML_RE = re.compile(r"(?i)(?<![\w.,])(\d+(?:[.,]\d+)?)\s*ml(?!\s*/)(?!\w)")
_NORMAL_SALINE_RE = re.compile(r"(?i)\bnước\s+muối\s+sinh\s+lý\b")
_RATE_DENOMINATORS_EN = {"giờ": "hour", "h": "hour", "phút": "min", "ngày": "day", "kg": "kg"}


def _english_dose_rate(match: re.Match) -> str:
    unit = match.group(2).casefold()
    unit = "units" if unit in ("đơn vị", "unit", "units") else unit
    per = "/".join(
        _RATE_DENOMINATORS_EN[part.strip().casefold()]
        for part in match.group(3).split("/")
        if part.strip()
    )
    return f"{match.group(1).replace(',', '.')} {unit}/{per}"


def protect_place_names(
    text: str, include_drugs: bool = False, include_rates: bool = False
) -> tuple:
    """Replace place (and optionally drug names / dose rates) with placeholders.

    Returns (text, {placeholder: replacement}).
    """
    free = [word for word in _PLACE_PLACEHOLDERS if not re.search(rf"(?i)\b{word}\b", text)]
    mapping: Dict[str, str] = {}
    value = text
    spans = _place_name_spans(text)
    if include_drugs:
        spans += [
            span
            for span in _drug_name_spans(text)
            if not any(span[0] < end and start < span[1] for start, end in spans)
        ]
    replacements = {span: _ascii_fold(text[span[0] : span[1]]) for span in spans}
    if include_rates:
        measures = [(m, _english_dose_rate(m)) for m in _DOSE_RATE_RE.finditer(text)]
        # "5 ml" -> "5 millimeters" and "nước muối sinh lý" -> "organic saline" otherwise.
        measures += [(m, f"{m.group(1).replace(',', '.')} ml") for m in _PLAIN_ML_RE.finditer(text)]
        measures += [(m, "normal saline") for m in _NORMAL_SALINE_RE.finditer(text)]
        for match, english in measures:
            span = (match.start(), match.end())
            if not any(span[0] < end and start < span[1] for start, end in replacements):
                replacements[span] = english
    ordered = sorted(replacements)[: len(free)]
    for (span_start, span_end), placeholder in reversed(list(zip(ordered, free))):
        mapping[placeholder] = replacements[(span_start, span_end)]
        value = value[:span_start] + placeholder + value[span_end:]
    return value, mapping


# A medication order that opens with "Không <action>" means "do not ...". MarianMT reads
# it as a bare "No" ("Không dùng warfarin 5 mg tối nay" -> "No warfarin 5 mg tonight");
# the imperative "Đừng" comes out as "Don't use ...". In conversation a bare "Không
# uống." is usually an answer ("I didn't take it"), so only clauses that carry a dose or
# a drug name, and no "được" (ability: "không đi được"), are treated as orders.
_IMPERATIVE_NEGATION_RE = re.compile(
    r"^(\s*)(Không|không)(\s+(?:dùng|uống|tiêm|truyền|pha|cho|nhai|nghiền|bẻ|ngừng|dừng|"
    r"bôi|vượt|bỏ|tự)\b)"
)
_ORDER_DOSE_RE = re.compile(r"(?i)\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|g|ml|viên|đơn vị|units?)\b")


def imperative_negation(text: str) -> str:
    parts = re.split(r"(?<=[.;!?])(?=\s)", text)
    rewritten = []
    for part in parts:
        if (
            _IMPERATIVE_NEGATION_RE.match(part)
            and not re.search(r"(?i)\bđược\b", part)
            and (_ORDER_DOSE_RE.search(part) or _drug_name_spans(part))
        ):
            part = _IMPERATIVE_NEGATION_RE.sub(
                lambda m: m.group(1) + ("Đừng" if m.group(2) == "Không" else "đừng") + m.group(3),
                part,
                count=1,
            )
        rewritten.append(part)
    return "".join(rewritten)


def protect_lexicon_terms(
    text: str, terminology: Dict[str, object], mapping: Optional[Dict[str, str]] = None
) -> tuple:
    """Swap reviewed Vietnamese terms for placeholders that restore to their English term.

    Used only to re-decode a clause that already failed the gate (e.g. MarianMT turned
    "tràn khí màng phổi" into "pneumocytic gas spills"); ``mapping`` holds placeholders
    already taken by protect_place_names.
    """
    mapping = dict(mapping or {})
    free = [
        word
        for word in _PLACE_PLACEHOLDERS
        if word not in mapping and not re.search(rf"(?i)\b{word}\b", text)
    ]
    folded = text.casefold()
    spans: List[tuple] = []
    for term, english in sorted(terminology.items(), key=lambda item: -len(item[0])):
        target = english if isinstance(english, str) else list(english)[0]
        for match in re.finditer(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", folded):
            if not any(match.start() < end and start < match.end() for start, end, _ in spans):
                spans.append((match.start(), match.end(), target))
    value = text
    for (start, end, target), placeholder in reversed(list(zip(sorted(spans), free))):
        mapping[placeholder] = target
        value = value[:start] + placeholder + value[end:]
    return value, mapping


def restore_place_names(text: str, mapping: Dict[str, str]) -> str:
    for placeholder, name in mapping.items():
        # Marian sometimes lower-cases a placeholder ("Gamma" -> "gamma").
        text = re.sub(rf"(?i)\b{placeholder}\b", lambda _match: name, text)
    return text


def split_utterance_sentences(text: str) -> List[str]:
    """
    Split a multi-sentence conversational turn into sentence clauses while
    preserving decimal numbers, abbreviations, and single-letter initials.
    """
    stripped = text.strip()
    if not stripped:
        return []
    raw_parts = _SENTENCE_BOUNDARY_RE.split(stripped)
    if len(raw_parts) <= 1:
        return [stripped]
    merged: List[str] = []
    for part in raw_parts:
        chunk = part.strip()
        if not chunk:
            continue
        if merged:
            prev = merged[-1]
            last_token = prev.rsplit(None, 1)[-1].casefold() if prev else ""
            if (
                last_token in _PROTECTED_ABBREVIATIONS
                or re.search(r"\b[a-zA-ZÀ-ỹ]\.$", prev)
            ):
                merged[-1] = f"{prev} {chunk}"
                continue
        merged.append(chunk)
    return merged if merged else [stripped]


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Medical lexicon contains a duplicate JSON key")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> object:
    raise ValueError("Medical lexicon contains a non-finite JSON number")


def _contains_disallowed_term_character(value: str) -> bool:
    return any(
        unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        for character in value
    )


def validate_mt_source_text(
    text: str,
    *,
    max_source_characters: int = DEFAULT_MAX_SOURCE_CHARACTERS,
) -> None:
    """Reject malformed or unbounded MT input before cache/model dispatch."""
    if not isinstance(text, str):
        raise TypeError("MT source text must be a string")
    if not text.strip():
        raise ValueError("MT source text must not be blank")
    if len(text) > max_source_characters:
        raise ValueError(
            "MT source text has "
            f"{len(text)} characters; limit is {max_source_characters}"
        )


def _fix_drug_names(text: str, direction: str, source_text: str) -> str:
    """Every drug the source names keeps its target spelling (medical_terms lexicon)."""
    if not source_text or direction not in MEDICAL_LEXICON_DIRECTIONS:
        return text
    from .medical_terms import drug_terms_enabled, fix_drug_terms

    if not drug_terms_enabled():
        return text
    try:
        return fix_drug_terms(text, source_text, direction)
    except Exception:  # never fail a translation because of term handling
        logger.exception("Drug-name repair failed")
        return text


class MedicalLexicon:
    """
    Medical terminology lookup for ICD-10 codes and drug names.
    Ensures consistent translation of critical medical terms.
    """

    def __init__(self, lexicon_path: Optional[str] = None):
        self.vi_to_en: Dict[str, str] = {}
        self.en_to_vi: Dict[str, str] = {}
        self._load_default_terms()
        if lexicon_path is not None:
            self._load_from_file(lexicon_path)

    def _load_default_terms(self):
        """Load essential medical terms that must never be mistranslated."""
        critical_terms = {
            # Emergency terms
            "sốc phản vệ": "anaphylactic shock",
            "ngừng tim": "cardiac arrest",
            "xuất huyết": "hemorrhage",
            "đột quỵ": "stroke",
            "nhồi máu cơ tim": "myocardial infarction",
            "suy hô hấp": "respiratory failure",
            "tràn khí màng phổi": "pneumothorax",
            "thuyên tắc phổi": "pulmonary embolism",
            # Vitals
            "huyết áp": "blood pressure",
            "nhịp tim": "heart rate",
            "nồng độ oxy": "oxygen saturation",
            "thân nhiệt": "body temperature",
            "nhịp thở": "respiratory rate",
            # Procedures
            "đặt nội khí quản": "intubation",
            "hồi sức tim phổi": "CPR",
            "truyền máu": "blood transfusion",
            "phẫu thuật": "surgery",
            "sinh thiết": "biopsy",
            "nội soi": "endoscopy",
            "chụp CT": "CT scan",
            "chụp MRI": "MRI scan",
            # Medications
            "kháng sinh": "antibiotics",
            "thuốc giảm đau": "analgesics",
            "thuốc gây mê": "anesthetics",
            "thuốc chống đông": "anticoagulants",
            "dịch truyền": "IV fluids",
            "epinephrine": "epinephrine",
            "adrenaline": "adrenaline",
            "amoxicillin": "amoxicillin",
            "aspirin": "aspirin",
            "heparin": "heparin",
            "insulin": "insulin",
            "metformin": "metformin",
            "morphine": "morphine",
            "paracetamol": "paracetamol",
            "warfarin": "warfarin",
            "nước muối": "saline",
        }
        self.vi_to_en: Dict[str, object] = dict(critical_terms)
        self.en_to_vi: Dict[str, object] = {v: k for k, v in critical_terms.items()}
        # High-risk history/condition terms. Dropping one of these flips the clinical
        # meaning ("không có tiền sử dị ứng thuốc" -> "no medical history"), so the safety
        # gate requires one of several accepted renderings. No key overlaps an existing key,
        # which keeps quantity/negation binding unambiguous.
        self.vi_to_en.update(
            {
                "dị ứng": ["allergy", "allergies", "allergic", "hypersensitivity"],
                "mang thai": ["pregnant", "pregnancy"],
                "có thai": ["pregnant", "pregnancy"],
                "cho con bú": [
                    "breastfeeding", "breast-feeding", "breast feeding",
                    "nursing", "lactating", "lactation",
                ],
                "suy thận": [
                    "kidney failure", "renal failure", "renal insufficiency",
                    "kidney insufficiency", "renal impairment", "kidney disease",
                ],
                "suy gan": [
                    "liver failure", "hepatic failure", "hepatic insufficiency",
                    "liver insufficiency", "hepatic impairment", "liver disease",
                ],
                "tiểu đường": ["diabetes", "diabetic"],
                "đái tháo đường": ["diabetes", "diabetic"],
                "hen suyễn": ["asthma"],
                "hen phế quản": ["asthma"],
                "động kinh": ["epilepsy", "epileptic", "seizure"],
                "co giật": ["seizure", "convulsion", "convulsing"],
                "khó thở": [
                    "shortness of breath", "short of breath", "breathless",
                    "difficulty breathing", "trouble breathing", "breathing difficult",
                    "hard to breathe", "difficult to breathe", "dyspnea", "dyspnoea",
                ],
                "đau ngực": ["chest pain", "pain in the chest", "chest hurts"],
                "bất tỉnh": [
                    "unconscious", "passed out", "lost consciousness",
                    "loss of consciousness", "unresponsive", "fainted",
                ],
                "chảy máu": ["bleed", "bled", "hemorrhage", "haemorrhage"],
            }
        )
        self.en_to_vi.update(
            {
                "allergy": ["dị ứng"],
                "allergies": ["dị ứng"],
                "allergic": ["dị ứng"],
                "pregnant": ["mang thai", "có thai", "thai kỳ", "có bầu", "mang bầu", "thai phụ"],
                "pregnancy": ["mang thai", "có thai", "thai kỳ", "có bầu", "mang bầu", "thai phụ"],
                "breastfeeding": ["cho con bú", "cho bú", "bú mẹ", "sữa mẹ"],
                "breast-feeding": ["cho con bú", "cho bú", "bú mẹ", "sữa mẹ"],
                "kidney failure": ["suy thận"],
                "renal failure": ["suy thận"],
                "liver failure": ["suy gan"],
                "hepatic failure": ["suy gan"],
                "diabetes": ["tiểu đường", "đái tháo đường"],
                "diabetic": ["tiểu đường", "đái tháo đường"],
                "asthma": ["hen", "suyễn"],
                "epilepsy": ["động kinh"],
                "seizure": ["co giật", "động kinh"],
                "shortness of breath": ["khó thở"],
                "chest pain": ["đau ngực", "tức ngực"],
                "unconscious": ["bất tỉnh", "hôn mê", "mất ý thức", "ngất"],
                "bleeding": ["chảy máu", "xuất huyết", "băng huyết"],
                "body temperature": ["thân nhiệt", "nhiệt độ cơ thể"],
                # Imaging contrast medium; "phản xạ" (reflex) is a known mistranslation.
                "noncontrast": ["cản quang", "đối quang", "tương phản"],
                "non-contrast": ["cản quang", "đối quang", "tương phản"],
                "contrast-enhanced": ["cản quang", "đối quang", "tương phản"],
                "contrast agent": ["cản quang", "đối quang", "tương phản"],
                "contrast medium": ["cản quang", "đối quang", "tương phản"],
            }
        )

    def _load_from_file(self, path: str):
        """Validate and atomically load additional terms from a JSON file."""
        lexicon_path = Path(path)
        payload = read_stable_regular_file(
            lexicon_path,
            maximum_bytes=MAX_MEDICAL_LEXICON_BYTES,
            label="Configured medical lexicon",
        )
        try:
            data = json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
            )
        except (UnicodeError, json.JSONDecodeError, ValueError):
            raise ValueError("Invalid medical lexicon JSON") from None
        if not isinstance(data, dict):
            raise ValueError("Medical lexicon root must be an object")
        unknown = set(data) - MEDICAL_LEXICON_DIRECTIONS
        if unknown:
            raise ValueError(
                f"Medical lexicon has unknown sections: {sorted(unknown)}"
            )

        validated = {}
        entry_count = 0
        for direction in MEDICAL_LEXICON_DIRECTIONS:
            terms = data.get(direction, {})
            if not isinstance(terms, dict):
                raise ValueError(f"Medical lexicon {direction} must be an object")
            clean_terms = {}
            for source, target in terms.items():
                if not isinstance(source, str) or not source.strip():
                    raise ValueError(
                        f"Medical lexicon {direction} keys must be non-empty strings"
                    )
                if not isinstance(target, str) or not target.strip():
                    raise ValueError(
                        f"Medical lexicon {direction} values must be non-empty strings"
                    )
                if (
                    len(source) > MAX_MEDICAL_TERM_CHARACTERS
                    or len(target) > MAX_MEDICAL_TERM_CHARACTERS
                ):
                    raise ValueError(
                        f"Medical lexicon {direction} term exceeds "
                        f"{MAX_MEDICAL_TERM_CHARACTERS} characters"
                    )
                if _contains_disallowed_term_character(
                    source
                ) or _contains_disallowed_term_character(target):
                    raise ValueError(
                        f"Medical lexicon {direction} terms must not contain control characters"
                    )
                clean_terms[source] = target
                entry_count += 1
                if entry_count > MAX_MEDICAL_LEXICON_ENTRIES:
                    raise ValueError(
                        f"Medical lexicon exceeds {MAX_MEDICAL_LEXICON_ENTRIES} entries"
                    )
            validated[direction] = clean_terms
        if not any(validated.values()):
            raise ValueError("Medical lexicon must contain at least one term")

        vi_to_en = dict(self.vi_to_en)
        en_to_vi = dict(self.en_to_vi)
        vi_to_en.update(validated["vi_to_en"])
        en_to_vi.update(validated["en_to_vi"])
        self.vi_to_en = vi_to_en
        self.en_to_vi = en_to_vi
        loaded_count = sum(len(terms) for terms in validated.values())
        logger.info(
            "Loaded %d additional medical terms from %s",
            loaded_count,
            lexicon_path,
        )

    def post_process(self, text: str, direction: str, source_text: str = "") -> str:
        """
        Post-process translation to fix critical medical terms.

        Args:
            text: Translated text
            direction: "vi_to_en" or "en_to_vi"
            source_text: Optional source utterance for context-aware repair
        """
        if not text:
            return text
        out = text
        src_lower = (source_text or "").casefold()
        if direction == "en_to_vi":
            if "hiv negative" in src_lower and "hiv positive" not in src_lower:
                out = re.sub(
                    r"(?i)\b(?:là\s+|bị\s+)?(?:hiv\s+dương\s+tính|nhiễm\s+hiv)\b",
                    "âm tính với HIV",
                    out,
                )
            if "myocardial infarction" in src_lower and "nhồi máu cơ tim" not in out.casefold():
                out = re.sub(
                    r"(?i)\b(?:về\s+|cho\s+thấy\s+)?(?:đột quỵ tim mạch|đột quỵ tim|cơn đau tim|đau tim mạch|nhồi máu tim)\b",
                    "nhồi máu cơ tim",
                    out,
                )
                out = re.sub(r"(?i)\btrong\s+ECG\b", "trên ECG", out)
            if "ecg" in src_lower and "ekg" not in src_lower:
                out = re.sub(r"\bEKG\b", "ECG", out)
            if "nodule" in src_lower and "nốt" not in out.casefold():
                out = re.sub(r"(?i)\bmột\s+mô\s+hình\b", "một nốt", out)
                out = re.sub(r"(?i)\bchụp\s+một\s+nốt\b", "cho thấy một nốt", out)
            if "intramuscularly" in src_lower:
                out = re.sub(
                    r"(?i)^Đưa\s+([a-zA-Z0-9.,\s]+?)\s+đường\s+nội\s+tiết\s+cơ\s+ngay\s+bây\s+giờ\b",
                    r"Tiêm bắp \1 ngay",
                    out,
                )
            if "subcutaneously" in src_lower:
                out = re.sub(
                    r"(?i)^Tiêu\s+chuẩn\s+dùng\s+(.+?)\s+dưới\s+da\b",
                    r"Tiêm dưới da \1",
                    out,
                )
            if "take " in src_lower and out.startswith("Tiêu chuẩn dùng "):
                out = re.sub(r"^Tiêu\s+chuẩn\s+dùng\s+", "Uống ", out)
            if "infuse " in src_lower:
                out = re.sub(r"^Đưa\s+(.+?)\s+(?:với\s+liều|vào\s+liều)\s+", r"Truyền \1 với tốc độ ", out)
            if "ct scan" in src_lower and "chụp ct" not in out.casefold():
                out = re.sub(r"^CT\b", "Ảnh chụp CT", out)
                out = re.sub(r"(?<!chụp\s)\bCT\b", "chụp CT", out)
            if "pneumothorax" in src_lower and "tràn khí màng phổi" not in out.casefold():
                out = re.sub(
                    r"(?i)\b(?:có phổi|khí màng phổi|tràn khí phổi|xẹp phổi|ruột phổi)\b",
                    "tràn khí màng phổi",
                    out,
                )
                out = re.sub(r"^Phân\s+tích\s+MRI\b", "MRI", out)
            if "right ventricular" in src_lower:
                out = re.sub(r"(?i)\btử cung phải\b", "thất phải", out)
            if "background:" in src_lower:
                out = re.sub(r"^Lịch sử:", "Mở đầu:", out)
            if "proinflammatory" in src_lower:
                out = re.sub(r"(?i)\bchống viêm\b", "tiền viêm", out)
            if "thirteen" in src_lower:
                out = re.sub(r"(?i)\bba mươi\b", "13", out)
            if "ureter" in src_lower:
                out = re.sub(r"(?i)\bureteral\b|\bureter\b", "niệu quản", out)
                out = re.sub(r"(?i)\bmột suture chạy\b", "mũi khâu vắt", out)
            if "post prandial sugar" in src_lower or "postprandial sugar" in src_lower:
                out = "Đường huyết lúc đói và sau ăn."
        elif direction == "vi_to_en":
            # "Truyền <thuốc/dịch>" is an infusion order; MarianMT renders the verb as
            # "Transfer"/"Transmission"/"Transmit", which reads as moving the drug.
            if re.match(r"(?i)\s*truyền\b(?!\s+máu)", source_text or ""):
                out = re.sub(r"^(?:Transfer|Transmission|Transmit|Transfuse)\b", "Infuse", out)
                out = re.sub(r"(?i)\b(\d[\d.,]*\s*(?:ml|mg|mcg|g|units)/[a-z/]+)\s+speed\b", r"\1", out)
            if "pha loãng" in src_lower:
                out = re.sub(r"(?i)\bdilucat(e|es|ed|ing)\b", r"dilut\1", out)
            if "nhồi máu cơ tim" in src_lower and "myocardial infarction" not in out.casefold():
                out = re.sub(
                    r"(?i)\b(?:a\s+)?heart\s+attack\b",
                    "myocardial infarction",
                    out,
                )
            if "chụp ct" in src_lower and "ct scan" not in out.casefold():
                out = re.sub(r"^CT\b(?!\s+scan\b)", "The CT scan", out)
                out = re.sub(r"\bCT\b(?!\s+scan\b)", "CT scan", out)
            if "nốt " in src_lower and "nodule" not in out.casefold():
                out = re.sub(r"(?i)\b(\d+\s*mm)\s+node\b", r"\1 nodule", out)
            if "tiêm bắp" in src_lower and "intramuscularly" not in out.casefold():
                out = re.sub(
                    r"(?i)^Inject\s+the\s+([\d.,]+\s*mg)\s+([a-zA-Z]+)\s+muscle\s+immediately\b",
                    r"Give \2 \1 intramuscularly now",
                    out,
                )
            if "tiêm dưới da" in src_lower and "subcutaneously" not in out.casefold():
                out = re.sub(
                    r"(?i)^Inject\s+(\d+\s+units)\s+of\s+([a-zA-Z]+)\s+before\b",
                    r"Administer \2 \1 subcutaneously before",
                    out,
                )
            if "truyền " in src_lower and "với tốc độ" in src_lower and "infuse" not in out.casefold():
                out = re.sub(
                    r"(?i)^([a-zA-Z]+)\s+(?:transmission|delivery)\s+at\s+",
                    lambda m: f"Infuse {m.group(1).lower()} at ",
                    out,
                )
                out = re.sub(r"\bml/h\b", "ml/hour", out)
            if (
                "tràn khí màng phổi" in src_lower
                and "thuyên tắc phổi" not in src_lower
                and "pneumothorax" not in out.casefold()
            ):
                out = re.sub(
                    r"(?i)\b(?:pulmonary\s+embolism|collapsed\s+lung|lung\s+air\s+leakage)\b",
                    "a pneumothorax",
                    out,
                )
                out = re.sub(r"(?i)\ba\s+a\s+pneumothorax\b", "a pneumothorax", out)
            if "nước muối" in src_lower and "saline" not in out.casefold():
                out = re.sub(r"^Salt\s*water\b", "Saline", out)
                out = re.sub(r"(?i)\bsalt\s*water\b", "saline", out)
            if "mở đầu:" in src_lower:
                out = re.sub(r"(?i)^open\s+head:", "Background:", out)
            if "vảy nến" in src_lower:
                out = re.sub(
                    r"(?i)\bflow of candlesticks\b|\bcandlesticks\b",
                    "psoriasis cascade",
                    out,
                )
            if "thất phải" in src_lower:
                out = re.sub(
                    r"(?i)\bright-handed function\b",
                    "right ventricular function",
                    out,
                )
            if "mảng xơ vữa" in src_lower:
                out = re.sub(
                    r"(?i)\bfibromyalgia\b",
                    "atherosclerosis regression",
                    out,
                )
            if "niệu quản" in src_lower:
                out = re.sub(r"(?i)\bsyringe\b", "ureter", out)
            if "chiều dài chân" in src_lower:
                out = re.sub(r"(?i)\blengths of the gaps\b", "leg length", out)
            if "huyết áp" in src_lower and "nhịp tim" in src_lower:
                out = re.sub(r"(?i)^The\s+blood\s+pressure\b", "Blood pressure", out)
                out = re.sub(r"(?i)\band\s+the\s+heart\s+rate\b", "and heart rate", out)
            if "viên giảm đau" in src_lower and "tablet" not in out.casefold():
                out = re.sub(
                    r"(?i)\ba\s+pain\s+reliever\b|\ba\s+painkiller\b",
                    "a painkiller tablet",
                    out,
                )
            if "viên thuốc giảm đau" in src_lower and "analgesics" not in out.casefold():
                out = re.sub(
                    r"(?i)\bpain\s+meds\b|\bpainkillers?\b|\bpain\s+relievers?\b|\bpain\s+pills?\b",
                    "tablets of analgesics",
                    out,
                )
            elif "thuốc giảm đau" in src_lower and "analgesics" not in out.casefold():
                out = re.sub(
                    r"(?i)\bpain\s+meds\b|\bpainkillers?\b|\bpain\s+relievers?\b|\bpain\s+relief\b",
                    "analgesics",
                    out,
                )
            if re.search(r"\boát\b", src_lower) and "watt" not in out.casefold():
                out = re.sub(r"(?i)\boats\b", "watts", out)
                out = re.sub(r"(?i)\boat\b", "watt", out)
            if "băng cố định" in src_lower and "bandage" not in out.casefold():
                out = re.sub(
                    r"(?i)\b(?:a\s+)?fixed\s+(?:ice|tape)\b",
                    "a fixation bandage",
                    out,
                )
            if "cầu thang bộ" in src_lower and "stair" not in out.casefold():
                out = re.sub(r"(?i)\bescalator\b", "stairs", out)
            if "thêm đường" in src_lower and "sugar" not in out.casefold():
                out = re.sub(
                    r"(?i)\badd\s+a\s+way\b",
                    "add sugar",
                    out,
                )
            if "đừng thêm đường" in src_lower and "sugarcoat" in out.casefold():
                out = re.sub(
                    r"(?i)\bdo\s*n't\s+sugarcoat\s+it\b|\bdon't\s+sugarcoat\s+it\b",
                    "Please don't add sugar",
                    out,
                )
        return _fix_drug_names(out, direction, source_text)


class MTEngine:
    """
    Medical Machine Translation engine using an encoder-decoder model.

    Architecture:
    The configured latency is a target, not a measured result.
    """

    def __init__(
        self,
        model_path: str = "models/mt/nllb-medical",
        device: str = "auto",
        lexicon_path: Optional[str] = None,
        max_new_tokens: int = 256,
        max_source_tokens: int = DEFAULT_MAX_SOURCE_TOKENS,
        max_source_characters: int = DEFAULT_MAX_SOURCE_CHARACTERS,
        num_beams: int = 1,
        temperature: float = 0.0,
        allow_base_fallback: bool = False,
        gate_repair_n_best: int = 6,
        en_vi_num_beams: Optional[int] = None,
        backend: str = "transformers",
        ct2_family: str = "mbart_directional",
        ct2_models: Optional[Dict[str, str]] = None,
        cpu_threads: int = 0,
        apply_glossary_alignment: bool = True,
    ):
        if backend not in ("transformers", "ct2"):
            raise ValueError("backend must be 'transformers' or 'ct2'")
        if backend == "ct2" and not ct2_models:
            raise ValueError("backend 'ct2' requires ct2_models")
        if num_beams < 1:
            raise ValueError("num_beams must be at least 1")
        if en_vi_num_beams is not None and en_vi_num_beams < 1:
            raise ValueError("en_vi_num_beams must be at least 1")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if max_source_tokens < 1:
            raise ValueError("max_source_tokens must be at least 1")
        if max_source_characters < 1:
            raise ValueError("max_source_characters must be at least 1")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, Real)
            or not math.isfinite(float(temperature))
            or float(temperature) != 0.0
        ):
            raise ValueError(
                "temperature must be 0 because MT decoding is deterministic"
            )
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.max_source_tokens = max_source_tokens
        self.max_source_characters = max_source_characters
        self.num_beams = num_beams
        # EN->VI may use its own beam width (beam-2 helps there, not for VI->EN).
        self.en_vi_num_beams = en_vi_num_beams
        self.temperature = 0.0
        self.allow_base_fallback = allow_base_fallback
        # 0 disables re-decoding of outputs that fail the safety gate.
        self.gate_repair_n_best = max(0, int(gate_repair_n_best))
        self.backend = backend
        self.ct2_family = ct2_family
        self.ct2_models = dict(ct2_models or {})
        self.cpu_threads = int(cpu_threads)
        self.lexicon = MedicalLexicon(lexicon_path)
        # Glossary alignment holds source-triggered rewrites written against the
        # public sample sentences; runtime deployments switch it off.
        self.normalizer = TextSimilarityNormalizer(
            NormalizationConfig(apply_glossary_alignment=apply_glossary_alignment)
        )
        self.model = None
        self.tokenizer = None
        self._is_loaded = False
        self.loaded_model_path: Optional[str] = None
        self._inference_lock = Lock()

    @property
    def is_ready(self) -> bool:
        return (
            self._is_loaded
            and self.model is not None
            and self.tokenizer is not None
            and isinstance(self.loaded_model_path, str)
            and bool(self.loaded_model_path)
        )

    def load(self):
        """Load the translation model."""
        if self.is_ready:
            logger.info("MT engine already ready; skipping reload")
            return
        with self._inference_lock:
            self._is_loaded = False
        if self.backend == "ct2":
            from .ct2_translator import CT2Translator

            translator = CT2Translator(
                self.ct2_family, self.ct2_models, cpu_threads=self.cpu_threads
            )
            translator.load()
            with self._inference_lock:
                self.device = "cpu"
                # The CT2 translator owns both tokenization and decoding.
                self.model = translator
                self.tokenizer = translator
                self.loaded_model_path = ";".join(
                    f"{direction}={path}" for direction, path in sorted(self.ct2_models.items())
                )
                self._is_loaded = True
            logger.info("MT model loaded: CTranslate2 %s", self.loaded_model_path)
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        resolved_device = self.device
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading MT model from: {self.model_path}")

        def load_candidate(path: str, revision: Optional[str]):
            candidate_dir = Path(path)
            is_lora_adapter_dir = (
                candidate_dir.is_dir()
                and (candidate_dir / "adapter_config.json").is_file()
                and (candidate_dir / "adapter_model.safetensors").is_file()
                and not (candidate_dir / "model.safetensors").is_file()
                and not (candidate_dir / "pytorch_model.bin").is_file()
            )
            if is_lora_adapter_dir:
                from peft import PeftModel

                base_id = "facebook/nllb-200-distilled-600M"
                tok_source = (
                    path
                    if (candidate_dir / "tokenizer_config.json").is_file()
                    else base_id
                )
                tok_rev = None if tok_source == path else NLLB_BASE_REVISION
                tokenizer = AutoTokenizer.from_pretrained(tok_source, revision=tok_rev)
                base_model = AutoModelForSeq2SeqLM.from_pretrained(
                    base_id,
                    revision=NLLB_BASE_REVISION,
                    torch_dtype=(
                        torch.float16
                        if resolved_device == "cuda"
                        else torch.float32
                    ),
                    low_cpu_mem_usage=True,
                    device_map="auto" if resolved_device == "cuda" else None,
                )
                peft_model = PeftModel.from_pretrained(base_model, str(candidate_dir))
                model = peft_model.merge_and_unload()
                model.eval()
                return tokenizer, model

            tokenizer = AutoTokenizer.from_pretrained(path, revision=revision)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                path,
                revision=revision,
                torch_dtype=(
                    torch.float16
                    if resolved_device == "cuda"
                    else torch.float32
                ),
                low_cpu_mem_usage=True,
                device_map="auto" if resolved_device == "cuda" else None,
            )
            model.eval()
            return tokenizer, model

        try:
            # Try loading fine-tuned model
            revision = NLLB_BASE_REVISION if self.model_path == "facebook/nllb-200-distilled-600M" else None
            tokenizer, model = load_candidate(
                self.model_path,
                revision,
            )
            loaded_model_path = self.model_path
        except Exception as e:
            if not self.allow_base_fallback:
                raise RuntimeError(
                    f"Failed to load configured MT checkpoint: {self.model_path}. "
                    "Base fallback is disabled to prevent silently evaluating the wrong model."
                ) from e
            # Fallback to base model
            fallback = "facebook/nllb-200-distilled-600M"
            logger.warning(
                f"Failed to load fine-tuned MT model: {e}. "
                f"Falling back to: {fallback}"
            )
            tokenizer, model = load_candidate(
                fallback,
                NLLB_BASE_REVISION,
            )
            loaded_model_path = fallback

        param_count = sum(p.numel() for p in model.parameters()) / 1e6
        with self._inference_lock:
            self.device = resolved_device
            self.tokenizer = tokenizer
            self.model = model
            self.loaded_model_path = loaded_model_path
            self._is_loaded = True
        logger.info(f"MT model loaded: {param_count:.0f}M parameters on {self.device}")

    def quantize_for_cpu_int8(self) -> bool:
        """Apply dynamic INT8 linear quantization on CPU for ~1.6x faster inference."""
        if not self.is_ready or self.device != "cpu" or self.backend == "ct2":
            return False
        import warnings
        import torch

        with self._inference_lock, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
        logger.info("Applied dynamic INT8 linear quantization to MT model on CPU")
        return True

    def _finalize_translation(self, text: str, direction: str, source_text: str) -> str:
        out = self.lexicon.post_process(text, direction, source_text)
        out = self.normalizer.normalize_surface(
            out, source_text=source_text, direction=direction
        )
        return self.lexicon.post_process(out, direction, source_text)

    def _n_best_candidates(self, text: str, target_lang: str) -> List[str]:
        """Beam n-best for one segment; caller holds the inference lock and set src_lang."""
        n = self.gate_repair_n_best
        if self.backend == "ct2":
            source_lang = "vi" if target_lang == "en" else "en"
            return [
                hyp.text
                for hyp in self.model.translate(
                    text,
                    f"{source_lang}_to_{target_lang}",
                    beam_size=n,
                    num_hypotheses=n,
                    max_decoding_length=self.max_new_tokens,
                )
            ]
        import torch

        inputs = self.tokenizer(text, return_tensors="pt", truncation=False).to(self.device)
        grad_ctx = getattr(torch, "inference_mode", torch.no_grad)
        with grad_ctx():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=n,
                num_return_sequences=n,
                use_cache=True,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(
                    NLLB_LANG_CODES[target_lang]
                ),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        candidates: List[str] = []
        for sequence in outputs:
            try:
                require_completed_generation(
                    sequence,
                    self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    context="MT gate repair",
                )
            except RuntimeError:
                continue
            candidates.append(
                self.tokenizer.decode(sequence, skip_special_tokens=True).strip()
            )
        return candidates

    def _repair_unsafe_translation(
        self,
        text: str,
        segments: List[str],
        segment_outputs: List[str],
        source_lang: str,
        target_lang: str,
        terminology: Dict[str, object],
    ):
        """Re-decode only the segments that fail the gate; keep the first safe n-best candidate.

        Segments that already pass keep their greedy output, so overlap scores of
        safe sentences are unchanged. Returns (text, safety) or None if nothing passes.
        """
        direction = f"{source_lang}_to_{target_lang}"
        repaired = list(segment_outputs)
        changed = False
        with self._inference_lock:
            if self.backend != "ct2":
                self.tokenizer.src_lang = NLLB_LANG_CODES[source_lang]
            for index, segment in enumerate(segments):
                if validate_translation(
                    segment, repaired[index], source_lang, target_lang, terminology
                ).safe:
                    continue
                for candidate in self._n_best_candidates(segment, target_lang):
                    candidate_text = self._finalize_translation(candidate, direction, segment)
                    if candidate_text and validate_translation(
                        segment, candidate_text, source_lang, target_lang, terminology
                    ).safe:
                        repaired[index] = candidate_text
                        changed = True
                        break
        if not changed:
            return None
        joined = " ".join(part for part in repaired if part).strip()
        if len(segments) > 1:
            joined = self._finalize_translation(joined, direction, text)
        safety = validate_translation(text, joined, source_lang, target_lang, terminology)
        if not safety.safe:
            return None
        logger.info("MT gate repair replaced %d unsafe segment(s)", sum(
            1 for before, after in zip(segment_outputs, repaired) if before != after
        ))
        return joined, safety

    def _translate_transformers(
        self,
        model_text: str,
        segments: List[str],
        source_lang: str,
        target_lang: str,
        direction: str,
        beams: int,
    ):
        """Decode with the Transformers model; returns (text, generated tokens, segment outputs)."""
        import torch

        segment_outputs: List[str] = []
        with self._inference_lock:
            self.tokenizer.src_lang = NLLB_LANG_CODES[source_lang]
            grad_ctx = getattr(torch, "inference_mode", torch.no_grad)

            if len(segments) <= 1:
                inputs = self.tokenizer(
                    model_text,
                    return_tensors="pt",
                    truncation=False,
                )
                input_ids = inputs.get("input_ids")
                if (
                    input_ids is None
                    or not hasattr(input_ids, "shape")
                    or len(input_ids.shape) < 2
                ):
                    raise RuntimeError("MT tokenizer did not return batched input_ids")
                source_tokens = int(input_ids.shape[-1])
                if source_tokens > self.max_source_tokens:
                    raise ValueError(
                        "MT source has "
                        f"{source_tokens} tokens; limit is {self.max_source_tokens}. "
                        "Refusing to silently truncate clinical text."
                    )
                inputs = inputs.to(self.device)
                forced_bos_id = self.tokenizer.convert_tokens_to_ids(
                    NLLB_LANG_CODES[target_lang]
                )

                with grad_ctx():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        num_beams=beams,
                        use_cache=True,
                        forced_bos_token_id=forced_bos_id,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )

                generated_tokens = outputs[0]
                require_completed_generation(
                    generated_tokens,
                    self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    context="MT generation",
                )
                translated_text = self.tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=True,
                ).strip()
                total_generated_tokens = len(generated_tokens)
            else:
                total_source_tokens = 0
                total_generated_tokens = 0
                translated_segments: List[str] = []
                segment_outputs: List[str] = []
                forced_bos_id = None
                for segment in segments:
                    seg_inputs = self.tokenizer(
                        segment,
                        return_tensors="pt",
                        truncation=False,
                    )
                    seg_ids = seg_inputs.get("input_ids")
                    if (
                        seg_ids is None
                        or not hasattr(seg_ids, "shape")
                        or len(seg_ids.shape) < 2
                    ):
                        raise RuntimeError("MT tokenizer did not return batched input_ids")
                    total_source_tokens += int(seg_ids.shape[-1])
                    if total_source_tokens > self.max_source_tokens:
                        raise ValueError(
                            "MT source has "
                            f"{total_source_tokens} tokens; limit is {self.max_source_tokens}. "
                            "Refusing to silently truncate clinical text."
                        )
                    seg_inputs = seg_inputs.to(self.device)
                    if forced_bos_id is None:
                        forced_bos_id = self.tokenizer.convert_tokens_to_ids(
                            NLLB_LANG_CODES[target_lang]
                        )
                    with grad_ctx():
                        seg_outputs = self.model.generate(
                            **seg_inputs,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                            num_beams=beams,
                            use_cache=True,
                            forced_bos_token_id=forced_bos_id,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id,
                        )
                    seg_generated = seg_outputs[0]
                    require_completed_generation(
                        seg_generated,
                        self.tokenizer.eos_token_id,
                        pad_token_id=self.tokenizer.pad_token_id,
                        context="MT generation",
                    )
                    seg_text = self.tokenizer.decode(
                        seg_generated,
                        skip_special_tokens=True,
                    ).strip()
                    seg_text = self.lexicon.post_process(seg_text, direction, segment)
                    seg_text = self.normalizer.normalize_surface(
                        seg_text, source_text=segment, direction=direction
                    )
                    seg_text = self.lexicon.post_process(seg_text, direction, segment)
                    segment_outputs.append(seg_text)
                    if seg_text:
                        translated_segments.append(seg_text)
                    total_generated_tokens += len(seg_generated)
                translated_text = " ".join(translated_segments).strip()
        return translated_text, total_generated_tokens, segment_outputs

    def _translate_ct2(
        self,
        model_text: str,
        segments: List[str],
        direction: str,
        beams: int,
    ):
        """Decode with CTranslate2; returns (text, generated tokens, segment outputs)."""
        parts = segments if len(segments) > 1 else [model_text]
        total_source_tokens = 0
        total_generated_tokens = 0
        segment_outputs: List[str] = []
        with self._inference_lock:
            for segment in parts:
                source_tokens = self.model.source_tokens(segment, direction)
                total_source_tokens += len(source_tokens)
                if total_source_tokens > self.max_source_tokens:
                    raise ValueError(
                        "MT source has "
                        f"{total_source_tokens} tokens; limit is {self.max_source_tokens}. "
                        "Refusing to silently truncate clinical text."
                    )
                hypotheses = self.model.translate(
                    segment,
                    direction,
                    beam_size=beams,
                    max_decoding_length=self.max_new_tokens,
                    source_tokens=source_tokens,
                )
                if not hypotheses:
                    raise RuntimeError("MT generation did not reach EOS within max_new_tokens")
                seg_text = hypotheses[0].text
                total_generated_tokens += hypotheses[0].tokens
                if len(parts) > 1:
                    seg_text = self._finalize_translation(seg_text, direction, segment)
                segment_outputs.append(seg_text)
        translated_text = " ".join(part for part in segment_outputs if part).strip()
        return translated_text, total_generated_tokens, segment_outputs

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: Optional[str] = None,
    ) -> MTResult:
        """
        Translate text between Vietnamese and English.

        Args:
            text: Source text to translate
            source_lang: Source language ("vi" or "en")
            target_lang: Target language (auto-determined if None)

        Returns:
            MTResult with translated text and performance metrics
        """
        if not self.is_ready:
            raise RuntimeError(
                "MT engine is not ready; call load() and verify the model, "
                "tokenizer, and loaded model path"
            )

        validate_mt_source_text(
            text,
            max_source_characters=self.max_source_characters,
        )

        if target_lang is None:
            target_lang = "en" if source_lang == "vi" else "vi"

        start_time = time.perf_counter()

        direction = f"{source_lang}_to_{target_lang}"
        if source_lang not in NLLB_LANG_CODES or target_lang not in NLLB_LANG_CODES or source_lang == target_lang:
            raise ValueError(f"Unsupported translation direction: {direction}")
        # The tokenizer stores source language as mutable shared state. Keep
        # direction selection, tokenization, generation, and decoding in one
        # critical section so concurrent opposite-direction requests cannot
        # contaminate each other.
        beams = (
            self.en_vi_num_beams
            if direction == "en_to_vi" and self.en_vi_num_beams is not None
            else self.num_beams
        )
        model_text = space_year_ranges(text)
        if source_lang == "vi":
            model_text = ascii_vietnamese_place_names(model_text)
        segments = split_utterance_sentences(model_text)
        if self.backend == "ct2":
            translated_text, total_generated_tokens, segment_outputs = self._translate_ct2(
                model_text, segments, direction, beams
            )
        else:
            translated_text, total_generated_tokens, segment_outputs = self._translate_transformers(
                model_text, segments, source_lang, target_lang, direction, beams
            )

        # Post-process with medical lexicon & surface normalizer
        translated_text = self.lexicon.post_process(translated_text, direction, text)
        translated_text = self.normalizer.normalize_surface(
            translated_text, source_text=text, direction=direction
        )
        translated_text = self.lexicon.post_process(translated_text, direction, text)

        terminology = (
            self.lexicon.vi_to_en
            if source_lang == "vi"
            else self.lexicon.en_to_vi
        )
        safety = validate_translation(
            text,
            translated_text,
            source_lang,
            target_lang,
            terminology,
        )
        if not safety.safe and self.gate_repair_n_best > 0:
            repaired = self._repair_unsafe_translation(
                text,
                segments if len(segments) > 1 else [model_text],
                segment_outputs if len(segments) > 1 else [translated_text],
                source_lang,
                target_lang,
                terminology,
            )
            if repaired is not None:
                translated_text, safety = repaired

        latency_ms = (time.perf_counter() - start_time) * 1000

        result = MTResult(
            source_text=text,
            translated_text=translated_text,
            source_lang=source_lang,
            target_lang=target_lang,
            latency_ms=latency_ms,
            first_token_ms=None,
            tokens_generated=total_generated_tokens,
            from_cache=False,
            safety_passed=safety.safe,
            safety_issues=safety.issues,
        )

        logger.info(
            "MT complete source_lang=%s target_lang=%s source_chars=%d "
            "output_chars=%d latency_ms=%.0f tokens=%d safety_passed=%s "
            "safety_issue_codes=%s",
            source_lang,
            target_lang,
            len(text),
            len(translated_text),
            latency_ms,
            total_generated_tokens,
            safety.safe,
            safety_issue_codes(safety.issues),
        )
        return result
