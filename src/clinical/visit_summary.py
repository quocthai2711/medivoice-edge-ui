"""Bilingual visit summary ("Phiếu tóm tắt buổi khám song ngữ") from a session's turns.

Deterministic, no model: every item comes from a sentence that was actually said in the
session (and its machine translation), found with keyword cues, the curated drug lexicon
(``configs/medical_terms/drug_lexicon.json``) and the number/unit/negation/meal-timing
parsing the safety gate uses (``src/pipeline/safety_guard.py``).

Sections: symptoms / reason for visit, medicines and doses, measured vitals, advice and
warnings, follow-up. Each item keeps both languages of the pair (the sentence as spoken and
its translation; for medicines and vitals also normalised fields written from fixed templates,
never by the MT model) and the request id of its turn.

Conservative by design (missing beats wrong):

* blocked turns (safety gate) are never used; they are listed as excluded;
* questions are not facts ("Chị có dùng aspirin không?" gives no medicine item);
* a medicine named in a negated clause is "tránh dùng", in an allergy clause "dị ứng";
  "không được tự ngừng thuốc" (do not stop) is kept as a sentence, never turned into "avoid";
* with several medicines in one sentence, doses are only bound clause by clause;
* a field is dropped (with a note) when the spoken sentence and its translation disagree
  or when a sentence gives two different values for it.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from src.pipeline.safety_guard import (
    TIMING_PATTERNS,
    _number_word_spans,
    _zh_number_word_spans,
)

LANGS = ("vi", "en", "zh", "ko")
LANG_NAMES_VI = {"vi": "Tiếng Việt", "en": "Tiếng Anh", "zh": "Tiếng Trung", "ko": "Tiếng Hàn"}

SECTIONS: list[tuple[str, dict[str, str]]] = [
    ("symptoms", {"vi": "Triệu chứng / lý do khám", "en": "Symptoms / reason for visit", "zh": "症状 / 就诊原因", "ko": "증상 / 방문 이유"}),
    ("drugs", {"vi": "Thuốc & liều dùng", "en": "Medicines & doses", "zh": "药物和剂量", "ko": "약 및 용량"}),
    ("vitals", {"vi": "Chỉ số đo được", "en": "Measurements", "zh": "测量值", "ko": "측정값"}),
    ("advice", {"vi": "Dặn dò / cảnh báo", "en": "Advice / warnings", "zh": "医嘱 / 警告", "ko": "주의사항 / 경고"}),
    ("followup", {"vi": "Lịch tái khám", "en": "Follow-up", "zh": "复诊安排", "ko": "재진 일정"}),
]
SECTION_TITLES = dict(SECTIONS)

NOTICE = {
    "vi": "Bản dịch máy — cần nhân viên y tế xác nhận",
    "en": "Machine translation — to be confirmed by a health worker",
    "zh": "机器翻译 — 需由医护人员确认",
    "ko": "기계 번역 — 의료진 확인 필요",
}
TITLE = {
    "vi": "Phiếu tóm tắt buổi khám",
    "en": "Visit summary",
    "zh": "就诊摘要",
    "ko": "진료 요약",
}

_NUM = r"(\d+(?:[.,]\d+)?)"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


# --------------------------------------------------------------------------- numbers
_EN_ONCE = re.compile(r"(?i)(?<![\w'])(once|twice|thrice)(?![\w'])")
_EN_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "single", "double", "triple",
}
_KO_NATIVE = {
    "한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5,
    "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
}
_KO_NATIVE_RE = re.compile(
    r"(?<![가-힣])(하나|다섯|여섯|일곱|여덟|아홉|한|두|둘|세|셋|네|넷|열)\s*(?=(?:번|알|정|개|시간|포|방울|캡슐|봉지|봉|주일|달)(?![가-힣]{2}))"
)


def digitize(text: str, lang: str) -> str:
    """Spelled-out numbers -> digits, with the safety gate's number-word parsers
    ("năm trăm" -> 500, "twice" -> "2 times", "三次" -> "3次", "세 번" -> "3 번").
    "không" alone stays a word (it is the negation far more often than zero)."""
    value = _nfc(text)
    if lang == "en":
        value = _EN_ONCE.sub(lambda m: {"once": "1", "twice": "2", "thrice": "3"}[m.group(1).lower()] + " times", value)
        value = re.sub(r"(?i)(?<![\w'])(?:a|an)\s+(?=(?:tablets?|pills?|capsules?|sachets?|teaspoons?|spoonfuls?|day|week)\b)", "1 ", value)
        value = re.sub(r"(?i)(?<![\w'])half\s+(?:a\s+)?(?=tablets?|pills?)", "0.5 ", value)
    if lang == "vi":
        value = re.sub(r"(?i)(?<!\w)nửa\s+(?=viên)", "0.5 ", value)
    if lang in ("vi", "en"):
        spans = []
        for val, start, end in _number_word_spans(value, lang):
            word = value[start:end].casefold()
            if lang == "vi" and word == "không":
                continue
            if lang == "en" and word in _EN_MONTHS:
                continue
            spans.append((val, start, end))
    elif lang == "zh":
        spans = _zh_number_word_spans(value)
    elif lang == "ko":
        spans = [(str(_KO_NATIVE[m.group(1)]), m.start(1), m.end(1)) for m in _KO_NATIVE_RE.finditer(value)]
    else:
        spans = []
    for val, start, end in sorted(spans, key=lambda s: s[1], reverse=True):
        value = value[:start] + val + value[end:]
    # Decimals said aloud: "38 phẩy 5", "thirty-eight point five".
    value = re.sub(r"(?i)(\d+)\s*(?:phẩy|point|点)\s*(\d+)", r"\1.\2", value)
    return value


def _num(text: str) -> float:
    return float(text.replace(",", ".").replace(" ", ""))


def fmt_num(value: float, lang: str) -> str:
    s = f"{value:g}"
    return s.replace(".", ",") if lang == "vi" else s


# --------------------------------------------------------------------------- units
_UNIT_PATTERNS: dict[str, str] = {
    # strength (mass / activity)
    "mg": r"mg|mi\s?li\s?gam|miligam|miligram|milligrams?|毫克|밀리그램|밀리그람",
    "mcg": r"mcg|µg|μg|micr[ôo]\s?gam|micrograms?|微克|마이크로그램",
    "g": r"gam|grams?|g|克|그램",
    "iu": r"iu|ui|units?|đơn vị|单位|단위",
    # dose (count / volume)
    "capsule": r"viên nang|capsules?|胶囊|캡슐",
    "tablet": r"viên nén|viên(?!\s+pin\b)|tablets?|pills?|tabs?|片|粒|정(?!도)|알",
    "sachet": r"gói|sachets?|packets?|袋|봉지|포(?![가-힣])",
    "ml": r"ml|mi\s?li\s?l[ií]t|mililit|mililít|milliliters?|millilitres?|毫升|밀리리터|㎖",
    "drop": r"giọt|drops?|滴|방울",
    "puff": r"nhát xịt|nhát|puffs?|sprays?|喷",
    "ampoule": r"ống|ampoules?|ampules?|vials?|支|앰플",
    "spoon": r"thìa|muỗng|teaspoons?|spoonfuls?|spoons?|勺|스푼|숟가락",
}
STRENGTH_UNITS = ("mg", "mcg", "g", "iu")
DOSE_UNITS = ("capsule", "tablet", "sachet", "ml", "drop", "puff", "ampoule", "spoon")
_UNIT_ORDER = ("mg", "mcg", "iu", "capsule", "ml", "g", "tablet", "sachet", "drop", "puff", "ampoule", "spoon")
_ALL_UNITS = "|".join(f"(?P<{u}>{_UNIT_PATTERNS[u]})" for u in _UNIT_ORDER)
_END = r"(?![a-zà-ỹ])"
_QTY_RE = re.compile(rf"(?i){_NUM}\s*(?:§\s*)?(?:{_ALL_UNITS}){_END}")
UNIT_NAMES: dict[str, dict[str, Any]] = {
    "mg": {"vi": "mg", "en": ("mg", "mg"), "zh": "mg", "ko": "mg"},
    "mcg": {"vi": "mcg", "en": ("mcg", "mcg"), "zh": "mcg", "ko": "mcg"},
    "g": {"vi": "g", "en": ("g", "g"), "zh": "g", "ko": "g"},
    "iu": {"vi": "đơn vị", "en": ("unit", "units"), "zh": "单位", "ko": "단위"},
    "tablet": {"vi": "viên", "en": ("tablet", "tablets"), "zh": "片", "ko": "정"},
    "capsule": {"vi": "viên nang", "en": ("capsule", "capsules"), "zh": "粒", "ko": "캡슐"},
    "sachet": {"vi": "gói", "en": ("sachet", "sachets"), "zh": "袋", "ko": "포"},
    "ml": {"vi": "ml", "en": ("ml", "ml"), "zh": "ml", "ko": "ml"},
    "drop": {"vi": "giọt", "en": ("drop", "drops"), "zh": "滴", "ko": "방울"},
    "puff": {"vi": "nhát xịt", "en": ("puff", "puffs"), "zh": "喷", "ko": "회 흡입"},
    "ampoule": {"vi": "ống", "en": ("ampoule", "ampoules"), "zh": "支", "ko": "앰플"},
    "spoon": {"vi": "thìa", "en": ("spoon", "spoons"), "zh": "勺", "ko": "스푼"},
}


def _unit_of(match: re.Match[str]) -> str:
    for unit in _UNIT_ORDER:
        if match.group(unit):
            return unit
    return ""


def unit_word(unit: str, n: float, lang: str) -> str:
    names = UNIT_NAMES.get(unit, {})
    word = names.get(lang) or names.get("en") or unit
    if isinstance(word, tuple):
        word = word[0] if n == 1 else word[1]
    return word


def qty_text(n: float, unit: str, lang: str) -> str:
    sep = "" if lang in ("zh",) and unit not in STRENGTH_UNITS else " "
    return f"{fmt_num(n, lang)}{sep}{unit_word(unit, n, lang)}"


# --------------------------------------------------------------------------- cues
def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


_W = r"(?<![\w'])"
_WE = r"(?![\w'])"

QUESTION_RE = {
    "vi": _rx(r"[?？]\s*$|(?<!\w)có(?!\w).*(?<!\w)(?:không|chưa)\s*[.]?\s*$"),
    "en": _rx(
        r"[?]\s*$|^\s*(?:do|does|did|are|is|was|were|have|has|any|can|could|how|what|when|where|why|who)"
        r"(?![\w'])(?!\s+not\b)(?!.*[.!]\s*$)"
    ),
    "zh": _rx(r"[?？]\s*$|(?:吗|呢)\s*[。]?\s*$|有没有|是不是|是否"),
    "ko": _rx(r"[?？]\s*$|(?:까|나요|가요|습니까)\s*[.]?\s*$"),
}
CONDITIONAL_RE = {
    "vi": _rx(r"(?<!\w)(?:nếu|lỡ|trường hợp|hễ|phòng khi)(?!\w)"),
    "en": _rx(rf"{_W}(?:if|in case|unless|whenever){_WE}"),
    "zh": _rx(r"如果|要是|万一|假如|一旦"),
    "ko": _rx(r"만약|만일|경우에|(?:으면|면)\s+(?:바로|즉시|다시)"),
}
NEGATION_RE = {
    "vi": _rx(r"(?<!\w)(?:không|đừng|chưa|chẳng|tránh|kiêng|cấm)(?!\w)"),
    "en": _rx(rf"{_W}(?:not|\w+n't|never|no|avoid|cannot){_WE}"),
    "zh": _rx(r"不|没|未|别|勿|禁止|避免"),
    "ko": _rx(r"않|(?<![가-힣])안\s|(?<![가-힣])못\s|마세요|말고|마십시오|금지|피하|없"),
}
# Prescriptive negation ("đừng uống", "do not take", "不要吃", "드시지 마세요"): the medicine
# is not to be used. A declarative one ("Tôi chưa uống paracetamol", "I'm not taking
# aspirin") only makes the sentence a note, never "do not use".
PROHIBIT_RE = {
    "vi": _rx(
        r"(?<!\w)(?:không được|đừng|không nên|tránh|kiêng|cấm)(?!\w)|"
        r"(?:^|[,.;:]\s*)(?:(?:anh|chị|em|bác|ông|bà|cô|chú|bạn|cháu|con)\s+)?không\s+(?:uống|dùng|tiêm|bôi)(?!\w)"
    ),
    "en": _rx(
        r"(?:^|[,.;:]\s*)(?:please\s+)?(?:do not|don't|never)\b|"
        r"\byou\s+(?:should not|shouldn't|must not|mustn't|cannot|can't)\b|\bavoid\b|\bnot\s+to\s+take\b"
    ),
    "zh": _rx(r"不要|别|避免|禁止|不能|不可|不得|忌|勿"),
    "ko": _rx(r"마세요|말고|마십시오|금지|피하|안 됩니다|안 돼요"),
}
NOT_NEGATION_RE = {
    "vi": _rx(r"(?<!\w)không\s+(?:cần|sao|phải lo|bị sao)(?!\w)"),
    "en": _rx(r"\bno\s+need\b|\bnot\s+only\b"),
    "zh": _rx(r"不用担心|没关系|不客气"),
    "ko": _rx(r"괜찮"),
}
STOP_VERB_RE = {
    "vi": _rx(r"(?<!\w)(?:ngừng|ngưng|dừng|bỏ|thôi)(?!\w)"),
    "en": _rx(rf"{_W}(?:stop|quit|skip|discontinue){_WE}"),
    "zh": _rx(r"停|中断"),
    "ko": _rx(r"중단|끊|그만"),
}
ALLERGY_RE = {
    "vi": _rx(r"(?<!\w)dị ứng(?!\w)"),
    "en": _rx(rf"{_W}(?:allerg\w*){_WE}"),
    "zh": _rx(r"过敏"),
    "ko": _rx(r"알레르기|알러지"),
}
MAX_CUE = {
    "vi": r"(?:không\s+(?:được\s+)?(?:uống\s+|dùng\s+|tiêm\s+)?quá|tối đa|nhiều nhất)",
    "en": r"(?:(?:do not|don't|never)\s+take\s+more\s+than|(?:do not|don't)\s+exceed|no\s+more\s+than|not\s+more\s+than|not\s+to\s+exceed|(?:a\s+)?maximum\s+of|max(?:imum)?|at\s+most|up\s+to)",
    "zh": r"(?:不超过|不要超过|不得超过|最多)",
    "ko": r"(?:최대)",
}
MAX_RE = {
    lang: re.compile(
        rf"(?i){cue}\s*{_NUM}\s*(?:§\s*)?(?:{_ALL_UNITS}){_END}"
        r"(?:\s*(?:/|a|per|each|in\s+a|in\s+1|within|1|một|mỗi|trong|trên)?\s*(?P<per>day|ngày|24\s*(?:hours|giờ)))?"
    )
    for lang, cue in MAX_CUE.items()
}
# Chinese / Korean put the daily scope first: "每天不超过4片", "하루 최대 4정".
MAX_PER_DAY_BEFORE = {
    "zh": re.compile(rf"(?:每天|每日|一天|一日|24小时内?)\s*(?:{MAX_CUE['zh']})"),
    "ko": re.compile(r"(?:하루|1일)\s*(?:에\s*)?최대"),
}

FREQ_RE: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "vi": [
        ("per_day", _rx(r"(\d+)\s*lần\s*(?:/|một|mỗi|trong|1|trên)?\s*(?:1\s*)?ngày")),
        ("per_day", _rx(r"(?:mỗi\s+ngày|hằng\s+ngày|hàng\s+ngày|1\s+ngày|ngày)\s*(?:uống|dùng|tiêm|bôi|xịt|nhỏ|ngậm)?\s*(\d+)\s*lần")),
        ("every_hours", _rx(r"(?:mỗi|cách)\s*(\d+)\s*(?:giờ|tiếng)")),
        ("per_week", _rx(r"(\d+)\s*lần\s*(?:/|một|mỗi|1|trên)?\s*(?:1\s*)?tuần|tuần\s*(?:uống|dùng|tiêm)?\s*(\d+)\s*lần")),
    ],
    "en": [
        ("per_day", _rx(r"(\d+)\s*times?\s*(?:a|per|each|every|1)\s*day|(\d+)\s*times?\s*daily")),
        ("every_hours", _rx(r"every\s*(\d+)\s*(?:hours?|hrs?|h)\b")),
        ("per_week", _rx(r"(\d+)\s*times?\s*(?:a|per|each|every|1)\s*week|(\d+)\s*times?\s*weekly")),
    ],
    "zh": [
        ("per_day", re.compile(r"(?:每天|每日|一天|一日|天天)\s*(?:服用|服|吃|用)?\s*(\d+)\s*次")),
        ("every_hours", re.compile(r"每\s*(?:隔)?\s*(\d+)\s*(?:个)?\s*小时")),
        ("per_week", re.compile(r"(?:每周|每星期|一周)\s*(\d+)\s*次")),
    ],
    "ko": [
        ("per_day", re.compile(r"(?:하루|1일|매일)\s*(?:에)?\s*(\d+)\s*(?:번|회)")),
        ("every_hours", re.compile(r"(\d+)\s*시간\s*(?:마다|간격)")),
        ("per_week", re.compile(r"(?:일주일|1주|매주)\s*(?:에)?\s*(\d+)\s*(?:번|회)")),
    ],
}

TIMING_EXTRA: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "vi": [
        ("empty_stomach", _rx(r"(?<!\w)(?:lúc|khi)\s+(?:bụng\s+)?đói|bụng\s+đói(?!\w)")),
        ("as_needed", _rx(r"(?<!\w)khi\s+cần(?!\w)")),
        ("morning", _rx(r"(?<!\w)(?:buổi|mỗi|vào)\s+sáng(?!\w)")),
        ("evening", _rx(r"(?<!\w)(?:buổi|mỗi|vào)\s+tối(?!\w)")),
    ],
    "en": [
        ("empty_stomach", _rx(r"empty\s+stomach")),
        ("as_needed", _rx(r"\b(?:as|when|if)\s+(?:needed|necessary)\b")),
        ("morning", _rx(r"\b(?:in\s+the|every|each)\s+morning\b")),
        ("evening", _rx(r"\b(?:in\s+the|every|each)\s+evening\b|\bat\s+night\b")),
    ],
    "zh": [
        ("before_meal", re.compile(r"饭前|餐前")),
        ("after_meal", re.compile(r"饭后|餐后")),
        ("bedtime", re.compile(r"睡前")),
        ("empty_stomach", re.compile(r"空腹")),
        ("as_needed", re.compile(r"必要时|需要时")),
        ("morning", re.compile(r"早上|早晨")),
        ("evening", re.compile(r"晚上")),
    ],
    "ko": [
        ("before_meal", re.compile(r"식전|식사\s*전|밥\s*먹기\s*전")),
        ("after_meal", re.compile(r"식후|식사\s*후|밥\s*먹고")),
        ("bedtime", re.compile(r"자기\s*전|취침\s*전|잠자기\s*전")),
        ("empty_stomach", re.compile(r"공복")),
        ("as_needed", re.compile(r"필요시|필요할\s*때")),
        ("morning", re.compile(r"아침")),
        ("evening", re.compile(r"저녁")),
    ],
}

ROUTE_RE: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "vi": [
        ("im", _rx(r"tiêm\s+bắp|vào\s+(?:cơ|bắp)")),
        ("iv", _rx(r"(?:tiêm|truyền)\s+tĩnh\s+mạch")),
        ("sc", _rx(r"tiêm\s+dưới\s+da")),
        ("sublingual", _rx(r"ngậm\s+dưới\s+lưỡi|dưới\s+lưỡi")),
        ("eye", _rx(r"nhỏ\s+mắt")),
        ("inhaled", _rx(r"(?<!\w)(?:xịt|hít)(?!\w)")),
        ("topical", _rx(r"(?<!\w)(?:bôi|thoa)(?!\w)")),
        ("oral", _rx(r"(?<!\w)uống(?!\w)")),
    ],
    "en": [
        ("im", _rx(r"intramuscular|into\s+the\s+(?:thigh\s+)?muscle")),
        ("iv", _rx(r"intravenous|into\s+the\s+vein|\bIV\b")),
        ("sc", _rx(r"subcutaneous|under\s+the\s+skin")),
        ("sublingual", _rx(r"sublingual|under\s+the\s+tongue")),
        ("eye", _rx(r"eye\s+drops?|in\s+(?:the|each|your)\s+eyes?")),
        ("inhaled", _rx(r"inhal\w+|\bpuffs?\b")),
        ("topical", _rx(r"\bapply\b|\brub\b|topical")),
        ("oral", _rx(r"by\s+mouth|orally|\bswallow")),
    ],
    "zh": [
        ("im", re.compile(r"肌肉注射|肌注")),
        ("iv", re.compile(r"静脉")),
        ("sc", re.compile(r"皮下注射")),
        ("sublingual", re.compile(r"舌下")),
        ("eye", re.compile(r"滴眼")),
        ("inhaled", re.compile(r"吸入|喷")),
        ("topical", re.compile(r"外用|涂抹|涂")),
        ("oral", re.compile(r"口服|服用|吃")),
    ],
    "ko": [
        ("im", re.compile(r"근육주사|근육\s*주사")),
        ("iv", re.compile(r"정맥")),
        ("sc", re.compile(r"피하주사|피하\s*주사")),
        ("sublingual", re.compile(r"설하|혀\s*밑")),
        ("eye", re.compile(r"안약|점안")),
        ("inhaled", re.compile(r"흡입")),
        ("topical", re.compile(r"바르")),
        ("oral", re.compile(r"복용|드세요|드십시오|먹")),
    ],
}

DURATION_RE = {
    "vi": [
        _rx(r"(?:trong|liên\s+tục|liền|dùng|uống|đủ)\s*(\d+)\s*(ngày|tuần|tháng)"),
        _rx(r"(\d+)\s*(ngày|tuần|tháng)\s*(?:liền|liên\s+tục)"),
    ],
    "en": [_rx(r"for\s*(?:the\s+next\s+)?(\d+)\s*(days?|weeks?|months?)")],
    "zh": [
        re.compile(r"(?:连续|连服|服用|吃|用)\s*(\d+)\s*(天|日|周|个星期|星期|个月)"),
        re.compile(r"(\d+)\s*(天|周)\s*的?\s*(?:量|疗程)"),
    ],
    "ko": [re.compile(r"(\d+)\s*(일|주|개월)\s*(?:간|동안)")],
}
_DUR_UNIT = {
    "ngày": "day", "tuần": "week", "tháng": "month", "day": "day", "days": "day", "week": "week",
    "weeks": "week", "month": "month", "months": "month", "天": "day", "日": "day", "周": "week",
    "个星期": "week", "星期": "week", "个月": "month", "일": "day", "주": "week", "개월": "month",
    "달": "month",
}

SYMPTOM_RE = {
    "vi": _rx(
        r"(?<!\w)(?:đau|sốt|ho|nôn|ói|buồn nôn|chóng mặt|hoa mắt|khó thở|tiêu chảy|đi ngoài|táo bón|mệt|"
        r"ngứa|phát ban|nổi mẩn|sưng|chảy máu|ra máu|nhức|tê|mất ngủ|khó ngủ|sổ mũi|nghẹt mũi|"
        r"đánh trống ngực|hồi hộp|ợ chua|đầy bụng|tiểu buốt|tiểu rắt|co giật|ngất|choáng|"
        r"bị thương|bị ngã|lý do khám|đến khám vì|bị bệnh)(?!\w)"
    ),
    "en": _rx(
        r"\b(?:pain|painful|hurts?|hurting|ache|aches|aching|headache|stomachache|toothache|fever|cough\w*|"
        r"vomit\w*|throwing up|nause\w*|dizz\w*|lightheaded|breath\w*|diarrh\w*|constipat\w*|tired|"
        r"fatigue\w*|itch\w*|rash|swell\w*|swollen|bleed\w*|numb\w*|insomnia|sore\s+throat|runny\s+nose|"
        r"palpitation\w*|sick|injur\w*|fell|faint\w*|seizure|sneez\w*|chills?)\b"
    ),
    "zh": re.compile(r"痛|疼|发烧|发热|咳|吐|恶心|头晕|晕|呼吸|腹泻|拉肚子|便秘|累|乏力|痒|皮疹|肿|出血|麻|失眠|流鼻涕|鼻塞|不舒服|心慌"),
    "ko": re.compile(r"아프|아파|통증|열이|기침|토하|구토|메스꺼|어지러|숨이|숨을|설사|변비|피곤|가려|발진|붓|부었|피가|저리|불면|콧물|코막힘|두통|복통"),
}
WARNING_RE = {
    "vi": _rx(
        r"(?<!\w)(?:không được|đừng|tránh|kiêng|cấm|không nên|ngay lập tức|quay lại ngay|"
        r"đến (?:bệnh viện|viện|phòng khám|cấp cứu) ngay|nếu|dị ứng)(?!\w)|"
        r"(?:^|[,.;:]\s*)(?:(?:anh|chị|em|bác|ông|bà|cô|chú|bạn|cháu|con)\s+)?"
        r"không\s+(?:uống|ăn|dùng|hút|lái|tự|mang|làm|tắm|bơi)(?!\w)"
    ),
    "en": _rx(
        r"(?:^|[,.;:]\s*)(?:please\s+)?(?:do not|don't|never)\b|"
        r"\byou\s+(?:should not|shouldn't|must not|mustn't|cannot|can't)\b|"
        r"\b(?:avoid|no alcohol|allerg\w*|immediately|right away|straight away|if|stop taking|unless)\b"
    ),
    "zh": re.compile(r"不要|别|避免|禁止|不能|不可以|忌|过敏|立即|马上|如果"),
    "ko": re.compile(r"마세요|말고|피하|금지|안 됩니다|안 돼요|알레르기|알러지|즉시|바로 오|만약"),
}
INSTRUCTION_RE = {
    "vi": _rx(
        r"(?<!\w)(?:(?:anh|chị|em|bác|ông|bà|cô|chú|bạn|cháu|con)\s+(?:nên|phải|cần)|^\s*(?:nên|hãy|nhớ)|"
        r"nhớ\s+(?:uống|đo|mang|tái)|nghỉ ngơi|uống nhiều nước|ăn nhẹ|theo dõi|giữ ấm|kiêng)(?!\w)"
    ),
    "en": _rx(
        r"\b(?:you\s+(?:should|must|need\s+to|have\s+to)|make sure|remember to|get some rest|rest|"
        r"drink plenty|drink lots|keep|monitor|check your)\b"
    ),
    "zh": re.compile(r"应该|应当|必须|一定要|注意|多喝水|休息|记得"),
    "ko": re.compile(r"해야|꼭|반드시|주의하|쉬세요|물을 많이|잊지 마"),
}
FOLLOWUP_RE = {
    "vi": _rx(
        r"(?<!\w)(?:tái khám|khám lại|lịch hẹn|hẹn (?:\w+\s+)?(?:quay lại|đến|tới|gặp|khám)|"
        r"quay lại (?:khám|kiểm tra|gặp|vào|đây vào|đây sau|sau)|đến khám lại|kiểm tra lại)(?!\w)"
    ),
    "en": _rx(
        r"\b(?:follow[- ]?up|come back (?:on|in|next|for|after|at)|return (?:on|in|next|for|after)|"
        r"see you (?:on|in|next|again)|appointment|next visit|check[- ]?up|recheck)\b"
    ),
    "zh": re.compile(r"复诊|复查|下次来|回来复查|预约|再来"),
    "ko": re.compile(r"재진|재방문|다시 오|다시 와|예약|다음 진료|다시 방문"),
}

# --------------------------------------------------------------------------- vitals
VITAL_RE: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "vi": [
        ("bp", _rx(r"huyết\s+áp[^\d]{0,24}?(\d{2,3})\s*(?:/|trên)\s*(\d{2,3})")),
        ("pulse", _rx(r"(?<!tĩnh )(?<!động )(?:mạch|nhịp\s+tim|nhịp\s+mạch)(?!\s+máu)[^\d]{0,16}?(\d{2,3})(?!\s*(?:/|trên)\s*\d)")),
        ("temp", _rx(r"(?:nhiệt\s+độ|thân\s+nhiệt|sốt)[^\d]{0,16}?(\d{2}(?:[.,]\d)?)\s*(?:độ|°)\s*(?:c\b)?(\s*rưỡi)?")),
        ("glucose", _rx(r"(?:đường\s+huyết|đường\s+máu|đường\s+trong\s+máu)[^\d]{0,16}?(\d{1,3}(?:[.,]\d+)?)\s*(mmol(?:\s*/\s*l)?|mg\s*/\s*dl|mi\s?li\s?mol)?")),
    ],
    "en": [
        ("bp", _rx(r"(?:blood\s+pressure|\bbp\b)[^\d]{0,24}?(\d{2,3})\s*(?:/|over)\s*(\d{2,3})")),
        ("pulse", _rx(r"(?:pulse|heart\s+rate)[^\d]{0,16}?(\d{2,3})(?!\s*(?:/|over)\s*\d)")),
        ("temp", _rx(r"(?:temperature|fever|\btemp\b)[^\d]{0,20}?(\d{2,3}(?:\.\d)?)\s*(?:degrees?|°)?\s*(c\b|f\b|celsius|fahrenheit)?")),
        ("glucose", _rx(r"(?:blood\s+sugar|blood\s+glucose|glucose|sugar\s+level)[^\d]{0,16}?(\d{1,3}(?:\.\d+)?)\s*(mmol(?:\s*/\s*l)?|mg\s*/\s*dl|millimoles?)?")),
    ],
    "zh": [
        ("bp", re.compile(r"血压[^\d]{0,8}?(\d{2,3})\s*(?:/|比|over)\s*(\d{2,3})")),
        ("pulse", re.compile(r"(?:脉搏|心率|心跳)[^\d]{0,6}?(\d{2,3})")),
        ("temp", re.compile(r"(?:体温|发烧|发热|烧到)[^\d]{0,6}?(\d{2}(?:\.\d)?)\s*(?:度|°)")),
        ("glucose", re.compile(r"血糖[^\d]{0,6}?(\d{1,3}(?:\.\d+)?)\s*(mmol(?:/l)?|毫摩尔)?", re.I)),
    ],
    "ko": [
        ("bp", re.compile(r"혈압[^\d]{0,8}?(\d{2,3})\s*(?:/|에)\s*(\d{2,3})")),
        ("pulse", re.compile(r"(?:맥박|심박수|심박)[^\d]{0,6}?(\d{2,3})")),
        ("temp", re.compile(r"(?:체온|열이?)[^\d]{0,6}?(\d{2}(?:\.\d)?)\s*(?:도|°)")),
        ("glucose", re.compile(r"혈당[^\d]{0,6}?(\d{1,3}(?:\.\d+)?)\s*(mmol(?:/l)?|mg/dl)?", re.I)),
    ],
}
_BP_ANY = re.compile(r"(?i)(\d{2,3})\s*/\s*(\d{2,3})\s*mm\s*hg")
VITAL_LABEL = {
    "bp": {"vi": "Huyết áp", "en": "Blood pressure", "zh": "血压", "ko": "혈압"},
    "pulse": {"vi": "Mạch", "en": "Pulse", "zh": "脉搏", "ko": "맥박"},
    "temp": {"vi": "Nhiệt độ", "en": "Temperature", "zh": "体温", "ko": "체온"},
    "glucose": {"vi": "Đường huyết", "en": "Blood glucose", "zh": "血糖", "ko": "혈당"},
}
PULSE_UNIT = {"vi": "lần/phút", "en": "beats/min", "zh": "次/分", "ko": "회/분"}
NO_UNIT = {"vi": "(không nói đơn vị)", "en": "(unit not stated)", "zh": "（未说明单位）", "ko": "(단위 미언급)"}

# --------------------------------------------------------------------------- follow-up
_VI_WEEKDAY = {"hai": 0, "2": 0, "ba": 1, "3": 1, "tư": 2, "4": 2, "năm": 3, "5": 3, "sáu": 4, "6": 4, "bảy": 5, "7": 5}
_EN_WEEKDAY = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_ZH_WEEKDAY = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_KO_WEEKDAY = {"월": 0, "화": 1, "수": 2, "목": 3, "금": 4, "토": 5, "일": 6}
WEEKDAY_NAMES = {
    "vi": ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"],
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "zh": ["周一", "周二", "周三", "周四", "周五", "周六", "周日"],
    "ko": ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"],
}
_EN_MONTH = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])}
_EN_MONTH.update({m[:3]: i for m, i in list(_EN_MONTH.items())})
_EN_MONTH["sept"] = 9
EN_MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NEXT_WEEK_RE = {
    "vi": _rx(r"tuần\s+(?:sau|tới)"),
    "en": _rx(r"\bnext\s+(?:week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"),
    "zh": re.compile(r"下周|下星期|下个星期|下礼拜"),
    "ko": re.compile(r"다음\s*주"),
}
RELATIVE_RE = {
    "vi": [_rx(r"sau\s*(\d+)\s*(ngày|tuần|tháng)"), _rx(r"(\d+)\s*(ngày|tuần|tháng)\s*nữa")],
    "en": [_rx(r"(?:in|after)\s*(\d+)\s*(days?|weeks?|months?)"), _rx(r"(\d+)\s*(days?|weeks?|months?)\s*(?:later|from\s+now)")],
    "zh": [re.compile(r"(\d+)\s*(天|周|个星期|个月)\s*(?:后|以后|之后)")],
    "ko": [re.compile(r"(\d+)\s*(일|주|개월|달)\s*(?:후|뒤)")],
}


# --------------------------------------------------------------------------- helpers
def _first_unique(values: Iterable[Any]) -> tuple[Any, bool]:
    """(value, ambiguous): one distinct value -> it; several -> (None, True)."""
    distinct: list[Any] = []
    for v in values:
        if v not in distinct:
            distinct.append(v)
    if len(distinct) == 1:
        return distinct[0], False
    return None, len(distinct) > 1


def _clauses(text: str, lang: str) -> list[str]:
    if lang == "zh":
        parts = re.split(r"[，,；;。！？!?]+|和|以及", text)
    elif lang == "ko":
        parts = re.split(r"[,;.!?]+|그리고|및", text)
    elif lang == "vi":
        parts = re.split(r"[,;.!?]+|(?<!\w)(?:và|cùng với)(?!\w)", text)
    else:
        parts = re.split(r"[,;.!?]+|\b(?:and|plus)\b", text, flags=re.I)
    return [p for p in parts if p and p.strip()]


def _sentence_split(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.!?。！？])\s+", text.strip()) if p.strip()]


def is_question(text: str, lang: str) -> bool:
    rx = QUESTION_RE.get(lang)
    return bool(rx and rx.search(_nfc(text).strip()))


@dataclass
class DoseFields:
    strength: tuple[float, str] | None = None
    dose: tuple[float, str] | None = None
    freq: tuple[str, int] | None = None
    timing: tuple[str, ...] = ()
    route: str | None = None
    duration: tuple[int, str] | None = None
    max: tuple[float, str, bool] | None = None  # (n, unit, per_day)
    ambiguous: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "strength": self.strength,
            "dose": self.dose,
            "freq": self.freq,
            "timing": self.timing or None,
            "route": self.route,
            "duration": self.duration,
            "max": self.max,
        }


def parse_dose(text: str, lang: str, drug_spans: Sequence[tuple[int, int]] = ()) -> DoseFields:
    """Dose fields in one stretch of text (one language). ``drug_spans`` are masked so
    "one paracetamol tablet" reads as "1 § tablet"."""
    raw = _nfc(text)
    if drug_spans:
        chars = list(raw)
        for s, e in sorted(drug_spans, reverse=True):
            chars[s:e] = list("§")
        raw = "".join(chars)
    value = digitize(raw, lang)
    out = DoseFields()

    # Maximum ("không quá 4 viên một ngày") first, then remove it so it is not the dose.
    maxes = []
    for m in MAX_RE.get(lang, re.compile(r"$^")).finditer(value):
        per_day = bool(m.group("per"))
        if lang in MAX_PER_DAY_BEFORE and MAX_PER_DAY_BEFORE[lang].search(value[max(0, m.start() - 12) : m.end()]):
            per_day = True
        maxes.append(((_num(m.group(1)), _unit_of(m), per_day), m.span()))
    if lang == "ko":
        for m in re.finditer(rf"(?:하루|1일)\s*(?:에\s*)?최대\s*{_NUM}\s*(?:{_ALL_UNITS})", value):
            maxes.append(((_num(m.group(1)), _unit_of(m), True), m.span()))
    out.max, amb = _first_unique(v for v, _ in maxes)
    if amb:
        out.ambiguous.append("max")
    for _, (s, e) in sorted(maxes, key=lambda x: x[1], reverse=True):
        value = value[:s] + " " * (e - s) + value[e:]

    strengths, doses = [], []
    for m in _QTY_RE.finditer(value):
        unit = _unit_of(m)
        n = _num(m.group(1))
        (strengths if unit in STRENGTH_UNITS else doses).append((n, unit))
    out.strength, amb = _first_unique(strengths)
    if amb:
        out.ambiguous.append("strength")
    out.dose, amb = _first_unique(doses)
    if amb:
        out.ambiguous.append("dose")

    freqs = []
    freq_spans = []
    for kind, rx in FREQ_RE.get(lang, []):
        for m in rx.finditer(value):
            n = next((g for g in m.groups() if g), None)
            if n is not None:
                freqs.append((kind, int(float(n))))
                freq_spans.append(m.span())
    out.freq, amb = _first_unique(freqs)
    if amb:
        out.ambiguous.append("freq")
    # "2 lần trong 1 ngày" is a frequency, not a 1-day course.
    for s, e in sorted(freq_spans, reverse=True):
        value = value[:s] + " " * (e - s) + value[e:]

    timing: list[str] = []
    for relation, rx in TIMING_PATTERNS.get(lang, {}).items():
        if rx.search(raw):
            timing.append(relation)
    for relation, rx in TIMING_EXTRA.get(lang, []):
        if rx.search(raw) and relation not in timing:
            timing.append(relation)
    out.timing = tuple(sorted(timing, key=_TIMING_ORDER.index))

    routes = [route for route, rx in ROUTE_RE.get(lang, []) if rx.search(raw)]
    # Injection / specific routes win over the generic "uống" ("uống" may be another clause).
    out.route = routes[0] if routes else None

    durations = []
    for rx in DURATION_RE.get(lang, []):
        for m in rx.finditer(value):
            durations.append((int(float(m.group(1))), _DUR_UNIT.get(m.group(2).lower(), m.group(2))))
    out.duration, amb = _first_unique(durations)
    if amb:
        out.ambiguous.append("duration")
    return out


_TIMING_ORDER = ["empty_stomach", "before_meal", "after_meal", "morning", "evening", "bedtime", "as_needed"]
TIMING_NAMES = {
    "before_meal": {"vi": "trước ăn", "en": "before meals", "zh": "饭前", "ko": "식전"},
    "after_meal": {"vi": "sau ăn", "en": "after meals", "zh": "饭后", "ko": "식후"},
    "bedtime": {"vi": "trước khi ngủ", "en": "at bedtime", "zh": "睡前", "ko": "취침 전"},
    "empty_stomach": {"vi": "lúc đói", "en": "on an empty stomach", "zh": "空腹", "ko": "공복"},
    "as_needed": {"vi": "khi cần", "en": "as needed", "zh": "必要时", "ko": "필요시"},
    "morning": {"vi": "buổi sáng", "en": "in the morning", "zh": "早上", "ko": "아침"},
    "evening": {"vi": "buổi tối", "en": "in the evening", "zh": "晚上", "ko": "저녁"},
}
ROUTE_NAMES = {
    "oral": {"vi": "đường uống", "en": "by mouth", "zh": "口服", "ko": "경구"},
    "im": {"vi": "tiêm bắp", "en": "intramuscular", "zh": "肌肉注射", "ko": "근육주사"},
    "iv": {"vi": "tiêm tĩnh mạch", "en": "intravenous", "zh": "静脉注射", "ko": "정맥주사"},
    "sc": {"vi": "tiêm dưới da", "en": "subcutaneous", "zh": "皮下注射", "ko": "피하주사"},
    "sublingual": {"vi": "ngậm dưới lưỡi", "en": "under the tongue", "zh": "舌下含服", "ko": "설하"},
    "topical": {"vi": "bôi ngoài da", "en": "on the skin", "zh": "外用", "ko": "외용"},
    "eye": {"vi": "nhỏ mắt", "en": "eye drops", "zh": "滴眼", "ko": "점안"},
    "inhaled": {"vi": "xịt / hít", "en": "inhaled", "zh": "吸入", "ko": "흡입"},
}
FIELD_LABELS = {
    "strength": {"vi": "Hàm lượng", "en": "Strength"},
    "dose": {"vi": "Liều mỗi lần", "en": "Dose"},
    "freq": {"vi": "Số lần", "en": "Frequency"},
    "timing": {"vi": "Thời điểm", "en": "Timing"},
    "route": {"vi": "Đường dùng", "en": "Route"},
    "duration": {"vi": "Thời gian dùng", "en": "Duration"},
    "max": {"vi": "Tối đa", "en": "Maximum"},
}
FIELD_ORDER = ("strength", "dose", "freq", "timing", "route", "duration", "max")


def render_field(key: str, value: Any, lang: str) -> str:
    if value is None or value == () or value == []:
        return ""
    if key in ("strength", "dose"):
        return qty_text(value[0], value[1], lang)
    if key == "freq":
        kind, n = value
        if kind == "per_day":
            return {
                "vi": f"ngày {n} lần",
                "en": {1: "once a day", 2: "twice a day"}.get(n, f"{n} times a day"),
                "zh": f"每天{n}次",
                "ko": f"하루 {n}회",
            }[lang]
        if kind == "every_hours":
            return {"vi": f"mỗi {n} giờ", "en": f"every {n} hours", "zh": f"每{n}小时", "ko": f"{n}시간마다"}[lang]
        return {
            "vi": f"tuần {n} lần",
            "en": {1: "once a week", 2: "twice a week"}.get(n, f"{n} times a week"),
            "zh": f"每周{n}次",
            "ko": f"주 {n}회",
        }[lang]
    if key == "timing":
        return ", ".join(TIMING_NAMES[t][lang] for t in value)
    if key == "route":
        return ROUTE_NAMES[value][lang]
    if key == "duration":
        n, unit = value
        en_unit = unit if n == 1 else unit + "s"
        return {
            "vi": f"trong {n} " + {"day": "ngày", "week": "tuần", "month": "tháng"}[unit],
            "en": f"for {n} {en_unit}",
            "zh": f"连续{n}" + {"day": "天", "week": "周", "month": "个月"}[unit],
            "ko": f"{n}" + {"day": "일간", "week": "주간", "month": "개월간"}[unit],
        }[lang]
    if key == "max":
        n, unit, per_day = value
        q = qty_text(n, unit, lang)
        if per_day:
            return {"vi": f"tối đa {q}/ngày", "en": f"max {q} a day", "zh": f"每天最多{q}", "ko": f"하루 최대 {q}"}[lang]
        return {"vi": f"tối đa {q}", "en": f"max {q}", "zh": f"最多{q}", "ko": f"최대 {q}"}[lang]
    return str(value)


# --------------------------------------------------------------------------- vitals
def parse_vitals(text: str, lang: str) -> dict[str, Any]:
    value = digitize(text, lang)
    found: dict[str, list[Any]] = {}
    for kind, rx in VITAL_RE.get(lang, []):
        for m in rx.finditer(value):
            v = _vital_value(kind, m, lang)
            if v is not None:
                found.setdefault(kind, []).append(v)
    if "bp" not in found:
        for m in _BP_ANY.finditer(value):
            s, d = int(m.group(1)), int(m.group(2))
            if 60 <= s <= 260 and 30 <= d <= 160 and s > d + 10:
                found.setdefault("bp", []).append((s, d))
    out: dict[str, Any] = {}
    for kind, values in found.items():
        v, amb = _first_unique(values)
        if v is not None:
            out[kind] = v
    return out


def _vital_value(kind: str, m: re.Match[str], lang: str) -> Any:
    try:
        if kind == "bp":
            s, d = int(m.group(1)), int(m.group(2))
            return (s, d) if 60 <= s <= 260 and 30 <= d <= 160 and s > d + 10 else None
        if kind == "pulse":
            p = int(m.group(1))
            return p if 30 <= p <= 220 else None
        if kind == "temp":
            t = _num(m.group(1))
            if lang == "vi" and m.lastindex and m.lastindex >= 2 and m.group(2):
                t += 0.5
            scale = "C"
            if lang == "en" and m.group(2) and m.group(2).lower().startswith("f"):
                scale = "F"
            if scale == "C" and 34.0 <= t <= 43.5:
                return (t, "C")
            if scale == "F" and 93.0 <= t <= 110.0:
                return (t, "F")
            if lang == "en" and not m.group(2) and 93.0 <= t <= 110.0:
                return (t, "F")
            return None
        if kind == "glucose":
            g = _num(m.group(1))
            unit_raw = (m.group(2) or "").lower().replace(" ", "")
            if unit_raw.startswith(("mmol", "milimol", "millimol", "毫摩尔", "milimol")) or "mol" in unit_raw:
                return (g, "mmol/L") if 1.0 <= g <= 40.0 else None
            if unit_raw.startswith("mg"):
                return (g, "mg/dL") if 20 <= g <= 700 else None
            return (g, "") if 1.0 <= g <= 700 else None
    except (TypeError, ValueError):
        return None
    return None


def render_vital(kind: str, value: Any, lang: str) -> str:
    label = VITAL_LABEL[kind][lang]
    if kind == "bp":
        return f"{label} {value[0]}/{value[1]} mmHg"
    if kind == "pulse":
        return f"{label} {value} {PULSE_UNIT[lang]}"
    if kind == "temp":
        return f"{label} {fmt_num(value[0], lang)} °{value[1]}"
    if kind == "glucose":
        unit = value[1] or NO_UNIT[lang]
        return f"{label} {fmt_num(value[0], lang)} {unit}"
    return label


# --------------------------------------------------------------------------- follow-up
def parse_followup(text: str, lang: str) -> dict[str, Any]:
    raw = _nfc(text)
    value = digitize(raw, lang)
    low = value.casefold()
    out: dict[str, Any] = {}
    weekdays: list[int] = []
    if lang == "vi":
        weekdays += [_VI_WEEKDAY[m.group(1)] for m in re.finditer(r"(?<!\w)thứ\s+(hai|ba|tư|năm|sáu|bảy|[2-7])(?!\w)", low)]
        weekdays += [6 for _ in re.finditer(r"chủ\s+nhật", low)]
    elif lang == "en":
        weekdays += [_EN_WEEKDAY.index(m.group(1)) for m in re.finditer(r"\b(" + "|".join(_EN_WEEKDAY) + r")\b", low)]
    elif lang == "zh":
        weekdays += [_ZH_WEEKDAY[m.group(1)] for m in re.finditer(r"(?:星期|周|礼拜)([一二三四五六日天])", raw)]
    elif lang == "ko":
        weekdays += [_KO_WEEKDAY[m.group(1)] for m in re.finditer(r"([월화수목금토일])요일", raw)]
    wd, amb = _first_unique(weekdays)
    if wd is not None:
        out["weekday"] = wd
        if NEXT_WEEK_RE[lang].search(raw):
            out["next_week"] = True
    elif NEXT_WEEK_RE[lang].search(raw):
        out["next_week"] = True

    rel = []
    for rx in RELATIVE_RE.get(lang, []):
        for m in rx.finditer(value):
            rel.append((int(m.group(1)), _DUR_UNIT.get(m.group(2).lower(), "day")))
    r, _ = _first_unique(rel)
    if r is not None:
        out["relative"] = r

    dates = []
    if lang == "vi":
        dates += [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"ngày\s*(\d{1,2})\s*(?:tháng\s*|/\s*)(\d{1,2})", low)]
        if not dates:
            dates += [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"(?<![\d/])(\d{1,2})\s*/\s*(\d{1,2})(?![\d/]|\s*mm)", low)]
    elif lang == "en":
        names = "|".join(sorted(_EN_MONTH, key=len, reverse=True))
        for m in re.finditer(rf"\b({names})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", low):
            dates.append((int(m.group(2)), _EN_MONTH[m.group(1)]))
        for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({names})\b", low):
            dates.append((int(m.group(1)), _EN_MONTH[m.group(2)]))
    elif lang == "zh":
        dates += [(int(m.group(2)), int(m.group(1))) for m in re.finditer(r"(\d{1,2})\s*月\s*(\d{1,2})\s*(?:日|号)", value)]
    elif lang == "ko":
        dates += [(int(m.group(2)), int(m.group(1))) for m in re.finditer(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일", value)]
    dates = [d for d in dates if 1 <= d[0] <= 31 and 1 <= d[1] <= 12]
    d, _ = _first_unique(dates)
    if d is not None:
        out["date"] = d

    times = []
    if lang == "vi":
        for m in re.finditer(r"(?<![\d.,])(\d{1,2})\s*(?:giờ|h)(?:\s*(\d{1,2})(?:\s*phút)?|\s*(rưỡi))?(?:\s*(sáng|trưa|chiều|tối|đêm))?", low):
            if re.search(r"(?:mỗi|cách|trong)\s*$", low[: m.start()]):
                continue
            times.append(_clock(int(m.group(1)), int(m.group(2) or (30 if m.group(3) else 0)), m.group(4)))
    elif lang == "en":
        for m in re.finditer(r"(?<![\d.])(\d{1,2})(?::(\d{2}))?\s*(a\.?\s?m\.?|p\.?\s?m\.?|o'?clock)", low):
            period = m.group(3).replace(".", "").replace(" ", "")
            times.append(_clock(int(m.group(1)), int(m.group(2) or 0), period))
        if not times:
            for m in re.finditer(r"\bat\s+(\d{1,2}):(\d{2})\b", low):
                times.append(_clock(int(m.group(1)), int(m.group(2)), None))
    elif lang == "zh":
        for m in re.finditer(r"(上午|早上|下午|晚上|中午)?\s*(\d{1,2})\s*(?:点|點|时)(?:\s*(\d{1,2})\s*分|(半))?", value):
            period = {"上午": "am", "早上": "am", "下午": "pm", "晚上": "pm", "中午": "noon"}.get(m.group(1) or "", None)
            times.append(_clock(int(m.group(2)), int(m.group(3) or (30 if m.group(4) else 0)), period))
    elif lang == "ko":
        for m in re.finditer(r"(오전|오후|아침|저녁)?\s*(\d{1,2})\s*시(?!간)(?:\s*(\d{1,2})\s*분|\s*(반))?", value):
            period = {"오전": "am", "아침": "am", "오후": "pm", "저녁": "pm"}.get(m.group(1) or "", None)
            times.append(_clock(int(m.group(2)), int(m.group(3) or (30 if m.group(4) else 0)), period))
    times = [t for t in times if t is not None]
    t, _ = _first_unique(times)
    if t is not None:
        out["time"] = t
    return out


def _clock(hour: int, minute: int, period: str | None) -> tuple[int, int, bool] | None:
    """(hour24, minute, period_known)."""
    if not (0 <= hour <= 24 and 0 <= minute < 60):
        return None
    p = (period or "").lower()
    known = bool(p) and p not in ("oclock", "o'clock")
    if p in ("pm", "chiều", "tối", "đêm") and hour < 12:
        hour += 12
    elif p in ("am", "sáng") and hour == 12:
        hour = 0
    elif p in ("trưa", "noon") and hour < 11:
        hour += 12
    return (hour % 24, minute, known)


def render_time(t: tuple[int, int, bool], lang: str) -> str:
    h, m, known = t
    if not known:
        return f"{h}:{m:02d}"
    h12 = h % 12 or 12
    am = h < 12
    if lang == "vi":
        part = "sáng" if h < 11 else "trưa" if h < 13 else "chiều" if h < 18 else "tối"
        return f"{h12}:{m:02d} {part}"
    if lang == "en":
        return f"{h12}:{m:02d} {'AM' if am else 'PM'}"
    if lang == "zh":
        return f"{'上午' if am else '下午'}{h12}:{m:02d}"
    return f"{'오전' if am else '오후'} {h12}:{m:02d}"


def render_followup(fu: Mapping[str, Any], lang: str) -> str:
    parts: list[str] = []
    if "weekday" in fu:
        name = WEEKDAY_NAMES[lang][fu["weekday"]]
        if fu.get("next_week"):
            name = {"vi": f"{name} tuần sau", "en": f"next {name}", "zh": f"下{name}", "ko": f"다음 주 {name}"}[lang]
        parts.append(name)
    elif fu.get("next_week"):
        parts.append({"vi": "Tuần sau", "en": "Next week", "zh": "下周", "ko": "다음 주"}[lang])
    if "date" in fu:
        day, month = fu["date"]
        parts.append({"vi": f"ngày {day}/{month}", "en": f"{EN_MONTH_ABBR[month - 1]} {day}", "zh": f"{month}月{day}日", "ko": f"{month}월 {day}일"}[lang])
    if "relative" in fu:
        n, unit = fu["relative"]
        parts.append({
            "vi": f"sau {n} " + {"day": "ngày", "week": "tuần", "month": "tháng"}[unit],
            "en": f"in {n} {unit if n == 1 else unit + 's'}",
            "zh": f"{n}" + {"day": "天", "week": "周", "month": "个月"}[unit] + "后",
            "ko": f"{n}" + {"day": "일", "week": "주", "month": "개월"}[unit] + " 후",
        }[lang])
    if "time" in fu:
        parts.append(render_time(fu["time"], lang))
    if not parts:
        return ""
    text = " · ".join(parts)
    return text[0].upper() + text[1:]


# --------------------------------------------------------------------------- drugs
def _lexicon():
    from src.pipeline.medical_terms import load_lexicon  # noqa: PLC0415

    return load_lexicon()


def drug_display_name(entry: Any, lang: str) -> str:
    name = entry.canonical(lang) or entry.canonical("en") or entry.id
    if entry.is_brand and entry.generic:
        generic = entry.generic
        return f"{name} ({generic})" if generic.lower() not in name.lower() else name
    if re.match(r"[a-z]", name):
        name = name[0].upper() + name[1:]
    return name


def _drug_role(clause: str, lang: str) -> str:
    """take | allergy | avoid (prescriptive "do not use") | stop ("ngừng uống X") |
    keep_sentence (negated stop: "không được tự ngừng" = keep taking it) | mention
    (declarative negation: "Tôi chưa uống X")."""
    if ALLERGY_RE[lang].search(clause):
        return "allergy"
    stripped = re.sub(MAX_CUE[lang], " ", clause, flags=re.I)
    stripped = NOT_NEGATION_RE[lang].sub(" ", stripped)
    neg = bool(NEGATION_RE[lang].search(stripped))
    stop = bool(STOP_VERB_RE[lang].search(stripped))
    if stop:
        return "keep_sentence" if neg else "stop"
    if PROHIBIT_RE[lang].search(stripped.strip()):
        return "avoid"
    if neg:
        return "mention"
    return "take"


_CJK_DRUG_CACHE: dict[tuple[int, str], list[tuple[re.Pattern[str], Any, str]]] = {}


def find_drugs(text: str, lang: str, lex: Any = None) -> list[tuple[int, int, Any, str]]:
    lex = lex or _lexicon()
    if lex.is_empty:
        return []
    if lang not in ("zh", "ko"):
        return lex.find(_nfc(text), lang)
    # Chinese / Korean: no spaces around words ("我对阿莫西林过敏", "아목시실린을"), so the
    # lexicon's whole-word regex cannot see them; match the written forms as substrings
    # (Latin brand names still need Latin-letter boundaries).
    key = (id(lex), lang)
    rows = _CJK_DRUG_CACHE.get(key)
    if rows is None:
        rows = []
        for entry in lex.drugs:
            for form in entry.forms(lang):
                body = re.escape(form)
                if re.match(r"[A-Za-z]", form):
                    body = rf"(?<![A-Za-z]){body}(?![A-Za-z])"
                rows.append((re.compile(body, re.IGNORECASE), entry, form))
        rows.sort(key=lambda r: -len(r[2]))
        _CJK_DRUG_CACHE[key] = rows
    value = _nfc(text)
    found: list[tuple[int, int, Any, str]] = []
    for rx, entry, _form in rows:
        for m in rx.finditer(value):
            if any(m.start() < e and s < m.end() for s, e, _, _ in found):
                continue
            found.append((m.start(), m.end(), entry, m.group(0)))
    return sorted(found, key=lambda f: f[0])


def _strong_clauses(text: str, lang: str) -> list[str]:
    """Clauses split at punctuation and "but" only: the scope of a negation / allergy."""
    if lang in ("zh", "ko"):
        parts = re.split(r"[，,；;。！？!?]+|但是|可是|하지만|그런데", text)
    else:
        parts = re.split(r"[,;.!?]+|(?<!\w)(?:nhưng|but)(?!\w)", text, flags=re.I)
    return [p for p in parts if p and p.strip()]


def extract_drug_items(text: str, lang: str, lex: Any = None) -> list[dict[str, Any]]:
    """Medicine mentions of one sentence (one language) with role and dose fields."""
    lex = lex or _lexicon()
    value = _nfc(text)
    mentions = find_drugs(value, lang, lex)
    if not mentions:
        return []
    ids = []
    for _, _, entry, _ in mentions:
        if entry.id not in ids:
            ids.append(entry.id)
    results: list[dict[str, Any]] = []
    strong = _strong_clauses(value, lang)

    def role_of(entry_id: str) -> str:
        for clause in strong:
            if any(e.id == entry_id for _, _, e, _ in find_drugs(clause, lang, lex)):
                return _drug_role(clause, lang)
        return _drug_role(value, lang)

    if len(ids) == 1:
        entry = mentions[0][2]
        fields = parse_dose(value, lang, [(s, e) for s, e, _, _ in mentions])
        results.append({"entry": entry, "role": role_of(entry.id), "fields": fields, "shared_sentence": False})
        return results
    # Several medicines: bind numbers clause by clause only.
    seen: set[str] = set()
    for clause in _clauses(value, lang):
        found = find_drugs(clause, lang, lex)
        cids = {e.id for _, _, e, _ in found}
        for _, _, entry, _ in found:
            if entry.id in seen:
                continue
            seen.add(entry.id)
            if len(cids) == 1:
                fields = parse_dose(clause, lang, [(s, e) for s, e, _, _ in found])
            else:
                fields = DoseFields()
            results.append({"entry": entry, "role": role_of(entry.id), "fields": fields, "shared_sentence": True})
    return results


# --------------------------------------------------------------------------- items
def _turn_get(t: Any, key: str, default: Any = None) -> Any:
    if isinstance(t, Mapping):
        return t.get(key, default)
    return getattr(t, key, default)


def _hhmm(value: str) -> str:
    return value[:5] if value else ""


def _merge_fields(src: DoseFields, tgt: DoseFields | None, allow_tgt: bool) -> tuple[dict[str, Any], list[str]]:
    """Source wins; the translation fills gaps only for a clean (ok) turn; any disagreement
    drops the field."""
    a = src.as_dict()
    b = tgt.as_dict() if tgt else {}
    out: dict[str, Any] = {}
    mismatched: list[str] = []
    for key in FIELD_ORDER:
        va, vb = a.get(key), b.get(key)
        if key in src.ambiguous or (tgt and key in tgt.ambiguous):
            mismatched.append(key)
            continue
        if va is not None and vb is not None and va != vb:
            if key == "timing" and set(va) <= set(vb) | set(va) and _timing_compatible(va, vb):
                out[key] = tuple(sorted(set(va) | set(vb), key=_TIMING_ORDER.index))
                continue
            if key == "route" and "oral" in (va, vb):
                out[key] = va if va != "oral" else vb
                continue
            mismatched.append(key)
            continue
        if va is not None:
            out[key] = va
        elif vb is not None and allow_tgt:
            out[key] = vb
    return out, mismatched


def _timing_compatible(a: Sequence[str], b: Sequence[str]) -> bool:
    exclusive = {"before_meal", "after_meal", "empty_stomach"}
    meal_a = set(a) & exclusive
    meal_b = set(b) & exclusive
    return not meal_a or not meal_b or meal_a == meal_b


def _texts(src_lang: str, tgt_lang: str, src_text: str, tgt_text: str) -> dict[str, str]:
    return {src_lang: src_text, tgt_lang: tgt_text}


def build_summary(
    turns: Sequence[Any],
    *,
    pair: str = "vi-en",
    now: float | None = None,
    lex: Any = None,
) -> dict[str, Any]:
    """Summary dict for the UI, the printout and the QR code (see module docstring)."""
    lex = lex or _lexicon()
    langs = [p for p in (pair or "vi-en").split("-") if p in LANGS] or ["vi", "en"]
    if len(langs) != 2:
        langs = ["vi", "en"]
    items: dict[str, list[dict[str, Any]]] = {key: [] for key, _ in SECTIONS}
    excluded: list[dict[str, Any]] = []
    times: list[str] = []
    used_turns = 0

    for index, turn in enumerate(turns, start=1):
        rid = int(_turn_get(turn, "request_id", index))
        no = int(_turn_get(turn, "no", index) or index)
        src_lang = str(_turn_get(turn, "source_lang", langs[0]))
        tgt_lang = str(_turn_get(turn, "target_lang", langs[1]))
        src = _nfc(str(_turn_get(turn, "source_text", "") or "")).strip()
        tgt = _nfc(str(_turn_get(turn, "translated_text", "") or "")).strip()
        kind = str(_turn_get(turn, "kind", "ok"))
        when = _hhmm(str(_turn_get(turn, "time", "") or ""))
        if when:
            times.append(when)
        base = {"turn": rid, "no": no, "time": when, "spoken_lang": src_lang, "kind": kind}
        if kind == "blocked":
            excluded.append({**base, "reason": "blocked", "source_text": src})
            continue
        if kind == "error" or not src or not tgt:
            continue
        if src_lang not in LANGS or tgt_lang not in LANGS:
            continue
        reasons = list(_turn_get(turn, "reasons", []) or [])
        base["check"] = reasons if kind == "advisory" else []
        emergency = _turn_get(turn, "emergency")
        base["emergency"] = (
            str(emergency.get("label") or "") if isinstance(emergency, Mapping) and emergency.get("level") == "alert" else ""
        )
        texts = _texts(src_lang, tgt_lang, src, tgt)
        if is_question(src, src_lang):
            continue
        used = False
        sentence_used = False

        # -- medicines
        src_drugs = extract_drug_items(src, src_lang, lex)
        tgt_drugs = {d["entry"].id: d for d in extract_drug_items(tgt, tgt_lang, lex)}
        drug_sentence_done = False
        roles_seen: list[str] = []
        for k, d in enumerate(src_drugs):
            entry = d["entry"]
            other = tgt_drugs.get(entry.id)
            role = d["role"]
            notes: list[str] = []
            if other is None:
                notes.append("Bản dịch không có tên thuốc này — xem câu gốc.")
            elif "keep_sentence" in (role, other["role"]):
                role = "keep_sentence"
            elif other["role"] != role:
                notes.append("Hai ngôn ngữ hiểu khác nhau (dùng / không dùng / dị ứng) — xem câu gốc.")
                role = "mention"
            roles_seen.append(role)
            names = {lang: drug_display_name(entry, lang) for lang in (src_lang, tgt_lang)}
            if role == "take":
                fields, mismatched = _merge_fields(d["fields"], other["fields"] if other else None, kind == "ok")
                if mismatched:
                    notes.append(
                        "Không khớp giữa hai ngôn ngữ hoặc có hai giá trị: "
                        + ", ".join(FIELD_LABELS[m]["vi"].lower() for m in mismatched)
                        + " — xem câu gốc."
                    )
                if d["shared_sentence"]:
                    notes.append("Câu có nhiều thuốc: liều chỉ ghi khi nằm cùng vế câu với tên thuốc.")
                rows = [
                    {
                        "key": key,
                        "label": FIELD_LABELS[key]["vi"],
                        "values": {lang: render_field(key, fields[key], lang) for lang in (src_lang, tgt_lang)},
                    }
                    for key in FIELD_ORDER
                    if fields.get(key) not in (None, (), [])
                ]
                summary = {
                    lang: " · ".join([names[lang]] + [r["values"][lang] for r in rows]) for lang in (src_lang, tgt_lang)
                }
                items["drugs"].append({
                    **base,
                    "id": f"r{rid}-drug-{k}",
                    "section": "drugs",
                    "tag": "",
                    "drug": {"id": entry.id, "names": names, "generic": entry.generic or entry.id},
                    "fields": rows,
                    "summary": summary,
                    "text": texts,
                    "notes": notes,
                    "include": True,
                })
                drug_sentence_done = True
            elif role in ("avoid", "allergy", "stop"):
                tag_other = {
                    "allergy": {"en": "Allergy", "zh": "过敏", "ko": "알레르기", "vi": "Dị ứng"},
                    "avoid": {"en": "Do not use", "zh": "不要使用", "ko": "사용 금지", "vi": "Không dùng"},
                    "stop": {"en": "Stop taking", "zh": "停用", "ko": "복용 중단", "vi": "Ngừng dùng"},
                }[role]
                tag = tag_other["vi"]
                items["advice"].append({
                    **base,
                    "id": f"r{rid}-drug-{k}",
                    "section": "advice",
                    "tag": tag,
                    "level": "warning",
                    "drug": {"id": entry.id, "names": names, "generic": entry.generic or entry.id},
                    "summary": {lang: f"{tag_other[lang]}: {names[lang]}" for lang in (src_lang, tgt_lang)},
                    "text": texts,
                    "notes": notes,
                    "include": True,
                })
                drug_sentence_done = True
        if drug_sentence_done:
            used = True

        # -- vitals (independent of the other sections)
        v_src = parse_vitals(src, src_lang)
        v_tgt = parse_vitals(tgt, tgt_lang)
        for kind_v in ("bp", "pulse", "temp", "glucose"):
            a, b = v_src.get(kind_v), v_tgt.get(kind_v)
            if a is None and (b is None or kind != "ok"):
                continue
            notes = []
            if a is not None and b is not None and _vital_norm(kind_v, a) != _vital_norm(kind_v, b):
                notes.append("Số đo trong câu gốc và bản dịch khác nhau — chỉ ghi theo câu gốc, cần kiểm tra.")
            val = a if a is not None else b
            items["vitals"].append({
                **base,
                "id": f"r{rid}-vital-{kind_v}",
                "section": "vitals",
                "tag": "",
                "vital": {"kind": kind_v, "value": list(val) if isinstance(val, tuple) else val},
                "summary": {lang: render_vital(kind_v, val, lang) for lang in (src_lang, tgt_lang)},
                "text": texts,
                "notes": notes,
                "include": True,
            })
            used = True

        # -- sentence-level sections (a medicine sentence is already shown with its item)
        if not drug_sentence_done:
            conditional = bool(CONDITIONAL_RE[src_lang].search(src))
            warning = conditional or bool(WARNING_RE[src_lang].search(src))
            followup = bool(FOLLOWUP_RE[src_lang].search(src)) and not conditional
            instruction = bool(INSTRUCTION_RE[src_lang].search(src))
            any_drug = bool(src_drugs)
            if followup:
                fu_src = parse_followup(src, src_lang)
                fu_tgt = parse_followup(tgt, tgt_lang)
                fu, notes = _merge_followup(fu_src, fu_tgt, kind == "ok")
                when_text = {lang: render_followup(fu, lang) for lang in (src_lang, tgt_lang)}
                items["followup"].append({
                    **base,
                    "id": f"r{rid}-followup",
                    "section": "followup",
                    "tag": "",
                    "summary": when_text if any(when_text.values()) else None,
                    "text": texts,
                    "notes": notes,
                    "include": True,
                })
                used = sentence_used = True
            if warning or (instruction and not followup) or any_drug:
                is_allergy = bool(ALLERGY_RE[src_lang].search(src))
                drug_note = any_drug and "keep_sentence" not in roles_seen and not warning
                level = "warning" if ((warning or any_drug) and not drug_note) else "instruction"
                if is_allergy:
                    tag = "Dị ứng"
                elif drug_note:
                    tag = "Lưu ý"
                else:
                    tag = "Cảnh báo" if level == "warning" else "Dặn dò"
                if not (followup and not warning):
                    items["advice"].append({
                        **base,
                        "id": f"r{rid}-advice",
                        "section": "advice",
                        "tag": tag,
                        "level": level,
                        "summary": None,
                        "text": texts,
                        "notes": [],
                        "include": True,
                    })
                    used = sentence_used = True
            if not sentence_used and SYMPTOM_RE[src_lang].search(src):
                items["symptoms"].append({
                    **base,
                    "id": f"r{rid}-symptom",
                    "section": "symptoms",
                    "tag": "",
                    "summary": None,
                    "text": texts,
                    "notes": [],
                    "include": True,
                })
                used = True
        if used:
            used_turns += 1

    # Warnings before plain advice; otherwise spoken order.
    items["advice"].sort(key=lambda it: (0 if it.get("level") == "warning" else 1, it["no"]))
    stamp = time.localtime(now if now is not None else time.time())
    return {
        "title": {lang: TITLE[lang] for lang in langs},
        "notice": {lang: NOTICE[lang] for lang in langs},
        "pair": f"{langs[0]}-{langs[1]}",
        "langs": langs,
        "lang_names": {lang: LANG_NAMES_VI[lang] for lang in langs},
        "date": time.strftime("%d/%m/%Y", stamp),
        "created": time.strftime("%H:%M", stamp),
        "time_from": min(times) if times else "",
        "time_to": max(times) if times else "",
        "turn_count": len(turns),
        "used_turns": used_turns,
        "sections": [
            {"id": key, "title": {lang: title[lang] for lang in langs}, "items": items[key]}
            for key, title in SECTIONS
        ],
        "excluded": excluded,
        "method": (
            "Trích tự động, không dùng mô hình: từ khóa, từ điển thuốc và bộ đọc số/đơn vị/phủ định của cổng an toàn. "
            "Chỉ ghi điều đã được nói; câu bị cổng an toàn chặn và câu hỏi không được đưa vào."
        ),
    }


def _vital_norm(kind: str, value: Any) -> Any:
    if kind == "temp" and isinstance(value, tuple) and value[1] == "F":
        return (round((value[0] - 32) * 5 / 9, 1), "C")
    if kind == "glucose":
        return value[0]
    return value


def _merge_followup(a: Mapping[str, Any], b: Mapping[str, Any], allow_tgt: bool) -> tuple[dict[str, Any], list[str]]:
    out: dict[str, Any] = {}
    notes: list[str] = []
    for key in ("weekday", "next_week", "date", "relative", "time"):
        va, vb = a.get(key), b.get(key)
        if key == "time" and va is not None and vb is not None:
            # "8 giờ" (period unspoken) and "8 AM" agree on the hour.
            if va[:2] == vb[:2] or (va[1] == vb[1] and va[0] % 12 == vb[0] % 12 and not (va[2] and vb[2])):
                out[key] = va if va[2] else vb
                continue
        if va is not None and vb is not None and va != vb:
            notes.append("Ngày/giờ hẹn trong câu gốc và bản dịch khác nhau — xem câu gốc.")
            continue
        if va is not None:
            out[key] = va
        elif vb is not None and allow_tgt:
            out[key] = vb
    return out, notes


def turn_texts_for_print(summary: Mapping[str, Any]) -> Iterable[str]:  # pragma: no cover - debug aid
    for section in summary.get("sections", []):
        for it in section.get("items", []):
            yield f"[{section['id']}] {it.get('summary') or it.get('text')}"
