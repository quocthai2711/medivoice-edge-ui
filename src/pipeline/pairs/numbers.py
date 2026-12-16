"""What the zh / ko voices are sent (``tts_text``): numbers, units, times, drug names.

The organizer references for VI<->KO keep numbers as digits ("15,000원이에요.", "8시간마다
2알씩"), so translations keep digits; only the text sent to a TTS voice is spelled out here.
Chinese voices (MeloTTS / Piper zh) read digits through their own number FSTs, so Korean
needs the number front-end and Chinese only the parts those FSTs and the voice's lexicon do
not cover: Latin units ("mg", "ml", "mmHg" are not in MeloTTS's lexicon), "140/90", "7:30",
"2-3", "%", "°C". Latin drug names are replaced by the lexicon's Chinese / Korean name
(configs/medical_terms/drug_lexicon.json) when it has one. Nothing here changes the displayed
translation. ``MEDIVOICE_VOICE_TEXT=0`` keeps the number reading only (the behaviour before
28/11/2026).

Korean has two number systems: Sino-Korean (일, 이, 삼 ...) for money, dates, minutes, room
and bus numbers, and native Korean (하나/한, 둘/두 ...) before counters such as 시 (o'clock),
시간 (hours), 개, 명, 살, 알, 잔, 병, 번 (times). Native forms are used only for 1..99.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

_SINO = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_SINO_DIGIT = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_NATIVE_ONES = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
# Counters that take native numbers. "번" is native for "times" (두 번) but Sino for
# numbered things (5번 정류장, 3번 방): treat "번" + noun-ish continuation as Sino.
_NATIVE_COUNTERS = ("시간", "시", "개월", "개", "명", "분이", "살", "알", "잔", "병", "마리", "권", "장", "곳",
                    "대", "가지", "번째", "번", "봉지", "포", "방울", "숟가락", "군데", "차례")
_SINO_AFTER_BEON = re.compile(r"^번\s*(?:정류장|출구|방|버스|게이트|창구|홈|선|째\s*방)")


def ko_sino(n: int) -> str:
    if n == 0:
        return "영"
    out = []
    for value, name in ((10**12, "조"), (10**8, "억"), (10**4, "만")):
        if n >= value:
            head = n // value
            out.append(("" if head == 1 and name == "만" else ko_sino(head)) + name)
            n %= value
    parts = ""
    for value, name in ((1000, "천"), (100, "백"), (10, "십")):
        d = n // value
        if d:
            parts += ("" if d == 1 else _SINO[d]) + name
        n %= value
    if n:
        parts += _SINO[n]
    if parts:
        out.append(parts)
    return " ".join(out)


def ko_native(n: int) -> str:
    """Attributive native form (before a counter): 1 -> 한, 20 -> 스무."""
    if not 1 <= n <= 99:
        return ko_sino(n)
    tens, ones = divmod(n, 10)
    if n == 20:
        return "스무"
    return (_NATIVE_TENS[tens] + " " if tens and ones else _NATIVE_TENS[tens]) + _NATIVE_ONES[ones]


_KO_NUM = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(\s*)")
_MONTH_IRREG = {6: "유", 10: "시"}


def verbalize_ko(text: str) -> str:
    if not text or not any(c.isdigit() for c in text):
        return text

    def _sub(m: re.Match) -> str:
        whole = int(m.group(1).replace(",", ""))
        frac, space = m.group(2), m.group(3)
        rest = text[m.end():]
        if frac:
            return f"{ko_sino(whole)} 점 {''.join(_SINO_DIGIT[int(c)] for c in frac)}{space or ' '}"
        if len(m.group(1)) >= 5 and "," not in m.group(1) and m.group(1).startswith("0"):
            return " ".join(_SINO_DIGIT[int(c)] for c in m.group(1)) + space
        if rest.startswith("월") and whole in _MONTH_IRREG:
            return _MONTH_IRREG[whole] + space
        if not space and rest.startswith(_NATIVE_COUNTERS) and not _SINO_AFTER_BEON.match(rest):
            # "분" alone (minutes) stays Sino; "분이" (people, honorific) is native.
            return ko_native(whole) + " "
        return ko_sino(whole) + (space or " ")

    out = _KO_NUM.sub(_sub, text)
    return re.sub(r" {2,}", " ", out).strip()


# ---------------------------------------------------------------- units, times, names
_KO_UNITS = {
    "mmhg": "밀리미터 수은주", "mmol": "밀리몰", "kcal": "킬로칼로리", "mcg": "마이크로그램", "µg": "마이크로그램",
    "μg": "마이크로그램", "mg": "밀리그램", "ml": "밀리리터", "dl": "데시리터", "kg": "킬로그램", "km": "킬로미터",
    "cm": "센티미터", "mm": "밀리미터", "g": "그램", "l": "리터", "m": "미터",
}
_ZH_UNITS = {
    "mmhg": "毫米汞柱", "mmol": "毫摩尔", "kcal": "千卡", "mcg": "微克", "µg": "微克", "μg": "微克", "mg": "毫克",
    "ml": "毫升", "dl": "分升", "kg": "公斤", "km": "公里", "cm": "厘米", "mm": "毫米", "g": "克", "l": "升",
    "m": "米",
}
# Single letters are units only in lower case (and "L"): "5G" is not five grams.
_UNIT_AFTER_DIGIT = re.compile(
    r"(?<![A-Za-z])(\d)\s?((?i:mmHg|mmol|kcal|mcg|µg|μg|mg|ml|dl|kg|km|cm|mm)|g|l|L|m)(?![A-Za-z])"
)
_CLOCK = re.compile(r"(?<![\d:.])([01]?\d|2[0-4]):([0-5]\d)(?![\d:])")
_PRESSURE = re.compile(r"(?<![\d/.,])(\d{2,3})\s?/\s?(\d{2,3})(?![\d/]|[.,]\d)")
_RANGE = re.compile(r"(?<![A-Za-z0-9\-–~/.,])(\d{1,3})\s?[-–~～]\s?(\d{1,3})(?![\d\-–~/]|[.,]\d)")
_ISO_DATE = re.compile(r"(?<![\d\-/])(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?![\d\-/])")
_DATE_WORDS = {"ko": ("년 ", "월 ", "일"), "zh": ("年", "月", "日")}


def _iso_dates(text: str, lang: str) -> str:
    year, month, day = _DATE_WORDS[lang]

    def _date(m: re.Match) -> str:
        if not (1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31):
            return m.group(0)
        return f"{m.group(1)}{year}{int(m.group(2))}{month}{int(m.group(3))}{day}"

    return _ISO_DATE.sub(_date, text)
_KO_PHONE = re.compile(r"(?<![\d\-])0\d{1,2}-\d{3,4}-\d{4}(?![\d\-])")
_KO_PHONE_DIGIT = ["공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_KO_FRACTION = re.compile(r"(?<![\d/.,])(\d)\s?/\s?(\d{1,2})(?![\d/]|[.,]\d)")
# Counters repeated on both sides of a range: "2~3알씩" -> "2알에서 3알씩" (두 알에서 세 알씩).
_KO_RANGE_COUNTERS = tuple(sorted(
    set(_NATIVE_COUNTERS) | {"일", "주", "년", "분", "초", "회", "층", "도", "원", "밀리그램", "밀리리터"}, key=len, reverse=True))
_LEXICON_PATH = Path(__file__).resolve().parents[3] / "configs" / "medical_terms" / "drug_lexicon.json"
_DRUG_NAMES: dict[str, tuple[re.Pattern, dict[str, str]] | None] = {}


def _voice_text_on() -> bool:
    return os.environ.get("MEDIVOICE_VOICE_TEXT", "1").strip() != "0"


def _drug_names(lang: str) -> tuple[re.Pattern, dict[str, str]] | None:
    """Latin drug spellings -> the lexicon's name in ``lang`` script (None when unreadable)."""
    if lang not in _DRUG_NAMES:
        native = re.compile(r"[一-鿿]" if lang == "zh" else r"[가-힣]")
        table: dict[str, str] = {}
        try:
            entries = json.loads(_LEXICON_PATH.read_text(encoding="utf-8")).get("entries", [])
            for entry in entries:
                target = next((n for n in entry.get(lang, []) if native.search(n)), None)
                if not target:
                    continue
                for name in [*entry.get("en", []), *entry.get("vi", [])]:
                    if re.fullmatch(r"[A-Za-z][A-Za-z\-]{3,}", name):
                        table.setdefault(name.casefold(), target)
        except (OSError, ValueError, AttributeError):
            table = {}
        if table:
            names = sorted(table, key=len, reverse=True)
            pattern = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z])", re.I)
            _DRUG_NAMES[lang] = (pattern, table)
        else:
            _DRUG_NAMES[lang] = None
    return _DRUG_NAMES[lang]


def _native_drug_names(text: str, lang: str) -> str:
    if not re.search(r"[A-Za-z]{4}", text):
        return text
    found = _drug_names(lang)
    if found is None:
        return text
    pattern, table = found
    return pattern.sub(lambda m: table[m.group(1).casefold()], text)


def _units(text: str, table: dict[str, str]) -> str:
    return _UNIT_AFTER_DIGIT.sub(lambda m: f"{m.group(1)}{table[m.group(2).casefold()]}", text)


def _ascending(m: re.Match) -> bool:
    low, high = m.group(1), m.group(2)
    return not (len(low) > 1 and low[0] == "0") and not (len(high) > 1 and high[0] == "0") and int(low) < int(high)


def _ko_voice(text: str) -> str:
    """Korean: units, clock times, ranges, blood pressure, fractions, phone numbers -> a form
    ``verbalize_ko`` reads correctly."""
    text = _native_drug_names(text, "ko")
    text = _iso_dates(text, "ko")
    text = _KO_PHONE.sub(lambda m: " ".join("".join(_KO_PHONE_DIGIT[int(c)] for c in g) for g in m.group(0).split("-")), text)

    def _clock(m: re.Match) -> str:
        hour, minute = int(m.group(1)), int(m.group(2))
        spoken = (ko_native(hour) if 1 <= hour <= 12 else ko_sino(hour)) + " 시"
        return spoken + (f" {ko_sino(minute)} 분" if minute else "")

    text = _CLOCK.sub(_clock, text)
    text = _PRESSURE.sub(lambda m: f"{m.group(1)}에 {m.group(2)}" if int(m.group(1)) > int(m.group(2)) >= 30 else m.group(0), text)
    text = _KO_FRACTION.sub(
        lambda m: f"{m.group(2)}분의 {m.group(1)}" if 0 < int(m.group(1)) < int(m.group(2)) <= 10 else m.group(0), text)
    text = _units(text, _KO_UNITS)
    text = re.sub(r"(\d)\s?%", r"\1 퍼센트", text)
    text = re.sub(r"(\d)\s?(?:°\s?C|℃)", r"\1도", text)

    def _range(m: re.Match) -> str:
        if not _ascending(m):
            return m.group(0)
        rest = m.string[m.end():]
        counter = next((c for c in _KO_RANGE_COUNTERS if rest.startswith(c)), "")
        return f"{m.group(1)}{counter}에서 {m.group(2)}"

    return _RANGE.sub(_range, text)


def _zh_voice(text: str) -> str:
    """Chinese: what MeloTTS's number FSTs and lexicon do not read (see the module text)."""
    text = _native_drug_names(text, "zh")
    text = _iso_dates(text, "zh")
    text = _CLOCK.sub(lambda m: f"{int(m.group(1))}点" + (f"{int(m.group(2))}分" if int(m.group(2)) else ""), text)
    text = _PRESSURE.sub(lambda m: f"{m.group(1)}、{m.group(2)}" if int(m.group(1)) > int(m.group(2)) >= 30 else m.group(0), text)
    text = _units(text, _ZH_UNITS)
    text = re.sub(r"(\d+(?:\.\d+)?)\s?%", r"百分之\1", text)
    text = re.sub(r"(\d)\s?(?:°\s?C|℃)", r"\1摄氏度", text)
    return _RANGE.sub(lambda m: f"{m.group(1)}到{m.group(2)}" if _ascending(m) else m.group(0), text)


def tts_text(text: str, lang: str) -> str:
    """Prepare translated text for a voice (spell out what the voice cannot read)."""
    if lang == "ko":
        return verbalize_ko(_ko_voice(text) if _voice_text_on() and text else text)
    if lang == "zh" and text and _voice_text_on():
        return _zh_voice(text)
    return text
