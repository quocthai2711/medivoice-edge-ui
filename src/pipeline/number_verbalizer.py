"""Spell numbers out as words in the served translation (Vietnamese and English).

The BTC reference translations never contain digits: every number is written in words
("hai giờ", "bảy trăm ba mươi bốn", "two hours"), and long codes are read digit by digit
("sáu bảy hai chín bảy"). The models and Whisper emit digits, so the served text is
normalised to the reference style. Generic rules only, no sentence-specific rewrites.
"""

from __future__ import annotations

import os
import re

_VI_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")]
_VI_SCALES = [(10**9, "tỷ"), (10**6, "triệu"), (1000, "nghìn")]
_EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
           "nine": "ninth", "twelve": "twelfth"}

# 1,234 / 1.234 thousands groups, decimals, times, plain integers (with optional currency/%).
# Never inside a letter-digit token: "SpO2", "B12", "kg/m2" keep their digits (they used to
# come out as "SpOtwo" / "Bmười hai", which also tripped the gate's identifier check).
_NUMBER = re.compile(
    r"(?:(?P<cur>[$€£])|(?<![^\W_]))(?P<num>\d{1,3}(?:[.,]\d{3})+(?![\d])|\d+(?:[.,]\d+)?)(?P<pct>\s?%)?"
    r"(?P<ord>st|nd|rd|th)?\b"
)
# "500mg" -> "500 mg" so the number and its dose unit are read like the spaced form.
_GLUED_UNIT = re.compile(r"(?i)(?<![^\W_])(\d+(?:[.,]\d+)?)(mg|ml|mcg|µg|kg|cm|mm)\b")
# Ascending ranges of small numbers: "1-2 viên" -> "một đến hai viên", "5-10 minutes" ->
# "five to ten minutes". Not scores / blood pressure (descending), dates or phone numbers
# (a third group), codes (leading zero) or arithmetic.
_RANGE = re.compile(r"(?<![\w\-–/.,])(\d{1,3})\s?[-–]\s?(\d{1,3})(?![\w\-–/=+*:]|[.,]\d|\s*[=+*])")
# "0912 345 678" / "+84 91 234 5678": three or more digit groups starting with 0 or + are a
# phone number, read digit by digit (not "100 000 000 đồng", not a date).
_PHONE = re.compile(r"(?<![\w.,])(?:\+\d|0)\d{1,3}(?:[ .\-]\d{2,4}){2,4}(?![\w]|[.,]\d)")
# Vietnamese clock shorthand: "14h30" -> "14 giờ 30 phút", "7h" -> "7 giờ".
_VI_HOUR = re.compile(r"(?<![^\W_])([01]?\d|2[0-4])\s?h([0-5]\d)?(?![^\W_])")
# VinAI writes clock times as "5: 30" (space after the colon); both forms are times.
_TIME = re.compile(r"\b([01]?\d|2[0-4]):\s?([0-5]\d)\b(\s*(?:a\.?m\.?|p\.?m\.?))?", re.I)
# Vietnamese dates: "20/4/1980" -> "ngày hai mươi tháng tư năm một nghìn chín trăm tám mươi".
# Without a year only after "ngày" ("ngày 20/4"), since "1/2 viên" is half a tablet.
_VI_DATE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/])")
_VI_FRACTION = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?![\d/])")
_VI_MONTH = {4: "tư"}


# ---------------------------------------------------------------- English
def _en_below_1000(n: int) -> str:
    parts = []
    if n >= 100:
        parts.append(f"{_EN_ONES[n // 100]} hundred")
        n %= 100
    if n >= 20:
        parts.append(_EN_TENS[n // 10] + (f" {_EN_ONES[n % 10]}" if n % 10 else ""))
    elif n > 0 or not parts:
        parts.append(_EN_ONES[n])
    return " ".join(parts)


def en_int(n: int) -> str:
    if n == 0:
        return "zero"
    parts = []
    for value, name in _EN_SCALES:
        if n >= value:
            parts.append(f"{en_int(n // value)} {name}")
            n %= value
    if n:
        parts.append(_en_below_1000(n))
    return " ".join(parts)


def en_ordinal(n: int) -> str:
    words = en_int(n).split()
    last = words[-1]
    if last in _EN_ORD:
        words[-1] = _EN_ORD[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


# ---------------------------------------------------------------- Vietnamese
def _vi_below_1000(n: int, full: bool) -> str:
    """``full``: a higher group precedes, so 5 -> "không trăm lẻ năm"."""
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    parts = []
    if hundreds or full:
        parts.append(f"{_VI_DIGITS[hundreds]} trăm")
    if tens == 0:
        if ones and (hundreds or full):
            parts.append("lẻ")
        if ones:
            parts.append(_VI_DIGITS[ones])
    elif tens == 1:
        parts.append("mười")
        if ones == 5:
            parts.append("lăm")
        elif ones:
            parts.append(_VI_DIGITS[ones])
    else:
        parts.append(f"{_VI_DIGITS[tens]} mươi")
        if ones == 1:
            parts.append("mốt")
        elif ones == 5:
            parts.append("lăm")
        elif ones:
            parts.append(_VI_DIGITS[ones])
    return " ".join(parts)


def vi_int(n: int) -> str:
    if n == 0:
        return "không"
    parts = []
    started = False
    for value, name in _VI_SCALES:
        if n >= value:
            parts.append(f"{vi_int(n // value)} {name}")
            n %= value
            started = True
    if n:
        parts.append(_vi_below_1000(n, full=started))
    return " ".join(parts)


# ---------------------------------------------------------------- shared
def _digits(s: str, lang: str) -> str:
    table = _VI_DIGITS if lang == "vi" else _EN_ONES[:10]
    return " ".join(table[int(c)] for c in s if c.isdigit())


def _integer_words(token: str, lang: str) -> str:
    # Codes (zip, phone, ids): 5+ digits or a leading zero are read digit by digit.
    if len(token) >= 5 or (len(token) > 1 and token.startswith("0")):
        return _digits(token, lang)
    return vi_int(int(token)) if lang == "vi" else en_int(int(token))


def _number_words(raw: str, lang: str) -> str:
    grouped = re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw)
    if grouped:
        n = int(re.sub(r"[.,]", "", raw))
        return vi_int(n) if lang == "vi" else en_int(n)
    m = re.fullmatch(r"(\d+)[.,](\d+)", raw)
    if m:
        whole, frac = m.groups()
        point = "phẩy" if lang == "vi" else "point"
        return f"{_integer_words(whole, lang) if len(whole) < 5 else _digits(whole, lang)} {point} {_digits(frac, lang)}"
    return _integer_words(raw, lang)


# Dose units after a spelled-out number are spelled too ("năm trăm mg" -> "năm trăm
# miligam", "five ml" -> "five milliliters"): the references are spoken-style and TTS
# reads "mg" letter by letter. Only directly after a number, so "MG" elsewhere stays.
_VI_NUMBER_WORDS = set(_VI_DIGITS) | {
    "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "lăm", "mốt", "lẻ", "linh", "phẩy", "rưỡi", "tư",
}
_EN_NUMBER_WORDS = set(_EN_ONES) | set(_EN_TENS[2:]) | {
    "hundred", "thousand", "million", "point", "half", "a", "one",
}
_UNIT_WORDS = {
    "vi": {"mg": "miligam", "ml": "mililit", "mcg": "microgam", "µg": "microgam", "gram": "gam", "grams": "gam"},
    "en": {"mg": "milligrams", "ml": "milliliters", "mcg": "micrograms", "µg": "micrograms"},
}
_EN_SINGULAR = {"milligrams": "milligram", "milliliters": "milliliter", "micrograms": "microgram"}
_UNIT_AFTER_WORD = re.compile(r"(?i)(?<![\w])([^\W\d_]+)(\s+)(mg|ml|mcg|µg|grams?)(?![\w/])")


def spell_dose_units(text: str, lang: str) -> str:
    """Spell mg/ml/mcg (and Vietnamese "gram") that follow a spelled-out number."""
    units = _UNIT_WORDS.get(lang)
    if not text or not units or os.environ.get("MEDIVOICE_DRUG_TERMS", "1").strip() == "0":
        return text
    numbers = _VI_NUMBER_WORDS if lang == "vi" else _EN_NUMBER_WORDS

    def _unit(m: re.Match) -> str:
        word, unit = m.group(1), m.group(3).casefold()
        if word.casefold() not in numbers or unit not in units:
            return m.group(0)
        spelled = units[unit]
        before = m.string[: m.start()].rstrip()
        compound = before.endswith("-") or (before.split() or [""])[-1].casefold() in numbers
        if lang == "en" and word.casefold() in ("one", "a") and not compound:
            spelled = _EN_SINGULAR.get(spelled, spelled)
        return f"{word}{m.group(2)}{spelled}"

    return _UNIT_AFTER_WORD.sub(_unit, text)


_EN_DIGIT_WORD = {w: str(i) for i, w in enumerate(_EN_ONES[:10])} | {"oh": "0"}
_EN_DECIMAL = re.compile(
    r"(?i)\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine)\s+point\s+"
    r"((?:zero|oh|one|two|three|four|five|six|seven|eight|nine)(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*)\b"
)


def en_number_words_to_digits(text: str, min_value: int = 10) -> str:
    """Pre-MT clean-up of an English transcript: spelled-out numbers -> digits.

    VinAI EN->VI copies digits exactly but mistranslates spelled-out numbers ("nineteen
    eighty" -> "một nghìn tám trăm tám mươi", "nine hundred" -> "chín nghìn"); the served
    Vietnamese is spelled out again by ``verbalize_numbers``. Only compound numbers (two or
    more words, value >= ``min_value``) and decimals ("zero point five" -> "0.5") change;
    single words ("one", "twenty", "a") stay, since "one" is often a pronoun.
    """
    if not text or os.environ.get("MEDIVOICE_EN_ITN", "1").strip() == "0":
        return text
    from src.pipeline.safety_guard import _number_word_spans  # noqa: PLC0415

    try:
        spans = _number_word_spans(text, "en")
    except Exception:
        return text
    out, last = [], 0
    for value, start, end in spans:
        if not value.isdigit() or int(value) < min_value or len(text[start:end].split()) < 2:
            continue
        head = re.search(r"(?i)\ban?\s+$", text[last:start])
        if head and text[start:end].split()[0].casefold() in ("hundred", "thousand", "million"):
            start -= len(head.group(0))  # "a hundred and twenty" -> "120"
        out.append(text[last:start])
        # Grouped thousands: a bare 5+ digit run is read digit by digit (codes, phones).
        out.append(f"{int(value):,}" if int(value) >= 10000 else value)
        last = end
    if out:
        out.append(text[last:])
        text = "".join(out)

    def _dec(m: re.Match) -> str:
        whole = m.group(1)
        whole = whole if whole.isdigit() else _EN_DIGIT_WORD[whole.casefold()]
        return whole + "." + "".join(_EN_DIGIT_WORD[w.casefold()] for w in m.group(2).split())

    return _EN_DECIMAL.sub(_dec, text)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def verbalize_numbers(text: str, lang: str) -> str:
    """Replace digits in ``text`` with words in ``lang`` ("vi" or "en").

    A sentence that started with a digit starts with a capital letter afterwards
    ("734 Đường chính" -> "Bảy trăm ba mươi bốn Đường chính")."""
    if not text or not any(c.isdigit() for c in text):
        return spell_dose_units(text, lang)
    parts = _SENTENCE_SPLIT.split(text)
    if len(parts) > 1 or text[:1].isdigit():
        out = []
        for p in parts:
            v = _verbalize(p, lang)
            out.append(v[:1].upper() + v[1:] if p[:1].isdigit() else v)
        return " ".join(out)
    return _verbalize(text, lang)


def _verbalize(text: str, lang: str) -> str:
    if not text or not any(c.isdigit() for c in text):
        return spell_dose_units(text, lang)

    def _time(m: re.Match) -> str:
        h, mins, ampm = int(m.group(1)), int(m.group(2)), (m.group(3) or "").strip().lower()
        if lang == "vi":
            out = f"{vi_int(h)} giờ" + (f" {vi_int(mins)} phút" if mins else "")
        else:
            out = en_int(h) + (f" {en_int(mins) if mins >= 10 else 'oh ' + en_int(mins)}" if mins else "")
            if ampm:
                out += " a m" if ampm.startswith("a") else " p m"
        return out

    text = _TIME.sub(_time, text)
    text = _GLUED_UNIT.sub(r"\1 \2", text)
    text = _PHONE.sub(lambda m: _digits(m.group(0), lang), text)

    if lang == "vi":
        text = _VI_HOUR.sub(
            lambda m: f"{int(m.group(1))} giờ" + (f" {int(m.group(2))} phút" if m.group(2) and int(m.group(2)) else ""),
            text,
        )

        def _date(m: re.Match) -> str:
            d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
            after_ngay = m.string[: m.start()].rstrip().casefold().endswith("ngày")
            if not (1 <= d <= 31 and 1 <= mo <= 12) or not (y or after_ngay):
                return m.group(0)
            out = ("" if after_ngay else "ngày ") + f"{vi_int(d)} tháng {_VI_MONTH.get(mo, vi_int(mo))}"
            return out + (f" năm {vi_int(int(y))}" if y else "")

        text = _VI_DATE.sub(_date, text)
        def _fraction(m: re.Match) -> str:
            top, bottom = int(m.group(1)), int(m.group(2))
            if not bottom:
                return m.group(0)
            # "90/60" (first value larger, 60 or more) is a blood pressure, not a fraction.
            return f"{vi_int(top)} {'trên' if top >= 60 and top > bottom else 'phần'} {vi_int(bottom)}"

        text = _VI_FRACTION.sub(_fraction, text)

    def _range(m: re.Match) -> str:
        low, high = m.group(1), m.group(2)
        if (len(low) > 1 and low[0] == "0") or (len(high) > 1 and high[0] == "0") or int(low) >= int(high):
            return m.group(0)
        if lang == "vi" and m.string[: m.start()].rstrip().casefold().endswith("ngày"):
            return m.group(0)  # "ngày 5-12" may be a date
        return f"{low} {'đến' if lang == 'vi' else 'to'} {high}"

    text = _RANGE.sub(_range, text)

    def _num(m: re.Match) -> str:
        words = _number_words(m.group("num"), lang)
        if m.group("ord") and lang == "en" and re.fullmatch(r"\d+", m.group("num")):
            words = en_ordinal(int(m.group("num")))
        if m.group("pct"):
            words += " phần trăm" if lang == "vi" else " percent"
        cur = m.group("cur")
        if cur:
            name = {"$": ("đô la", "dollars"), "€": ("euro", "euros"), "£": ("bảng", "pounds")}[cur]
            words += f" {name[0] if lang == 'vi' else name[1]}"
        return words

    return spell_dose_units(_NUMBER.sub(_num, text), lang)


# ---------------------------------------------------------------- voice-only readings
# ``voice_text`` is what a Vietnamese / English TTS voice is sent. It is never displayed,
# scored or compared by the safety gate: the served text keeps "95%", "140/90 mmHg", "IV".
# Generic rules only. zh / ko voices: ``src/pipeline/pairs/numbers.py::tts_text``.

# unit -> (singular, plural) in English, spoken syllables in Vietnamese.
_VOICE_UNITS: dict[str, dict[str, tuple[str, str]]] = {
    "en": {
        "mg": ("milligram", "milligrams"), "ml": ("milliliter", "milliliters"),
        "mcg": ("microgram", "micrograms"), "µg": ("microgram", "micrograms"), "μg": ("microgram", "micrograms"),
        "g": ("gram", "grams"), "kg": ("kilogram", "kilograms"), "l": ("liter", "liters"),
        "dl": ("deciliter", "deciliters"), "cm": ("centimeter", "centimeters"), "mm": ("millimeter", "millimeters"),
        "m": ("meter", "meters"), "km": ("kilometer", "kilometers"), "m2": ("square meter", "square meters"),
        "m²": ("square meter", "square meters"), "mmhg": ("millimeter of mercury", "millimeters of mercury"),
        "mmol": ("millimole", "millimoles"), "iu": ("international unit", "international units"),
        "bpm": ("beat per minute", "beats per minute"), "kcal": ("kilocalorie", "kilocalories"),
        "h": ("hour", "hours"), "hr": ("hour", "hours"), "hrs": ("hour", "hours"),
        "min": ("minute", "minutes"), "mins": ("minute", "minutes"), "sec": ("second", "seconds"),
    },
    "vi": {
        "mg": ("mi li gam",) * 2, "ml": ("mi li lít",) * 2, "mcg": ("mi cờ rô gam",) * 2,
        "µg": ("mi cờ rô gam",) * 2, "μg": ("mi cờ rô gam",) * 2, "g": ("gam",) * 2, "kg": ("ki lô gam",) * 2,
        "l": ("lít",) * 2, "dl": ("đề xi lít",) * 2, "cm": ("xen ti mét",) * 2, "mm": ("mi li mét",) * 2,
        "m": ("mét",) * 2, "km": ("ki lô mét",) * 2, "m2": ("mét vuông",) * 2, "m²": ("mét vuông",) * 2,
        "mmhg": ("mi li mét thủy ngân",) * 2, "mmol": ("mi li mol",) * 2, "iu": ("đơn vị",) * 2,
        "bpm": ("nhịp mỗi phút",) * 2, "kcal": ("ki lô ca lo",) * 2, "h": ("giờ",) * 2, "hr": ("giờ",) * 2,
        "hrs": ("giờ",) * 2, "min": ("phút",) * 2, "mins": ("phút",) * 2, "sec": ("giây",) * 2,
    },
}
# What may follow "/" in a rate ("mg/kg", "lần/phút", "tablets/day"), besides the units above.
_VOICE_PER_WORDS = {
    "en": {"minute": "minute", "hour": "hour", "day": "day", "week": "week", "month": "month", "dose": "dose"},
    "vi": {"phút": "phút", "giờ": "giờ", "ngày": "ngày", "tuần": "tuần", "tháng": "tháng", "lần": "lần",
           "liều": "liều"},
}
_VI_TIME_WORDS = {"phút", "giờ", "ngày", "tuần", "tháng", "giây"}
# Single letters (g, l, m, h) are units only right after a digit; longer ones also after a
# spelled-out number ("bảy mươi kg").
_UNIT_ALT = r"mmHg|mmol|mcg|µg|μg|kcal|bpm|mins|min|sec|hrs|hr|mg|ml|dl|kg|km|cm|mm|m2|m²|iu|g|l|m|h"
_VOICE_UNIT_AFTER_DIGIT = re.compile(
    rf"(?i)(?<![^\W_])(?P<num>\d+(?:[.,]\d+)?)(?P<sp>\s?)(?P<unit>(?:{_UNIT_ALT})(?:/[^\W\d_]+[2²]?)*)(?![^\W_])"
)
_VOICE_UNIT_AFTER_WORD = re.compile(
    r"(?<![^\W_])(?P<word>[^\W\d_]+)(?P<sp>\s+)"
    r"(?P<unit>(?:(?i:mmHg|mmol|mcg|µg|μg|kcal|bpm|mins|min|hrs|hr|sec|mg|ml|dl|kg|km|cm|mm|iu)|[glmhL])"
    r"(?:/[^\W\d_]+[2²]?)*)(?![^\W_])"
)
_VOICE_RATE = re.compile(r"(?<=[^\W\d_])/(?P<den>[^\W\d_]+[2²]?)(?![^\W_])")
_VOICE_PERCENT = re.compile(r"\s?%")
_VOICE_DEGREE = re.compile(r"\s?°\s?(?P<scale>[CF])?(?![^\W_])")
# "140/90" (first value larger, like a blood pressure) -> "140 over 90" / "140 trên 90".
_VOICE_PRESSURE = re.compile(r"(?<![\d/.,])(\d{2,3})\s?/\s?(\d{2,3})(?![\d/]|[.,]\d)")
# The same already spelled out: "<tens or hundreds>/<tens or hundreds>" with no further
# slash ("one hundred forty/ninety"), so fractions ("three/four") and dates stay.
_VOICE_BIG = {"vi": {"trăm", "mươi", "mười"}, "en": {"hundred"} | set(_EN_TENS[2:])}


def _number_run(words: set[str]) -> str:
    one = "(?:" + "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True)) + ")"
    return rf"{one}(?:[ -]{one})*"


_VOICE_SLASH_WORDS = {
    lang: re.compile(rf"(?i)(?<![/\w])(?P<a>{_number_run(words)})\s?/\s?(?P<b>{_number_run(words)})(?![\w]|\s?/)")
    for lang, words in (("vi", _VI_NUMBER_WORDS), ("en", _EN_NUMBER_WORDS))
}
# A phone number that still has its digits: groups separated by a short pause.
_VOICE_PHONE = _PHONE
_VOICE_CALL = {
    "en": re.compile(r"(?i)\b(call|dial|ring)(\s+(?:number\s+)?)(\d{3,4})\b"),
    "vi": re.compile(r"(?i)(?<![^\W_])(gọi|bấm)(\s+(?:số\s+|cấp cứu\s+|đến\s+|tới\s+)?)(\d{3,4})(?![^\W_])"),
}
_VI_SPELLED_UNITS = {
    "miligam": "mi li gam", "mililit": "mi li lít", "mililít": "mi li lít", "microgam": "mi cờ rô gam",
    "micrôgam": "mi cờ rô gam", "kilogam": "ki lô gam", "kilôgam": "ki lô gam", "milimét": "mi li mét",
    "milimet": "mi li mét", "centimet": "xen ti mét", "xentimét": "xen ti mét", "kilomet": "ki lô mét",
    "kilômét": "ki lô mét", "gram": "gam",
}
_VI_SPELLED_UNIT = re.compile(r"(?i)(?<![^\W_])(" + "|".join(sorted(_VI_SPELLED_UNITS, key=len, reverse=True)) + r")(?![^\W_])")
# English: titles that espeak takes for the end of a sentence, abbreviations it misreads
# ("IV" -> "Roman four", "COPD" -> "copd"), Roman numerals after "type" / "stage".
_EN_TITLES = {"Dr.": "Doctor", "Mr.": "Mister", "Mrs.": "Missus", "Ms.": "Miz", "Prof.": "Professor"}
_EN_TITLE = re.compile(r"(?<![^\W_])(Dr|Mr|Mrs|Ms|Prof)\.(?=\s+[A-Z])")
_EN_NUMBER_ABBR = re.compile(
    r"(?<![^\W_])No\.\s?(?=\d|(?i:" + "|".join(_EN_ONES[1:] + _EN_TENS[2:]) + r")\b)"
)
_EN_SPELL_OUT = {"IV": "I V", "COPD": "C O P D", "OBGYN": "O B G Y N", "ALT": "A L T", "APTT": "A P T T",
                 "SSRI": "S S R I"}
_EN_SPELL = re.compile(r"(?<![^\W_])(" + "|".join(_EN_SPELL_OUT) + r")(?![^\W_])")
_EN_ROMAN = {"I": "one", "II": "two", "III": "three", "IV": "four", "V": "five", "VI": "six"}
_EN_ROMAN_AFTER = re.compile(r"(?i)\b(stage|type|grade|class|phase|level)(\s+)(VI|IV|V|III|II|I)\b(?!\.)")
_EN_AM_PM = re.compile(r"(?<=[a-z] )([ap]) m\b")
_EN_HALF = re.compile(
    r"(?i)(?<![\w/])(?:1/2|one/two)(?=\s+(?P<next>a|an|the|of|tablets?|pills?|capsules?|doses?|cups?|teaspoons?)\b)"
)
# Vietnamese through espeak (the Piper fallback voice) reads "MRI" as one syllable: spell
# plain-ASCII capitals out. VieNeu's own front end already does this.
_VI_CAPS = re.compile(r"(?<![^\W_])[A-Z]{2,5}(?![^\W_])")


def _unit_words(expr: str, lang: str, plural: bool) -> str | None:
    """'mg/kg/phút' -> 'milligrams per kilogram per ...' / 'mi li gam trên ki lô gam mỗi phút'."""
    units, per = _VOICE_UNITS[lang], _VOICE_PER_WORDS[lang]
    head, *rest = expr.split("/")
    if head.casefold() not in units:
        return None
    out = [units[head.casefold()][1 if plural else 0]]
    for den in rest:
        key = den.casefold()
        word = units[key][0] if key in units else per.get(key)
        if word is None:
            return None
        out.append(("mỗi " if word in _VI_TIME_WORDS else "trên ") + word if lang == "vi" else "per " + word)
    return " ".join(out)


def _is_one(number: str) -> bool:
    return number.replace(",", ".") in ("1", "1.0")


def voice_text(text: str, lang: str, *, engine: str = "") -> str:
    """Rewrite ``text`` the way the ``lang`` ("vi" / "en") voice should say it.

    Units next to a number ("5 mg/kg", "70 kg", "38,5°C", "95%"), blood pressure ("140/90"),
    rates ("lần/phút"), phone numbers, a few abbreviations, then any digit that is left
    (``verbalize_numbers``). Text without these comes back unchanged. ``engine``: "piper"
    for the espeak-based voices, "vieneu" for VieNeu (which spells capitals itself).
    ``MEDIVOICE_VOICE_TEXT=0`` turns the whole step off."""
    if not text or lang not in ("vi", "en") or os.environ.get("MEDIVOICE_VOICE_TEXT", "1").strip() == "0":
        return text
    units, numbers = _VOICE_UNITS[lang], (_VI_NUMBER_WORDS if lang == "vi" else _EN_NUMBER_WORDS)

    if lang == "en":
        text = _EN_TITLE.sub(lambda m: _EN_TITLES[m.group(0)], text)
        text = _EN_NUMBER_ABBR.sub("number ", text)
        text = _EN_ROMAN_AFTER.sub(lambda m: m.group(1) + m.group(2) + _EN_ROMAN[m.group(3).upper()], text)
        text = _EN_SPELL.sub(lambda m: _EN_SPELL_OUT[m.group(1)], text)
        text = _EN_AM_PM.sub(lambda m: m.group(1).upper() + "M", text)
        text = _EN_HALF.sub(
            lambda m: "half" if m.group("next").casefold() in ("a", "an", "the", "of") else "half a", text
        )
    else:
        text = _VI_SPELLED_UNIT.sub(lambda m: _VI_SPELLED_UNITS[m.group(1).casefold()], text)

    def _after_digit(m: re.Match) -> str:
        head = m.group("unit").split("/")[0]
        if len(head) == 1 and head.isupper() and head != "L":
            return m.group(0)  # "5G", "4 M": not grams / meters
        words = _unit_words(m.group("unit"), lang, plural=not _is_one(m.group("num")))
        return f"{m.group('num')} {words}" if words else m.group(0)

    def _after_word(m: re.Match) -> str:
        if m.group("word").casefold() not in numbers:
            return m.group(0)
        words = _unit_words(m.group("unit"), lang, plural=m.group("word").casefold() not in ("one", "a"))
        return f"{m.group('word')} {words}" if words else m.group(0)

    def _rate(m: re.Match) -> str:
        key = m.group("den").casefold()
        word = units[key][0] if key in units and len(key) > 1 else _VOICE_PER_WORDS[lang].get(key)
        if word is None:
            return m.group(0)
        return (" mỗi " if word in _VI_TIME_WORDS else " trên ") + word if lang == "vi" else " per " + word

    def _pressure(m: re.Match) -> str:
        high, low = int(m.group(1)), int(m.group(2))
        if high <= low or high < 60:
            return m.group(0)
        return f"{m.group(1)} {'trên' if lang == 'vi' else 'over'} {m.group(2)}"

    def _slash(m: re.Match) -> str:
        big = _VOICE_BIG[lang]
        if not all(set(re.split(r"[ -]", m.group(g).casefold())) & big for g in ("a", "b")):
            return m.group(0)
        return f"{m.group('a')} {'trên' if lang == 'vi' else 'over'} {m.group('b')}"

    text = _VOICE_PHONE.sub(lambda m: ", ".join(_digits(g, lang) for g in re.split(r"[ .\-]", m.group(0)) if g), text)
    text = _VOICE_CALL[lang].sub(lambda m: m.group(1) + m.group(2) + _digits(m.group(3), lang), text)
    text = _VOICE_PRESSURE.sub(_pressure, text)
    text = _VOICE_UNIT_AFTER_DIGIT.sub(_after_digit, text)
    text = _VOICE_UNIT_AFTER_WORD.sub(_after_word, text)
    text = _VOICE_RATE.sub(_rate, text)
    text = _VOICE_DEGREE.sub(
        lambda m: {"vi": {"C": " độ xê", "F": " độ ép", None: " độ"},
                   "en": {"C": " degrees Celsius", "F": " degrees Fahrenheit", None: " degrees"}}[lang][m.group("scale")],
        text,
    )
    text = _VOICE_PERCENT.sub(" phần trăm" if lang == "vi" else " percent", text)
    text = _VOICE_SLASH_WORDS[lang].sub(_slash, text)
    if any(c.isdigit() for c in text):
        text = verbalize_numbers(text, lang)
        if lang == "vi":
            text = _VI_SPELLED_UNIT.sub(lambda m: _VI_SPELLED_UNITS[m.group(1).casefold()], text)
        else:
            text = _EN_AM_PM.sub(lambda m: m.group(1).upper() + "M", text)
    if lang == "vi" and engine == "piper":
        text = _VI_CAPS.sub(lambda m: " ".join(m.group(0)), text)
    return re.sub(r" {2,}", " ", text).strip()
