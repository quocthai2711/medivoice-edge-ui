"""Conservative text-level guards for safety-critical medical translation."""

from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Mapping


# A number may be glued to a unit or word ("250mg" = "250 mg", "165pts", "8FDG"),
# but not to more digits after letters ("2a3" is an identifier, not a number).
NUMBER_RE = re.compile(
    r"(?i)(?<!\w)\d+(?:[.,]\s*\d+)?"
    r"(?:(?!\w)|(?=[^\W\d_]+(?!\w)))"
)
COMPACT_IDENTIFIER_RE = re.compile(r"(?i)\b([a-z]+)(\d+)\b")
# "T 3" is the hormone T3, but "paired t 6.16" is a statistic followed by a decimal.
SPACED_IDENTIFIER_RE = re.compile(r"(?i)\b([BT])\s+(\d+)\b(?![.,]\d)")
HYPHENATED_IDENTIFIER_RE = re.compile(r"(?i)\b([a-z]{2,})-(\d+)\b")
QUANTITY_RE = re.compile(
    r"(?i)(?<!\w)(\d+(?:[.,]\s*\d+)?)"
    r"(?:[\s-]*|\s+(?:(?:\d+|double|extra|single)[-\s]strength|consecutive|additional|more|painkiller)\s+)"
    r"(mcg/kg/min|µg/kg/min|mg/kg/hour|mg/kg/giờ|mg/kg/h|units/kg/hour|units/kg/h|đơn vị/kg/giờ|đơn vị/kg/h|"
    r"mmol/l|mg/kg|mcg/kg|µg/kg|ml/hour|ml/giờ|ml/h|l/min|"
    r"milligrams?|micrograms?|grams?|kilograms?|milliliters?|millilitres?|liters?|"
    # Spelled-out Vietnamese units (number_verbalizer writes "năm trăm miligam").
    r"mi\s?li\s?gam|miligram|micr[ôo]\s?gam|mi\s?li\s?l[ií]t|ki\s?l[ôo]\s?gam|gam|"
    r"mg|mcg|µg|g|kg|ml|l|mmhg|bpm|iu|ui|units?|đơn vị|%|°c|độ c|"
    r"tablets?|pills?|viên(?!\s+pin\b)|hours?|hrs?|giờ|tiếng|days?|ngày)(?!\w)"
)
VI_NEGATION_RE = re.compile(r"(?i)\b(?:không được|không thể|không có|không phải|không|chưa|chẳng|đừng)\b")
EN_NEGATION_RE = re.compile(
    r"(?i)\b(?:does not|do not|did not|is not|are not|was not|were not|"
    r"doesn't|don't|didn't|isn't|aren't|wasn't|weren't|"
    r"cannot|can't|could not|couldn't|should not|shouldn't|would not|wouldn't|"
    r"will not|won't|must not|mustn't|need not|needn't|"
    r"has not|hasn't|have not|haven't|had not|hadn't|"
    r"neither|nor|none|nobody|nothing|nowhere|"
    r"no|not|never|without)\b"
)
EN_TOKENIZED_NEGATION_RE = re.compile(
    r"(?i)\b(?:does|do|did|is|are|was|were|could|should|would|must|need|"
    r"has|have|had|ca|wo|sha)\s+n['’]t\b"
)
VI_IMPLICIT_NEGATION_RE = re.compile(
    r"(?i)\b(?:bất\s*(?:thường|động|tỉnh|lực|hoạt|ổn|khả|tương thích|toàn)|"
    r"vô\s*(?:niệu|khuẩn|căn|hiệu|cảm|thức)|"
    r"âm tính)\b"
)
EN_IMPLICIT_NEGATION_RE = re.compile(
    r"(?i)\b(?:unequal|uneven|absent|absence|negative|impossible|unable|lack|lacking|"
    r"unavailable|irreversible|irreversibly|inoperable|incurable|intractable|intolerant|"
    r"unresponsive|unremarkable|unstable|undetectable|uncontrolled|unconscious|"
    r"noninvasive|non-invasive|nonresponsive|non-responsive|asymptomatic|afebrile|"
    # Rendered with không/chưa/bất in Vietnamese ("không rõ", "bất thường", ...).
    r"abnormal|abnormally|abnormality|abnormalities|irregular|irregularly|atypical|"
    r"unknown|unclear|uncertain|unexplained|incomplete|incompletely|unnecessary|"
    r"unnecessarily|insensitive|nonadherence|noncompliance)\b"
    # "non-small cell", "non-contrast", "non-adherence" -> "không ..."
    r"|\bnon-(?=[a-z])"
)
# Negative-affix words that Vietnamese renders either with a negation ("unlike" ->
# "không giống", "inability" -> "không thể") or without one ("khác với", "bất lực").
# Each may add at most one Vietnamese negation; they never excuse a dropped "not".
EN_SOFT_NEGATION_RE = re.compile(
    r"(?i)\b(?:unlike|unusual|unusually|unaware|inability|maladaptive|unweaned|"
    r"incorrect|incorrectly|unreasonable|unreasonably|inappropriate|inappropriately|"
    r"inadequate|inadequately|insufficient|insufficiently|inactive|ineffective|"
    r"inconsistent|invalid|unsuccessful|unsuccessfully|unsafe|unhealthy|untreated|"
    r"unvaccinated|unchanged|uncommon|unrelated|unaffected|unsatisfactory|unfavou?rable|"
    r"undiagnosed|unexpected|unexpectedly|uncomplicated|unsuitable|unhygienic|unwanted|"
    r"unintended|unplanned|unsupervised|unnecess?ary|unnescessary|"
    r"fail(?:s|ed|ing)?\s+to|failure\s+to|rather\s+than|instead\s+of)\b"
    r"|\bnon(?!e\b|etheless\b|sense\b)(?=[a-z]{4,}\b)"
    r"|\b[a-z]+-free\b"
)
# Words that look negative but are not ("gram-negative bacteria", "Hospital No. 2",
# "không khí" = air, "chẳng hạn" = for example). Spans inside these are not counted.
EN_NON_NEGATION_CONTEXT_RE = re.compile(
    r"(?i)\bgram[\s-]+negative\b|\bnegative[\s-]+gram\b|\bno\.(?=\s*\d)|"
    r"\bno\s+(?:problem|worries)\b(?!\s+\w+ing\b)|"
    r"\bnegative\s+(?:impacts?|effects?|emotions?|thoughts?|feelings?|attitudes?|aspects?|"
    r"consequences?|predictive|correlations?|associations?|relationships?|experiences?)\b"
)
VI_NON_NEGATION_CONTEXT_RE = re.compile(
    r"(?i)\bkhông\s+(?:khí|gian|quân)\b|\bchẳng\s+hạn\b|"
    # "Không sao (đâu)" = "it's fine / no problem": reassurance, not a negated predicate.
    r"\b(?:không|chẳng)\s+sao\b(?!\s+(?:chép|lưu|kê))"
)
# Mandarin / Korean (VI<->ZH, VI<->KO pairs). CJK has no word boundaries, so these match
# morphemes; idioms that only look negative are excluded by the *_NON_NEGATION_CONTEXT_RE.
ZH_NEGATION_RE = re.compile(r"不|没有?|未|别|勿|禁止|无法|无")
ZH_NON_NEGATION_CONTEXT_RE = re.compile(
    r"(\w)不\1|(\w)没\2|对不起|不客气|不好意思|差不多|不错|不过|不但|不仅|不久|不少|不一定|"
    r"没关系|未来|别人|别的|特别|区别|分别|告别|无论|并无|有没有|要不要|是不是"
)
KO_NEGATION_RE = re.compile(
    r"(?<![가-힣])안(?=\s)|(?<![가-힣])못(?=\s)|않|없|마세요|마십시오|말고|말아|아니|금지"
)
KO_NON_NEGATION_CONTEXT_RE = re.compile(r"아니면|없이도|못지않")
_CJK_LANGS = ("zh", "ko")
_CJK_CHAR = r"[㐀-䶿一-鿿豈-﫿가-힯㄰-㆏]"
# Simplified Chinese numerals ("两片", "三十五"); a lone 一 is usually "a/one" in a word
# (一下, 一起, 统一), so it only counts inside a longer numeral.
_ZH_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10_000}
_ZH_NUMERAL_RE = re.compile(r"[零〇一二两三四五六七八九十百千万]+")
# Medication timing relative to meals/sleep. Swapping "sau khi ăn" for "before meals"
# keeps every number, unit and negation intact, so it needs its own check.
_EN_MEAL = r"(?:(?:a|the|each|every|your|his|her|their|any)\s+)?(?:meals?|eating|food|breakfast|lunch|dinner|supper)"
TIMING_PATTERNS = {
    "vi": {
        "before_meal": re.compile(r"(?i)\btrước\s+(?:khi\s+)?(?:ăn|bữa)\b"),
        "after_meal": re.compile(r"(?i)\bsau\s+(?:khi\s+)?(?:ăn|bữa)\b"),
        "bedtime": re.compile(r"(?i)\btrước\s+khi\s+(?:đi\s+)?ngủ\b|\blúc\s+đi\s+ngủ\b"),
    },
    "en": {
        "before_meal": re.compile(
            rf"(?i)\b(?:before|prior\s+to)\s+{_EN_MEAL}\b|\bpre-?prandial\b|\bpre-meal\b"
        ),
        "after_meal": re.compile(
            rf"(?i)\b(?:after|following)\s+{_EN_MEAL}\b|\bpost-?\s?prandial\b|\bpost-meal\b"
        ),
        "bedtime": re.compile(
            r"(?i)\bbefore\s+(?:going\s+to\s+)?(?:bed|sleep|sleeping|bedtime)\b|\bat\s+bedtime\b"
        ),
    },
}
VI_CARDINAL_VALUES = {
    "không": 0,
    "một": 1,
    "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "năm": 5,
    "lăm": 5,
    "nhăm": 5,
    "sáu": 6,
    "bảy": 7,
    "tám": 8,
    "chín": 9,
}
VI_NUMBER_MARKERS = {"mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "linh", "lẻ"}
EN_CARDINAL_VALUES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
EN_NUMBER_MARKERS = {"hundred", "thousand", "million", "billion", "and"}
EN_NUMBER_ALIASES = {
    "once": 1,
    "twice": 2,
    "thrice": 3,
    "single": 1,
    "double": 2,
    "triple": 3,
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

UNIT_ALIASES = {
    "ui": "iu",  # French/Vietnamese order of "IU"
    "µg": "mcg",
    "µg/kg": "mcg/kg",
    "µg/kg/min": "mcg/kg/min",
    "units": "unit",
    "đơn vị": "unit",
    "units/kg/hour": "unit/kg/h",
    "đơn vị/kg/giờ": "unit/kg/h",
    "units/kg/h": "unit/kg/h",
    "đơn vị/kg/h": "unit/kg/h",
    "ml/hour": "ml/h",
    "ml/giờ": "ml/h",
    "mg/kg/hour": "mg/kg/h",
    "mg/kg/giờ": "mg/kg/h",
    "milligram": "mg",
    "millilitre": "ml",
    "millilitres": "ml",
    "miligam": "mg",
    "mi li gam": "mg",
    "miligram": "mg",
    "microgam": "mcg",
    "micrôgam": "mcg",
    "mililit": "ml",
    "mililít": "ml",
    "mi li lít": "ml",
    "mi li lit": "ml",
    "kilôgam": "kg",
    "ki lô gam": "kg",
    "gam": "g",
    "milligrams": "mg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "gram": "g",
    "grams": "g",
    "kilogram": "kg",
    "kilograms": "kg",
    "milliliter": "ml",
    "milliliters": "ml",
    "liter": "l",
    "liters": "l",
    "hour": "h",
    "hours": "h",
    "hr": "h",
    "hrs": "h",
    "giờ": "h",
    "tiếng": "h",
    "day": "day",
    "days": "day",
    "ngày": "day",
    "tablet": "tablet",
    "tablets": "tablet",
    "pill": "tablet",
    "pills": "tablet",
    "viên": "tablet",
}


def _canonical_number(value: str, language: str | None = None) -> str:
    compact = unicodedata.normalize("NFKC", value).replace(" ", "")
    normalized = compact.replace(",", ".")
    # Thousands groups never start with 0: "0.013" is a p-value, not 13.
    # English groups with commas ("17,200"), Vietnamese with dots ("17.200").
    grouped = r"[1-9]\d{0,2}(?:\.\d{3})+"
    if (language == "en" and re.fullmatch(grouped, normalized)) or (
        language == "vi" and re.fullmatch(grouped, compact)
    ):
        return str(int(normalized.replace(".", "")))
    if re.fullmatch(r"\d+", normalized):
        return str(int(normalized))
    return normalized


def _normalized_identifiers(text: str) -> str:
    """Collapse medical identifiers such as T 3, T3, B12, and COVID-19."""
    value = HYPHENATED_IDENTIFIER_RE.sub(lambda match: f"{match.group(1)}{match.group(2)}", text or "")
    value = SPACED_IDENTIFIER_RE.sub(lambda match: f"{match.group(1)}{match.group(2)}", value)
    return value


def extract_identifiers(text: str) -> list[str]:
    normalized = _normalized_identifiers(text)
    identifiers: list[str] = []
    for prefix, digits in COMPACT_IDENTIFIER_RE.findall(normalized):
        prefix_lower = prefix.casefold()
        if prefix_lower in ("thg", "th") and 1 <= int(digits) <= 12:
            continue
        identifiers.append(f"{prefix_lower}{digits}")
    return identifiers


def extract_numbers(text: str, language: str | None = None) -> list[str]:
    normalized = _normalized_identifiers(text)
    if language in _CJK_LANGS:
        # "每天2次" / "2번": digits sit directly next to CJK characters (no \b there).
        normalized = re.sub(rf"(?<=\d)(?={_CJK_CHAR})|(?<={_CJK_CHAR})(?=\d)", " ", normalized)
    normalized = re.sub(r"(?<!\d)(\d{1,2}):00(?!\d)", r"\1", normalized)
    if language in (None, "en"):
        normalized = re.sub(r"(?i)\b(\d+)(?:st|nd|rd|th),\s*(?=\d{4}\b)", r"\1 ; ", normalized)
        normalized = re.sub(r"(?i)\b(\d+)(?:st|nd|rd|th)\b", r"\1", normalized)
    return [_canonical_number(value, language) for value in NUMBER_RE.findall(normalized)]


def _parse_vietnamese_cardinal(words: list[str]) -> int | None:
    total = 0
    current = 0
    pending: int | None = None
    saw_value = False
    scale_values = {"nghìn": 1_000, "ngàn": 1_000, "triệu": 1_000_000, "tỷ": 1_000_000_000}
    for word in words:
        if word in VI_CARDINAL_VALUES:
            if pending is not None:
                return None
            pending = VI_CARDINAL_VALUES[word]
            saw_value = True
        elif word == "mười":
            if pending is not None:
                return None
            current += 10
            saw_value = True
        elif word == "mươi":
            if pending is None:
                return None
            current += pending * 10
            pending = None
        elif word == "trăm":
            current += (1 if pending is None else pending) * 100
            pending = None
            saw_value = True
        elif word in {"linh", "lẻ"}:
            if not saw_value:
                return None
        elif word in scale_values:
            group = current + (0 if pending is None else pending)
            if group == 0:
                return None
            total += group * scale_values[word]
            current = 0
            pending = None
        else:
            return None
    return total + current + (0 if pending is None else pending) if saw_value else None


def _parse_english_cardinal(words: list[str]) -> int | None:
    total = 0
    current = 0
    saw_value = False
    for word in words:
        if word in EN_CARDINAL_VALUES:
            current += EN_CARDINAL_VALUES[word]
            saw_value = True
        elif word == "hundred":
            current = max(1, current) * 100
            saw_value = True
        elif word in {"thousand", "million", "billion"}:
            scale = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}[word]
            total += max(1, current) * scale
            current = 0
            saw_value = True
        elif word == "and":
            if not saw_value:
                return None
        else:
            return None
    return total + current if saw_value else None


_EN_SCALE_VALUES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
# Spoken years: "nineteen eighty" = 1980, "twenty twenty four" = 2024. Only these century
# heads, so "fifteen twenty minutes" stays a range (15, 20), not 1520.
_EN_YEAR_HEADS = {19, 20}


def _segment_english_run(words: list[str]) -> list[tuple[int, int, int]]:
    """Numbers in a run of English number words, as (value, first, last + 1) word indexes.

    The run is split where English grammar starts a new number: "one thousand nine hundred
    and ninety and two thousand" is 1990 and 2000 (not 993000), "two three" is 2 and 3.
    "and" only joins after "hundred"/"thousand"/... ("a hundred and twenty" = 120).
    """
    segs: list[tuple[int, int, int, bool]] = []  # value, i0, i1, plain two-digit group
    i, n = 0, len(words)
    while i < n:
        if words[i] not in EN_CARDINAL_VALUES and words[i] not in _EN_SCALE_VALUES and words[i] != "hundred":
            i += 1
            continue
        total, cur, last, j, plain = 0, 0, None, i, True
        while j < n:
            w = words[j]
            if w == "and":
                nxt = words[j + 1] if j + 1 < n else ""
                if last in ("hundred", "scale") and EN_CARDINAL_VALUES.get(nxt, 100) < 100:
                    last, j = "and", j + 1
                    continue
                break
            if w in EN_CARDINAL_VALUES:
                v = EN_CARDINAL_VALUES[w]
                if last in (None, "hundred", "scale", "and"):
                    cur += v
                    last = "tens" if v >= 20 else ("ones" if v < 10 else "teen")
                elif last == "tens" and 0 < v < 10:
                    cur += v
                    last = "done"  # "twenty one": nothing below 100 may follow
                else:
                    break
            elif w == "hundred":
                if last not in (None, "ones", "teen", "tens", "done"):
                    break
                cur = (cur - cur % 100) + max(1, cur % 100) * 100
                last, plain = "hundred", False
            elif w in _EN_SCALE_VALUES:
                if last in ("scale", "and"):
                    break
                total += max(1, cur) * _EN_SCALE_VALUES[w]
                cur, last, plain = 0, "scale", False
            else:
                break
            j += 1
        if j == i:
            i += 1
            continue
        value = total + cur
        segs.append((value, i, j, plain and 10 <= value <= 99))
        i = j
    out: list[tuple[int, int, int]] = []
    k = 0
    while k < len(segs):
        v, a, b, plain = segs[k]
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        if plain and v in _EN_YEAR_HEADS and nxt and nxt[1] == b and nxt[3]:
            out.append((v * 100 + nxt[0], a, nxt[2]))
            k += 2
            continue
        out.append((v, a, b))
        k += 1
    return out


def _parse_chinese_numeral(chars: str) -> int | None:
    total, section, digit = 0, 0, None
    for ch in chars:
        if ch in _ZH_DIGITS:
            if digit is not None and ch not in "零〇":
                return None  # "三五" (three or five) is a range, not a number
            digit = _ZH_DIGITS[ch] if ch not in "零〇" else digit
        elif ch == "万":
            section += digit or 0
            total += max(section, 1) * 10_000
            section, digit = 0, None
        else:
            section += (1 if digit is None else digit) * _ZH_UNITS[ch]
            digit = None
    return total + section + (digit or 0)


def _zh_number_word_spans(text: str) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for match in _ZH_NUMERAL_RE.finditer(text or ""):
        chars = match.group(0)
        if chars in ("一", "万", "千万", "万一"):  # "a", "ten thousand", "by all means", "in case"
            continue
        value = _parse_chinese_numeral(chars)
        if value is not None:
            spans.append((str(value), match.start(), match.end()))
    return spans


def _number_word_spans(text: str, language: str) -> list[tuple[str, int, int]]:
    if language == "zh":
        return _zh_number_word_spans(text)
    if language == "ko":
        # Korean has two numeral systems whose syllables are also common morphemes
        # (이 = 2 / "this", 사 = 4 / "buy"); the organizers' references keep digits, so
        # only digits are compared.
        return []
    tokens = list(re.finditer(r"\b\w+\b", (text or "").casefold(), flags=re.UNICODE))
    if language == "vi":
        core = set(VI_CARDINAL_VALUES) | VI_NUMBER_MARKERS
        aliases: dict[str, int] = {}
        parser = _parse_vietnamese_cardinal
    elif language == "en":
        core = set(EN_CARDINAL_VALUES) | EN_NUMBER_MARKERS
        aliases = EN_NUMBER_ALIASES
        parser = _parse_english_cardinal
    else:
        raise ValueError(f"Unsupported language for number-word check: {language}")

    spans: list[tuple[str, int, int]] = []
    index = 0
    while index < len(tokens):
        word = tokens[index].group(0)
        if (
            language == "en"
            and word == "may"
            and text[tokens[index].start()] == "M"
            and (
                re.match(r"\s+\d", text[tokens[index].end():])
                or re.search(r"\d\s+$", text[: tokens[index].start()])
            )
        ):
            # The month ("May 2022", "5 May"), not the modal verb.
            spans.append(("5", tokens[index].start(), tokens[index].end()))
            index += 1
            continue
        if word in aliases:
            spans.append((str(aliases[word]), tokens[index].start(), tokens[index].end()))
            index += 1
            continue
        if word not in core or word in {"and", "linh", "lẻ"}:
            index += 1
            continue
        if language == "vi" and index > 0 and tokens[index - 1].group(0) == "thứ":
            index += 1
            continue
        if language == "vi" and word == "trăm" and index > 0 and tokens[index - 1].group(0) == "phần":
            index += 1  # "phần trăm" = percent, not 100
            continue
        end = index + 1
        while end < len(tokens):
            gap = text[tokens[end - 1].end() : tokens[end].start()]
            if not re.fullmatch(r"[\s-]*", gap) or tokens[end].group(0) not in core:
                break
            end += 1
        words = [match.group(0) for match in tokens[index:end]]
        while words and words[-1] in {"and", "linh", "lẻ"}:
            words.pop()
            end -= 1
        if language == "en" and os.environ.get("MEDIVOICE_EN_NUMBER_SEGMENTS", "1").strip() != "0":
            for value, first, last in _segment_english_run(words):
                spans.append((str(value), tokens[index + first].start(), tokens[index + last - 1].end()))
            index = max(end, index + 1)
            continue
        value = parser(words)
        if value is not None:
            spans.append((str(value), tokens[index].start(), tokens[end - 1].end()))
            index = end
        else:
            index += 1
    return spans


def number_word_counts(text: str, language: str) -> Counter[str]:
    return Counter(value for value, _, _ in _number_word_spans(text, language))


def spoken_number_counts(text: str, language: str) -> Counter[str]:
    """Every number >= 10, written in digits or in words ("900", "nine hundred", "chín trăm").

    Small numbers are left out: "one"/"một"/"a" are also articles and pronouns. Catches number
    errors a digit-only check cannot see, e.g. 1980 -> 1880, 900 -> 9000, or two years merged."""
    if os.environ.get("MEDIVOICE_SPOKEN_NUMBER_CHECK", "1").strip() == "0":
        return Counter()
    counts: Counter[str] = Counter()
    for value in extract_numbers(text, language):
        try:
            number = float(str(value).replace(",", ""))
        except ValueError:
            continue
        if number >= 10:
            counts[str(int(number)) if number.is_integer() else str(value)] += 1
    for value, _, _ in _number_word_spans(text, language):
        if value.isdigit() and int(value) >= 10:
            counts[value] += 1
    return counts


def reconciled_number_counts(source: str, target: str, source_lang: str, target_lang: str) -> tuple[Counter[str], Counter[str]]:
    """Accept digit↔word rendering only when it explains an actual missing digit."""
    source_counts = Counter(extract_numbers(source, source_lang))
    target_counts = Counter(extract_numbers(target, target_lang))
    source_words = number_word_counts(source, source_lang)
    target_words = number_word_counts(target, target_lang)
    for value in set(source_counts) | set(target_counts):
        if source_counts[value] > target_counts[value]:
            target_counts[value] += min(source_counts[value] - target_counts[value], target_words[value])
        elif target_counts[value] > source_counts[value]:
            source_counts[value] += min(target_counts[value] - source_counts[value], source_words[value])
    return source_counts, target_counts


def _canonical_unit(value: str) -> str:
    folded = value.casefold().strip().replace(" ", " ")
    return UNIT_ALIASES.get(folded, folded.replace("µg", "mcg"))


def _quantity_scan_text(text: str) -> str:
    normalized = re.sub(r"\s*/\s*", "/", text or "")
    normalized = re.sub(r"(?i)\s+per\s+", "/", normalized)
    normalized = re.sub(
        r"(?i)\bmột\s+ngày\s+tốt\s+đẹp\b",
        "greeting_day",
        normalized,
    )
    normalized = re.sub(
        r"(?i)\blần\s+một\s+ngày\b",
        "lần / ngày",
        normalized,
    )
    normalized = re.sub(
        r"(?i)(?<!half\s)(?<!once\s)(?<!twice\s)(?<!thrice\s)(?<!times\s)\b(?:a|an)\s+(?=(?:(?:painkiller\s+)?tablets?|pills?|hours?|hrs?|days?)\b)",
        "1 ",
        normalized,
    )
    replacements = _number_word_spans(normalized, "en") + _number_word_spans(normalized, "vi")
    for value, start, end in sorted(replacements, key=lambda item: item[1], reverse=True):
        normalized = normalized[:start] + value + normalized[end:]
    # Distinguish Vietnamese clock-time expressions ("lúc 8 giờ", "9 giờ tối", "trước 3 giờ")
    # from duration hours ("mỗi 6 giờ", "trong 6 giờ", "12 đến 48 giờ") while keeping
    # numbers intact. A clock reads at most 24.
    normalized = re.sub(
        r"(?i)(?<!đợi\s)(?<!chờ\s)\b(lúc|trước|đến|từ|khoảng)\s+((?:[01]?\d|2[0-4])(?:[.,]\d+)?)\s+giờ\b",
        r"\1 \2 oclock",
        normalized,
    )
    normalized = re.sub(
        r"(?i)\b(\d+(?:[.,]\d+)?)\s+giờ(?=\s+(?:sáng|trưa|chiều|tối|đêm|rưỡi|kém|là\s+vừa)\b)",
        r"\1 oclock",
        normalized,
    )
    return normalized


def _quantity_spans(text: str) -> tuple[str, list[tuple[tuple[str, str], int, int]]]:
    normalized = _quantity_scan_text(text)
    return normalized, [
        (
            (_canonical_number(match.group(1)), _canonical_unit(match.group(2))),
            match.start(),
            match.end(),
        )
        for match in QUANTITY_RE.finditer(normalized)
    ]


def extract_quantities(text: str) -> list[tuple[str, str]]:
    """Return number-unit pairs so swapped dosages cannot pass as equal multisets."""
    _, spans = _quantity_spans(text)
    return [quantity for quantity, _, _ in spans]


def extract_units(text: str) -> list[str]:
    return [unit for _, unit in extract_quantities(text)]


def has_negation(text: str, language: str) -> bool:
    return negation_count(text, language) > 0


def _is_vietnamese_final_question_particle(text: str, match: re.Match[str]) -> bool:
    """Distinguish final polar-question ``không``/``chưa`` from predicate negation."""
    token = match.group(0).casefold()
    if token not in ("không", "chưa"):
        return False
    clause_prefix = re.split(r"[.;!?]+", text[: match.start()])[-1]
    if token == "không" and re.search(r"(?i)\blúc\s+có\s+lúc\s*$", clause_prefix):
        return True
    if re.search(r"(?i)\b(?:tại\s+sao|vì\s+sao|sao)\s*$", clause_prefix):
        return False
    suffix = text[match.end() :]
    if re.search(r"\w", suffix, flags=re.UNICODE):
        if not re.match(r"^\s*\?", suffix) and not (
            token == "chưa" and re.match(r"^\s*,[^.!;?]*\?", suffix)
        ):
            return False
    return bool(re.search(r"\w", clause_prefix, flags=re.UNICODE))


def negation_count(text: str, language: str) -> int:
    """Count explicit and implicit negations so one dropped clause cannot hide another."""
    return len(_negation_spans(text, language))


def _soft_negation_spans(text: str, language: str) -> list[tuple[int, int]]:
    if language != "en":
        return []
    value = (text or "").translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'"}))
    strict = _negation_spans(value, language)
    spans = {
        (match.start(), match.end())
        for match in EN_SOFT_NEGATION_RE.finditer(value)
        if not any(start < match.end() and match.start() < end for start, end in strict)
    }
    return _drop_non_negation_spans(spans, value, EN_NON_NEGATION_CONTEXT_RE)


def _negation_counts_agree(
    source_strict: int,
    source_soft: int,
    target_strict: int,
    target_soft: int,
) -> bool:
    """Soft (negative-affix) words on one side may each account for one extra negation
    on the other side; strict negations must always be matched one for one."""
    if source_soft and target_soft:
        return source_strict == target_strict and source_soft == target_soft
    if source_soft:
        return source_strict <= target_strict <= source_strict + source_soft
    if target_soft:
        return target_strict <= source_strict <= target_strict + target_soft
    return source_strict == target_strict


def extract_timing_relations(text: str, language: str) -> Counter[str]:
    """Count medication-timing relations (before/after meals, bedtime) in text."""
    patterns = TIMING_PATTERNS.get(language, {})
    return Counter(
        {
            relation: len(pattern.findall(text or ""))
            for relation, pattern in patterns.items()
            if pattern.search(text or "")
        }
    )


def _phrase_spans(text: str, phrase: str) -> list[tuple[int, int]]:
    words = [word for word in re.split(r"\s+", phrase.strip()) if word]
    if not words:
        return []
    pattern = re.compile(
        r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)",
        flags=re.IGNORECASE,
    )
    return [(match.start(), match.end()) for match in pattern.finditer(text)]


def _terminology_anchors(
    text: str,
    terminology: Mapping[str, str | Sequence[str]],
    *,
    source_side: bool,
) -> list[tuple[str, int, int]]:
    anchors: list[tuple[str, int, int]] = []
    for term, expected in terminology.items():
        alternatives = [expected] if isinstance(expected, str) else list(expected)
        phrases = [term] if source_side else alternatives
        key = term.casefold()
        for phrase in phrases:
            if not isinstance(phrase, str):
                continue
            anchors.extend(
                (key, start, end) for start, end in _phrase_spans(text, phrase)
            )
    return anchors


def _span_distance(start: int, end: int, anchor_start: int, anchor_end: int) -> int:
    if end <= anchor_start:
        return anchor_start - end
    if anchor_end <= start:
        return start - anchor_end
    return 0


def _quantity_bindings(
    spans: list[tuple[tuple[str, str], int, int]],
    anchors: list[tuple[str, int, int]],
) -> tuple[dict[str, Counter[tuple[str, str]]], bool]:
    bindings: defaultdict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    ambiguous = False
    for quantity, start, end in spans:
        if not anchors:
            break
        distances = [
            (_span_distance(start, end, anchor_start, anchor_end), key)
            for key, anchor_start, anchor_end in anchors
        ]
        minimum = min(distance for distance, _ in distances)
        nearest = [
            (key, anchor_start, anchor_end)
            for (distance, key), (_, anchor_start, anchor_end) in zip(distances, anchors)
            if distance == minimum
        ]
        nearest_keys = {key for key, _, _ in nearest}
        if len(nearest_keys) != 1:
            # Synonym entries (e.g. "mang thai" / "có thai" -> "pregnant") anchor the very
            # same words; that is one piece of evidence, not an ambiguity.
            if len({(start, end) for _, start, end in nearest}) != 1:
                ambiguous = True
                continue
        for key in nearest_keys:
            bindings[key][quantity] += 1
    return dict(bindings), ambiguous


def _negation_spans(
    text: str, language: str, explicit_only: bool = False
) -> list[tuple[int, int]]:
    # Tokenizers and generated text commonly emit typographic apostrophes in
    # contractions (``don’t``/``canʼt``).  They are one code point just like the
    # ASCII apostrophe, so normalizing them preserves offsets used by binding.
    value = (text or "").translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'"}))
    if language == "vi":
        explicit_spans = {
            (match.start(), match.end())
            for match in VI_NEGATION_RE.finditer(value)
            if not _is_vietnamese_final_question_particle(value, match)
        }
        implicit_spans = (
            set()
            if explicit_only
            else {
                (match.start(), match.end())
                for match in VI_IMPLICIT_NEGATION_RE.finditer(value)
            }
        )
        return _drop_non_negation_spans(
            explicit_spans | implicit_spans, value, VI_NON_NEGATION_CONTEXT_RE
        )
    elif language in _CJK_LANGS:
        pattern, context = (
            (ZH_NEGATION_RE, ZH_NON_NEGATION_CONTEXT_RE)
            if language == "zh"
            else (KO_NEGATION_RE, KO_NON_NEGATION_CONTEXT_RE)
        )
        spans = {(match.start(), match.end()) for match in pattern.finditer(value)}
        return _drop_non_negation_spans(spans, value, context)
    elif language == "en":
        patterns = (EN_NEGATION_RE, EN_TOKENIZED_NEGATION_RE)
        if not explicit_only:
            patterns += (EN_IMPLICIT_NEGATION_RE,)
    else:
        raise ValueError(f"Unsupported language for negation check: {language}")
    spans = {
        (match.start(), match.end())
        for pattern in patterns
        for match in pattern.finditer(value)
    }
    return _drop_non_negation_spans(spans, value, EN_NON_NEGATION_CONTEXT_RE)


def _drop_non_negation_spans(
    spans: set[tuple[int, int]], text: str, context_re: re.Pattern[str]
) -> list[tuple[int, int]]:
    """Remove spans inside non-negating idioms and count each start position once."""
    excluded = [(match.start(), match.end()) for match in context_re.finditer(text)]
    longest_by_start: dict[int, int] = {}
    for start, end in spans:
        if any(ex_start <= start and end <= ex_end for ex_start, ex_end in excluded):
            continue
        longest_by_start[start] = max(end, longest_by_start.get(start, end))
    return sorted(longest_by_start.items())


def _clause_spans(text: str) -> list[tuple[int, int]]:
    """Return strong scope boundaries without splitting ordinary drug lists or decimal numbers."""
    boundaries = re.compile(
        r"(?:(?<!\d)\.(?!\d)|[;!?])+|\b(?:but|nhưng)\b",
        flags=re.IGNORECASE,
    )
    spans: list[tuple[int, int]] = []
    start = 0
    for match in boundaries.finditer(text):
        if start < match.start():
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def _negation_bindings(
    text: str,
    language: str,
    anchors: list[tuple[str, int, int]],
    soft: bool = False,
) -> Counter[str]:
    clauses = _clause_spans(text)
    negations = (_soft_negation_spans if soft else _negation_spans)(text, language)
    clause_negations = [
        sum(start <= negation_start < end for negation_start, _ in negations)
        for start, end in clauses
    ]
    clauses_by_term: defaultdict[str, set[int]] = defaultdict(set)
    for key, anchor_start, _ in anchors:
        for index, (start, end) in enumerate(clauses):
            if start <= anchor_start < end:
                clauses_by_term[key].add(index)
                break
    return Counter(
        {
            key: sum(clause_negations[index] for index in indices)
            for key, indices in clauses_by_term.items()
        }
    )


def _terminology_binding_issues(
    source: str,
    target: str,
    source_lang: str,
    target_lang: str,
    terminology: Mapping[str, str | Sequence[str]],
) -> list[str]:
    source_quantity_text, source_quantity_spans = _quantity_spans(source)
    target_quantity_text, target_quantity_spans = _quantity_spans(target)
    source_quantity_anchors = _terminology_anchors(
        source_quantity_text, terminology, source_side=True
    )
    target_quantity_anchors = _terminology_anchors(
        target_quantity_text, terminology, source_side=False
    )
    source_quantities, source_ambiguous = _quantity_bindings(
        source_quantity_spans, source_quantity_anchors
    )
    target_quantities, target_ambiguous = _quantity_bindings(
        target_quantity_spans, target_quantity_anchors
    )

    issues: list[str] = []
    if source_ambiguous or target_ambiguous:
        issues.append("quantity_binding_ambiguous")
    quantity_keys = {key for key, _, _ in source_quantity_anchors} & {
        key for key, _, _ in target_quantity_anchors
    }
    for key in sorted(quantity_keys):
        source_values = source_quantities.get(key, Counter())
        target_values = target_quantities.get(key, Counter())
        if source_values != target_values:
            issues.append(
                f"quantity_binding_mismatch:{key}:"
                f"{list(source_values.elements())}->{list(target_values.elements())}"
            )

    source_anchors = _terminology_anchors(source, terminology, source_side=True)
    target_anchors = _terminology_anchors(target, terminology, source_side=False)
    source_negations = _negation_bindings(source, source_lang, source_anchors)
    target_negations = _negation_bindings(target, target_lang, target_anchors)
    source_soft = _negation_bindings(source, source_lang, source_anchors, soft=True)
    target_soft = _negation_bindings(target, target_lang, target_anchors, soft=True)
    negation_keys = {key for key, _, _ in source_anchors} & {
        key for key, _, _ in target_anchors
    }
    for key in sorted(negation_keys):
        if not _negation_counts_agree(
            source_negations[key], source_soft[key], target_negations[key], target_soft[key]
        ):
            issues.append(
                f"negation_binding_mismatch:{key}:"
                f"{source_negations[key]}->{target_negations[key]}"
            )
    return issues


def _drug_name_issues(source: str, target: str, source_lang: str, target_lang: str) -> list[str]:
    """A translation that drops a drug name the source gives, or names a drug the source
    does not (a swap), is flagged (``drug_name_missing`` / ``drug_name_unexpected``)."""
    if not target.strip() or source_lang == target_lang:
        return []
    try:
        from .medical_terms import drug_term_issues, drug_terms_enabled

        if not drug_terms_enabled():
            return []
        return drug_term_issues(source, target, source_lang, target_lang)
    except Exception:  # the lexicon is optional; numbers/negation checks still run
        return []


@dataclass
class SafetyCheck:
    safe: bool
    issues: list[str] = field(default_factory=list)


def safety_issue_codes(issues: Sequence[str]) -> tuple[str, ...]:
    """Return stable issue categories without logging clinical text/details."""
    return tuple(sorted({issue.partition(":")[0] for issue in issues}))


def validate_translation(
    source: str,
    target: str,
    source_lang: str,
    target_lang: str,
    terminology: Mapping[str, str | Sequence[str]] | None = None,
) -> SafetyCheck:
    issues: list[str] = []
    if not target.strip():
        issues.append("empty_translation")
    source_numbers, target_numbers = reconciled_number_counts(source, target, source_lang, target_lang)
    if source_numbers != target_numbers:
        issues.append(f"number_mismatch:{list(source_numbers.elements())}->{list(target_numbers.elements())}")

    # Units, number-unit pairs and meal timing are written with Latin/Vietnamese/English
    # patterns only; for Chinese/Korean ("毫克", "식후") the digit and negation checks run.
    latin_pair = source_lang not in _CJK_LANGS and target_lang not in _CJK_LANGS
    if latin_pair and source_numbers == target_numbers:
        # Speech: the recogniser writes "nine hundred" and the served Vietnamese is spelled out
        # ("chín nghìn"), so the digit check above never sees these numbers.
        spoken_src = spoken_number_counts(source, source_lang)
        spoken_tgt = spoken_number_counts(target, target_lang)
        if spoken_src != spoken_tgt:
            issues.append(
                f"spoken_number_mismatch:{list(spoken_src.elements())}->{list(spoken_tgt.elements())}"
            )
    source_units = Counter(extract_units(source)) if latin_pair else Counter()
    target_units = Counter(extract_units(target)) if latin_pair else Counter()
    if source_units != target_units:
        issues.append(f"unit_mismatch:{list(source_units.elements())}->{list(target_units.elements())}")

    source_quantities = Counter(extract_quantities(source)) if latin_pair else Counter()
    target_quantities = Counter(extract_quantities(target)) if latin_pair else Counter()
    if source_quantities != target_quantities:
        issues.append(
            f"quantity_mismatch:{list(source_quantities.elements())}->{list(target_quantities.elements())}"
        )

    source_identifiers = Counter(extract_identifiers(source))
    target_identifiers = Counter(extract_identifiers(target))
    if source_identifiers != target_identifiers:
        issues.append(
            f"identifier_mismatch:{list(source_identifiers.elements())}->{list(target_identifiers.elements())}"
        )

    source_soft = len(_soft_negation_spans(source, source_lang))
    target_soft = len(_soft_negation_spans(target, target_lang))
    if not _negation_counts_agree(
        negation_count(source, source_lang),
        source_soft,
        negation_count(target, target_lang),
        target_soft,
    ):
        issues.append("negation_mismatch")
    elif (source_soft or target_soft) and {source_lang, target_lang} == {"en", "vi"}:
        # The soft range must not let "bất thường" (from "unusual") stand in for a
        # dropped "not": every explicit English negation needs an explicit
        # không/chưa/chẳng/đừng on the Vietnamese side.
        en_text, vi_text = (source, target) if source_lang == "en" else (target, source)
        if len(_negation_spans(en_text, "en", explicit_only=True)) > len(
            _negation_spans(vi_text, "vi", explicit_only=True)
        ):
            issues.append("negation_mismatch")

    source_timing = extract_timing_relations(source, source_lang) if latin_pair else Counter()
    target_timing = extract_timing_relations(target, target_lang) if latin_pair else Counter()
    if source_timing != target_timing:
        issues.append(
            f"timing_mismatch:{sorted(source_timing.elements())}->{sorted(target_timing.elements())}"
        )

    if terminology:
        issues.extend(
            _terminology_binding_issues(
                source,
                target,
                source_lang,
                target_lang,
                terminology,
            )
        )

    issues.extend(_drug_name_issues(source, target, source_lang, target_lang))

    source_folded = source.casefold()
    target_folded = target.casefold()
    for term, expected in (terminology or {}).items():
        alternatives = [expected] if isinstance(expected, str) else list(expected)
        if term.casefold() in source_folded and not any(
            alternative.casefold() in target_folded for alternative in alternatives
        ):
            issues.append(f"terminology_missing:{term}->{alternatives}")
    return SafetyCheck(safe=not issues, issues=issues)
