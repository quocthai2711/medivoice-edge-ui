"""Scoring one "nói theo" attempt: how much of the expected phrase the offline ASR heard.
The same alignment grades typed answers (dictation, fill the missing word).

What this measures, honestly: whether the recogniser for the target language turned the
learner's speech back into the expected words. It is not a phonetic or accent assessment: a
clear phrase can still be misheard by the ASR, and a recogniser with a strong language model can
"fill in" a word the learner mumbled. The UI says so in small text.

Method
------
* The expected phrase is tokenised into display units: words for Vietnamese / English,
  characters for Chinese, syllable blocks for Korean (spaces kept only for display).
* The heard text is normalised *towards* the expected phrase: punctuation and case removed,
  digits rewritten as the number word the phrase uses ("3" -> "three" / "ba" / "三" / "삼|세"),
  English contractions expanded or contracted to match ("do not" <-> "don't").
* A Levenshtein alignment over tokens with a graded substitution cost marks every expected
  token ``ok`` (same), ``near`` (Vietnamese: same letters, different tone mark or vowel hat;
  English: small spelling difference such as a plural; Korean: one jamo different; Chinese:
  same syllable with another tone) or ``miss``. Extra heard tokens are counted.
* Chinese uses the character -> pinyin table built from the content (src/web/learn_zh.py): a
  heard character with the same syllable and tone is a homophone the ASR cannot tell apart and
  counts as ``ok``; the same syllable with another tone is ``near`` and the token carries both
  tones (``tone``) for a hint. A character the table has never seen can only match itself.
* score = 100 * (ok + 0.5 * near) / (n_expected + 0.5 * extra), extra capped at n_expected.
  For Vietnamese a tone-insensitive ``score_loose`` (near counted as ok) is reported beside
  the strict score.
* stars: >= 85 -> 3, >= 65 -> 2, >= 40 -> 1, else 0.

Typed answers (``grade_typed``) go through the same alignment, so the learner sees ok / near /
miss per token: case and punctuation are ignored and a Vietnamese word typed without its tone
mark is ``near``. Chinese and Korean may also be typed in romanisation (pinyin with tone marks,
tone digits or no tones; Revised Romanization), because a clinic laptop often has no IME: the
answer is then compared syllable by syllable / word by word with the phrase's romanisation.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any, Callable

from src.web.learn_zh import ZhTable, align_pinyin, is_han, mark_syllable, tone_hint_vi, typed_syllables

# Combining marks that carry a Vietnamese TONE (not the vowel hats ˆ ˘ or the horn ʼ).
_VI_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}
_PUNCT = re.compile(r"[^\w\s'’-]", re.UNICODE)

STAR_THRESHOLDS = (85, 65, 40)
NEAR_CREDIT = 0.5

UNIT_VI = {"vi": "từ", "en": "từ", "zh": "chữ", "ko": "âm tiết"}
LANG_VI = {"vi": "tiếng Việt", "en": "tiếng Anh", "zh": "tiếng Trung", "ko": "tiếng Hàn"}

# Number words a recogniser may write as digits. Several candidates where the language has
# two counting systems (Korean Sino/native, Chinese 二/两); the one the phrase uses wins.
_NUMBERS: dict[str, dict[int, list[str]]] = {
    "en": {
        0: ["zero"], 1: ["one"], 2: ["two"], 3: ["three"], 4: ["four"], 5: ["five"], 6: ["six"],
        7: ["seven"], 8: ["eight"], 9: ["nine"], 10: ["ten"], 11: ["eleven"], 12: ["twelve"],
        15: ["fifteen"], 20: ["twenty"], 30: ["thirty"],
    },
    "vi": {
        0: ["không"], 1: ["một"], 2: ["hai"], 3: ["ba"], 4: ["bốn", "tư"], 5: ["năm"], 6: ["sáu"],
        7: ["bảy"], 8: ["tám"], 9: ["chín"], 10: ["mười"],
    },
    "zh": {
        0: ["零"], 1: ["一"], 2: ["两", "二"], 3: ["三"], 4: ["四"], 5: ["五"], 6: ["六"], 7: ["七"],
        8: ["八"], 9: ["九"], 10: ["十"],
    },
    "ko": {
        1: ["일", "한"], 2: ["이", "두"], 3: ["삼", "세"], 4: ["사", "네"], 5: ["오", "다섯"],
        6: ["육", "여섯"], 7: ["칠", "일곱"], 8: ["팔", "여덟"], 9: ["구", "아홉"], 10: ["십", "열"],
    },
}

_EN_CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "can not",
    "won't": "will not", "isn't": "is not", "aren't": "are not", "i'm": "i am", "you're": "you are",
    "we're": "we are", "they're": "they are", "it's": "it is", "that's": "that is",
    "what's": "what is", "where's": "where is", "let's": "let us", "i've": "i have",
    "i'll": "i will", "you'll": "you will", "we'll": "we will", "he's": "he is", "she's": "she is",
}

# Readings known before any content is loaded (the seed list of learn_zh): used when the caller
# has no table. The learning adapter passes the table built from the phrasebook and vocabulary.
_DEFAULT_ZH = ZhTable()


def strip_vi_tones(word: str) -> str:
    """Remove only the tone mark of each syllable: "bác sĩ" -> "bac si", "đầu" -> "đâu"."""
    decomposed = unicodedata.normalize("NFD", word)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if c not in _VI_TONE_MARKS))


def strip_all_marks(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def is_cjk_lang(lang: str) -> bool:
    return lang in ("zh", "ko")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold().replace("’", "'")
    # SenseVoice-style tags (<|zh|><|NEUTRAL|>...) never belong to the speech.
    text = re.sub(r"<\|[^|]*\|>", " ", text)
    return text


def expected_tokens(text: str, lang: str) -> list[dict[str, Any]]:
    """Display units of the expected phrase: [{"t": shown text, "n": normalised, "sp": space before}]."""
    out: list[dict[str, Any]] = []
    raw = unicodedata.normalize("NFC", text or "")
    if is_cjk_lang(lang):
        space = False
        for ch in raw:
            if ch.isspace():
                space = bool(out)
                continue
            if not (ch.isalnum()):
                continue  # punctuation
            out.append({"t": ch, "n": ch.casefold(), "sp": space})
            space = False
        return out
    for word in raw.replace("-", " ").split():
        shown = word.strip(".,!?;:()\"“”«»…。，？！")
        norm = _PUNCT.sub("", shown.casefold().replace("’", "'")).strip("'")
        if not norm:
            continue
        out.append({"t": shown, "n": norm, "sp": bool(out)})
    return out


# ---------------------------------------------------------------- numbers written as digits
# A recogniser with inverse text normalisation writes "200,000" where the phrase says "two
# hundred thousand". Each digit string is rewritten as the number words *the phrase uses*: every
# reading the language allows is generated (nghìn / ngàn, linh / lẻ, 二 / 两, Sino / native Korean,
# with or without "and") and the one found in the phrase wins; a run of digits may also be a
# list read digit by digit ("12345" for "one, two, three, four, five").
_EN_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
_EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_EN_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth",
    9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth", 20: "twentieth", 30: "thirtieth",
}
_VI_ONES = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
_ZH_DIGITS = "零一二三四五六七八九"
_KO_SINO = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_KO_NATIVE = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_KO_NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
_KO_COUNT = {1: "하나", 2: "둘", 3: "셋", 4: "넷"}  # counting aloud, no noun after it
_DECIMAL_WORD = {"en": ["point"], "vi": ["phẩy", "chấm"], "zh": ["点"], "ko": ["점"]}
_NUMBER = re.compile(r"\d{1,3}(?:[., ]\d{3})+(?!\d)|\d+")
_MAX_NUMBER = 10**12


def _en_under_1000(n: int, use_and: bool) -> str:
    parts: list[str] = []
    if n >= 100:
        parts.append(_EN_SMALL[n // 100] + " hundred")
        n %= 100
        if n and use_and:
            parts.append("and")
    if n >= 20:
        parts.append(_EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + _EN_SMALL[n % 10]))
    elif n > 0 or not parts:
        parts.append(_EN_SMALL[n])
    return " ".join(parts)


def _en_number(n: int, use_and: bool = False) -> str:
    if n < 1000:
        return _en_under_1000(n, use_and)
    out: list[str] = []
    for scale, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= scale:
            out.append(_en_under_1000(n // scale, use_and) + " " + name)
            n %= scale
    if n:
        out.append(("and " if use_and and n < 100 else "") + _en_under_1000(n, use_and))
    return " ".join(out)


def _vi_under_100(n: int, tu: bool) -> str:
    if n < 10:
        return _VI_ONES[n]
    tens, ones = divmod(n, 10)
    head = "mười" if tens == 1 else _VI_ONES[tens] + " mươi"
    if ones == 0:
        return head
    if ones == 1 and tens > 1:
        tail = "mốt"
    elif ones == 5:
        tail = "lăm"
    elif ones == 4 and tens > 1 and tu:
        tail = "tư"
    else:
        tail = _VI_ONES[ones]
    return f"{head} {tail}"


def _vi_under_1000(n: int, linh: str, tu: bool, inner: bool = False) -> str:
    hundreds, rest = divmod(n, 100)
    parts: list[str] = []
    if hundreds or inner:
        parts.append(_VI_ONES[hundreds] + " trăm")
    if rest:
        parts.append(f"{linh} {_VI_ONES[rest]}" if (rest < 10 and parts) else _vi_under_100(rest, tu))
    elif not parts:
        parts.append(_VI_ONES[0])
    return " ".join(parts)


def _vi_number(n: int, nghin: str = "nghìn", linh: str = "linh", tu: bool = False) -> str:
    if n < 1000:
        return _vi_under_1000(n, linh, tu)
    groups: list[int] = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    names = ["", nghin, "triệu", "tỷ"]
    out: list[str] = []
    for idx in range(len(groups) - 1, -1, -1):
        if groups[idx]:
            out.append((_vi_under_1000(groups[idx], linh, tu, inner=idx != len(groups) - 1) + " " + names[idx]).strip())
    return " ".join(out)


def _zh_under_10000(n: int, leading: bool) -> str:
    out = ""
    gap = False
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        digit, n = divmod(n, unit)
        if digit == 0:
            gap = bool(out)
            continue
        if gap:
            out += "零"
            gap = False
        out += "十" if (unit == 10 and digit == 1 and not out and leading) else _ZH_DIGITS[digit] + name
    return out


def _zh_number(n: int) -> str:
    if n == 0:
        return _ZH_DIGITS[0]
    out = ""
    for unit, name in ((10**8, "亿"), (10**4, "万"), (1, "")):
        part, n = divmod(n, unit)
        if part:
            out += ("零" if out and part < 1000 else "") + _zh_under_10000(part, leading=not out) + name
    return out


def _ko_under_10000(n: int) -> str:
    out = ""
    for unit, name in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
        digit, n = divmod(n, unit)
        if digit:
            out += ("" if digit == 1 and name else _KO_SINO[digit]) + name
    return out


def _ko_sino(n: int) -> str:
    if n == 0:
        return "영"
    out = ""
    for unit, name in ((10**8, "억"), (10**4, "만"), (1, "")):
        part, n = divmod(n, unit)
        if part:
            out += ("" if (name == "만" and part == 1) else _ko_under_10000(part)) + name
    return out


def number_words(value: int, lang: str) -> list[str]:
    """Every usual way to say ``value`` in ``lang``, most standard first ([] when unsupported)."""
    if value < 0 or value >= _MAX_NUMBER:
        return []
    small = _NUMBERS.get(lang, {}).get(value) if value <= 10 else None
    out: list[str] = list(small or [])
    if lang == "en":
        out += [_en_number(value), _en_number(value, use_and=True)]
    elif lang == "vi":
        out += [_vi_number(value, n, li, tu) for n in ("nghìn", "ngàn") for li in ("linh", "lẻ") for tu in (False, True)]
    elif lang == "zh":
        std = _zh_number(value)
        out.append(std)
        if std[0] == "二" and len(std) > 1 and std[1] in "百千万亿":
            out.append("两" + std[1:])
        if value == 0:
            out.append("〇")
    elif lang == "ko":
        out.append(_ko_sino(value))
        if 1 <= value <= 99:
            tens, ones = divmod(value, 10)
            out.append(_KO_NATIVE_TENS[tens] + _KO_NATIVE[ones])
            if value == 20:
                out.append("스무")
            if value in _KO_COUNT:
                out.append(_KO_COUNT[value])
        if 10**4 <= value < 2 * 10**4:
            out.append("일" + _ko_sino(value))
    else:
        return []
    return list(dict.fromkeys(w for w in out if w))


def _plain_expected(expected_norm: str, lang: str) -> str:
    """The expected phrase as bare words (space-padded) / bare characters, for "is it in there"."""
    if is_cjk_lang(lang):
        return "".join(c for c in expected_norm if c.isalnum())
    return " " + " ".join(_PUNCT.sub(" ", expected_norm.replace("-", " ")).split()) + " "


def _digits_to_words(text: str, lang: str, expected_norm: str) -> str:
    plain = _plain_expected(expected_norm, lang)
    cjk = is_cjk_lang(lang)

    def used(words: str) -> bool:
        return (words in plain) if cjk else (f" {words} " in plain)

    def pick(cands: list[str]) -> str | None:
        return next((c for c in cands if used(c)), cands[0] if cands else None)

    def spoken(digits: str) -> str | None:
        cands = number_words(int(digits), lang)
        for cand in cands:
            if used(cand):
                return cand
        if len(digits) > 1:  # a list or a room / phone number read digit by digit
            each = [pick(number_words(int(d), lang)) for d in digits]
            if all(each):
                joined = ("" if cjk else " ").join(each)  # type: ignore[arg-type]
                if used(joined):
                    return joined
        return cands[0] if cands else None

    def clock(m: re.Match[str]) -> str:
        hour = m.group(1)
        if lang == "en":
            return f" {hour} o'clock " if " o'clock " in plain else f" {hour} "
        if lang == "vi":
            return f" {hour} giờ "
        return hour + ("点" if lang == "zh" else "시")

    def decimal(m: re.Match[str]) -> str:
        word = pick(_DECIMAL_WORD.get(lang, []))
        if word is None:
            return m.group(0)
        frac = "".join(d if cjk else f" {d} " for d in m.group(2))
        return f"{m.group(1)}{word}{frac}" if cjk else f"{m.group(1)} {word} {frac}"

    def number(m: re.Match[str]) -> str:
        words = spoken(re.sub(r"\D", "", m.group(0)))
        if words is None:
            return m.group(0)
        return words if cjk else f" {words} "

    text = re.sub(r"(?<!\d)(\d{1,2})\s?(?::|h)\s?00(?!\d)", clock, text)
    if lang == "vi":
        text = re.sub(r"(?<!\d)(\d{1,2})\s?h(?![a-zà-ỹ])", clock, text)
    if lang == "en":
        text = re.sub(
            r"\b(\d{1,2})(?:st|nd|rd|th)\b",
            lambda m: f" {_EN_ORDINALS[int(m.group(1))]} " if int(m.group(1)) in _EN_ORDINALS else m.group(0),
            text,
        )
    text = re.sub(r"(?<![\d.,])(\d+)[.,](\d{1,2})(?![\d.,]\d)(?!\d)", decimal, text)
    return _NUMBER.sub(number, text)


# English spellings a recogniser may choose that are the same word (British / American, "OK").
_EN_SAME_WORD = {
    "ok": "okay", "okey": "okay", "alright": "allright", "centre": "center", "litre": "liter", "litres": "liters",
    "metre": "meter", "metres": "meters", "millilitre": "milliliter", "millilitres": "milliliters",
    "grey": "gray", "colour": "color", "tumour": "tumor", "diarrhoea": "diarrhea", "anaemia": "anemia",
    "haemorrhage": "hemorrhage", "haemoglobin": "hemoglobin", "oedema": "edema", "oesophagus": "esophagus",
    "paediatric": "pediatric", "paediatrician": "pediatrician", "gynaecologist": "gynecologist",
    "anaesthetic": "anesthetic", "anaesthesia": "anesthesia", "programme": "program", "practise": "practice",
    "licence": "license", "mum": "mom", "dr": "doctor", "mr": "mister",
}


def _same_word(word: str) -> str:
    return _EN_SAME_WORD.get(word, word)


def _rejoin(words: list[str], expected: list[str]) -> list[str]:
    """Follow the phrase's word division where the recogniser wrote a compound differently:
    "checkup" for "check-up" (two expected words), "all right" for "alright" (one)."""
    pairs = {a + b: (a, b) for a, b in zip(expected, expected[1:])}
    singles = set(expected)
    canon = {_same_word(x) for x in singles}
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        split = pairs.get(w) or pairs.get(_same_word(w))
        if w not in singles and split:
            out.extend(split)
        elif i + 1 < len(words) and w not in singles and _same_word(w + words[i + 1]) in canon:
            out.append(w + words[i + 1])
            i += 1
        else:
            out.append(w)
        i += 1
    return out


def normalise_heard(heard: str, lang: str, expected_text: str) -> str:
    """The heard text with its digit strings rewritten as the number words the phrase uses."""
    return _digits_to_words(_clean(heard), lang, _clean(expected_text))


def heard_tokens(heard: str, lang: str, expected_text: str) -> list[str]:
    """Normalise what the ASR heard towards the expected phrase's conventions."""
    exp_norm = _clean(expected_text)
    text = _digits_to_words(_clean(heard), lang, exp_norm)
    if is_cjk_lang(lang):
        return [c for c in text if c.isalnum()]
    if lang == "en":
        for short, full in _EN_CONTRACTIONS.items():
            if short in exp_norm:
                text = re.sub(rf"\b{full}\b", short, text)
            elif full in exp_norm:
                text = re.sub(rf"\b{re.escape(short)}\b", full, text)
        text = re.sub(r"\bcannot\b", "can not" if "can not" in exp_norm else "can't", text)
    fillers = _FILLERS.get(lang, set())
    words = []
    for w in text.replace("-", " ").split():
        w = _PUNCT.sub("", w).strip("'")
        if w and w not in fillers:
            words.append(w)
    if lang == "en":
        words = _rejoin(words, [t["n"] for t in expected_tokens(expected_text, lang)])
    return words


# Hesitation sounds a recogniser may write out; never part of a phrase.
_FILLERS = {"en": {"um", "uh", "erm", "hmm", "uhm", "er"}, "vi": {"ừm", "ờ", "ừ", "hừm"}}


# ---------------------------------------------------------------- per-language "near"
_HANGUL_BASE, _HANGUL_END = 0xAC00, 0xD7A3


def _jamo(ch: str) -> tuple[int, int, int] | None:
    code = ord(ch)
    if not _HANGUL_BASE <= code <= _HANGUL_END:
        return None
    idx = code - _HANGUL_BASE
    return idx // 588, (idx % 588) // 28, idx % 28


def token_match(exp: str, got: str, lang: str, zh: ZhTable | None = None) -> str:
    """"ok" | "near" | "miss" for one expected token against one heard token."""
    if exp == got:
        return "ok"
    if lang == "vi":
        if strip_vi_tones(exp) == strip_vi_tones(got) or strip_all_marks(exp) == strip_all_marks(got):
            return "near"
        return "miss"
    if lang == "en":
        if _same_word(exp) == _same_word(got):
            return "ok"  # "OK" / "okay", British / American spelling: the same word
        if min(len(exp), len(got)) >= 3 and difflib.SequenceMatcher(a=exp, b=got).ratio() >= 0.8:
            return "near"
        return "miss"
    if lang == "zh":
        return (zh or _DEFAULT_ZH).compare(exp, got)[0]
    if lang == "ko":
        a, b = _jamo(exp), _jamo(got)
        if a and b and sum(x != y for x, y in zip(a, b)) == 1:
            return "near"
        return "miss"
    return "miss"


_COST = {"ok": 0.0, "near": 0.5, "miss": 1.0}


def align(
    exp: list[str],
    got: list[str],
    lang: str,
    match: Callable[[int, int], str] | None = None,
) -> tuple[list[tuple[str, str | None]], int]:
    """Levenshtein alignment. Returns per expected token (status, heard token or None) and the
    number of heard tokens that matched nothing (insertions). ``match(i, j)`` replaces the
    per-language token comparison when the caller knows more (readings, romanisation)."""
    n, m = len(exp), len(got)
    if match is None:
        table = [[token_match(exp[i], got[j], lang) for j in range(m)] for i in range(n)]
    else:
        table = [[match(i, j) for j in range(m)] for i in range(n)]
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
    for j in range(1, m + 1):
        dp[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j - 1] + _COST[table[i - 1][j - 1]],
                dp[i - 1][j] + 1.0,  # expected token not heard
                dp[i][j - 1] + 1.0,  # extra heard token
            )
    marks: list[tuple[str, str | None]] = [("miss", None)] * n
    extra = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + _COST[table[i - 1][j - 1]]:
            # A substitution marks the expected token missed; it is not an extra token.
            marks[i - 1] = (table[i - 1][j - 1], got[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1.0:
            marks[i - 1] = ("miss", None)
            i -= 1
        else:
            extra += 1
            j -= 1
    return marks, extra


def stars_for(score: int) -> int:
    for stars, threshold in zip((3, 2, 1), STAR_THRESHOLDS):
        if score >= threshold:
            return stars
    return 0


def _script_ok(heard: str, lang: str) -> bool:
    """Does the heard text look like the expected language at all? ``heard`` is the text after
    digits became number words; digits that are left over say nothing about the language."""
    letters = [c for c in heard if c.isalpha()]
    if not letters:
        return any(c.isdigit() for c in heard)
    if lang == "zh":
        return any("一" <= c <= "鿿" for c in letters)
    if lang == "ko":
        return any(_HANGUL_BASE <= ord(c) <= _HANGUL_END for c in letters)
    if lang == "en":
        vi_only = set("ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ")
        return not any(c in vi_only for c in heard.casefold())
    return True


def _quote(words: list[str]) -> str:
    return ", ".join(f"«{w}»" for w in words[:3]) + ("…" if len(words) > 3 else "")


def hint_vi(tokens: list[dict[str, Any]], score: int, extra: int, lang: str, script_ok: bool) -> str:
    unit = UNIT_VI.get(lang, "từ")
    missed = [t["t"] for t in tokens if t["s"] == "miss"]
    near = [t["t"] for t in tokens if t["s"] == "near"]
    if not script_ok:
        return f"App không nghe ra {LANG_VI.get(lang, lang)}. Bạn có đang nói ngôn ngữ khác không? Nghe mẫu rồi nói lại."
    if score < 25:
        return "App chưa nhận ra câu này. Bấm Nghe chậm, rồi nói to và rõ từng " + unit + "."
    if not missed and not near:
        if extra:
            return "Đủ cả câu. App nghe thêm vài " + unit + " không có trong câu mẫu: nói gọn đúng câu mẫu."
        return "Chính xác. App nhận ra trọn câu."
    parts: list[str] = []
    if near:
        if lang == "vi":
            parts.append(f"Đúng chữ nhưng sai dấu ở {_quote(near)}.")
        elif lang == "ko":
            parts.append(f"Gần đúng ở {_quote(near)}: chú ý nguyên âm, phụ âm cuối.")
        elif lang == "zh":
            tones = [tone_hint_vi(t["t"], t["tone"]) for t in tokens if t["s"] == "near" and t.get("tone")]
            parts.append(("Thanh điệu: " + "; ".join(tones[:2]) + ".") if tones else f"Gần đúng ở {_quote(near)}.")
        else:
            parts.append(f"Gần đúng ở {_quote(near)}.")
    if missed:
        n = len(tokens)
        tail = n >= 3 and all(t["s"] == "miss" for t in tokens[n - len(missed):]) and len(missed) <= n // 2
        if tail and len(missed) >= 2:
            parts.append(f"Bạn còn thiếu phần cuối: {_quote(missed)}.")
        else:
            parts.append(f"App chưa nghe ra {_quote(missed)}.")
    parts.append("Nghe bản chậm rồi thử lại." if score < 85 else "")
    return " ".join(p for p in parts if p)


def zh_readings(expected: str, pinyin: str | None) -> list[tuple[str, int] | None] | None:
    """The reading of every scored character of ``expected`` according to the sentence's own
    pinyin (aligned with ``expected_tokens(expected, "zh")``), or ``None`` if they do not align."""
    if not pinyin:
        return None
    aligned = align_pinyin(expected, pinyin)
    if aligned is None:
        return None
    out: list[tuple[str, int] | None] = []
    for unit in aligned["units"]:
        if unit["r"] is None and not is_han(unit["t"][0]):
            out.extend([None] * len(unit["t"]))
        else:
            out.append(unit["r"])
    return out


def _result(tokens: list[dict[str, Any]], extra: int, lang: str, script_ok: bool) -> dict[str, Any]:
    n = len(tokens)
    ok = sum(1 for t in tokens if t["s"] == "ok")
    near = sum(1 for t in tokens if t["s"] == "near")
    denom = n + 0.5 * min(extra, n)
    score = round(100 * (ok + NEAR_CREDIT * near) / denom) if denom else 0
    loose = round(100 * (ok + near) / denom) if (lang == "vi" and denom) else score
    if not script_ok:
        score = loose = 0
    score = max(0, min(100, score))
    return {
        "score": score,
        "score_loose": max(0, min(100, loose)),
        "stars": stars_for(score),
        "tokens": tokens,
        "extra": extra,
        "hint": "",
        "wrong_lang": not script_ok,
    }


def score_attempt(
    expected: str,
    heard: str,
    lang: str,
    *,
    zh: ZhTable | None = None,
    pinyin: str | None = None,
) -> dict[str, Any]:
    """Full result for one attempt (see module docstring). ``zh`` is the character -> pinyin
    table and ``pinyin`` the expected sentence's own pinyin (both optional, Chinese only)."""
    exp = expected_tokens(expected, lang)
    got = heard_tokens(heard, lang, expected)
    if not exp:
        return {"score": 0, "score_loose": 0, "stars": 0, "tokens": [], "extra": 0, "hint": "", "wrong_lang": False}
    table = (zh or _DEFAULT_ZH) if lang == "zh" else None
    readings: list[tuple[str, int] | None] | None = None
    match: Callable[[int, int], str] | None = None
    if table is not None:
        readings = zh_readings(expected, pinyin)
        if readings is None or len(readings) != len(exp):
            readings = [None] * len(exp)

        def match(i: int, j: int) -> str:  # noqa: F811
            return table.compare(exp[i]["n"], got[j], readings[i])[0]

    marks, extra = align([t["n"] for t in exp], got, lang, match)
    tokens: list[dict[str, Any]] = []
    for i, (t, (status, h)) in enumerate(zip(exp, marks)):
        tok: dict[str, Any] = {"t": t["t"], "sp": t["sp"], "s": status, "ok": status == "ok", "heard": h}
        if table is not None and readings is not None:
            tok["r"] = mark_syllable(readings[i]) if readings[i] else table.roman(t["n"])
            if status == "near" and h is not None:
                note = table.compare(t["n"], h, readings[i])[1]
                if note:
                    tok["tone"] = note
        tokens.append(tok)
    # Checked after digits became words: "1, 2, 3" is a counting line, not another language.
    script_ok = _script_ok(normalise_heard(heard, lang, expected), lang)
    out = _result(tokens, extra, lang, script_ok)
    out["hint"] = hint_vi(tokens, out["score"], extra, lang, script_ok)
    return out


# --------------------------------------------------------------------------- typed answers
def _plain(word: str) -> str:
    return _PUNCT.sub("", unicodedata.normalize("NFC", word).casefold().replace("’", "'")).strip("'-")


def _grade_pinyin(expected: str, typed: str, pinyin: str, table: ZhTable) -> dict[str, Any] | None:
    aligned = align_pinyin(expected, pinyin)
    if aligned is None:
        return None
    units = aligned["units"]
    got = typed_syllables(typed)

    def match(i: int, j: int) -> str:
        reading, raw = got[j]
        if units[i]["r"] is None:
            return "ok" if raw == units[i]["t"].casefold() else "miss"
        return table.compare_syllable(units[i]["r"], reading)[0]

    marks, extra = align([u["t"] for u in units], [raw for _, raw in got], "zh", match)
    by_raw = {raw: reading for reading, raw in got}
    tokens: list[dict[str, Any]] = []
    for i, (unit, (status, h)) in enumerate(zip(units, marks)):
        first_of_word = i > 0 and unit["w"] != units[i - 1]["w"]
        tok: dict[str, Any] = {
            "t": unit["t"], "sp": first_of_word, "s": status, "ok": status == "ok", "heard": h,
            "r": mark_syllable(unit["r"]) if unit["r"] else unit["t"],
        }
        if status == "near" and h is not None:
            note = table.compare_syllable(unit["r"], by_raw.get(h))[1]
            if note:
                tok["tone"] = note
        tokens.append(tok)
    return _result(tokens, extra, "zh", True)


def _grade_ko_roman(expected: str, typed: str, roman: str) -> dict[str, Any] | None:
    words = [w for w in (x.strip(".,!?;:()\"“”…") for x in unicodedata.normalize("NFC", expected).split()) if w]
    want = [w for w in (_plain(x) for x in roman.replace("-", "").split()) if w]
    if not words or len(words) != len(want):
        return None
    got = [w for w in (_plain(x) for x in typed.replace("-", "").split()) if w]
    if len(got) != len(want) and "".join(got) == "".join(want):
        got = list(want)  # typed without the spaces

    def match(i: int, j: int) -> str:
        if want[i] == got[j]:
            return "ok"
        if min(len(want[i]), len(got[j])) >= 3 and difflib.SequenceMatcher(a=want[i], b=got[j]).ratio() >= 0.8:
            return "near"
        return "miss"

    marks, extra = align(want, got, "ko", match)
    tokens = [
        {"t": w, "sp": i > 0, "s": status, "ok": status == "ok", "heard": h, "r": want[i]}
        for i, (w, (status, h)) in enumerate(zip(words, marks))
    ]
    return _result(tokens, extra, "ko", True)


def typed_hint_vi(res: dict[str, Any], lang: str, mode: str) -> str:
    tokens = res["tokens"]
    missed = [t["t"] for t in tokens if t["s"] == "miss"]
    near = [t for t in tokens if t["s"] == "near"]
    if res.get("wrong_lang"):
        return f"Câu vừa gõ không phải {LANG_VI.get(lang, lang)}."
    if not missed and not near:
        return "Chính xác." if not res["extra"] else "Đủ câu, nhưng có chữ thừa."
    parts: list[str] = []
    if near:
        shown = _quote([t["t"] for t in near])
        if lang == "vi":
            parts.append(f"Đúng chữ nhưng thiếu hoặc sai dấu ở {shown}.")
        elif lang == "zh":
            tones = [tone_hint_vi(t["t"], t["tone"]) for t in near if t.get("tone")]
            parts.append(("Thanh điệu: " + "; ".join(tones[:2]) + ".") if tones else f"Gần đúng ở {shown}.")
        elif lang == "en":
            parts.append(f"Gần đúng, xem lại chính tả ở {shown}.")
        else:
            parts.append(f"Gần đúng ở {shown}.")
    if missed:
        parts.append(f"Chưa đúng ở {_quote(missed)}.")
    if res["extra"] and not missed:
        parts.append("Có chữ thừa.")
    del mode
    return " ".join(parts)


def grade_typed(
    expected: str,
    typed: str,
    lang: str,
    *,
    roman: str | None = None,
    zh: ZhTable | None = None,
) -> dict[str, Any]:
    """Grade a typed answer against the expected text (dictation, fill the missing word).

    ``roman`` is the expected text's romanisation (zh_pinyin / ko_rr): with it, Chinese may be
    typed as pinyin and Korean in Revised Romanization. The result has the shape of
    ``score_attempt`` plus ``mode`` ("script" | "roman")."""
    typed = unicodedata.normalize("NFC", typed or "").strip()
    table = (zh or _DEFAULT_ZH) if lang == "zh" else None
    res: dict[str, Any] | None = None
    mode = "script"
    latin_only = bool(typed) and any(c.isalpha() for c in typed) and not any(
        is_han(c) or _HANGUL_BASE <= ord(c) <= _HANGUL_END for c in typed
    )
    if latin_only and roman and lang == "zh" and table is not None:
        res = _grade_pinyin(expected, typed, roman, table)
    elif latin_only and roman and lang == "ko":
        res = _grade_ko_roman(expected, typed, roman)
    if res is not None:
        mode = "roman"
    else:
        res = score_attempt(expected, typed, lang, zh=zh, pinyin=roman if lang == "zh" else None)
        if not typed:
            res["wrong_lang"] = False
    res["mode"] = mode
    res["hint"] = "Chưa gõ câu trả lời." if not typed else typed_hint_vi(res, lang, mode)
    return res
