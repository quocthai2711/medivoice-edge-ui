"""Text helpers shared by the pair engines and the evaluation script."""

from __future__ import annotations

import re
import unicodedata
from math import gcd
from pathlib import Path

import numpy as np

_PUNCT = re.compile(r"[\s　]+|[^\w]", re.UNICODE)


def cer_normalize(text: str) -> str:
    """Normalise for character error rate: NFKC, lowercase, drop punctuation and spaces."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    return _PUNCT.sub("", text)


def wer_normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def bleu_tokenizer(lang: str) -> str:
    """sacrebleu tokenizer per target language ('flores200' SPM for Korean, see docs)."""
    return {"zh": "zh", "ko": "flores200", "ja": "ja-mecab"}.get(lang, "13a")


def load_audio_16k(path: str | Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly

        g = gcd(int(sr), 16000)
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


# Sentence-final softeners that can follow a Vietnamese question particle ("... không ạ",
# "... gì thế", "... đâu vậy"); the recogniser's finaliser checks only the last word.
_VI_SOFTENERS = ("ạ", "vậy", "thế", "đây")


def vi_question_hint(text: str) -> str:
    """Restore '?' on a Vietnamese ASR sentence whose question particle is followed by a
    softener ("Có lý do gì không ạ." -> "...không ạ?"), using the same lexical rule as the
    recogniser (``asr_engine.restore_vi_question_mark``) on the text without the softeners.
    Text that already ends with '?' or has no question particle is returned unchanged."""
    from src.pipeline.asr_engine import restore_vi_question_mark

    stripped = (text or "").rstrip()
    if not stripped or stripped.endswith("?"):
        return text
    core = stripped.rstrip(" .!").strip()
    words = core.split()
    n = len(words)
    while n > 1 and re.sub(r"[^\w]", "", words[n - 1].lower()) in _VI_SOFTENERS:
        n -= 1
    if n == len(words):
        return text
    if restore_vi_question_mark(" ".join(words[:n]) + ".").endswith("?"):
        return core + "?"
    # "Anh từ đâu tới vậy." : a question word anywhere before a final "vậy" / "thế"
    # A negator before the question word makes it indefinite ("không ... gì đâu"), and
    # "nên / như / là vậy" closes a statement.
    low = [re.sub(r"[^\w]", "", w.casefold()) for w in words[:n]]
    last = re.sub(r"[^\w]", "", words[-1].casefold())
    q_at = [i for i, w in enumerate(low) if w in _VI_QWORDS]
    if last in ("vậy", "thế") and q_at and low[-1] not in ("nên", "như", "là", "vì") \
            and not any(w in ("không", "chẳng", "chả", "chưa") for w in low[: q_at[-1]]):
        return core + "?"
    return text


_VI_QWORDS = ("đâu", "gì", "nào", "ai", "sao", "mấy", "bao")


# Sentence-initial discourse words that the organizer texts (and written Vietnamese) separate
# with a comma ("Vâng, ...", "Xin lỗi, ..."). The recogniser emits no inner punctuation, and
# without the comma NLLB tends to drop the word ("Xin lỗi tôi đánh mất hộ chiếu rồi." ->
# "여권을 잃어버렸어") or merge it into the clause. Value: next words after which NO comma is
# added (the marker then belongs to the clause: "Xin lỗi vì...", "Cảm ơn anh", "Chào bác").
_VI_PRONOUNS = ("anh", "chị", "em", "ông", "bà", "bạn", "cô", "chú", "bác", "cậu", "các", "mọi", "quý", "cháu", "con")
_VI_LEAD_MARKERS = {
    ("vâng",): ("ạ",),
    ("dạ",): ("ạ", "vâng"),
    ("ừ",): (),
    ("ừm",): (),
    ("ồ",): (),
    ("ôi",): ("trời",),
    ("xin", "lỗi"): ("vì", "đã", "nhé", "nha", "ạ", "nhiều", "đến", "mọi", "bắt", "để", "làm") + _VI_PRONOUNS,
    ("cảm", "ơn"): ("vì", "đã", "nhé", "nha", "ạ", "nhiều", "rất", "đến", "mọi") + _VI_PRONOUNS,
    ("xin", "chào"): _VI_PRONOUNS + ("ạ", "mọi", "buổi"),
    ("chào",): _VI_PRONOUNS + ("ạ", "mọi", "buổi", "tạm", "đón", "mừng", "hỏi"),
    ("này",): (),
    ("thôi",): ("thì", "nào", "được", "đi", "mà"),
}


def vi_lead_comma(text: str) -> str:
    """'Vâng anh dùng gì ạ?' -> 'Vâng, anh dùng gì ạ?': put back the comma after a
    sentence-initial discourse word (``_VI_LEAD_MARKERS``) when the next word does not bind
    it to the clause. Text that already has the comma is unchanged."""
    m = re.match(r"\s*", text or "")
    head, body = text[: m.end()], text[m.end():]
    words = body.split(" ")
    low = [re.sub(r"[^\w]", "", w.casefold()) for w in words]
    for marker, blockers in _VI_LEAD_MARKERS.items():
        n = len(marker)
        if len(words) <= n or tuple(low[:n]) != marker:
            continue
        last = words[n - 1]
        if not re.fullmatch(r"\w+", last, flags=re.UNICODE):  # already punctuated
            return text
        nxt = low[n]
        if not nxt or nxt in blockers:
            return text
        words[n - 1] = last + ","
        return head + " ".join(words)
    return text


# One-word replies that open a turn ("Được, tôi thử trước nhé.", "Có, nhưng ...", "Không, tôi
# ..."). The recogniser writes "Được tôi thử trước nhé."; without the comma the MT model drops
# the reply ("Let me try it first.") or reads it into the clause ("Cảm ơn chị tôi qua đó nhé."
# -> "Thank my sister for coming over."). A comma is restored only when the next words open
# the speaker's own clause, so "Có biển màu xanh", "Được nghỉ hai ngày", "Đúng bảy giờ",
# "Có mình tôi thôi" stay as they are. Precision on punctuated text with the commas removed
# (28/11/2026): 23/23 inserted commas match the original, 10 of them on text not used to write
# the rule (VI-KO organiser sentences, in-style scenario dialogues); no change at all on 540
# other sentences (VI-ZH organiser text, drug challenge set, held-out VI<->EN validation set).
_VI_REPLY_1 = ("được", "có", "đúng", "vâng", "dạ", "ừ", "không", "chưa", "ok", "okay")
_VI_REPLY_2 = (("được", "rồi"), ("đúng", "rồi"), ("vâng", "ạ"), ("dạ", "vâng"), ("dạ", "được"),
               ("tất", "nhiên"), ("không", "sao"))
_VI_REPLY_2_OPEN = (("được", "rồi"), ("đúng", "rồi"))  # a comma before any following clause
_VI_REPLY_2_BLOCK = ("đấy", "đó", "ạ", "nhé", "nha", "mà", "chứ", "à", "thì", "thôi", "còn", "đâu")
_VI_FIRST_PERSON = ("tôi", "tớ", "mình")
_VI_PLURAL_FIRST = ("tôi", "ta", "mình", "tớ", "em")  # after "chúng" / "bọn" / "bên"
_VI_CLAUSE_FORMULA = (("cảm", "ơn"), ("xin", "lỗi"), ("xin", "cảm"), ("hẹn", "gặp"), ("để", "tôi"), ("để", "em"))
_VI_ADDRESS = ("anh", "chị", "em", "ông", "bà", "bạn", "cô", "chú", "bác", "cậu")
_VI_THANKS = (("cảm", "ơn"), ("xin", "lỗi"), ("xin", "chào"), ("chào",))


def _vi_opens_clause(low: list[str], i: int) -> bool:
    """Word ``i`` starts the speaker's own clause: "tôi ...", "chúng tôi ...", "cảm ơn ...",
    "nhưng ..."."""
    if i >= len(low):
        return False
    word = low[i]
    if word in _VI_FIRST_PERSON:
        return i + 1 < len(low)  # "Có tôi." stays
    if word in ("chúng", "bọn", "bên") and i + 1 < len(low) and low[i + 1] in _VI_PLURAL_FIRST:
        return True
    if word == "nhưng":
        return True
    return any(tuple(low[i:i + len(f)]) == f for f in _VI_CLAUSE_FORMULA)


def vi_reply_comma(text: str) -> str:
    """'Được tôi thử trước nhé.' -> 'Được, tôi thử trước nhé.'; 'Cảm ơn chị tôi qua đó nhé.' ->
    'Cảm ơn chị, tôi qua đó nhé.': restore the comma after a turn-initial reply word (or a
    thanks / apology with its addressee) when the speaker's own clause follows. Text whose
    first two words already carry punctuation is returned unchanged."""
    m = re.match(r"\s*", text or "")
    head, body = text[: m.end()], text[m.end():]
    words = body.split(" ")
    if len(words) < 3 or any(re.search(r"[,;:.!?]$", w) for w in words[:2]):
        return text
    low = [re.sub(r"[^\w]", "", w.casefold()) for w in words]
    for reply in _VI_REPLY_2:
        n = len(reply)
        if tuple(low[:n]) == reply:
            if len(words) > n + 1 and low[n] not in _VI_REPLY_2_BLOCK \
                    and (reply in _VI_REPLY_2_OPEN or _vi_opens_clause(low, n)):
                words[n - 1] += ","
                return head + " ".join(words)
            return text
    if low[0] in _VI_REPLY_1 and _vi_opens_clause(low, 1) and not (low[0] == "có" and low[1] == "mình"):
        words[0] += ","
        return head + " ".join(words)
    for thanks in _VI_THANKS:
        n = len(thanks)
        if tuple(low[:n]) == thanks and len(words) > n + 2 and low[n] in _VI_ADDRESS \
                and low[n + 1] != "nhưng" and _vi_opens_clause(low, n + 1):
            words[n] += ","
            return head + " ".join(words)
    return text


def vi_number_words_to_digits(text: str, min_value: int = 10) -> str:
    """'tám mươi usd' -> '80 usd': spelled-out Vietnamese cardinals with a tens/hundreds/
    thousands marker (value >= ``min_value``) become digits, as the organizer references
    write them. Single number words ("một", "ba", "năm") are ambiguous (a / father / year) and
    stay words. Thousands get the Vietnamese '.' grouping ("15.000")."""
    from src.pipeline.safety_guard import _number_word_spans

    try:
        spans = _number_word_spans(text, "vi")
    except Exception:
        return text
    out, last = [], 0
    for value, start, end in spans:
        val = int(value)
        words = text[start:end].split()
        if val < min_value or len(words) < 2:
            continue
        digits = f"{val:,}".replace(",", ".") if val >= 10000 else str(val)
        out.append(text[last:start])
        out.append(digits)
        last = end
    if not out:
        return text
    out.append(text[last:])
    return "".join(out)


# A spelled-out number directly before a measurement unit ("không phẩy năm miligam", "mười ml",
# "ba mươi chín độ"). The Vietnamese recogniser writes every number in words, and VinAI VI->EN
# mistranslates exactly the ones that matter for dosing: "không phẩy năm miligam" -> "non-comma
# five milligrams", "mười ml" -> "eight ounces", "năm phân" -> "two inches". Digits are copied.
_VI_NUM_WORD = (r"(?:không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|bẩy|tám|chín|mười|mươi|trăm|nghìn|ngàn|triệu|"
                r"linh|lẻ)")
_VI_MEASURE_UNIT = (r"(?:mi\s?li\s?gam|miligam|mg|mcg|microgam|mi\s?crô\s?gam|gam|gram|ml|mi\s?li\s?lít|mililit|cc|"
                    r"lít|đơn vị|kg|ki\s?lô(?:\s?gam)?|ký|cân|độ|phân|cm|xăng\s?ti\s?mét|mm|mi\s?li\s?mét|mmhg|"
                    r"phần trăm|%)")
_VI_MEASURE = re.compile(
    rf"(?i)(?<![\wà-ỹ])((?:{_VI_NUM_WORD}\s+)*{_VI_NUM_WORD})"
    rf"(?:\s+phẩy\s+((?:{_VI_NUM_WORD}\s+)*{_VI_NUM_WORD}))?(?=\s+{_VI_MEASURE_UNIT}(?![\wà-ỹ]))")
_VI_DIGIT_WORD = {"không": "0", "một": "1", "mốt": "1", "hai": "2", "ba": "3", "bốn": "4", "tư": "4", "năm": "5",
                  "lăm": "5", "sáu": "6", "bảy": "7", "bẩy": "7", "tám": "8", "chín": "9"}


def _vi_cardinal(words: list[str]) -> int | None:
    from src.pipeline.safety_guard import _parse_vietnamese_cardinal

    if words == ["không"]:
        return 0
    if "không" in words:
        return None
    try:
        return _parse_vietnamese_cardinal(words)
    except Exception:
        return None


def vi_measure_digits(text: str) -> str:
    """'không phẩy năm miligam' -> '0,5 miligam'; 'mười ml' -> '10 ml'; 'ba mươi chín độ' ->
    '39 độ': a spelled-out number directly before a measurement unit is written in digits
    (Vietnamese decimal comma). Counts of tablets, times a day, hours ... are not touched, and
    a bare 'không' before 'cân' / 'độ' is the negator, not a zero."""
    def _digits(match: re.Match) -> str:
        words = match.group(1).casefold().split()
        if words == ["không"] and not match.group(2):
            return match.group(0)
        whole = _vi_cardinal(words)
        if whole is None:
            return match.group(0)
        out = f"{whole:,}".replace(",", ".") if whole >= 10000 else str(whole)
        if match.group(2):
            frac_words = match.group(2).casefold().split()
            if all(w in _VI_DIGIT_WORD for w in frac_words):
                frac = "".join(_VI_DIGIT_WORD[w] for w in frac_words)
            else:
                value = _vi_cardinal(frac_words)
                if value is None:
                    return match.group(0)
                frac = str(value)
            out += "," + frac
        return out

    return _VI_MEASURE.sub(_digits, text or "")


def vi_asr_normalize(text: str, question: bool = True, lead_comma: bool = True,
                     numbers: bool = False, reply_comma: bool = False) -> str:
    """Pre-MT clean-up of a Vietnamese transcript (13/11/2026, VI->KO from audio): restore
    '?' after a softened question particle and the comma after a sentence-initial discourse
    word. ``numbers`` (off): spelled-out compound numbers -> digits; NLLB already turns
    "tám mươi đô" into "80달러", and Vietnamese dot grouping ("20.000") made it write
    "20만" (200,000), so the conversion is not used. ``reply_comma`` (28/11/2026): the comma
    after a turn-initial reply word (``vi_reply_comma``), applied before the lead-in rule so
    "Dạ được tôi sẽ làm ngay." keeps its two-word reply together."""
    if not (text or "").strip():
        return text
    if numbers:
        text = vi_number_words_to_digits(text)
    if reply_comma:
        text = vi_reply_comma(text)
    if lead_comma:
        text = vi_lead_comma(text)
    if question:
        text = vi_question_hint(text)
    return text


# Korean recogniser text (SenseVoice) sometimes splits words into syllables: "전 화가 왔어요."
# (NLLB: "Tôi đã đến với sự giận dữ" - 화 = anger), "뒤 에 건 물이 나오 게 찍 어 주세요.".
# A lone Hangul syllable is joined to the following Hangul word. Chosen on DEV (90 ko->vi clips,
# NLLB): 16.69 -> 18.02 BLEU, chrF 34.74 -> 34.84 (41 sentences changed); a finer variant that
# attached particles to the previous word and kept 수/것/좀/저/... apart scored 16.49.
_KO_LONE = re.compile(r"(?<![\w])([가-힣])\s+(?=[가-힣])")


def ko_join_syllables(text: str) -> str:
    """'전 화가 왔어요.' -> '전화가 왔어요.'; '찍 어 주세요' -> '찍어 주세요'."""
    return _KO_LONE.sub(lambda m: m.group(1), text or "")
