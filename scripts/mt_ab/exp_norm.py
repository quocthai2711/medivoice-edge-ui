"""Experimental pre-MT source normalisers (candidates for src/pipeline/pairs/textnorm.py)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.pairs.textnorm import vi_asr_normalize  # noqa: E402

_W = re.compile(r"[^\w]", re.UNICODE)
# Speaker-side subjects and formulae that open a new clause after a one-word reply.
_FIRST_PERSON = ("tôi", "tớ", "mình")
_PLURAL_FIRST = ("tôi", "ta", "mình", "tớ", "em")  # after "chúng" / "bọn" / "bên"
_FORMULA = (("cảm", "ơn"), ("xin", "lỗi"), ("xin", "cảm"), ("hẹn", "gặp"), ("để", "tôi"), ("để", "em"))
_REPLIES_1 = ("được", "có", "đúng", "vâng", "dạ", "ừ", "không", "chưa", "ok", "okay")
_REPLIES_2 = (("được", "rồi"), ("đúng", "rồi"), ("vâng", "ạ"), ("dạ", "vâng"), ("dạ", "được"), ("tất", "nhiên"),
              ("không", "sao"))
_REPLY2_BLOCK = ("đấy", "đó", "ạ", "nhé", "nha", "mà", "chứ", "à", "thì", "thôi", "còn", "đâu")
_ADDRESS = ("anh", "chị", "em", "ông", "bà", "bạn", "cô", "chú", "bác", "cậu")
_THANKS = (("cảm", "ơn"), ("xin", "lỗi"), ("chào",), ("xin", "chào"))


def _low(words):
    return [_W.sub("", w.casefold()) for w in words]


def _opens_clause(low, i):
    """Does word i start a speaker clause ("tôi ...", "chúng tôi ...", "cảm ơn ...", "nhưng ...")?"""
    if i >= len(low):
        return False
    w = low[i]
    if w in _FIRST_PERSON:
        return i + 1 < len(low)  # "Có tôi." alone stays
    if w in ("chúng", "bọn", "bên") and i + 1 < len(low) and low[i + 1] in _PLURAL_FIRST:
        return True
    if w == "nhưng":
        return True
    return any(tuple(low[i:i + len(f)]) == f for f in _FORMULA)


def vi_reply_comma(text: str) -> str:
    """'Được tôi thử trước nhé.' -> 'Được, tôi thử trước nhé.'; 'Cảm ơn chị tôi qua đó nhé.' ->
    'Cảm ơn chị, tôi qua đó nhé.' Only when the reply word is followed by a speaker clause, so
    'Có biển màu xanh', 'Được nghỉ', 'Đúng bảy giờ', 'Không có gì' are untouched."""
    m = re.match(r"\s*", text or "")
    head, body = text[: m.end()], text[m.end():]
    words = body.split(" ")
    if len(words) < 3 or any(re.search(r"[,;:.!?]$", w) for w in words[:2]):
        return text
    low = _low(words)
    for rep in _REPLIES_2:
        n = len(rep)
        if tuple(low[:n]) == rep and len(words) > n + 1 and low[n] not in _REPLY2_BLOCK:
            if _opens_clause(low, n) or rep in (("được", "rồi"), ("đúng", "rồi")):
                words[n - 1] += ","
                return head + " ".join(words)
            return text
    if low[0] in _REPLIES_1 and _opens_clause(low, 1) and not (low[0] == "có" and low[1] == "mình"):
        words[0] += ","
        return head + " ".join(words)
    for th in _THANKS:
        n = len(th)
        if tuple(low[:n]) == th and len(words) > n + 2 and low[n] in _ADDRESS and _opens_clause(low, n + 1) \
                and low[n + 1] != "nhưng":
            words[n] += ","
            return head + " ".join(words)
    return text


def vi_norm_all(text: str) -> str:
    return vi_asr_normalize(vi_reply_comma(text), question=True, lead_comma=True)


def vi_old(text: str) -> str:
    return vi_asr_normalize(text, question=False, lead_comma=True)


_EN_FILLER = re.compile(r"(?i)(?<![\w'\-])(?:um+|uh+|uhm+|erm+|hmm+)(?![\w'\-])\s*[,.]?\s*")


def en_strip_fillers(text: str) -> str:
    """'Um I work as ...' -> 'I work as ...'; 'and uh please put' -> 'and please put'."""
    if not text or not _EN_FILLER.search(text):
        return text

    def _drop(m: re.Match) -> str:
        # a sentence that started with a capitalised filler starts with a capital again
        opens = not text[: m.start()].strip() or re.search(r"[.?!]\s*$", text[: m.start()])
        return " \x00" if opens and m.group(0)[:1].isupper() else " "

    out = _EN_FILLER.sub(_drop, text)
    out = re.sub(r"\x00\s*(\w)", lambda m: m.group(1).upper(), out).replace("\x00", "")
    out = re.sub(r"\s+([,.?!])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"^[,.]\s*", "", out)
    return out if re.search(r"\w", out) else text


def pre_en_fill(text: str, direction: str) -> str:
    return en_strip_fillers(text) if direction.startswith("en") else text


def pre_both(text: str, direction: str) -> str:
    return vi_norm_all(text) if direction.startswith("vi") else en_strip_fillers(text)


_VI_NUM_WORD = r"(?:không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|bẩy|tám|chín|mười|mươi|trăm|nghìn|ngàn|triệu|linh|lẻ|rưỡi)"
_VI_UNIT = (r"(?:mi\s?li\s?gam|miligam|mg|mcg|microgam|mi\s?crô\s?gam|gam|gram|ml|mi\s?li\s?lít|mililit|cc|lít|đơn vị|kg|"
            r"ki\s?lô(?:\s?gam)?|ký|cân|độ|phân|cm|xăng\s?ti\s?mét|mm|mi\s?li\s?mét|mmhg|phần trăm|%)")
_VI_MEASURE = re.compile(
    rf"(?i)(?<![\wà-ỹ])((?:{_VI_NUM_WORD}\s+)*{_VI_NUM_WORD})(?:\s+phẩy\s+((?:{_VI_NUM_WORD}\s+)*{_VI_NUM_WORD}))?"
    rf"(?=\s+{_VI_UNIT}(?![\wà-ỹ]))")
_VI_DIGIT = {"không": "0", "một": "1", "mốt": "1", "hai": "2", "ba": "3", "bốn": "4", "tư": "4", "năm": "5", "lăm": "5",
             "sáu": "6", "bảy": "7", "bẩy": "7", "tám": "8", "chín": "9"}


def _vi_int(words):
    from src.pipeline.safety_guard import _parse_vietnamese_cardinal

    if words == ["không"]:
        return 0
    if "không" in words or "rưỡi" in words:
        return None
    return _parse_vietnamese_cardinal(words)


def vi_measure_digits(text: str) -> str:
    """'không phẩy năm miligam' -> '0,5 miligam'; 'mười ml' -> '10 ml'; 'ba mươi chín độ' -> '39 độ':
    a spelled-out number directly before a measurement unit is written in digits (Vietnamese
    decimal comma), because the MT model copies digits but mistranslates spelled decimals."""
    def rep(m):
        words = m.group(1).casefold().split()
        if words == ["không"] and not m.group(2):
            return m.group(0)  # the negator ("không cân được"), not a zero
        whole = _vi_int(words)
        if whole is None:
            return m.group(0)
        out = f"{whole:,}".replace(",", ".") if whole >= 10000 else str(whole)
        if m.group(2):
            frac_words = m.group(2).casefold().split()
            if all(w in _VI_DIGIT for w in frac_words):
                frac = "".join(_VI_DIGIT[w] for w in frac_words)
            else:
                val = _vi_int(frac_words)
                if val is None:
                    return m.group(0)
                frac = str(val)
            out += "," + frac
        return out
    return _VI_MEASURE.sub(rep, text or "")


def pre_vi_itn(text: str, direction: str) -> str:
    return vi_measure_digits(text) if direction.startswith("vi") else text


def pre_vi_all(text: str, direction: str) -> str:
    return vi_measure_digits(vi_norm_all(text)) if direction.startswith("vi") else text


_ADDR_HEAD = re.compile(r"^(\W*)(anh|chị|bạn|ông|bà|em|cô|chú|bác|cháu|cậu)(\s+(?:anh|chị|em|bà))?(?=\s)", re.I)


def vi_address_to_ban(clause: str) -> str:
    """'Anh uống paracetamol ...' -> 'Bạn uống paracetamol ...' (the unambiguous second person)."""
    return _ADDR_HEAD.sub(lambda m: m.group(1) + ("Các bạn" if m.group(3) else "Bạn"), clause, count=1)


def pre_vi_lead(text: str, direction: str) -> str:
    """Existing normaliser (pairs/textnorm.vi_asr_normalize) on the VI->EN path."""
    return vi_asr_normalize(text, question=True, lead_comma=True) if direction.startswith("vi") else text


def pre_vi_reply(text: str, direction: str) -> str:
    return vi_norm_all(text) if direction.startswith("vi") else text


def hy_vi_reply(text: str, src: str) -> str:
    return vi_norm_all(text) if src == "vi" else text


if __name__ == "__main__":
    tests = ["Được tôi thử trước nhé.", "Có tôi thêm một viên pin.", "Đúng tôi đứng ngay dưới biển đó.",
             "Được chúng tôi sẽ đi sau bữa tối.", "Được cảm ơn anh đã hỗ trợ.", "Có nhưng bác sĩ sẽ chọn sau khi khám.",
             "Được rồi tôi vào được rồi.", "Cảm ơn chị tôi qua đó nhé.", "Được hẹn gặp lại.",
             "Có biển màu xanh ngay trước cửa.", "Đúng từ bảy đến chín giờ tối.", "Được nhờ gọi trước khi đến.",
             "Không có gì.", "Có tôi.", "Được rồi đấy.", "Không tôi không đi.", "Cảm ơn anh nhiều.",
             "Xin lỗi anh tôi đến muộn.", "Vâng anh dùng gì ạ.", "Được nghỉ hai ngày.", "Có mình tôi thôi.",
             "Chưa tôi chưa uống thuốc.", "Dạ được tôi sẽ làm ngay."]
    for t in tests:
        print(f"{t!r:55} -> {vi_norm_all(t)!r}")
