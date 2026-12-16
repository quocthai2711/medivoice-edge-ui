"""Korean register normalisation: formal 합쇼체 sentence endings -> polite 해요체.

The organizer Korean references are written in 해요체 ("전화가 왔어요", "얼마죠?"), while
MT models often answer in 합쇼체 ("전화가 왔습니다"). Only sentence-final forms are
rewritten (before . ? ! , or the end), with regular conjugation rules; irregular stems
(르, ㅂ, ㄷ, ㅅ irregulars) are left formal rather than risk a wrong form.
"""

from __future__ import annotations

import re

_BASE, _NV, _NT = 0xAC00, 21, 28
_V = {name: i for i, name in enumerate("ㅏ ㅐ ㅑ ㅒ ㅓ ㅔ ㅕ ㅖ ㅗ ㅘ ㅙ ㅚ ㅛ ㅜ ㅝ ㅞ ㅟ ㅠ ㅡ ㅢ ㅣ".split())}
_T_B = 17  # ㅂ final
_T_SS = 20  # ㅆ final


def _split(ch: str):
    code = ord(ch) - _BASE
    if not 0 <= code < 11172:
        return None
    return code // (_NV * _NT), (code // _NT) % _NV, code % _NT


def _join(lead: int, vowel: int, tail: int = 0) -> str:
    return chr(_BASE + (lead * _NV + vowel) * _NT + tail)


def _bright(ch: str) -> bool:
    s = _split(ch)
    return bool(s) and s[1] in (_V["ㅏ"], _V["ㅗ"], _V["ㅑ"])


def _has_batchim(ch: str) -> bool:
    s = _split(ch)
    return bool(s) and s[2] != 0


_IRREGULAR_CONSONANT_STEMS = {"덥", "춥", "어렵", "쉽", "가깝", "무겁", "가볍", "고맙", "반갑", "즐겁", "아름답",
                              "듣", "걷", "묻", "낫", "짓", "붓"}


def _consonant_stem(stem: str) -> str | None:
    """stem ends in a consonant (…습니다): 없 -> 없어, 왔 -> 왔어, 좋 -> 좋아."""
    if any(stem.endswith(irr) for irr in _IRREGULAR_CONSONANT_STEMS):
        return None
    last = stem[-1]
    s = _split(last)
    if not s:
        return None
    if s[2] == _T_SS:  # past / future tense 았/었/겠 -> 어
        return stem + "어"
    return stem + ("아" if _bright(last) else "어")


def _vowel_stem(stem: str, prev: str) -> str | None:
    """stem syllable without its ㅂ (…ㅂ니다): 하 -> 해, 가 -> 가, 보 -> 봐, 시 -> 세."""
    last = stem[-1]
    s = _split(last)
    if not s:
        return None
    lead, vowel, _ = s
    head = stem[:-1]
    if last == "하":
        return head + "해"
    if last == "이" and len(stem) == 1:  # copula 입니다 after a noun
        return "이에" if (prev and _has_batchim(prev)) else "예"
    if last == "시":  # honorific -시-
        return head + "세"
    if last == "르":
        return None  # 르-irregular (다릅니다 -> 달라요): leave formal
    if vowel in (_V["ㅏ"], _V["ㅓ"], _V["ㅐ"], _V["ㅔ"], _V["ㅕ"], _V["ㅖ"], _V["ㅘ"], _V["ㅝ"], _V["ㅙ"]):
        return stem
    swap = {_V["ㅗ"]: _V["ㅘ"], _V["ㅜ"]: _V["ㅝ"], _V["ㅚ"]: _V["ㅙ"], _V["ㅣ"]: _V["ㅕ"]}
    if vowel in swap:
        if vowel == _V["ㅣ"] and lead == 11:  # 이 (ㅇ lead) -> 여
            return head + _join(lead, _V["ㅕ"])
        return head + _join(lead, swap[vowel])
    if vowel == _V["ㅡ"]:
        new = _V["ㅏ"] if head and _bright(head[-1]) else _V["ㅓ"]
        return head + _join(lead, new)
    return None


# First-person offers / promises: "-겠습니다" is "-ㄹ게요" in 해요체 ("오늘은 제가 낼게요",
# "알려드릴게요", "깎아 드릴게요" in the organizer references), not "-겠어요" ("지불하겠어요"
# reads as a guess). Rewritten only when the speaker is clearly the subject: the humble
# "…드리겠습니다", or a first-person subject earlier in the clause. Everything else keeps
# "-겠어요": states ("알겠어요", "모르겠어요"), guesses about others ("비가 오겠어요",
# "좋겠어요"), honorific "-시겠-" and questions.
_FIRST_PERSON_SUBJECT = re.compile(r"(?:^|[\s,])(?:제가|저는|내가|나는|저희가|저희는|우리가)(?=[\s,])")
_NO_VOLITION = ("알", "모르", "좋", "싫", "있", "없", "같", "되", "괜찮", "힘들", "어렵", "쉽", "아프", "바쁘")
_T_L = 8  # ㄹ final


def _volitional(stem: str) -> str | None:
    """Verb stem before 겠 -> stem + ㄹ게 ("드리" -> "드릴게", "하" -> "할게", "먹" -> "먹을게");
    None when the form would need an irregular conjugation."""
    if not stem or any(stem.endswith(irr) for irr in _IRREGULAR_CONSONANT_STEMS):
        return None
    s = _split(stem[-1])
    if not s:
        return None
    lead, vowel, tail = s
    if tail == 0:
        return stem[:-1] + _join(lead, vowel, _T_L) + "게"
    if tail == _T_L:
        return stem + "게"
    return stem + "을게"


def _first_person_offer(word: str, before: str) -> str | None:
    """'…겠' word (the part before 습니다) -> '…ㄹ게' when the speaker promises or offers."""
    if not word.endswith("겠") or len(word) < 2:
        return None
    stem = word[:-1]
    if stem.endswith(("시", "으시", "셨", "았", "었", "였", "했")) or any(stem.endswith(v) for v in _NO_VOLITION):
        return None
    clause = re.split(r"[.?!]", before)[-1]
    if not (stem.endswith("드리") or _FIRST_PERSON_SUBJECT.search(clause)):
        return None
    return _volitional(stem)


# Set phrases that stay formal even in 해요체 speech ("감사합니다", "죄송합니다").
_FIXED = ("감사합", "죄송합", "실례합", "축하합", "환영합")
_END = r"(?=\s*(?:[.?!,~]|$))"
_SEUP = re.compile(r"([가-힣]+)습니(다|까)" + _END)
_BNI = re.compile(r"([가-힣]+)니(다|까)" + _END)
_SIPSIO = re.compile(r"([가-힣]*)십시오" + _END)


_PLEASE = re.compile(r"^제발[,\s]\s*(?=\S.*(?:주세요|세요|요)[.!?]?\s*$)")


def to_haeyo(text: str) -> str:
    # MT renders Vietnamese "Hãy ..." (a plain polite imperative) as "제발, ..." ("I beg you");
    # a request already ending in -(주)세요 is polite without it.
    text = _PLEASE.sub("", text or "")
    if not text or "니" not in text and "십시오" not in text:
        return text

    def _sipsio(m: re.Match) -> str:
        return m.group(1) + "세요"

    def _seup(m: re.Match) -> str:
        if m.group(2) == "다":
            offer = _first_person_offer(m.group(1), m.string[: m.start()])
            if offer:
                return offer + "요"
        new = _consonant_stem(m.group(1))
        return new + "요" if new else m.group(0)

    def _bni(m: re.Match) -> str:
        word = m.group(1)
        last = word[-1]
        s = _split(last)
        if not s or s[2] != _T_B or last == "습" or word.endswith(_FIXED):
            return m.group(0)
        stem = word[:-1] + _join(s[0], s[1])
        prev = word[-2] if len(word) >= 2 else ""
        if last == "입" and len(word) >= 2:  # noun + 입니다
            return word[:-1] + ("이에요" if _has_batchim(prev) else "예요")
        new = _vowel_stem(stem, prev)
        return new + "요" if new else m.group(0)

    text = _SIPSIO.sub(_sipsio, text)
    text = _SEUP.sub(_seup, text)
    return _BNI.sub(_bni, text)
