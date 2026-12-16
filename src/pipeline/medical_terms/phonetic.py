"""Language-neutral phonetic keys for drug names.

A Vietnamese speaker says "amoxicillin" as "a-mốc-xi-xi-lin" and "omeprazol" as
"ô-mê-pra-dôn"; PhoWhisper writes those syllables. Both the INN spelling and the
Vietnamese syllables are reduced to one rough sound key so they can be compared:

  amoxicillin       -> amoksisilin        a mốc xi xi lin -> amoksisilin
  omeprazole        -> omeprazon          ô mê pra dôn    -> omeprazon
  salbutamol        -> sanbutamon         xan bu ta mol   -> sanbutamon

Vietnamese syllables follow Vietnamese orthography (d = /z/, đ = /d/, x = /s/, final c =
/k/); Latin words follow INN/English rules (c before e/i/y = /s/, x = /ks/, silent final
e). Syllable-final l becomes n and pre-consonantal r is dropped because Vietnamese has no
such codas.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_VI_MARKS = set("ăâđêôơưĂÂĐÊÔƠƯ")
_VI_SYLLABLE = re.compile(
    r"^(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?"
    r"[aăâeêioôơuưy]{1,3}(?:ch|ng|nh|[cmnpt])?$"
)
_VOWELS = "aeiou"
_SPLIT = re.compile(r"[\s\-‐–_.]+")
_FINISH = (
    (re.compile(r"[^a-z]"), ""),
    (re.compile(r"(.)\1+"), r"\1"),
    (re.compile(r"l(?![aeiou])"), "n"),
    (re.compile(r"r(?![aeiou])"), ""),
    (re.compile(r"h(?![aeiou])"), ""),
    (re.compile(r"(.)\1+"), r"\1"),
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


@lru_cache(maxsize=65536)
def _has_vi_marks(token: str) -> bool:
    if any(ch in _VI_MARKS for ch in token):
        return True
    decomposed = unicodedata.normalize("NFD", token)
    return any(unicodedata.category(ch) == "Mn" for ch in decomposed)


def is_vietnamese_syllable(token: str) -> bool:
    """True for a token written as one Vietnamese syllable (with or without tone marks)."""
    low = unicodedata.normalize("NFC", token.casefold())
    base = _fold(low.replace("đ", "\x00")).replace("\x00", "đ")
    return bool(_VI_SYLLABLE.match(base)) or (_has_vi_marks(low) and len(low) <= 7)


def _vi_syllable_key(token: str) -> str:
    low = unicodedata.normalize("NFC", token.casefold())
    marked = _has_vi_marks(low)
    # "pờ", "gờ", "xờ": the schwa a Vietnamese speaker inserts to say a cluster.
    epenthetic = re.fullmatch(r"(ph|th|[bcdđgkpstvx])ờ", low)
    if epenthetic:
        low = epenthetic.group(1)
    low = low.replace("đ", "D")
    s = _fold(low)
    s = re.sub(r"^gi(?=[aeiouy])", "z", s)
    if marked:
        s = re.sub(r"^d", "z", s)
    s = s.replace("D", "d")
    s = re.sub(r"^ngh", "ng", s)
    s = re.sub(r"^gh", "g", s)
    s = re.sub(r"^ph", "f", s)
    s = re.sub(r"^th", "t", s)
    s = re.sub(r"^kh", "k", s)
    s = re.sub(r"^ch", "k", s)
    s = re.sub(r"^qu", "kw", s)
    s = re.sub(r"ch$", "k", s)
    s = re.sub(r"nh$", "n", s)
    s = s.replace("oa", "ua").replace("oe", "ue")
    s = s.replace("x", "s").replace("c", "k").replace("q", "k").replace("y", "i")
    return s


def _latin_word_key(token: str) -> str:
    s = _fold(unicodedata.normalize("NFC", token.casefold())).replace("đ", "d")
    s = re.sub(r"[^a-z]", "", s)
    if not s:
        return ""
    if len(s) > 4:
        s = re.sub(r"(?<=[^aeiou])e$", "", s)  # amlodipine -> amlodipin
    s = re.sub(r"^x", "s", s)
    s = s.replace("ph", "f").replace("th", "t").replace("ch", "k").replace("ck", "k")
    s = s.replace("qu", "kw").replace("q", "k")
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = s.replace("c", "k").replace("x", "ks").replace("y", "i").replace("w", "u")
    s = s.replace("j", "z")
    return s


@lru_cache(maxsize=65536)
def token_key(token: str) -> str:
    if not token:
        return ""
    if _has_vi_marks(token) or (len(token) <= 4 and is_vietnamese_syllable(token)):
        return _vi_syllable_key(token)
    return _latin_word_key(token)


def finish_key(raw: str) -> str:
    s = raw
    for pattern, replacement in _FINISH:
        s = pattern.sub(replacement, s)
    return s


def key_from_tokens(tokens: tuple) -> str:
    """Sound key of a span given as a tuple of word tokens (each token key is cached)."""
    keys = [token_key(t) for t in tokens]
    for index in range(len(keys) - 1):
        # "tọc va", "moóc phin": a final c stands for the r Vietnamese cannot end on.
        if (
            keys[index].endswith("k")
            and keys[index + 1][:1] not in ("", "s", "a", "e", "i", "o", "u")
            and _has_vi_marks(tokens[index])
        ):
            keys[index] = keys[index][:-1]
    return finish_key("".join(keys))


@lru_cache(maxsize=4096)
def phonetic_key(text: str) -> str:
    """Sound key of a word or multi-word span (tokens split on spaces and hyphens)."""
    return key_from_tokens(tuple(t for t in _SPLIT.split(text or "") if t))
