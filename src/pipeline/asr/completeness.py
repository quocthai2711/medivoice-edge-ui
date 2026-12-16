"""Is the transcript of the speech so far a finished sentence? (semantic endpointing)

Used at a pause inside an utterance: a sentence that ends in a conjunction, preposition,
article, possessive or filler ("and", "the", "um", "của", "và", "thì") is still going, so the
endpointer waits longer instead of cutting it; anything else may end after a short silence.
Deliberately lexical and cheap: it runs on the transcript the app needs anyway.
"""

from __future__ import annotations

import re
import unicodedata

_EN_CONTINUE = frozenset(
    """
    a an the and or but nor so because since as if though although unless until while whereas
    than of to into onto between during upon via per toward towards
    my your our their its whose whether
    um uh er erm uhm hmm mm ah eh
    """.split()
)
# Sentence-final prepositions are normal in English ("Where are you from?", "Come in."), so
# only words that almost never end a sentence are listed.
# Words a Vietnamese sentence rarely ends with: conjunctions, prepositions, classifiers,
# quantifiers, auxiliaries, fillers. Question/answer particles (không, chưa, à, nhé, ạ, rồi,
# được, đâu, gì, nào) are NOT here: they end sentences.
_VI_CONTINUE = frozenset(
    """
    và với nhưng mà thì là của để cho vì nên nếu khi hay hoặc như rằng
    các những một mỗi mọi vài mấy cái chiếc
    rất hơi khá cũng đã sẽ đang vẫn chỉ
    ở tại từ bằng bị do tuy dù
    ừm ờ ơ
    """.split()
)
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+", re.UNICODE)


def looks_complete(text: str, lang: str, *, min_words: int = 2) -> str | None:
    """Return "complete", "incomplete" or None (no opinion: empty / unsupported language)."""
    text = unicodedata.normalize("NFC", str(text or "")).strip()
    if not text:
        return None
    if lang not in ("vi", "en"):
        return None
    stripped = text.rstrip()
    if stripped.endswith((",", ";", ":", "-", "…", "...")):
        return "incomplete"
    words = [w.casefold() for w in _WORD.findall(stripped)]
    if len(words) < min_words:
        # "Được." / "Yes." can be whole answers, but one word at a pause is more often the
        # start of a sentence ("Okay, ..."): wait for the normal end-of-speech silence.
        return None
    last = words[-1]
    if lang == "en":
        return "incomplete" if last in _EN_CONTINUE else "complete"
    return "incomplete" if last in _VI_CONTINUE else "complete"
