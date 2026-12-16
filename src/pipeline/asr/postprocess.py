"""Turn raw recogniser output into the cased, punctuated sentence the MT models expect.

Transducers (Zipformer) emit lower-case words without punctuation; VinAI Translate was
trained on cased, punctuated text (+1.0 BLEU VI->EN from sentence casing alone, 12/11/2026),
so Vietnamese transcripts get the question mark restored from the sentence's own question
words, a full stop otherwise, and sentence casing.

``finalize_transcript`` is also the single place where the medical-term corrector of
``src.pipeline.medical_terms`` (owned by the terms agent) is applied to the final text.
"""

from __future__ import annotations

import os
import re
from typing import Any

from src.pipeline import asr_engine as _asr_engine
from src.pipeline.asr_engine import restore_vi_question_mark

# Generic Vietnamese clean-ups from asr_engine (filler removal etc.). Read leniently: the
# integration owner of asr_engine.py is removing the BTC-sentence-specific rules, and this
# module must keep working whether the tuple shrinks, is renamed or disappears.
_VI_ASR_REPLACEMENTS = tuple(getattr(_asr_engine, "_VI_ASR_REPLACEMENTS", ()) or ())

_SENTENCE_START = re.compile(r"(^|[.!?]\s+)(\w)")
_TERMINAL = ("." , "?", "!", "…")
_FINAL_QUESTION_A = re.compile(r"\w\s+([àÀ])\?$")
_SPACE_BEFORE_MARK = re.compile(r"\s+([?.!…,;:])")


def sentence_case(text: str) -> str:
    return _SENTENCE_START.sub(lambda m: m.group(1) + m.group(2).upper(), text)


def _apply_term_corrections(text: str, lang: str) -> tuple[str, list[Any]]:
    # ---------------------------------------------------------------------------------
    # MEDICAL TERM CORRECTION HOOK (terms agent: src/pipeline/medical_terms).
    # correct_asr_terms(text, lang) -> (text, hits) runs on every final transcript of
    # every engine. Before that module exists this is a no-op.
    # ---------------------------------------------------------------------------------
    try:
        from src.pipeline.medical_terms import correct_asr_terms  # type: ignore[attr-defined]
    except ImportError:
        return text, []
    try:
        corrected, hits = correct_asr_terms(text, lang)
    except Exception:  # a corrector bug must never lose the transcript
        return text, []
    return (corrected if isinstance(corrected, str) and corrected.strip() else text), list(hits or [])


def finalize_transcript(
    text: str, lang: str, *, punctuated: bool, apply_terms: bool = True
) -> tuple[str, list[Any]]:
    """Return (final transcript, medical-term hits).

    ``punctuated``: the engine already emits casing/punctuation (Whisper, Parakeet), so only
    the shared clean-ups run. ``apply_terms=False`` skips the drug-name corrector (evaluation
    of the raw recogniser output only).
    """
    text = " ".join(str(text or "").split()).strip()
    if not text:
        return "", []
    if lang == "vi":
        if not punctuated:
            text = text.lower()
        text = restore_vi_question_mark(text)
        legacy = os.environ.get("MEDIVOICE_VI_QUESTION_RULES", "").strip().lower() == "legacy"
        # "à" closing a question is the question particle ("anh đến lần đầu à?"), not a
        # hesitation: keep it through the filler clean-up (28/11/2026; before, the sentence
        # came out as "Anh đến lần đầu ?").
        final_a = None if legacy else _FINAL_QUESTION_A.search(text)
        if final_a:
            text = text[: final_a.start(1)] + "\x00" + text[final_a.end(1):]
        for pattern, replacement in _VI_ASR_REPLACEMENTS:
            text = pattern.sub(replacement, text)
        if final_a:
            text = text.replace("\x00", final_a.group(1))
        text = " ".join(text.split()).strip()
        if not legacy:
            text = _SPACE_BEFORE_MARK.sub(r"\1", text)
            if not re.search(r"\w", text):
                return "", []  # only a hesitation ("à", "ờ") was said
        if text and not punctuated and not text.endswith(_TERMINAL):
            text += "."
        text = sentence_case(text)
    elif not punctuated and text:
        text = sentence_case(text.lower())
        if not text.endswith(_TERMINAL):
            text += "."
    if not text:
        return "", []
    if not apply_terms:
        return text, []
    return _apply_term_corrections(text, lang)
