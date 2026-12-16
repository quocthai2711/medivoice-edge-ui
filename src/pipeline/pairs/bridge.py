"""Glue between the app worker (src/desktop/pipeline_client.py) and ``PairEngines``.

* ``PairASREngine`` exposes a pairs recogniser (SenseVoice zh/ko) as an ``ASREngine`` of
  ``src.pipeline.asr`` so the worker's ``PairSpeechRecognizer`` routes zh/ko exactly like vi/en:
  language ID restricted to the active pair, dual decoding when unsure, transcript finalisation.
* ``RouterASRDelegate`` is the opposite direction: the router's Vietnamese engine (gipformer)
  handed to ``PairEngines(delegates={"asr": {"vi": ...}})`` so Vietnamese is never loaded twice.
* ``release_language`` drops the per-language recogniser / voice of a pair that is no longer
  active (switching VI-ZH -> VI-KO keeps one SenseVoice session, not two).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.pipeline.asr.base import ASRResult

SENSEVOICE_LABEL = "SenseVoice-Small INT8"


class PairASREngine:
    """``ASREngine`` for one zh/ko language backed by ``PairEngines.transcribe``."""

    supports_hotwords = False
    punctuated = True  # SenseVoice ITN restores punctuation and digits
    model_type = "sensevoice"

    def __init__(self, pairs: Any, language: str, *, name: str = SENSEVOICE_LABEL) -> None:
        self.pairs = pairs
        self.language = language
        self.name = name

    def transcribe(self, audio: np.ndarray) -> ASRResult:
        t0 = time.perf_counter()
        res = self.pairs.transcribe(np.asarray(audio, dtype=np.float32).reshape(-1), self.language)
        text = str(res.get("text") or "").strip()
        return ASRResult(
            text=text,
            confidence=float(res.get("confidence") or 0.0) if text else 0.0,
            lang=self.language,
            engine=self.name,
            decode_ms=float(res.get("ms") or (time.perf_counter() - t0) * 1000.0),
            extra={"detected": res.get("language")},
        )

    def detect_language(self, audio: np.ndarray) -> tuple[str, str]:
        """SenseVoice's own language ID for the router's ``lid.verify`` (auto mode)."""
        asr = self.pairs._asr(self.language)  # noqa: SLF001
        det = getattr(asr, "detect_language", None)
        if not callable(det):
            return "", ""
        return det(np.asarray(audio, dtype=np.float32).reshape(-1))

    def load(self) -> None:
        asr = self.pairs._asr(self.language)  # noqa: SLF001 - PairEngines builds lazily
        loader = getattr(asr, "load", None)
        if callable(loader):
            try:
                loader(langs=(self.language,))
            except TypeError:
                loader()


class RouterASRDelegate:
    """``transcribe(audio, lang) -> dict`` over the worker router's engine for ``lang``."""

    def __init__(self, router: Any, language: str = "vi") -> None:
        self.router = router
        self.language = language

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> dict[str, Any]:
        code = lang or self.language
        res = self.router.transcribe(audio, code, pair=(code, code))
        return {
            "text": res.get("text", ""),
            "confidence": res.get("confidence", 0.0),
            "avg_logprob": None,
            "ms": res.get("decode_ms", 0.0),
            "language": code,
        }


def release_language(pairs: Any, language: str) -> None:
    """Free the zh/ko-specific sessions of ``language`` (models load again on demand)."""
    if pairs is None:
        return
    try:
        asr = pairs._asr(language)  # noqa: SLF001
        recs = getattr(asr, "_rec", None)
        if isinstance(recs, dict):
            recs.pop(language, None)
            recs.pop("auto", None)  # language-ID session (router lid.verify)
    except Exception:
        pass
    try:  # MT models only this language's directions use (VI<->KO consensus: NLLB + VinAI)
        if hasattr(pairs, "release_mt"):
            pairs.release_mt(language)
    except Exception:
        pass
    try:
        spec = dict((pairs.cfg.get("tts") or {}).get(language) or {})
        if spec.get("family") in (None, "vieneu") or language in pairs.delegates.get("tts", {}):
            return
        if spec.get("family") == "supertonic":
            spec.pop("lang", None)  # one Supertonic instance is shared by its languages
        from src.pipeline.pairs import _spec_key  # noqa: PLC0415

        inst = pairs._instances.pop(("tts", _spec_key(spec)), None)  # noqa: SLF001
        if inst is not None and hasattr(inst, "close"):
            inst.close()
    except Exception:
        pass
