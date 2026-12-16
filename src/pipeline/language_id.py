"""Spoken language ID restricted to the active language pair, with a tiny multilingual Whisper
(CTranslate2, whisper-tiny: vi, en, zh, ko and 95 more languages).

The ASR engines are monolingual, so the app must know which of the pair's two languages was
spoken before transcribing. whisper-tiny's language-token probabilities, restricted to the
pair, decide it from one short encoder pass (~0.1 s on the laptop).

Pair decisions use ``share = P(a) / (P(a) + P(b))`` for the pair ``(a, b)`` and a per-pair
threshold: ``a`` wins when ``share >= threshold``. Pairs are written ``"vi-en"``,
``"vi-zh"``, ``"vi-ko"`` (order matters: the threshold is on the first language).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

SAMPLE_RATE = 16000
SUPPORTED_LANGS = ("vi", "en", "zh", "ko")
# Calibrated on the BTC samples (12/11/2026): English clips scored P(vi|vi,en) <= 0.039,
# Vietnamese clips >= 0.099, so 0.06 sits between them on a log scale; 0.5 misread two
# Vietnamese clips containing English terms. Other pairs: see docs/submission/ASR_RESULTS_2026-11.md.
DEFAULT_THRESHOLDS = {"vi-en": 0.06, "vi-zh": 0.5, "vi-ko": 0.5}


def pair_key(pair: Iterable[str]) -> str:
    a, b = tuple(pair)
    return f"{a}-{b}"


class SpokenLanguageID:
    def __init__(
        self,
        model_dir: str | Path,
        cpu_threads: int = 4,
        window_seconds: float = 10.0,
        vi_threshold: float = 0.06,
        thresholds: dict[str, float] | None = None,
    ) -> None:
        """``vi_threshold``: P(vi | vi or en) above which a vi/en utterance is Vietnamese
        (kept for the old API; same as ``thresholds["vi-en"]``)."""
        self.model_dir = Path(model_dir)
        self.cpu_threads = int(cpu_threads)
        self.window_seconds = float(window_seconds)
        self.vi_threshold = float(vi_threshold)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self.thresholds["vi-en"] = self.vi_threshold
        if thresholds:
            self.thresholds.update({str(k): float(v) for k, v in thresholds.items()})
        self._model: Any = None
        self._features: Any = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        import ctranslate2
        from faster_whisper.feature_extractor import FeatureExtractor

        if not (self.model_dir / "model.bin").is_file():
            raise FileNotFoundError(f"Missing language-ID model: {self.model_dir / 'model.bin'}")
        self._model = ctranslate2.models.Whisper(
            str(self.model_dir), device="cpu", compute_type="int8", intra_threads=self.cpu_threads
        )
        self._features = FeatureExtractor(chunk_length=int(max(1, round(self.window_seconds))))
        self.language_probs(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up

    def language_probs(self, audio: np.ndarray) -> dict[str, float]:
        """Whisper's language-token probabilities for the start of the utterance, keyed by
        bare code ("vi", "en", ...)."""
        import ctranslate2

        if self._model is None:
            raise RuntimeError("language ID not loaded")
        n = int(self.window_seconds * SAMPLE_RATE)
        clip = np.asarray(audio, dtype=np.float32).reshape(-1)[:n]
        mel = self._features(clip)  # padded to the window inside the extractor
        frames = int(self.window_seconds * 100)
        mel = mel[:, :frames]
        if mel.shape[1] < frames:
            mel = np.pad(mel, ((0, 0), (0, frames - mel.shape[1])))
        encoded = self._model.encode(ctranslate2.StorageView.from_array(mel[np.newaxis].astype(np.float32)))
        results = self._model.detect_language(encoded)[0]
        return {str(tok).strip("<|>"): float(p) for tok, p in results}

    def detect_pair(self, audio: np.ndarray, pair: Iterable[str] = ("vi", "en")) -> tuple[str, float]:
        """Return (spoken language, share of the pair's FIRST language) for ``pair = (a, b)``."""
        a, b = tuple(pair)
        probs = self.language_probs(audio)
        return self.decide(probs, (a, b))

    def decide(self, probs: dict[str, float], pair: Iterable[str]) -> tuple[str, float]:
        a, b = tuple(pair)
        pa, pb = float(probs.get(a, 0.0)), float(probs.get(b, 0.0))
        total = pa + pb
        share = pa / total if total > 0 else 0.5
        thr = self.thresholds.get(pair_key((a, b)))
        if thr is None:
            rev = self.thresholds.get(pair_key((b, a)))
            thr = 1.0 - rev if rev is not None else 0.5
        return (a if share >= thr else b), share

    def detect(self, audio: np.ndarray) -> tuple[str, float]:
        """Return ("vi" | "en", P(vi) among {vi, en}) (old vi/en API)."""
        return self.detect_pair(audio, ("vi", "en"))
