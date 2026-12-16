"""Speech recognition for the VI<->ZH / VI<->KO pairs.

- ``SenseVoiceASR``: SenseVoice-Small int8 through sherpa-onnx (zh/en/ja/ko/yue, CTC,
  non-autoregressive: one encoder pass per utterance, with inverse text normalisation so
  numbers come out as digits and punctuation is restored).
- ``WhisperASR``: any multilingual Whisper exported for CTranslate2, decoded through the
  project's ``FastWhisper`` (window fitted to the utterance). Used for Vietnamese
  (PhoWhisper, shared with the VI<->EN stack) and as a zh/ko alternative.

Both return ``{"text", "confidence", "avg_logprob", "ms", "language"}``.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def _as_audio(audio) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("empty audio")
    return audio


class SenseVoiceASR:
    family = "sensevoice"

    def __init__(self, model_dir: str | Path, n_threads: int = 4, use_itn: bool = True,
                 model_file: str = "model.int8.onnx"):
        self.model_dir = Path(model_dir)
        self.n_threads = int(n_threads)
        self.use_itn = bool(use_itn)
        self.model_file = model_file
        self._rec: dict[str, object] = {}
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return bool(self._rec)

    def _recognizer(self, lang: str):
        # sherpa-onnx fixes the SenseVoice language hint per recognizer; one per language.
        rec = self._rec.get(lang)
        if rec is None:
            model = self.model_dir / self.model_file
            tokens = self.model_dir / "tokens.txt"
            for p in (model, tokens):
                if not p.is_file():
                    raise FileNotFoundError(f"Missing SenseVoice artifact: {p}")
            import sherpa_onnx

            from src.pipeline.native_path import native_path

            rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=native_path(model), tokens=native_path(tokens), num_threads=self.n_threads,
                use_itn=self.use_itn, language=lang if lang in ("zh", "en", "ja", "ko", "yue") else "auto",
                debug=False,
            )
            self._rec[lang] = rec
        return rec

    def load(self, langs=("zh", "ko")) -> None:
        for lang in langs:
            self._recognizer(lang)

    def detect_language(self, audio) -> tuple[str, str]:
        """(language SenseVoice detects in auto mode, its transcript): a second language-ID
        opinion for the app's router (its own recogniser session, ~0.1-0.2 s)."""
        res = self.transcribe(audio, "auto")
        return str(res.get("language") or ""), str(res.get("text") or "")

    def transcribe(self, audio, lang: str) -> dict:
        audio = _as_audio(audio)
        start = time.perf_counter()
        with self._lock:
            rec = self._recognizer(lang)
            stream = rec.create_stream()
            stream.accept_waveform(SAMPLE_RATE, audio)
            rec.decode_stream(stream)
            result = stream.result
        text = (result.text or "").strip()
        detected = (getattr(result, "lang", "") or "").strip("<|>") or lang
        # SenseVoice (CTC) exposes no sequence log-prob through sherpa-onnx; report the
        # detected-language agreement as the confidence signal instead.
        conf = 1.0 if detected in (lang, "") else 0.5
        return {"text": text, "confidence": conf if text else 0.0, "avg_logprob": None,
                "ms": (time.perf_counter() - start) * 1000, "language": detected}


class WhisperASR:
    family = "whisper"

    def __init__(self, model_dir: str | Path, encoder_threads: int = 4, decoder_threads: int = 2,
                 beam_size: int = 1, initial_prompt: str | None = None):
        self.model_dir = Path(model_dir)
        self.encoder_threads = int(encoder_threads)
        self.decoder_threads = int(decoder_threads)
        self.beam_size = int(beam_size)
        self.initial_prompt = initial_prompt
        self._fw = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._fw is not None

    def load(self, langs=()) -> None:
        if self._fw is not None:
            return
        if not (self.model_dir / "model.bin").is_file():
            raise FileNotFoundError(f"Missing Whisper CT2 model: {self.model_dir / 'model.bin'}")
        from src.pipeline.fast_whisper_asr import FastWhisper

        self._fw = FastWhisper(self.model_dir, encoder_threads=self.encoder_threads,
                               decoder_threads=self.decoder_threads, beam_size=self.beam_size,
                               initial_prompt=self.initial_prompt)

    def transcribe(self, audio, lang: str) -> dict:
        audio = _as_audio(audio)
        self.load()
        start = time.perf_counter()
        with self._lock:
            segments, _info = self._fw.transcribe(audio, language=lang)
            segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        if lang in ("zh", "ko", "ja"):
            text = text.replace(" ", "") if lang == "zh" else text
        logps = [float(s.avg_logprob) for s in segments if s.avg_logprob is not None]
        avg = sum(logps) / len(logps) if logps else None
        conf = math.exp(avg) if avg is not None and math.isfinite(avg) else 0.0
        return {"text": text, "confidence": conf if text else 0.0, "avg_logprob": avg,
                "ms": (time.perf_counter() - start) * 1000, "language": lang}


ASR_BACKENDS = {"sensevoice": SenseVoiceASR, "whisper": WhisperASR}


def build_asr(spec: dict, root: Path):
    spec = dict(spec)
    family = spec.pop("family")
    spec["model_dir"] = root / spec.pop("path")
    return ASR_BACKENDS[family](**spec)
