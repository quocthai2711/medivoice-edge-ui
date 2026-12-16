"""faster-whisper / CTranslate2 INT8 engine (``type: whisper_ct2``): the previous default
(PhoWhisper-small for Vietnamese, distil-small.en for English), kept as the fallback."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.pipeline.asr.base import ASRResult, register_engine_type, resolve_path


class WhisperCT2ASR:
    def __init__(self, spec: dict[str, Any], root: Path) -> None:
        self.language = str(spec.get("language", "vi"))
        self.model_dir = resolve_path(root, spec["model_dir"])
        if not (self.model_dir / "model.bin").is_file():
            raise FileNotFoundError(f"Missing CTranslate2 Whisper export: {self.model_dir / 'model.bin'}")
        self.name = str(spec.get("name") or self.model_dir.name)
        self.beam_size = int(spec.get("beam_size", 1))
        self.max_new_tokens = int(spec.get("max_new_tokens", 128))
        threads = int(spec.get("num_threads", 4))
        if spec.get("fast", False):
            from src.pipeline.fast_whisper_asr import FastWhisper

            self._model: Any = FastWhisper(
                self.model_dir,
                encoder_threads=threads,
                decoder_threads=int(spec.get("decoder_threads", threads)),
                window_mode=str(spec.get("window_mode", "adaptive")),
                initial_prompt=spec.get("initial_prompt") or None,
            )
        else:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(str(self.model_dir), device="cpu", compute_type="int8", cpu_threads=threads)
        self._lock = threading.Lock()

    @property
    def supports_hotwords(self) -> bool:
        return False

    def transcribe(self, audio: np.ndarray) -> ASRResult:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        t0 = time.perf_counter()
        with self._lock:
            segs, _info = self._model.transcribe(
                arr,
                language=self.language,
                task="transcribe",
                beam_size=self.beam_size,
                temperature=0.0,
                condition_on_previous_text=False,
                without_timestamps=True,
                vad_filter=False,
                max_new_tokens=self.max_new_tokens,
            )
            segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        conf = (
            min(1.0, math.exp(sum(s.avg_logprob for s in segs) / len(segs))) if segs else 0.0
        )
        return ASRResult(
            text=text,
            confidence=conf if text else 0.0,
            lang=self.language,
            engine=self.name,
            decode_ms=(time.perf_counter() - t0) * 1000.0,
        )


register_engine_type("whisper_ct2", WhisperCT2ASR)
