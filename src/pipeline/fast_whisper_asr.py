"""Low-latency Whisper decoding for small ARM boards (CTranslate2 directly).

Two changes versus ``faster_whisper.WhisperModel.transcribe`` measured on the RB3 Gen 2
(QCS6490, 4 x Cortex-A78) with the BTC sample WAVs:

* **Window fitted to the utterance.** Whisper pads every input to 30 s, so the encoder costs
  the same for a 4 s sentence as for a 29 s one. Encoding a 10/15/20 s window instead
  (never shorter than 10 s: below that the model degenerates) cut PhoWhisper-small's encoder
  from ~3.1 s to ~0.7 s with the same WER on the samples.
* **Separate thread counts for encoder and decoder.** The encoder is a few large matrix
  products and scales to 4 threads; the token-by-token decoder is faster on 2 threads on this
  SoC (cross-cluster synchronisation). Two CTranslate2 instances of the same small model are
  loaded, one per stage (~+250 MB for PhoWhisper-small INT8).

``transcribe`` mirrors the subset of the faster-whisper API the desktop worker uses: it
returns ``(segments, info)`` where each segment has ``text`` and ``avg_logprob``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
WINDOWS = (10, 15, 20, 30)


@dataclass
class _Segment:
    text: str
    avg_logprob: float


def pick_window(seconds: float, mode: str = "adaptive") -> int:
    """Smallest window in WINDOWS that holds the audio with >= 1 s to spare."""
    if mode != "adaptive":
        return 30
    for window in WINDOWS:
        if seconds <= window - 1:
            return window
    return 30


class FastWhisper:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        encoder_threads: int = 4,
        decoder_threads: int = 2,
        window_mode: str = "adaptive",
        beam_size: int = 1,
        initial_prompt: str | None = None,
    ) -> None:
        import ctranslate2
        import tokenizers
        from faster_whisper.feature_extractor import FeatureExtractor

        self.model_dir = Path(model_dir)
        self.window_mode = window_mode
        self.beam_size = int(beam_size)
        self.initial_prompt = initial_prompt
        self._encoder = ctranslate2.models.Whisper(
            str(self.model_dir), device="cpu", compute_type="int8", intra_threads=int(encoder_threads)
        )
        if int(decoder_threads) == int(encoder_threads):
            self._decoder = self._encoder
        else:
            self._decoder = ctranslate2.models.Whisper(
                str(self.model_dir), device="cpu", compute_type="int8", intra_threads=int(decoder_threads)
            )
        self._tok = tokenizers.Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        # large-v3 / turbo / distil-large-v3.x use 128 mel bins, the older models 80.
        self._features = FeatureExtractor(feature_size=int(getattr(self._encoder, "n_mels", 80) or 80))
        self.multilingual = self._tok.token_to_id("<|vi|>") is not None
        self._eot = self._tok.token_to_id("<|endoftext|>")
        self._fallback: Any = None

    def _prompt(self, language: str) -> list[int]:
        ids: list[int] = []
        context = (self.initial_prompt or "").strip()
        if context:
            # Whisper "previous text" conditioning biases the vocabulary toward these words.
            ids.append(self._tok.token_to_id("<|startofprev|>"))
            ids += self._tok.encode(" " + context, add_special_tokens=False).ids[-120:]
        tokens = ["<|startoftranscript|>"]
        if self.multilingual:
            tokens += [f"<|{language}|>", "<|transcribe|>"]
        tokens.append("<|notimestamps|>")
        return ids + [self._tok.token_to_id(t) for t in tokens]

    def transcribe(
        self,
        audio: np.ndarray,
        language: str = "vi",
        max_new_tokens: int = 128,
        beam_size: int | None = None,
        **_: Any,
    ):
        import ctranslate2

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        seconds = audio.size / SAMPLE_RATE
        if seconds > 29.0:
            # Long input: let faster-whisper chunk it the usual way.
            if self._fallback is None:
                from faster_whisper import WhisperModel

                self._fallback = WhisperModel(str(self.model_dir), device="cpu", compute_type="int8")
            return self._fallback.transcribe(
                audio, language=language, beam_size=1, without_timestamps=True,
                condition_on_previous_text=False, max_new_tokens=max_new_tokens,
            )
        window = pick_window(seconds, self.window_mode)
        frames = window * 100
        mel = self._features(audio)[:, :frames]
        if mel.shape[1] < frames:
            mel = np.pad(mel, ((0, 0), (0, frames - mel.shape[1])))
        encoded = self._encoder.encode(
            ctranslate2.StorageView.from_array(np.ascontiguousarray(mel[np.newaxis], dtype=np.float32))
        )
        result = self._decoder.generate(
            encoded,
            [self._prompt(language)],
            beam_size=int(beam_size or self.beam_size),
            max_length=max_new_tokens,
            return_scores=True,
            suppress_blank=True,
            suppress_tokens=[-1],
        )[0]
        ids = [i for i in result.sequences_ids[0] if i != self._eot]
        text = self._tok.decode(ids, skip_special_tokens=True).strip()
        score = float(result.scores[0]) if result.scores else -1.0
        if not math.isfinite(score):
            score = -1.0
        return [_Segment(text=text, avg_logprob=score)] if text else [], {"window_s": window}
