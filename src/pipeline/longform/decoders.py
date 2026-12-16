"""Speech recognisers for the long-passage segmenter.

* ``TransducerDecoder``: a sherpa-onnx transducer built in this process from the same
  ``asr.engines.<lang>`` spec the app uses (gipformer for Vietnamese, Parakeet for English:
  same model files, beam search, drug hotwords). It returns the words **with their start
  times** (token timestamps), which lets the segmenter cut the audio exactly between two
  sentences. The worker process cannot return timestamps through its public
  ``transcribe_audio`` reply, hence this in-process copy (gipformer: ~185 MB RAM; Parakeet:
  ~800 MB, loaded only when English is the source of a long passage).
* ``WorkerDecoder``: any language through ``client.transcribe_audio`` (the worker the app
  already runs: SenseVoice for Chinese / Korean). Text only; the segmenter spreads the words
  over the voiced frames and removes the words repeated by the overlapping next decode.
* ``ScriptedDecoder``: words of a known script by time (tests, fake mode).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.pipeline.longform.segmenter import DecodeResult, Word

SAMPLE_RATE = 16000
_CJK = ("zh", "ja")


def split_units(text: str, lang: str) -> list[str]:
    """Words for the segmenter: whitespace words; for Chinese one unit per character with
    punctuation kept on the character before it."""
    text = " ".join(str(text or "").split())
    if lang not in _CJK:
        return text.split()
    units: list[str] = []
    for ch in text:
        if ch.isspace():
            continue
        if units and not ch.isalnum():
            units[-1] += ch
        else:
            units.append(ch)
    return units


def join_units(words: Sequence[str], lang: str) -> str:
    return ("" if lang in _CJK else " ").join(words).strip()


def tokens_to_words(tokens: Sequence[str], times: Sequence[float], offset_s: float, *, lower: bool) -> list[Word]:
    """sherpa-onnx tokens (a leading space starts a new word, BPE pieces continue it) to
    words with the start time of their first token."""
    words: list[Word] = []
    for k, tok in enumerate(tokens):
        tok = str(tok).replace("▁", " ")
        t = float(times[k]) if k < len(times) else (words[-1].start - offset_s if words else 0.0)
        piece = tok.strip()
        if not piece:
            continue
        if lower:
            piece = piece.lower()
        starts_word = tok.startswith(" ") or not words
        if not starts_word and not piece[0].isalnum() and words:
            words[-1].text += piece  # punctuation (Parakeet) belongs to the word before
            continue
        if starts_word:
            words.append(Word(piece, offset_s + t))
        else:
            words[-1].text += piece
    return words


class TransducerDecoder:
    """Decode with an in-process sherpa-onnx transducer engine (``SherpaTransducerASR``)."""

    def __init__(self, engine: Any, lang: str) -> None:
        from src.pipeline.asr.router import engine_is_punctuated  # noqa: PLC0415

        self.engine = engine
        self.lang = lang
        self.punctuated = engine_is_punctuated(engine)
        self.name = str(getattr(engine, "name", "asr"))
        self.last_confidence: float | None = None
        self._lock = threading.Lock()

    def decode(self, audio: np.ndarray, offset_s: float) -> DecodeResult:
        from src.pipeline.asr.base import mean_prob, normalize_gain  # noqa: PLC0415

        eng = self.engine
        rec = getattr(eng, "_recognizer", None)
        t0 = time.perf_counter()
        if rec is None or audio.size < 1600:
            if audio.size < 1600:
                return DecodeResult([], "", 0.0, self.name)
            res = eng.transcribe(audio)
            words = [Word(w, offset_s, timed=False) for w in split_units(res.text, self.lang)]
            return DecodeResult(words, res.text, (time.perf_counter() - t0) * 1000.0, self.name, res.confidence)
        samples = normalize_gain(audio)
        lock = getattr(eng, "_lock", None) or self._lock
        hot = getattr(eng, "_hotwords", "")
        with lock:
            if hot and getattr(eng, "supports_hotwords", False):
                stream = rec.create_stream(hotwords=hot)
            else:
                stream = rec.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            rec.decode_stream(stream)
            r = stream.result
        lower = bool(getattr(eng, "uppercase_vocab", False))
        words = tokens_to_words(list(r.tokens or []), list(r.timestamps or []), offset_s, lower=lower)
        text = " ".join(w.text for w in words)
        conf = mean_prob(getattr(r, "ys_log_probs", []) or [])
        if len(words) >= 3:
            self.last_confidence = conf
        return DecodeResult(words, text, (time.perf_counter() - t0) * 1000.0, self.name, conf)


def build_transducer_decoder(lang: str, root: Path, *, threads: int = 2,
                             on_loading: Callable[[str, str], None] | None = None) -> TransducerDecoder | None:
    """The app's configured engine for ``lang`` (configs/pipeline_config.yaml asr.engines),
    or None when it is not a sherpa transducer / cannot be loaded."""
    import yaml  # noqa: PLC0415

    import src.pipeline.asr  # noqa: F401,PLC0415  (registers engine types)
    from src.pipeline.asr.base import create_engine  # noqa: PLC0415
    from src.pipeline.asr.router import DEFAULT_ENGINES  # noqa: PLC0415

    try:
        cfg = yaml.safe_load((root / "configs" / "pipeline_config.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        cfg = {}
    spec = dict(((cfg.get("asr") or {}).get("engines") or {}).get(lang) or DEFAULT_ENGINES.get(lang) or {})
    if spec.get("type") != "sherpa_transducer":
        return None
    spec.update(language=lang, num_threads=int(threads))
    if on_loading:
        on_loading(lang, Path(str(spec.get("model_dir", ""))).name)
    try:
        engine = create_engine(spec, root)
    except Exception as exc:
        print(f"[longform] in-process ASR for {lang} unavailable: {type(exc).__name__}: {exc}", flush=True)
        return None
    return TransducerDecoder(engine, lang)


class WorkerDecoder:
    """Text-only decoding through the app's worker (``client.transcribe_audio``)."""

    def __init__(self, client: Any, lang: str, pair: tuple[str, str], *, lock: Any = None,
                 timeout: float = 30.0, punctuated: bool | None = None) -> None:
        self.client = client
        self.lang = lang
        self.pair = pair
        self.lock = lock or threading.RLock()
        self.timeout = timeout
        # The worker finalises transcripts (Vietnamese gets a closing full stop it did not
        # hear), so only zh / ko / en punctuation is trusted.
        self.punctuated = (lang in ("zh", "ko", "en")) if punctuated is None else punctuated
        self.name = "worker"

    def decode(self, audio: np.ndarray, offset_s: float) -> DecodeResult:
        if audio.size < 1600:
            return DecodeResult([], "", 0.0, self.name)
        t0 = time.perf_counter()
        with self.lock:
            res = self.client.transcribe_audio(audio, lang=self.lang, timeout=self.timeout, pair=self.pair)
        text = str(res.get("text") or "").strip() if res.get("ok") else ""
        if self.lang == "vi" and text.endswith("."):
            text = text[:-1]
        words = [Word(w, offset_s, timed=False) for w in split_units(text, self.lang)]
        self.name = str(res.get("engine") or "worker")
        return DecodeResult(words, text, (time.perf_counter() - t0) * 1000.0, self.name, res.get("confidence"))


class ScriptedDecoder:
    """Returns the words of ``script`` [(word, start_s)] that start inside the decoded audio.
    ``timed=False`` drops the times (like WorkerDecoder); ``ms`` is a simulated cost."""

    def __init__(self, script: Sequence[tuple[str, float]], lang: str = "vi", *, punctuated: bool = False,
                 timed: bool = True, ms: float = 0.0, sleep: bool = False) -> None:
        self.script = [(str(w), float(t)) for w, t in script]
        self.lang = lang
        self.punctuated = punctuated
        self.timed = timed
        self.ms = ms
        self.sleep = sleep
        self.name = "scripted"
        self.calls: list[tuple[float, float]] = []

    def decode(self, audio: np.ndarray, offset_s: float) -> DecodeResult:
        end = offset_s + audio.size / SAMPLE_RATE
        self.calls.append((offset_s, end))
        if self.sleep and self.ms:
            time.sleep(self.ms / 1000.0)
        # A word is heard once most of it is inside the window (its start + 0.1 s).
        words = [Word(w, t if self.timed else offset_s, timed=self.timed)
                 for w, t in self.script if offset_s - 0.02 <= t and t + 0.1 <= end]
        return DecodeResult(words, " ".join(w.text for w in words), self.ms, self.name)


class ScriptedVAD:
    """Speech probability from known speech intervals [(start_s, end_s)] (tests, fake mode)."""

    kind = "scripted"

    def __init__(self, intervals: Sequence[tuple[float, float]]) -> None:
        self.intervals = sorted((float(a), float(b)) for a, b in intervals)
        self.reset()

    def reset(self) -> None:
        self._k = 0

    def prob(self, _frame: np.ndarray) -> float:
        t = (self._k + 0.5) * 512 / SAMPLE_RATE
        self._k += 1
        return 0.95 if any(a <= t < b for a, b in self.intervals) else 0.02
