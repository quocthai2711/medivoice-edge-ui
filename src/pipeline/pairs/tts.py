"""Text-to-speech for zh / ko (and a Vietnamese delegate) through sherpa-onnx.

Backends (one ``SherpaTTS`` instance per voice):

- ``melo``      VITS MeloTTS zh_en (MIT), Mandarin + embedded English words.
- ``kokoro``    Kokoro-82M multi-lang v1.1 int8 (Apache-2.0), Mandarin voices.
- ``piper``     Piper zh_CN voices (VITS).
- ``supertonic``Supertonic 3 int8 (OpenRAIL-M), 31 languages incl. ko and vi.

``stream(text)`` synthesizes clause by clause so playback can start on the first clause;
``synthesize(text)`` returns the whole utterance.
"""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Iterator

import numpy as np

# A clause ends at CJK/Latin clause punctuation ('.' and ':' only before a space or the end,
# so decimals and times stay whole), keeping the trailing whitespace with the clause.
_CLAUSE = re.compile(r".+?(?:[。！？；!?;，,、：]|[.:](?=\s|$)|$)\s*", re.S)


def split_clauses(text: str, min_chars: int = 6) -> list[str]:
    """Split at clause punctuation, merging pieces shorter than ``min_chars`` characters."""
    raw = [m.group(0) for m in _CLAUSE.finditer(text.strip()) if m.group(0)]
    out: list[str] = []
    buf = ""
    for piece in raw:
        buf += piece
        if len(buf.strip()) >= min_chars:
            out.append(buf)
            buf = ""
    if buf.strip():
        if out:
            out[-1] += buf
        else:
            out.append(buf)
    return [p.strip() for p in out if p.strip()] or [text]


class SherpaTTS:
    def __init__(self, kind: str, model_dir: str | Path, n_threads: int = 2, sid: int = 0,
                 speed: float = 1.0, lang: str | None = None, num_steps: int = 5,
                 voice_file: str | None = None):
        if kind not in ("melo", "kokoro", "piper", "supertonic"):
            raise ValueError(f"unknown TTS kind {kind}")
        self.kind = kind
        self.model_dir = Path(model_dir)
        self.n_threads = int(n_threads)
        self.sid = int(sid)
        self.speed = float(speed)
        self.lang = lang
        self.num_steps = int(num_steps)
        self.voice_file = voice_file
        self._tts = None
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._tts is not None

    @property
    def sample_rate(self) -> int:
        self.load()
        return int(self._tts.sample_rate)

    def _p(self, name: str) -> str:
        path = self.model_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing TTS artifact: {path}")
        from src.pipeline.native_path import native_path  # narrow-path readers in sherpa-onnx

        return native_path(path)

    def _fsts(self, names) -> str:
        from src.pipeline.native_path import native_path

        return ",".join(native_path(self.model_dir / n) for n in names if (self.model_dir / n).is_file())

    def load(self) -> None:
        if self._tts is not None:
            return
        with self._load_lock:  # the player thread and the synthesis thread may both ask
            if self._tts is None:
                self._load()

    def _load(self) -> None:
        import sherpa_onnx as so

        d = self.model_dir
        rule_fsts = ""
        if self.kind == "melo":
            model = so.OfflineTtsModelConfig(
                vits=so.OfflineTtsVitsModelConfig(model=self._p("model.onnx"), lexicon=self._p("lexicon.txt"),
                                                  tokens=self._p("tokens.txt")),
                num_threads=self.n_threads)
            rule_fsts = self._fsts(["phone.fst", "date.fst", "number.fst", "new_heteronym.fst"])
        elif self.kind == "piper":
            onnx = next(p for p in d.glob("*.onnx"))
            model = so.OfflineTtsModelConfig(
                vits=so.OfflineTtsVitsModelConfig(model=self._p(onnx.name), lexicon=self._p("lexicon.txt"),
                                                  tokens=self._p("tokens.txt")),
                num_threads=self.n_threads)
            rule_fsts = self._fsts(["phone.fst", "date.fst", "number.fst"])
        elif self.kind == "kokoro":
            model = so.OfflineTtsModelConfig(
                kokoro=so.OfflineTtsKokoroModelConfig(
                    model=self._p("model.int8.onnx"), voices=self._p("voices.bin"), tokens=self._p("tokens.txt"),
                    data_dir=self._p("espeak-ng-data"),
                    lexicon=f"{self._p('lexicon-us-en.txt')},{self._p('lexicon-zh.txt')}"),
                num_threads=self.n_threads)
            rule_fsts = self._fsts(["phone-zh.fst", "date-zh.fst", "number-zh.fst"])
        else:  # supertonic
            model = so.OfflineTtsModelConfig(
                supertonic=so.OfflineTtsSupertonicModelConfig(
                    duration_predictor=self._p("duration_predictor.int8.onnx"),
                    text_encoder=self._p("text_encoder.int8.onnx"),
                    vector_estimator=self._p("vector_estimator.int8.onnx"),
                    vocoder=self._p("vocoder.int8.onnx"), tts_json=self._p("tts.json"),
                    unicode_indexer=self._p("unicode_indexer.bin"),
                    voice_style=self._p(self.voice_file or "voice.bin")),
                num_threads=self.n_threads)
        cfg = so.OfflineTtsConfig(model=model, rule_fsts=rule_fsts, max_num_sentences=1)
        if not cfg.validate():
            raise RuntimeError(f"invalid sherpa-onnx TTS config for {self.kind} at {d}")
        self._tts = so.OfflineTts(cfg)

    def _gen(self, text: str, lang: str | None = None) -> np.ndarray:
        import sherpa_onnx as so

        with self._lock:
            if self.kind == "supertonic":
                g = so.GenerationConfig()
                g.sid = self.sid
                g.speed = self.speed
                g.num_steps = self.num_steps
                if lang or self.lang:
                    g.extra = {"lang": lang or self.lang}
                audio = self._tts.generate(text, g)
            else:
                audio = self._tts.generate(text, sid=self.sid, speed=self.speed)
        return np.asarray(audio.samples, dtype=np.float32)

    def stream(self, text: str, lang: str | None = None) -> Iterator[np.ndarray]:
        """``lang`` overrides the voice language per call (Supertonic is multilingual).

        Each clause is synthesized on its own and comes with the voice's own silence at both
        ends (Supertonic: about 0.4 s before and 0.6 s after every piece). The edges are cut
        to a short lead, a clause / sentence pause between pieces and a short tail at the end
        (``MEDIVOICE_TTS_TRIM=0``: the pieces as the voice returned them)."""
        self.load()
        pieces = split_clauses(text)
        trim = os.environ.get("MEDIVOICE_TTS_TRIM", "1").strip().lower() not in ("0", "false", "off", "no")
        rate = int(self._tts.sample_rate) if trim else 0
        for index, piece in enumerate(pieces):
            samples = self._gen(piece, lang)
            if trim and samples.size:
                # src.pipeline.tts_engine: one definition of the edge / pause lengths for all voices
                from src.pipeline.tts_engine import _TAIL_KEEP_SECONDS, join_pause_seconds, trim_edges

                pause = _TAIL_KEEP_SECONDS if index == len(pieces) - 1 else join_pause_seconds(piece)
                samples = trim_edges(samples, rate, tail_keep_s=pause)
            if samples.size:
                yield samples

    def synthesize(self, text: str) -> tuple[np.ndarray, int, float]:
        """Return (audio, sample_rate, first_chunk_ms)."""
        self.load()
        start = time.perf_counter()
        chunks, first = [], None
        for c in self.stream(text):
            if first is None:
                first = (time.perf_counter() - start) * 1000
            chunks.append(c)
        if not chunks:
            raise RuntimeError(f"TTS produced no audio for {text!r}")
        return np.concatenate(chunks), self.sample_rate, first or 0.0


def build_tts(spec: dict, root: Path) -> SherpaTTS:
    spec = dict(spec)
    kind = spec.pop("family")
    return SherpaTTS(kind, root / spec.pop("path"), **spec)
