"""Voice activity detection and sentence endpointing for microphone input.

``SileroVAD`` runs Silero VAD v5 (MIT, 2.3 MB ONNX, ``models/asr/vad/silero_vad.onnx``) on
32 ms frames with onnxruntime (~0.1 ms/frame). ``EnergyVAD`` is the old adaptive-energy rule,
used when the ONNX file is missing.

``Endpointer`` turns frame-level speech probabilities into sentences:

* a sentence starts after ``start_ms`` of speech (a click or cough is shorter);
* it ends after ``end_silence_ms`` of continuous non-speech (hysteresis: a frame counts as
  speech above ``threshold`` and as silence only below ``neg_threshold``), so a comma or
  breath pause (0.2-0.6 s) never ends it;
* once a sentence is longer than ``soft_max_s`` the next pause of ``long_end_silence_ms``
  ends it, and at ``hard_max_s`` it is cut regardless (bounded length: the app refuses audio
  over 15 s rather than truncating it).

Everything here is pure numpy + onnxruntime so it runs in the UI process.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
FRAME = 512  # 32 ms at 16 kHz (Silero v5 frame size)
FRAME_MS = 1000.0 * FRAME / SAMPLE_RATE
_CONTEXT = 64
DEFAULT_VAD_PATH = Path(__file__).resolve().parents[3] / "models" / "asr" / "vad" / "silero_vad.onnx"


class SileroVAD:
    """Silero VAD v5 (stateful). ``prob(frame)`` takes exactly 512 float32 samples."""

    kind = "silero"

    def __init__(self, model_path: str | Path = DEFAULT_VAD_PATH, threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != FRAME:
            x = np.pad(x, ((0, 0), (0, max(0, FRAME - x.shape[1]))))[:, :FRAME]
        inp = np.concatenate([self._context, x], axis=1)
        out, self._state = self._sess.run(None, {"input": inp, "state": self._state, "sr": self._sr})
        self._context = x[:, -_CONTEXT:]
        return float(out.reshape(-1)[0])


class EnergyVAD:
    """Adaptive energy rule (room floor from the first frames): 1.0 = clearly louder than the
    room, 0.5 = soft (between the thresholds), 0.0 = room level."""

    kind = "energy"

    def __init__(self, speech_min_rms: float = 0.004, silence_max_rms: float = 0.0025) -> None:
        self.speech_min_rms = speech_min_rms
        self.silence_max_rms = silence_max_rms
        self.reset()

    def reset(self) -> None:
        self._noise = 0.0
        self._seen = 0

    def prob(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        if rms < 1e-4:
            return 0.0
        self._seen += 1
        if self._seen <= 10:
            self._noise = rms if self._seen == 1 else min(self._noise * 1.05, rms)
            return 0.0
        speech_thr = max(self.speech_min_rms, 3.0 * self._noise)
        silence_thr = max(self.silence_max_rms, 1.8 * self._noise)
        if rms < silence_thr:
            rate = 0.005 if rms > self._noise else 0.1
            self._noise = (1.0 - rate) * self._noise + rate * rms
            return 0.0
        return 1.0 if rms >= speech_thr else 0.5


def load_vad(kind: str | None = None, model_path: str | Path | None = None) -> Any:
    """``kind``: "silero" | "energy" | None (silero when the model file exists).
    MEDIVOICE_VAD overrides it."""
    kind = (os.environ.get("MEDIVOICE_VAD") or kind or "auto").strip().lower()
    path = Path(model_path) if model_path else DEFAULT_VAD_PATH
    if kind in ("auto", "silero") and path.is_file():
        try:
            return SileroVAD(path)
        except Exception:
            if kind == "silero":
                raise
    return EnergyVAD()


@dataclass
class EndpointConfig:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    start_ms: float = 160.0
    end_silence_ms: float = 900.0
    soft_max_s: float = 12.0
    long_end_silence_ms: float = 300.0
    hard_max_s: float = 14.5
    pre_roll_ms: float = 450.0
    post_roll_ms: float = 200.0
    # Semantic endpointing: after probe_silence_ms of silence the owner may transcribe the
    # sentence so far and call set_verdict(): "complete" ends it after fast_end_silence_ms,
    # "incomplete" waits up to max_end_silence_ms (a reader pausing after "and", "của",
    # "um"); without a verdict end_silence_ms applies.
    probe_silence_ms: float = 250.0
    fast_end_silence_ms: float = 900.0
    max_end_silence_ms: float = 1600.0


class Endpointer:
    """Frame-synchronous sentence segmenter.

    ``feed(samples)`` returns a list of events ``("start", sample_index)``,
    ``("pause", sample_index, last_voiced_sample)`` (silence reached probe_silence_ms) and
    ``("end", sample_index, reason, last_voiced_sample)``; sample indices count from the
    first sample fed after ``reset()``. ``in_speech`` tells whether a sentence is open."""

    def __init__(self, vad: Any = None, config: EndpointConfig | None = None) -> None:
        self.vad = vad if vad is not None else load_vad()
        self.cfg = config or EndpointConfig()
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self._buf = np.zeros(0, dtype=np.float32)
        self.pos = 0  # samples consumed into frames
        self.in_speech = False
        self.speech_started_at = -1
        self._voiced_run = 0.0
        self._silence_run = 0.0
        self._last_voiced_end = 0
        self.last_prob = 0.0
        self.gate_open = True
        self._verdict: tuple[int, str] | None = None
        self._probed = False

    def set_verdict(self, voiced_end: int, verdict: str | None) -> None:
        """Completeness of the sentence as it stood at ``voiced_end`` ("complete" /
        "incomplete" / None). Ignored if speech resumed since."""
        if verdict in ("complete", "incomplete"):
            self._verdict = (int(voiced_end), verdict)

    def current_verdict(self) -> str | None:
        if self._verdict is not None and self._verdict[0] == self._last_voiced_end:
            return self._verdict[1]
        return None

    def _end_silence_needed(self, length_s: float) -> float:
        verdict = self.current_verdict()
        if verdict == "complete":
            needed = self.cfg.fast_end_silence_ms
        elif verdict == "incomplete":
            needed = self.cfg.max_end_silence_ms
        else:
            needed = self.cfg.end_silence_ms
        if length_s >= self.cfg.soft_max_s:
            needed = min(needed, self.cfg.long_end_silence_ms)
        return needed

    def feed(self, samples: np.ndarray) -> list[tuple]:
        events: list[tuple] = []
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        self._buf = np.concatenate([self._buf, x]) if self._buf.size else x.copy()
        n_frames = self._buf.size // FRAME
        for i in range(n_frames):
            frame = self._buf[i * FRAME : (i + 1) * FRAME]
            p = self.vad.prob(frame)
            self.last_prob = p
            frame_start = self.pos
            self.pos += FRAME
            if not self.in_speech:
                if p >= self.cfg.threshold and self.gate_open:
                    self._voiced_run += FRAME_MS
                    if self._voiced_run >= self.cfg.start_ms:
                        self.in_speech = True
                        onset = frame_start + FRAME - int(self._voiced_run * SAMPLE_RATE / 1000)
                        self.speech_started_at = max(0, onset)
                        self._silence_run = 0.0
                        self._last_voiced_end = self.pos
                        events.append(("start", self.speech_started_at))
                else:
                    self._voiced_run = 0.0
                continue
            if p >= self.cfg.neg_threshold:
                self._silence_run = 0.0
                self._last_voiced_end = self.pos
                self._probed = False
            else:
                self._silence_run += FRAME_MS
                if not self._probed and self._silence_run >= self.cfg.probe_silence_ms:
                    self._probed = True
                    events.append(("pause", self.pos, self._last_voiced_end))
            length_s = (self.pos - self.speech_started_at) / SAMPLE_RATE
            if self._silence_run >= self._end_silence_needed(length_s):
                events.append(("end", self.pos, "silence", self._last_voiced_end))
                self._close()
            elif length_s >= self.cfg.hard_max_s:
                events.append(("end", self.pos, "max_length", self.pos))
                self._close()
        self._buf = self._buf[n_frames * FRAME :]
        return events

    def _close(self) -> None:
        self.in_speech = False
        self._voiced_run = 0.0
        self._silence_run = 0.0
        self._probed = False


def segment_offline(audio: np.ndarray, vad: Any = None, config: EndpointConfig | None = None,
                    block: int = 1024, advisor: Any = None) -> list[tuple[int, int, str, int]]:
    """Run the endpointer over a recording as if it came from the microphone in ``block``
    sized callbacks. Returns [(start_sample, end_sample, reason, decision_sample)] with
    pre/post-roll applied (what the app would send to ASR); decision_sample is when the end
    was decided. A sentence still open at the end is closed there.

    ``advisor(audio) -> "complete" | "incomplete" | None`` is consulted synchronously at each
    pause (semantic endpointing, see EndpointConfig)."""
    ep = Endpointer(vad, config)
    cfg = ep.cfg
    pre = int(cfg.pre_roll_ms * SAMPLE_RATE / 1000)
    post = int(cfg.post_roll_ms * SAMPLE_RATE / 1000)
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    segs: list[tuple[int, int, str, int]] = []
    start = None
    for off in range(0, x.size, block):
        for ev in ep.feed(x[off : off + block]):
            if ev[0] == "start":
                start = ev[1]
            elif ev[0] == "pause" and advisor is not None and start is not None:
                piece = x[max(0, start - pre) : min(x.size, ev[2] + post)]
                ep.set_verdict(ev[2], advisor(piece))
            elif ev[0] == "end" and start is not None:
                segs.append((max(0, start - pre), min(x.size, ev[3] + post), ev[2], ev[1]))
                start = None
    if start is not None:
        segs.append((max(0, start - pre), x.size, "stream_end", x.size))
    return segs
