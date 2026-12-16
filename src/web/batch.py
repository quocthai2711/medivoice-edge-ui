"""Batch WAV evaluation ("Nạp file"): run uploaded WAV files one by one through the same
worker the app uses (ASR -> MT with the safety gate -> optional TTS) and keep a results table
with measured per-stage times, exportable as CSV.

Per row:
  asr_ms           worker-reported ASR time
  mt_ms            worker-reported MT time (+ normalisation)
  tts_first_ms     time to the first audio sample of the spoken translation (when played)
  total_ms         end of utterance -> start of audio: ASR + MT + first audio (the sum the app's
                   turn log records); wall time to the end of MT when playback is off.
"""

from __future__ import annotations

import csv
import io
import itertools
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable
from uuid import uuid4

import numpy as np

from src.desktop.translation_audio import begin_turn, bind_outcome, current_session, play_logged, update_turn, uploaded_wav

SAMPLE_RATE = 16000
MAX_FILES = 500
MAX_FILE_BYTES = 25 * 1024 * 1024
# A batch measures; it should not fail a file because the machine is busy (the live flow uses
# the controller's request_timeout_s, 45 s by default).
BATCH_TIMEOUT_S = 90.0


@dataclass
class BatchRow:
    index: int
    name: str
    status: str = "waiting"  # waiting | running | done | error
    detected_lang: str = ""
    direction: str = ""
    source_text: str = ""
    translated_text: str = ""
    outcome: str = ""  # ok | advisory | blocked | error
    safety_codes: list[str] = field(default_factory=list)
    audio_s: float = 0.0
    asr_ms: float | None = None
    mt_ms: float | None = None
    tts_first_ms: float | None = None
    total_ms: float | None = None
    error: str = ""


def decode_wav(data: bytes) -> tuple[np.ndarray, float]:
    """WAV/FLAC/OGG bytes -> mono float32 at 16 kHz, plus duration in seconds."""
    import soundfile as sf  # noqa: PLC0415

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly  # noqa: PLC0415

        g = np.gcd(int(sr), SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return mono.astype(np.float32), float(mono.size) / SAMPLE_RATE


class BatchJob:
    _ids = itertools.count(1)

    def __init__(self, *, lang: str, play: bool, pair: tuple[str, str] = ("vi", "en")) -> None:
        self.id = next(self._ids)
        # The active language pair: "auto" picks between its two languages per file.
        self.pair = (str(pair[0]), str(pair[1]))
        self.lang = lang if lang in ("auto", *self.pair) else "auto"
        self.play = bool(play)
        self.rows: list[BatchRow] = []
        self._audio: dict[int, bytes] = {}
        self.state = "collecting"  # collecting | running | done | cancelled
        self.created = time.time()
        self.started: float | None = None
        self.finished: float | None = None
        self.cancel = threading.Event()

    def add_file(self, name: str, data: bytes) -> BatchRow:
        if self.state != "collecting":
            raise ValueError("Loạt này đã chạy, hãy tạo loạt mới.")
        if len(self.rows) >= MAX_FILES:
            raise ValueError(f"Tối đa {MAX_FILES} file một loạt.")
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("File quá lớn (tối đa 25 MB).")
        row = BatchRow(index=len(self.rows) + 1, name=name)
        self.rows.append(row)
        self._audio[row.index] = data
        return row

    def summary(self) -> dict[str, Any]:
        done = [r for r in self.rows if r.status in ("done", "error")]
        totals = sorted(r.total_ms for r in self.rows if r.total_ms is not None)

        def pct(q: float) -> float | None:
            if not totals:
                return None
            return round(totals[min(len(totals) - 1, int(round(q * (len(totals) - 1))))], 1)

        return {
            "id": self.id,
            "state": self.state,
            "lang": self.lang,
            "pair": f"{self.pair[0]}-{self.pair[1]}",
            "play": self.play,
            "total": len(self.rows),
            "done": len(done),
            "errors": sum(1 for r in self.rows if r.status == "error"),
            "p50_ms": pct(0.5),
            "p95_ms": pct(0.95),
            "under_2s": sum(1 for t in totals if t < 2000),
            "measured": len(totals),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.summary(), "rows": [asdict(r) for r in self.rows]}

    def to_csv(self) -> str:
        buf = io.StringIO()
        cols = [
            "index", "name", "status", "detected_lang", "direction", "source_text", "translated_text",
            "outcome", "safety_codes", "audio_s", "asr_ms", "mt_ms", "tts_first_ms", "total_ms", "error",
        ]
        w = csv.writer(buf)
        w.writerow(cols)
        for r in self.rows:
            d = asdict(r)
            d["safety_codes"] = " ".join(r.safety_codes)
            w.writerow(["" if d[c] is None else d[c] for c in cols])
        return "﻿" + buf.getvalue()  # BOM so Excel opens Vietnamese text correctly

    # ------------------------------------------------------------------
    def run(self, controller: Any, on_update: Callable[[], None]) -> None:
        """Process every row sequentially (call on a worker thread)."""
        self.state = "running"
        self.started = time.time()
        client = controller.client
        # The controller serialises calls into the single-request worker with this lock.
        self._lock = getattr(controller, "worker_lock", None) or threading.RLock()
        tier = controller.state.model_tier
        audio_session = current_session(controller)
        run_id = uuid4().hex
        try:
            for row in self.rows:
                if self.cancel.is_set():
                    break
                row.status = "running"
                on_update()
                audio_turn = begin_turn(controller, "upload", self.lang, session=audio_session,
                                        mode="batch", run_id=run_id)
                try:
                    self._run_row(row, controller, tier, audio_turn=audio_turn)
                except Exception as exc:  # one bad file never stops the batch
                    row.status = "error"
                    row.outcome = "error"
                    row.error = f"{type(exc).__name__}: {exc}"
                if row.status == "error":
                    update_turn(controller, audio_turn, status="error", error=row.error)
                self._audio.pop(row.index, None)
                on_update()
        finally:
            self.state = "cancelled" if self.cancel.is_set() else "done"
            self.finished = time.time()
            on_update()

    def _run_row(self, row: BatchRow, controller: Any, tier: str, *, audio_turn: str) -> None:
        client = controller.client
        audio, row.audio_s = decode_wav(self._audio[row.index])
        if audio_turn:
            update_turn(controller, audio_turn, input_wav=uploaded_wav(self._audio[row.index], audio))
        t0 = time.perf_counter()
        with self._lock:
            resp = client.transcribe_audio(audio, lang=self.lang, timeout=BATCH_TIMEOUT_S, pair=self.pair)
        row.asr_ms = round(float(resp.get("asr_ms", 0.0)), 1)
        text = str(resp.get("text", "")).strip()
        if not resp.get("ok") or not text:
            row.status = "error"
            row.outcome = "error"
            row.error = str(resp.get("error_message") or resp.get("error_code") or "Không nhận dạng được")
            return
        detected = resp.get("detected_lang") or resp.get("lang") or (self.lang if self.lang != "auto" else "vi")
        if detected not in self.pair:
            detected = self.pair[0]
        row.detected_lang = str(detected)
        other = self.pair[1] if detected == self.pair[0] else self.pair[0]
        row.direction = f"{detected}_to_{other}"
        row.source_text = text
        with self._lock:
            outcome = client.translate(
                text,
                direction=row.direction,
                tier=tier,
                wait_for_ready_seconds=BATCH_TIMEOUT_S,
                timeout=BATCH_TIMEOUT_S,
                asr_ms=row.asr_ms or 0.0,
                asr_confidence=resp.get("confidence"),
            )
        row.mt_ms = round(float(outcome.mt_ms) + float(outcome.norm_ms), 1)
        outcome = bind_outcome(controller, audio_turn, outcome)
        row.safety_codes = list(outcome.safety_issue_codes)
        if outcome.origin == "ERROR":
            row.status = "error"
            row.outcome = "error"
            row.error = str(outcome.error_message or outcome.error_code)
            return
        if not outcome.safety_passed:
            row.outcome = "blocked"
            row.status = "done"
            row.total_ms = None
            return
        row.translated_text = outcome.translated_text
        row.outcome = "advisory" if outcome.safety_issue_codes else "ok"
        if self.play and not self.cancel.is_set():
            first_at: list[float] = []

            def _stage(s: str) -> None:
                if s == "PLAYING_TTS" and not first_at:
                    first_at.append(time.perf_counter())

            before = getattr(client, "last_tts_stats", None)
            played, _msg = play_logged(
                controller, outcome.with_confirmation(True), user_confirmed=True, on_stage_change=_stage
            )
            stats = getattr(client, "last_tts_stats", None)
            if played and stats is not None and stats is not before:
                # StreamingVoiceTTS reports its own first-audio time, measured from speak().
                # Total = ASR + MT + first audio, the same sum the app's turn log records.
                row.tts_first_ms = round(float(stats.first_audio_ms), 1)
                row.total_ms = round((row.asr_ms or 0) + (row.mt_ms or 0) + row.tts_first_ms, 1)
            elif played and first_at:
                row.total_ms = round((first_at[0] - t0) * 1000.0, 1)
                row.tts_first_ms = round(row.total_ms - (row.asr_ms or 0) - (row.mt_ms or 0), 1)
        else:
            row.total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        row.status = "done"
