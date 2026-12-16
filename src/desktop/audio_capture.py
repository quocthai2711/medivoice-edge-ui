"""Bounded microphone capture, auto-stop at 15s, voice validation, and secure temp cleanup."""

from __future__ import annotations

from collections import deque
import glob
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np

from src.pipeline.audio_frontend import TIGHT_TRIM_THRESHOLD, speech_trim_bounds, validate_audio_input

SAMPLE_RATE = 16000
MAX_AUDIO_DURATION_SECONDS = 15.0
MIN_AUDIO_DURATION_SECONDS = 0.20
MAX_SINGLE_BLOCK_SAMPLES = 1024
# End-of-speech detection (energy based, adapts to the room's noise floor).
# 1.2 s: the live demo (12/11/2026) showed 0.7-1.0 s cutting readers mid-sentence ("…bad
# pain | in my stomach", "I haven't finished reading"); the other speaker's reply usually
# comes later than that. MEDIVOICE_SILENCE_STOP_MS overrides it.
SILENCE_STOP_MS = float(os.environ.get("MEDIVOICE_SILENCE_STOP_MS", "1200"))
ENDPOINT_FRAME_MS = 30.0
NOISE_FLOOR_FRAMES = 10
# Speech = louder than ~3x the room floor (+10 dB). The absolute floors are low because the
# laptop's built-in array mic delivers quiet speech (room ~ -50 dBFS on 12/11/2026): a fixed
# -38 dBFS threshold never saw speech, so continuous mode discarded every sentence.
SPEECH_MIN_RMS = float(os.environ.get("MEDIVOICE_SPEECH_RMS", "0.004"))    # ~ -48 dBFS
SILENCE_MAX_RMS = float(os.environ.get("MEDIVOICE_SILENCE_RMS", "0.0025"))  # ~ -52 dBFS
SPEECH_OVER_NOISE = 3.0
SILENCE_OVER_NOISE = 1.8
SPEECH_MIN_MS = 240.0
TEMP_AUDIO_PREFIX = "medivoice_mic_"
# Silero VAD endpointing (src/pipeline/asr/endpoint.py), used when models/asr/vad/silero_vad.onnx
# exists; MEDIVOICE_VAD=energy forces the energy rule above. Silences that end a sentence:
# without a semantic verdict / when the transcript so far looks finished / when it does not
# (ends in "and", "của", "um"...). Tuned on BTC streams: docs/submission/ASR_RESULTS_2026-11.md.
VAD_BACKEND = os.environ.get("MEDIVOICE_VAD", "auto")
VAD_END_SILENCE_MS = float(os.environ.get("MEDIVOICE_SILENCE_STOP_MS", "900"))
VAD_FAST_END_SILENCE_MS = float(os.environ.get("MEDIVOICE_FAST_END_MS", "900"))
VAD_MAX_END_SILENCE_MS = float(os.environ.get("MEDIVOICE_MAX_END_MS", "1600"))
PRE_ROLL_MS = 500.0
# Leading/trailing trim of prepare_recorded_audio: speech starts at the first sample above
# <threshold> x peak (0.2 s kept before it, 0.25 s after the last one). With a threshold
# below TRIM_LOUD_THRESHOLD, at most TRIM_MAX_LEAD_S / TRIM_MAX_TRAIL_S are kept before / after
# the part above TRIM_LOUD_THRESHOLD x peak.
# * TRIM_THRESHOLD (0.08): files, eval mode, practice recordings - the rule used all along.
# * MIC_TRIM_THRESHOLD (0.02, since 28/11/2026): live microphone turns of the controller. A
#   "gentle" trim that keeps up to 0.8 s of the room's own lead-in, which the English recogniser
#   needs (first words of a sentence cut 0.2 s before the speech were misread); the worker
#   re-applies the tight 0.08 rule for language ID and the other recognisers, see
#   asr.engines.<lang>.natural_lead_in. MEDIVOICE_MIC_TRIM_THRESHOLD=0.08 switches it off.
# Measurements: docs/submission/ASR_RESULTS_2026-11.md, section 28/11.
TRIM_THRESHOLD = float(os.environ.get("MEDIVOICE_TRIM_THRESHOLD", "0.08"))
MIC_TRIM_THRESHOLD = float(os.environ.get("MEDIVOICE_MIC_TRIM_THRESHOLD", "0.02"))
TRIM_LOUD_THRESHOLD = TIGHT_TRIM_THRESHOLD
TRIM_MAX_LEAD_S = float(os.environ.get("MEDIVOICE_TRIM_MAX_LEAD_S", "0.8"))
TRIM_MAX_TRAIL_S = float(os.environ.get("MEDIVOICE_TRIM_MAX_TRAIL_S", "0.6"))


def trim_threshold_for(microphone: bool = False) -> float:
    """Trim threshold of prepare_recorded_audio for a live microphone turn / anything else."""
    return MIC_TRIM_THRESHOLD if microphone else TRIM_THRESHOLD


def keeps_lead_in(threshold: float) -> bool:
    """A threshold below the tight one keeps a natural lead-in (the worker must be told)."""
    return float(threshold) < TRIM_LOUD_THRESHOLD


class AudioValidationError(ValueError):
    """Raised when recorded audio fails safety/duration/silence validation."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


def cleanup_stale_temp_audio() -> int:
    """Remove any leftover medivoice_mic_*.npy files from previous sessions."""
    removed = 0
    tmp_dir = tempfile.gettempdir()
    pattern = os.path.join(tmp_dir, f"{TEMP_AUDIO_PREFIX}*.npy")
    for path_str in glob.glob(pattern):
        try:
            os.remove(path_str)
            removed += 1
        except OSError:
            pass
    return removed


def prepare_recorded_audio(
    audio_samples: Any,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_duration_seconds: float = MAX_AUDIO_DURATION_SECONDS,
    min_duration_seconds: float = MIN_AUDIO_DURATION_SECONDS,
    trim_threshold: float | None = None,
    max_lead_seconds: float | None = None,
    max_trail_seconds: float | None = None,
) -> np.ndarray:
    """Validate, de-offset, trim leading/trailing silence, and normalize recorded audio.

    Strictly refuses silent truncation when audio exceeds max_duration_seconds.
    ``trim_threshold`` / ``max_lead_seconds`` / ``max_trail_seconds`` default to
    TRIM_THRESHOLD / TRIM_MAX_LEAD_S / TRIM_MAX_TRAIL_S (see their comment).
    """
    if sample_rate <= 0:
        raise AudioValidationError(
            "invalid_sample_rate", "Sample rate must be positive"
        )

    arr = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise AudioValidationError(
            "empty_asr_transcript",
            "Không nhận được tín hiệu âm thanh hợp lệ từ Microphone.",
        )

    try:
        arr = validate_audio_input(arr, sample_rate)
    except ValueError as exc:
        raise AudioValidationError("empty_asr_transcript", str(exc)) from None

    duration_s = float(arr.size) / float(sample_rate)
    if duration_s < min_duration_seconds:
        raise AudioValidationError(
            "empty_asr_transcript",
            f"Thời lượng thu âm quá ngắn ({duration_s:.2f}s < {min_duration_seconds:.2f}s). Vui lòng nói rõ hơn.",
        )

    # CRITICAL P1 FIX: Never silently truncate audio exceeding max_duration_seconds!
    if duration_s > max_duration_seconds:
        raise AudioValidationError(
            "audio_duration_exceeded",
            (
                f"Thu âm dài {duration_s:.1f}s vượt quá giới hạn an toàn ({max_duration_seconds:.0f}s). "
                "Hệ thống không tự ý cắt bớt âm thanh để tránh mất thông tin liều lượng/phủ định. "
                "Vui lòng thu âm lại câu ngắn hơn."
            ),
        )

    # Remove DC offset
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if peak < 0.0035:
        raise AudioValidationError(
            "empty_asr_transcript",
            "Không phát hiện giọng nói đủ lớn từ Microphone (Micro có thể đang tắt tiếng).",
        )

    # Trim leading/trailing silence only (never mid-utterance content)
    bounds = speech_trim_bounds(
        arr,
        sample_rate,
        TRIM_THRESHOLD if trim_threshold is None else float(trim_threshold),
        max_lead_seconds=TRIM_MAX_LEAD_S if max_lead_seconds is None else float(max_lead_seconds),
        max_trail_seconds=TRIM_MAX_TRAIL_S if max_trail_seconds is None else float(max_trail_seconds),
        loud_threshold=TRIM_LOUD_THRESHOLD,
    )
    if bounds is not None:
        s_idx, e_idx = bounds
        if e_idx - s_idx >= int(min_duration_seconds * sample_rate):
            arr = arr[s_idx:e_idx]

    peak_after = float(np.max(np.abs(arr)))
    if peak_after > 0.003:
        arr = np.clip(arr / max(peak_after, 1e-4) * 0.85, -1.0, 1.0)

    return arr.astype(np.float32)


def write_secure_temp_npy(arr: np.ndarray) -> Path:
    """Write float32 audio array to a restricted-permission temporary .npy file."""
    fd, tmp_path_str = tempfile.mkstemp(suffix=".npy", prefix=TEMP_AUDIO_PREFIX)
    os.close(fd)
    tmp_path = Path(tmp_path_str)
    try:
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        np.save(str(tmp_path), arr)
        return tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class MicrophoneRecorder:
    """Bounded 16kHz mono microphone recorder with hard 15s auto-stop & thread-safe chunks.

    End of speech: Silero VAD + :class:`src.pipeline.asr.endpoint.Endpointer` when the VAD
    model is installed (``vad="auto"``), otherwise the adaptive energy rule (``vad="energy"``).

    Continuous-listening extras (all off by default, set by the controller):

    * ``keep_stream_open``: ``stop()`` keeps the input stream running and the next ``start()``
      reuses it, prefixing the last ``PRE_ROLL_MS`` of audio, so the first syllable of a
      sentence spoken right after the previous one is not lost to a device reopen;
      ``close_stream()`` really closes it.
    * ``trim_leading_silence``: audio before speech starts is not accumulated (bounded RAM,
      no 15 s cap hit while nobody talks).
    * ``input_gate() -> bool``: half-duplex. While it returns False and no sentence has
      started, incoming audio is discarded (the app's own loudspeaker output is never
      recorded as a new sentence); a sentence already started is finished.
    * ``endpoint_advisor(audio, token) -> (verdict, payload)``: semantic endpointing, called
      on a background thread at each pause; "complete" lets the sentence end after a short
      silence, "incomplete" waits longer. If the sentence then ends without new speech the
      payload (e.g. the transcript computed for the verdict) is exposed as
      ``speculative_result`` so it need not be recomputed.
    """

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        max_duration_seconds: float = MAX_AUDIO_DURATION_SECONDS,
        on_auto_stop: Callable[[], None] | None = None,
        vad: str | None = None,
        endpoint_config: Any = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.max_duration_seconds = float(max_duration_seconds)
        self.max_samples = int(round(self.max_duration_seconds * self.sample_rate))
        self.on_auto_stop = on_auto_stop

        self._lock = threading.Lock()
        self.is_recording = False
        self.start_time = 0.0
        self.live_level = 0.0
        self.auto_stopped_due_to_limit = False
        self._collected_samples = 0
        self._auto_stop_notified = False
        self._stream: Any = None
        self._chunks: list[np.ndarray] = []
        self.auto_stopped_due_to_silence = False

        self.keep_stream_open = False
        self.trim_leading_silence = False
        self.input_gate: Callable[[], bool] | None = None
        self.endpoint_advisor: Callable[[np.ndarray, int], tuple[str | None, Any]] | None = None
        self.speculative_result: Any = None
        self.gated_samples = 0
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_samples = 0
        self._pending_preroll: list[np.ndarray] = []
        self._segment_id = 0
        self._trimmed = 0
        self._payloads: dict[int, Any] = {}

        self._ep: Any = None
        self.vad_backend = (vad or VAD_BACKEND).strip().lower()
        if self.vad_backend != "energy":
            try:
                from src.pipeline.asr.endpoint import EndpointConfig, Endpointer, load_vad

                vad_obj = load_vad(self.vad_backend)
                if getattr(vad_obj, "kind", "") == "silero":
                    cfg = endpoint_config or EndpointConfig(
                        end_silence_ms=VAD_END_SILENCE_MS,
                        fast_end_silence_ms=VAD_FAST_END_SILENCE_MS,
                        max_end_silence_ms=VAD_MAX_END_SILENCE_MS,
                        hard_max_s=min(14.5, self.max_duration_seconds - 0.3),
                    )
                    self._ep = Endpointer(vad_obj, cfg)
            except Exception:
                self._ep = None
        self.vad_backend = "silero" if self._ep is not None else "energy"
        # End-of-speech detection: once speech has been heard, stop after this much
        # continuous silence (0 disables). Saves the second F1 press and ~1 s per turn.
        self.silence_stop_ms = VAD_END_SILENCE_MS if self._ep is not None else SILENCE_STOP_MS
        self._reset_endpoint()

    def _reset_endpoint(self) -> None:
        self._noise_rms = 0.0
        self._frames_seen = 0
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._speech_started = False
        self._trimmed = 0
        self._payloads = {}
        if self._ep is not None:
            self._ep.cfg.end_silence_ms = float(self.silence_stop_ms)
            self._ep.reset()

    def _endpoint_update(self, arr: np.ndarray) -> bool:
        """Feed samples to the end-of-speech detector; True when the speaker has stopped."""
        if self.silence_stop_ms <= 0:
            return False
        if self._ep is not None:
            return self._vad_update(arr)
        frame = int(self.sample_rate * ENDPOINT_FRAME_MS / 1000)
        stop = False
        for start in range(0, arr.size - frame + 1, frame):
            rms = float(np.sqrt(np.mean(arr[start : start + frame] ** 2)))
            if rms < 1e-4:
                # Digital silence (the laptop mic delivers zeros while the stream warms up):
                # it is neither the room floor nor speech. Counts as silence only.
                if self._speech_started:
                    self._silence_ms += ENDPOINT_FRAME_MS
                    if self._silence_ms >= self.silence_stop_ms:
                        stop = True
                continue
            self._frames_seen += 1
            if self._frames_seen <= NOISE_FLOOR_FRAMES:
                # Floor from the first ~0.3 s of real input, before the speaker starts.
                self._noise_rms = (
                    rms if self._frames_seen == 1 else min(self._noise_rms * 1.05, rms)
                )
            speech_thr = max(SPEECH_MIN_RMS, SPEECH_OVER_NOISE * self._noise_rms)
            silence_thr = max(SILENCE_MAX_RMS, SILENCE_OVER_NOISE * self._noise_rms)
            if self._frames_seen > NOISE_FLOOR_FRAMES and (
                rms < silence_thr or (not self._speech_started and rms < speech_thr)
            ):
                # Follow the room (fan switched on, people moving) and correct a floor that
                # started too low, but only from quiet frames: adapting to soft speech pushed
                # the thresholds up and cut readers mid-sentence (live demo 12/11/2026).
                # Rises slowly (~6 s time constant) so a soft start of speech cannot drag it
                # up; falls quickly when the room gets quieter.
                rate = 0.005 if rms > self._noise_rms else 0.1
                self._noise_rms = (1.0 - rate) * self._noise_rms + rate * rms
                speech_thr = max(SPEECH_MIN_RMS, SPEECH_OVER_NOISE * self._noise_rms)
                silence_thr = max(SILENCE_MAX_RMS, SILENCE_OVER_NOISE * self._noise_rms)
            if rms >= speech_thr:
                self._voiced_ms += ENDPOINT_FRAME_MS
                self._silence_ms = 0.0
                if self._voiced_ms >= SPEECH_MIN_MS:
                    self._speech_started = True
            elif rms >= silence_thr:
                # Between the two thresholds: soft speech (quiet laptop mic, trailing
                # syllables). Not silence, so it must not count towards the end of sentence.
                self._silence_ms = 0.0
            else:
                self._silence_ms += ENDPOINT_FRAME_MS
            if self._speech_started and self._silence_ms >= self.silence_stop_ms:
                stop = True
        return stop

    def _vad_update(self, arr: np.ndarray) -> bool:
        """Silero endpointer path (called with the lock held)."""
        stop = False
        for ev in self._ep.feed(arr):
            if ev[0] == "start":
                self._speech_started = True
            elif ev[0] == "pause":
                self._schedule_advice(int(ev[2]))
            elif ev[0] == "end":
                voiced_end = int(ev[3])
                self.speculative_result = self._payloads.get(voiced_end)
                stop = True
                break
        if not self._speech_started and self.trim_leading_silence:
            self._trim_to_preroll()
        return stop

    def _trim_to_preroll(self) -> None:
        keep = int(PRE_ROLL_MS * self.sample_rate / 1000)
        excess = self._collected_samples - keep
        while excess > 0 and self._chunks:
            head = self._chunks[0]
            if head.size <= excess:
                self._chunks.pop(0)
                excess -= head.size
                self._collected_samples -= head.size
                self._trimmed += head.size
            else:
                self._chunks[0] = head[excess:]
                self._collected_samples -= excess
                self._trimmed += excess
                excess = 0

    def _schedule_advice(self, voiced_end: int) -> None:
        advisor = self.endpoint_advisor
        if advisor is None or not self._chunks:
            return
        post = int(0.2 * self.sample_rate)
        upto = max(0, voiced_end - self._trimmed + post)
        audio = np.concatenate(self._chunks)[:upto]
        seg_id = self._segment_id

        def _run() -> None:
            try:
                verdict, payload = advisor(audio, voiced_end)
            except Exception:
                return
            with self._lock:
                if seg_id != self._segment_id or not self.is_recording or self._ep is None:
                    return
                if payload is not None:
                    self._payloads[voiced_end] = payload
                self._ep.set_verdict(voiced_end, verdict)

        threading.Thread(target=_run, daemon=True).start()

    def endpoint_verdict(self) -> str | None:
        with self._lock:
            return self._ep.current_verdict() if self._ep is not None else None

    @property
    def collected_samples(self) -> int:
        with self._lock:
            return self._collected_samples

    @property
    def elapsed_seconds(self) -> float:
        with self._lock:
            if self._collected_samples > 0:
                return min(
                    self.max_duration_seconds,
                    float(self._collected_samples) / float(self.sample_rate),
                )
            if self.is_recording and self.start_time > 0:
                return min(
                    self.max_duration_seconds,
                    max(0.0, time.perf_counter() - self.start_time),
                )
            return 0.0

    def format_countdown(self) -> str:
        """Return formatted timer string '00:12 / 00:15'."""
        sec = int(min(self.max_duration_seconds, round(self.elapsed_seconds)))
        limit = int(round(self.max_duration_seconds))
        return f"00:{sec:02d} / 00:{limit:02d}"

    def _gate_closed(self) -> bool:
        gate = self.input_gate
        if gate is None:
            return False
        try:
            return not bool(gate())
        except Exception:
            return False

    def ingest_chunk(self, chunk_1d: np.ndarray) -> bool:
        """Thread-safely append a mono audio chunk up to max_samples; auto-stops at 15s."""
        arr = np.asarray(chunk_1d, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False

        should_notify_auto_stop = False
        with self._lock:
            if not self.is_recording:
                if self.keep_stream_open and self._stream is not None:
                    # Between sentences: keep a short pre-roll for the next start().
                    if self._gate_closed():
                        self._preroll.clear()
                        self._preroll_samples = 0
                    else:
                        self._preroll.append(np.copy(arr))
                        self._preroll_samples += arr.size
                        keep = int(PRE_ROLL_MS * self.sample_rate / 1000)
                        while self._preroll and self._preroll_samples - self._preroll[0].size >= keep:
                            self._preroll_samples -= self._preroll.popleft().size
                return False

            if self._pending_preroll:
                # First chunk after start() on a kept-open stream: the pre-roll goes first.
                arr = np.concatenate(self._pending_preroll + [arr])
                self._pending_preroll = []

            if not self._speech_started and self._gate_closed():
                # Half-duplex: the app is speaking; never start a sentence from the mic.
                self.gated_samples += arr.size
                self._chunks = []
                self._collected_samples = 0
                self.live_level = 0.0
                self._reset_endpoint()
                return True

            remaining = self.max_samples - self._collected_samples
            if remaining <= 0:
                self.is_recording = False
                self.auto_stopped_due_to_limit = True
                if not self._auto_stop_notified:
                    self._auto_stop_notified = True
                    should_notify_auto_stop = True
            else:
                if arr.size >= remaining:
                    clipped = np.copy(arr[:remaining])
                    self._chunks.append(clipped)
                    self._collected_samples += int(clipped.size)
                    rms = float(np.sqrt(np.mean(clipped**2)))
                    self.live_level = min(1.0, rms * 18.0)
                    self.is_recording = False
                    self.auto_stopped_due_to_limit = True
                    if not self._auto_stop_notified:
                        self._auto_stop_notified = True
                        should_notify_auto_stop = True
                else:
                    copied = np.copy(arr)
                    self._chunks.append(copied)
                    self._collected_samples += int(copied.size)
                    rms = float(np.sqrt(np.mean(copied**2)))
                    self.live_level = min(1.0, rms * 18.0)
                    if self._endpoint_update(copied):
                        self.is_recording = False
                        self.auto_stopped_due_to_silence = True
                        if not self._auto_stop_notified:
                            self._auto_stop_notified = True
                            should_notify_auto_stop = True

        if should_notify_auto_stop and self.on_auto_stop is not None:
            threading.Thread(target=self.on_auto_stop, daemon=True).start()
        return not should_notify_auto_stop

    def start(self) -> tuple[bool, str | None]:
        """Start capturing microphone audio; returns (ok, error_message)."""
        with self._lock:
            self._chunks = []
            self._collected_samples = 0
            self.live_level = 0.0
            self.auto_stopped_due_to_limit = False
            self.auto_stopped_due_to_silence = False
            self.speculative_result = None
            self._segment_id += 1
            self._reset_endpoint()
            self._auto_stop_notified = False
            preroll = list(self._preroll) if (self.keep_stream_open and self._stream is not None) else []
            self._preroll.clear()
            self._preroll_samples = 0
            if self._stream is not None and self.keep_stream_open:
                # Reuse the open stream: no device reopen gap between sentences. The pre-roll
                # is prepended to the next callback chunk (keeps the audio in order).
                self._pending_preroll = preroll
                self.is_recording = True
                self.start_time = time.perf_counter()
                reuse = True
            else:
                self._pending_preroll = []
                reuse = False
        if reuse:
            return True, None
        if self._stream is not None:
            self.close_stream()

        try:
            import sounddevice as sd

            def _callback(
                indata: Any, _frames: int, _time_info: Any, _status: Any
            ) -> None:
                self.ingest_chunk(indata[:, 0])

            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=MAX_SINGLE_BLOCK_SAMPLES,
                callback=_callback,
            )
            with self._lock:
                self._stream = stream
                self.is_recording = True
                self.start_time = time.perf_counter()
            stream.start()
            return True, None
        except Exception as exc:
            with self._lock:
                self.is_recording = False
                self._stream = None
            return False, f"{type(exc).__name__}: {exc}"

    def stop(self) -> tuple[list[np.ndarray], float]:
        """Thread-safely stop capturing and return (chunks, duration_seconds).

        With ``keep_stream_open`` the input stream keeps running (see the class doc)."""
        with self._lock:
            self.is_recording = False
            chunks = list(self._chunks)
            collected = self._collected_samples
            self._chunks = []
            self._collected_samples = 0
            self.live_level = 0.0
            stream = None if self.keep_stream_open else self._stream
            if not self.keep_stream_open:
                self._stream = None
            dur = (
                float(collected) / float(self.sample_rate)
                if collected > 0
                else (
                    max(0.0, time.perf_counter() - self.start_time)
                    if self.start_time > 0
                    else 0.0
                )
            )

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        return chunks, dur

    def close_stream(self) -> None:
        """Close the input stream (also when ``keep_stream_open`` kept it running)."""
        with self._lock:
            stream = self._stream
            self._stream = None
            self.is_recording = False
            self._preroll.clear()
            self._preroll_samples = 0
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
