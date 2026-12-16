"""End-of-speech detection (adaptive energy rule): stop after the speaker goes quiet, never
before speech starts. The Silero VAD path is tested on real speech in test_asr_segmentation.py."""

from __future__ import annotations

import numpy as np

from src.desktop.audio_capture import MicrophoneRecorder

RATE = 16000


def _feed(rec: MicrophoneRecorder, seconds: float, amplitude: float, block: int = 1024) -> None:
    rng = np.random.default_rng(0)
    total = int(seconds * RATE)
    for start in range(0, total, block):
        n = min(block, total - start)
        if amplitude > 0.02:
            t = np.arange(n) / RATE
            chunk = amplitude * np.sin(2 * np.pi * 220 * t)
        else:
            chunk = amplitude * rng.standard_normal(n)
        rec.ingest_chunk(chunk.astype(np.float32))


def _recorder() -> tuple[MicrophoneRecorder, list[int]]:
    calls: list[int] = []
    rec = MicrophoneRecorder(on_auto_stop=lambda: calls.append(1), vad="energy")
    rec.is_recording = True  # skip opening a real device
    return rec, calls


def test_stops_after_speech_then_silence():
    rec, _calls = _recorder()
    _feed(rec, 0.4, 0.002)   # room noise
    _feed(rec, 1.5, 0.2)     # speech
    assert rec.is_recording
    _feed(rec, 1.6, 0.002)   # silence > the 1.2 s hangover
    assert rec.is_recording is False
    assert rec.auto_stopped_due_to_silence is True


def test_silence_alone_never_stops():
    rec, _calls = _recorder()
    _feed(rec, 3.0, 0.002)
    assert rec.is_recording is True
    assert rec.auto_stopped_due_to_silence is False


def test_short_pause_inside_speech_keeps_recording():
    rec, _calls = _recorder()
    _feed(rec, 0.4, 0.002)
    _feed(rec, 1.0, 0.2)
    _feed(rec, 0.4, 0.002)   # breath between words
    _feed(rec, 1.0, 0.2)
    assert rec.is_recording is True


def _feed_tone(rec: MicrophoneRecorder, seconds: float, rms: float, noise_rms: float, block: int = 1024) -> None:
    """Quiet speech stand-in: a 220 Hz tone at `rms` on top of room noise at `noise_rms`."""
    rng = np.random.default_rng(1)
    total = int(seconds * RATE)
    for start in range(0, total, block):
        n = min(block, total - start)
        t = np.arange(start, start + n) / RATE
        tone = rms * np.sqrt(2) * np.sin(2 * np.pi * 220 * t) if rms > 0 else 0.0
        rec.ingest_chunk((tone + noise_rms * rng.standard_normal(n)).astype(np.float32))


def test_quiet_laptop_mic_speech_is_detected():
    """Laptop array mic on 12/11/2026: room ~ -50 dBFS, speech ~ -41 dBFS. The old fixed
    -38 dBFS threshold never saw speech, so continuous mode dropped every sentence."""
    rec, _calls = _recorder()
    _feed_tone(rec, 0.4, 0.0, 0.003)      # room only
    _feed_tone(rec, 1.5, 0.009, 0.003)    # quiet speech
    assert rec._speech_started is True
    _feed_tone(rec, 1.6, 0.0, 0.003)      # the speaker stops
    assert rec.is_recording is False
    assert rec.auto_stopped_due_to_silence is True


def test_soft_speech_and_short_pauses_do_not_end_the_sentence():
    """Live demo 12/11: "bạn ngắt quá vội, tôi chưa đọc xong". Soft syllables between the
    two thresholds and 0.5 s reading pauses must not add up to an end of sentence."""
    rec, _calls = _recorder()
    _feed_tone(rec, 0.4, 0.0, 0.003)        # room
    for _ in range(4):
        _feed_tone(rec, 0.8, 0.010, 0.003)  # a phrase
        _feed_tone(rec, 0.5, 0.0, 0.003)    # reading pause
        _feed_tone(rec, 0.6, 0.006, 0.003)  # soft trailing syllables (between thresholds)
    assert rec._speech_started is True
    assert rec.is_recording is True, "cut while the reader was still talking"
    _feed_tone(rec, 1.6, 0.0, 0.003)        # really finished
    assert rec.is_recording is False


def test_digital_silence_at_stream_start_does_not_break_the_floor():
    """The laptop mic opens with all-zero frames; the floor must come from the room, or the
    silence threshold ends up below the room noise and the sentence never ends."""
    rec, _calls = _recorder()
    rec.ingest_chunk(np.zeros(4096, dtype=np.float32))
    _feed_tone(rec, 0.4, 0.0, 0.0035)
    _feed_tone(rec, 1.5, 0.012, 0.0035)
    assert rec._speech_started is True
    _feed_tone(rec, 1.6, 0.0, 0.0035)
    assert rec.is_recording is False


def test_endpointing_can_be_disabled():
    rec, _calls = _recorder()
    rec.silence_stop_ms = 0
    _feed(rec, 0.4, 0.002)
    _feed(rec, 1.0, 0.2)
    _feed(rec, 2.0, 0.002)
    assert rec.is_recording is True
