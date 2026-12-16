"""Silero VAD endpointing, semantic endpointing, half-duplex gating and pre-roll on real speech
(BTC sample WAVs). Skipped when the VAD model or the samples are not installed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.asr.completeness import looks_complete
from src.pipeline.asr.endpoint import DEFAULT_VAD_PATH, EndpointConfig, Endpointer, segment_offline

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
VI_MANIFEST = ROOT / "data/phase3_sample/vi_to_en_samples_100.jsonl"

needs_vad = pytest.mark.skipif(not DEFAULT_VAD_PATH.is_file(), reason="Silero VAD model not installed")
needs_samples = pytest.mark.skipif(not VI_MANIFEST.is_file(), reason="BTC samples not present")


def _clip(index: int = 0) -> np.ndarray:
    import soundfile as sf

    row = json.loads(VI_MANIFEST.read_text(encoding="utf-8").splitlines()[index])
    audio, sr = sf.read(str(ROOT / "data/phase3_sample/audio/vi_to_en" / row["audio_filename"]), dtype="float32")
    assert sr == RATE
    return audio if audio.ndim == 1 else audio.mean(axis=1)


def _silence(seconds: float, level: float = 3e-4) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (level * rng.standard_normal(int(seconds * RATE))).astype(np.float32)


def _speech_bounds(audio: np.ndarray) -> tuple[int, int]:
    f = 160
    n = audio.size // f
    rms = np.sqrt(np.mean(audio[: n * f].reshape(n, f) ** 2, axis=1)) + 1e-9
    idx = np.where(20 * np.log10(rms / rms.max()) > -35)[0]
    return int(idx[0] * f), int((idx[-1] + 1) * f)


@needs_vad
@needs_samples
def test_sentence_is_found_and_ends_after_the_silence():
    clip = _clip(0)
    a, b = _speech_bounds(clip)
    stream = np.concatenate([_silence(1.0), clip[a:b], _silence(2.0)])
    cfg = EndpointConfig(end_silence_ms=900)
    segs = segment_offline(stream, config=cfg)
    assert len(segs) == 1
    start, end, reason, decided = segs[0]
    assert reason == "silence"
    true_end = RATE + (b - a)
    assert start <= RATE + 0.15 * RATE  # VAD onset minus the pre-roll
    assert end >= true_end - 0.15 * RATE
    # decided ~0.9 s after the end of speech (frame granularity + VAD tail)
    assert 0.7 * RATE <= decided - true_end <= 1.3 * RATE


@needs_vad
@needs_samples
def test_two_sentences_with_a_long_gap_are_two_segments_and_pauses_do_not_cut():
    c1, c2 = _clip(0), _clip(1)
    a1, b1 = _speech_bounds(c1)
    a2, b2 = _speech_bounds(c2)
    mid = a1 + (b1 - a1) // 2
    # a 0.45 s comma pause inside the first sentence, 1.8 s between the sentences
    stream = np.concatenate([_silence(0.8), c1[a1:mid], _silence(0.45), c1[mid:b1], _silence(1.8), c2[a2:b2], _silence(2.0)])
    segs = segment_offline(stream, config=EndpointConfig(end_silence_ms=900))
    assert len(segs) == 2


@needs_vad
@needs_samples
def test_semantic_verdict_shortens_or_extends_the_end_silence():
    clip = _clip(2)
    a, b = _speech_bounds(clip)
    stream = np.concatenate([_silence(0.8), clip[a:b], _silence(2.5)])
    cfg = EndpointConfig(end_silence_ms=900, fast_end_silence_ms=500, max_end_silence_ms=1600)
    true_end = int(0.8 * RATE) + (b - a)
    fast = segment_offline(stream, config=cfg, advisor=lambda _a: "complete")[0][3]
    default = segment_offline(stream, config=cfg)[0][3]
    slow = segment_offline(stream, config=cfg, advisor=lambda _a: "incomplete")[0][3]
    assert fast < default < slow
    assert (fast - true_end) / RATE < 0.8
    assert (slow - true_end) / RATE > 1.4


@needs_vad
def test_long_speech_is_bounded():
    rng = np.random.default_rng(3)
    ep = Endpointer(config=EndpointConfig(hard_max_s=3.0, soft_max_s=2.0))

    class AlwaysSpeech:
        kind = "fake"

        def reset(self):
            pass

        def prob(self, _f):
            return 0.99

    ep.vad = AlwaysSpeech()
    ep.reset()
    events = ep.feed((0.1 * rng.standard_normal(5 * RATE)).astype(np.float32))
    ends = [e for e in events if e[0] == "end"]
    assert ends and ends[0][2] == "max_length"
    assert ends[0][1] <= 3.1 * RATE


@needs_vad
@needs_samples
def test_recorder_vad_path_stops_and_respects_the_half_duplex_gate():
    from src.desktop.audio_capture import MicrophoneRecorder

    clip = _clip(0)
    a, b = _speech_bounds(clip)
    speech = clip[a:b]

    def feed(rec, audio):
        for i in range(0, audio.size, 1024):
            rec.ingest_chunk(audio[i : i + 1024])

    rec = MicrophoneRecorder(on_auto_stop=lambda: None)
    assert rec.vad_backend == "silero"
    rec.is_recording = True
    feed(rec, np.concatenate([_silence(0.5), speech, _silence(1.5)]))
    assert rec.is_recording is False and rec.auto_stopped_due_to_silence is True

    gated = MicrophoneRecorder(on_auto_stop=lambda: None)
    gated.input_gate = lambda: False  # the app is speaking
    gated.trim_leading_silence = True
    gated.is_recording = True
    feed(gated, np.concatenate([_silence(0.5), speech, _silence(1.5)]))
    assert gated._speech_started is False
    assert gated.is_recording is True
    assert gated.collected_samples == 0
    gated.input_gate = lambda: True  # playback finished
    feed(gated, np.concatenate([speech, _silence(1.5)]))
    assert gated._speech_started is True and gated.is_recording is False


@needs_vad
def test_recorder_keeps_stream_and_preroll_between_sentences():
    from src.desktop.audio_capture import MicrophoneRecorder

    rec = MicrophoneRecorder(on_auto_stop=lambda: None)
    rec.keep_stream_open = True
    rec._stream = object()  # stands in for an open sounddevice stream
    rec.is_recording = False
    for _ in range(20):
        rec.ingest_chunk(np.full(1024, 0.01, dtype=np.float32))
    assert 0 < rec._preroll_samples <= int(0.5 * RATE) + 1024
    ok, err = rec.start()  # reuses the stream: no device reopen
    assert ok and err is None and rec.is_recording
    rec.ingest_chunk(np.full(1024, 0.01, dtype=np.float32))
    assert rec.collected_samples > 1024  # the pre-roll is the start of the new sentence
    rec.keep_stream_open = False
    rec._stream = None


def test_completeness_heuristic():
    assert looks_complete("Tôi bị đau bụng từ tối qua.", "vi") == "complete"
    assert looks_complete("tôi muốn hỏi về lịch khám của", "vi") == "incomplete"
    assert looks_complete("anh có thấy đau không", "vi") == "complete"
    assert looks_complete("bệnh nhân bị sốt và", "vi") == "incomplete"
    assert looks_complete("I have a pain in my stomach.", "en") == "complete"
    assert looks_complete("I went to the pharmacy and", "en") == "incomplete"
    assert looks_complete("Where are you from?", "en") == "complete"
    assert looks_complete("Okay, um", "en") == "incomplete"
    assert looks_complete("Well,", "en") == "incomplete"
    assert looks_complete("Yes.", "en") is None  # one word: no opinion
    assert looks_complete("", "en") is None
    assert looks_complete("你好吗", "zh") is None
