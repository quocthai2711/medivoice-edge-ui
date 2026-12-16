import numpy as np
import pytest

from src.pipeline.speech_loudness import CEILING_DB, SpeechLoudness, loudness_target_db, louder_speech

SR = 22050


def _speechlike(level: float, seconds: float = 2.0, seed: int = 0) -> np.ndarray:
    """Syllable-like bursts (amplitude-modulated harmonics) with short pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    voice = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) / k for k, f in enumerate((140, 280, 420, 900), 1))
    envelope = np.clip(np.sin(2 * np.pi * 3.0 * t), 0, None) ** 0.5
    x = voice * envelope
    return (level * x / np.max(np.abs(x))).astype(np.float32)


def _rms_db(x: np.ndarray) -> float:
    voiced = x[np.abs(x) > 1e-3]
    return 20 * np.log10(np.sqrt(np.mean(voiced**2)))


def test_quiet_voice_gets_louder_and_never_passes_the_ceiling():
    quiet = _speechlike(0.2)  # peaks at -14 dBFS, like the Chinese voice on the board
    out = louder_speech(quiet, SR)
    assert _rms_db(out) - _rms_db(quiet) > 8.0
    assert np.max(np.abs(out)) <= 10 ** (CEILING_DB / 20) + 1e-4


def test_full_scale_voice_is_limited_not_clipped():
    loud = _speechlike(1.0)
    out = louder_speech(loud, SR)
    assert np.max(np.abs(out)) <= 10 ** (CEILING_DB / 20) + 1e-4
    assert _rms_db(out) > _rms_db(loud) - 1.5  # pressed down only at the peaks


def test_streaming_in_chunks_stays_close_to_whole_sentence():
    x = _speechlike(0.3, seconds=3.0, seed=1)
    whole = louder_speech(x, SR)
    proc = SpeechLoudness(SR)
    step = int(0.37 * SR)
    streamed = np.concatenate([proc.process(x[i : i + step]) for i in range(0, len(x), step)])
    assert streamed.shape == whole.shape
    assert np.max(np.abs(streamed)) <= 10 ** (CEILING_DB / 20) + 1e-4
    assert abs(_rms_db(streamed) - _rms_db(whole)) < 0.5


def test_silence_and_empty_chunks_pass_through():
    proc = SpeechLoudness(SR)
    assert proc.process(np.zeros(0, np.float32)).size == 0
    silent = np.zeros(SR, np.float32)
    assert np.array_equal(proc.process(silent), silent)


def test_leading_silence_does_not_slow_the_first_word():
    word = _speechlike(0.2, seconds=0.5)
    x = np.concatenate([np.zeros(SR // 2, np.float32), word])
    out = louder_speech(x, SR)
    first_word = out[SR // 2 : SR // 2 + SR // 10]  # its first 100 ms
    assert _rms_db(first_word) - _rms_db(x[SR // 2 : SR // 2 + SR // 10]) > 8.0


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", -10.0), ("1", -10.0), ("0", None), ("off", None), ("-14", -14.0), ("junk", -10.0), ("5", -10.0)],
)
def test_env_switch(monkeypatch, value, expected):
    monkeypatch.setenv("MEDIVOICE_TTS_LOUDNESS", value)
    assert loudness_target_db() == expected
