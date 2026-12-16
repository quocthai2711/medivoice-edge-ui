import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.pipeline.mt_engine import MTResult
from src.pipeline.orchestrator import MediVoicePipeline, tts_degradation_code
from src.pipeline.tts_engine import TTSEngine, TTSResult


class FakeVoice:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls: list[str] = []

    def synthesize(self, text: str):
        self.calls.append(text)
        return iter(self.chunks)


def loaded_engine(chunks, **kwargs) -> tuple[TTSEngine, FakeVoice]:
    engine = TTSEngine(**kwargs)
    voice = FakeVoice(chunks)
    engine._voices = {"vi": voice, "en": voice}
    engine._is_loaded = True
    return engine, voice


def audio_chunk(values, sample_rate=22050):
    return SimpleNamespace(
        audio_float_array=np.asarray(values, dtype=np.float32),
        sample_rate=sample_rate,
    )


def test_tts_rejects_invalid_text_before_voice_dispatch():
    engine, voice = loaded_engine(
        [audio_chunk([0.0, 0.1])],
        max_text_characters=10,
    )

    with pytest.raises(TypeError, match="must be a string"):
        engine.synthesize(None, "vi")
    with pytest.raises(ValueError, match="must not be blank"):
        engine.synthesize("   ", "vi")
    with pytest.raises(ValueError, match="11 characters.*limit is 10"):
        engine.synthesize("a" * 11, "vi")
    with pytest.raises(ValueError, match="control characters"):
        engine.synthesize("Give aspirin.\x00 Do not give warfarin.", "en")

    assert voice.calls == []


def test_tts_validates_and_returns_finite_normalized_audio():
    engine, voice = loaded_engine(
        [audio_chunk([0.0, 0.25]), audio_chunk([-0.25, 0.0])]
    )

    result = engine.synthesize("Bệnh nhân ổn định.", "vi")

    assert voice.calls == ["Bệnh nhân ổn định."]
    assert result.audio.dtype == np.float32
    assert result.audio.flags.c_contiguous
    assert np.array_equal(
        result.audio,
        np.array([0.0, 0.25, -0.25, 0.0], dtype=np.float32),
    )
    assert result.sample_rate == 22050
    assert result.duration_s == pytest.approx(4 / 22050)
    assert np.isfinite(result.rtf)


@pytest.mark.parametrize(
    ("chunks", "message"),
    [
        ([audio_chunk([])], "at least one sample"),
        ([audio_chunk([0.0, np.nan])], "finite"),
        ([audio_chunk([0.0, 1.1])], "normalized"),
        ([audio_chunk([[0.0], [0.1]])], "one-dimensional"),
        (
            [audio_chunk([0.0], 22050), audio_chunk([0.0], 16000)],
            "inconsistent sample rates",
        ),
    ],
)
def test_tts_rejects_malformed_piper_audio(chunks, message):
    engine, _voice = loaded_engine(chunks)

    with pytest.raises((ValueError, RuntimeError), match=message):
        engine.synthesize("Stable.", "en")


def test_tts_rejects_unbounded_duration_and_invalid_configuration():
    engine, _voice = loaded_engine(
        [audio_chunk(np.zeros(100, dtype=np.float32), sample_rate=10000)],
        max_duration_seconds=0.005,
    )
    with pytest.raises(RuntimeError, match="duration.*limit"):
        engine.synthesize("Stable.", "en")

    with pytest.raises(ValueError, match="output_sample_rate"):
        TTSEngine(output_sample_rate=0)
    with pytest.raises(ValueError, match="max_text_characters"):
        TTSEngine(max_text_characters=True)
    with pytest.raises(ValueError, match="max_duration_seconds"):
        TTSEngine(max_duration_seconds=float("inf"))


def test_tts_stops_consuming_chunks_as_soon_as_duration_limit_is_crossed():
    class UnboundedVoice:
        def synthesize(self, _text):
            yield audio_chunk(np.zeros(6, dtype=np.float32), sample_rate=8000)
            yield audio_chunk(np.zeros(6, dtype=np.float32), sample_rate=8000)
            raise AssertionError("TTS must stop before requesting another chunk")

    engine = TTSEngine(max_duration_seconds=0.001)
    voice = UnboundedVoice()
    engine._voices = {"vi": voice, "en": voice}
    engine._is_loaded = True

    with pytest.raises(RuntimeError, match="duration exceeds limit"):
        engine.synthesize("Stable.", "en")


def test_play_audio_validates_before_device_dispatch():
    with pytest.raises(ValueError, match="finite"):
        TTSEngine.play_audio(np.array([np.nan], dtype=np.float32), 22050)


def test_play_audio_stops_device_when_wait_is_interrupted(monkeypatch):
    events = []

    def interrupted_wait():
        events.append("wait")
        raise KeyboardInterrupt

    fake_sounddevice = SimpleNamespace(
        play=lambda audio, rate: events.append(("play", audio.copy(), rate)),
        wait=interrupted_wait,
        stop=lambda: events.append("stop"),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)
    audio = np.array([0.0, 0.25], dtype=np.float32)

    with pytest.raises(KeyboardInterrupt):
        TTSEngine.play_audio(audio, 22_050)

    assert events[0][0] == "play"
    assert np.array_equal(events[0][1], audio)
    assert events[0][2] == 22_050
    assert events[1:] == ["wait", "stop"]


def test_pipeline_audio_sink_rechecks_safety_before_device_dispatch(monkeypatch):
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")
    dispatched = []
    monkeypatch.setattr(
        pipeline.tts_engine,
        "play_audio",
        lambda audio, rate: dispatched.append((audio, rate)),
    )
    audio = np.zeros(8, dtype=np.float32)

    def playback_result(**overrides):
        values = {
            "asr_text": "Check the pulse",
            "translated_text": "Kiểm tra mạch",
            "asr_language": "en",
            "target_language": "vi",
            "output_audio": audio,
            "output_sample_rate": 22_050,
            "safety_passed": True,
            "safety_issues": [],
            "requires_confirmation": False,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    with pytest.raises(RuntimeError, match="clinical safety gate"):
        pipeline.play(playback_result(safety_passed=False))
    with pytest.raises(RuntimeError, match="confirmation state"):
        pipeline.play(playback_result(requires_confirmation=True))
    with pytest.raises(RuntimeError, match="clinical safety gate"):
        pipeline.play(playback_result(safety_passed="true"))
    with pytest.raises(RuntimeError, match="confirmation state"):
        pipeline.play(playback_result(requires_confirmation="false"))
    with pytest.raises(RuntimeError, match="no longer matches"):
        pipeline.play(
            playback_result(
                asr_text="Give aspirin 5 mg",
                translated_text="Cho aspirin 50 mg",
            )
        )

    assert dispatched == []
    pipeline.play(playback_result())
    assert len(dispatched) == 1
    assert np.array_equal(dispatched[0][0], audio)
    assert dispatched[0][1] == 22_050


def test_confirmed_clinical_action_is_synthesized_only_after_explicit_consent(
    monkeypatch,
):
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")
    pipeline.tts_engine._is_loaded = True
    pipeline.tts_engine._voices = {"vi": object(), "en": object()}
    audio = np.array([0.0, 0.25], dtype=np.float32)
    synthesized = TTSResult(
        audio=audio,
        sample_rate=22_050,
        duration_s=len(audio) / 22_050,
        latency_ms=2.0,
        rtf=0.1,
        language="vi",
    )
    synthesize_calls = []
    dispatched = []
    monkeypatch.setattr(
        pipeline.tts_engine,
        "synthesize",
        lambda text, language: (
            synthesize_calls.append((text, language)) or synthesized
        ),
    )
    monkeypatch.setattr(
        pipeline.tts_engine,
        "play_audio",
        lambda value, rate: dispatched.append((value.copy(), rate)),
    )
    result = SimpleNamespace(
        asr_text="Check the pulse",
        translated_text="Kiểm tra mạch",
        asr_language="en",
        target_language="vi",
        output_audio=None,
        output_sample_rate=22_050,
        safety_passed=True,
        safety_issues=[],
        requires_confirmation=True,
    )

    with pytest.raises(RuntimeError, match="explicit confirmation is required"):
        pipeline.confirm_and_play(result, confirmed=False)
    assert synthesize_calls == []
    assert dispatched == []

    returned = pipeline.confirm_and_play(result, confirmed=True)

    assert returned is synthesized
    assert synthesize_calls == [("Kiểm tra mạch", "vi")]
    assert len(dispatched) == 1
    assert np.array_equal(dispatched[0][0], audio)
    assert dispatched[0][1] == 22_050


def test_pipeline_revalidates_cached_audio_before_return(
    monkeypatch,
    mark_pipeline_ready,
):
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")
    mark_pipeline_ready(pipeline)
    monkeypatch.setattr(
        pipeline.audio_frontend.denoiser,
        "suppress",
        lambda audio, _sample_rate: audio,
    )
    monkeypatch.setattr(
        pipeline.asr_engine,
        "transcribe",
        lambda *_args, **_kwargs: SimpleNamespace(
            text="Check the pulse",
            language="en",
            confidence=1.0,
            latency_ms=1.0,
        ),
    )
    monkeypatch.setattr(
        pipeline.flash_cache,
        "lookup",
        lambda *_args: SimpleNamespace(
            source_lang="en",
            translated_text="Kiểm tra mạch",
            target_lang="vi",
            audio=np.array([np.nan], dtype=np.float32),
            audio_sample_rate=22050,
            requires_confirmation=False,
        ),
    )

    with pytest.raises(ValueError, match="finite"):
        pipeline.translate_speech(
            np.zeros(1600, dtype=np.float32),
            source_lang="en",
            target_lang="vi",
        )

    stats = pipeline.get_performance_stats()
    assert stats["total_translations"] == 0
    assert stats["cache_hits"] == 0
    assert stats["latency_window_samples"] == 0


def test_pipeline_records_pre_synthesized_cache_latency(
    monkeypatch,
    mark_pipeline_ready,
):
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")
    mark_pipeline_ready(pipeline)
    monkeypatch.setattr(
        pipeline.audio_frontend.denoiser,
        "suppress",
        lambda audio, _sample_rate: audio,
    )
    monkeypatch.setattr(
        pipeline.asr_engine,
        "transcribe",
        lambda *_args, **_kwargs: SimpleNamespace(
            text="Check the pulse",
            language="en",
            confidence=1.0,
            latency_ms=1.0,
        ),
    )
    monkeypatch.setattr(
        pipeline.flash_cache,
        "lookup",
        lambda *_args: SimpleNamespace(
            source_lang="en",
            translated_text="Kiểm tra mạch",
            target_lang="vi",
            audio=np.zeros(8, dtype=np.float32),
            audio_sample_rate=22050,
            requires_confirmation=False,
        ),
    )

    result = pipeline.translate_speech(
        np.zeros(1600, dtype=np.float32),
        source_lang="en",
        target_lang="vi",
    )
    stats = pipeline.get_performance_stats()

    assert result.from_cache
    assert stats["total_translations"] == 1
    assert stats["cache_hits"] == 1
    assert stats["latency_window_samples"] == 1
    assert len(pipeline._latency_history) == 1


def test_pipeline_applies_tts_boundary_configuration():
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")

    assert pipeline.tts_engine.requested_sample_rate == 22050
    assert pipeline.tts_engine.max_text_characters == 4096
    assert pipeline.tts_engine.max_duration_seconds == 120.0


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (FileNotFoundError("secret path"), "tts_artifact_unavailable"),
        (OSError("private device detail"), "tts_device_io_error"),
        (ValueError("private tensor detail"), "tts_output_validation_error"),
        (RuntimeError("private backend detail"), "tts_runtime_error"),
    ],
)
def test_tts_degradation_codes_are_stable_and_redacted(error, expected_code):
    assert tts_degradation_code(error) == expected_code
    assert str(error) not in tts_degradation_code(error)


def test_pipeline_preserves_safe_text_when_configured_tts_fallback_fires(
    monkeypatch,
    mark_pipeline_ready,
    caplog,
):
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")
    mark_pipeline_ready(pipeline)
    monkeypatch.setattr(
        pipeline.audio_frontend.denoiser,
        "suppress",
        lambda audio, _sample_rate: audio,
    )
    monkeypatch.setattr(
        pipeline.asr_engine,
        "transcribe",
        lambda *_args, **_kwargs: SimpleNamespace(
            text="Check the pulse",
            language="en",
            confidence=1.0,
            latency_ms=1.0,
        ),
    )
    monkeypatch.setattr(pipeline.flash_cache, "lookup", lambda *_args: None)
    monkeypatch.setattr(
        pipeline.mt_engine,
        "translate",
        lambda text, source_lang, target_lang: MTResult(
            source_text=text,
            translated_text="Kiểm tra mạch",
            source_lang=source_lang,
            target_lang=target_lang,
            latency_ms=1.0,
            first_token_ms=None,
            tokens_generated=3,
            from_cache=False,
        ),
    )

    def fail_tts(*_args, **_kwargs):
        raise RuntimeError("PATIENT_SECRET_BACKEND_DETAIL")

    monkeypatch.setattr(pipeline.tts_engine, "synthesize", fail_tts)
    caplog.set_level("INFO", logger="src.pipeline.orchestrator")

    result = pipeline.translate_speech(
        np.zeros(1600, dtype=np.float32),
        source_lang="en",
        target_lang="vi",
    )

    assert result.safety_passed
    assert result.translated_text == "Kiểm tra mạch"
    assert result.output_audio is None
    assert result.degraded_mode == "text_only"
    assert result.degradation_code == "tts_runtime_error"
    assert result.latency_breakdown["tts_ms"] >= 0.0
    stats = pipeline.get_performance_stats()
    assert stats["total_translations"] == 1
    assert stats["text_only_tts_fallbacks"] == 1
    assert stats["text_only_tts_fallback_rate"] == 1.0
    assert "PATIENT_SECRET_BACKEND_DETAIL" not in caplog.text
    assert "degradation_code=tts_runtime_error" in caplog.text


def test_pipeline_propagates_tts_failure_when_fallback_is_disabled(
    monkeypatch,
    mark_pipeline_ready,
):
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")
    pipeline.allow_text_only_tts_fallback = False
    mark_pipeline_ready(pipeline)
    monkeypatch.setattr(
        pipeline.audio_frontend.denoiser,
        "suppress",
        lambda audio, _sample_rate: audio,
    )
    monkeypatch.setattr(
        pipeline.asr_engine,
        "transcribe",
        lambda *_args, **_kwargs: SimpleNamespace(
            text="Check the pulse",
            language="en",
            confidence=1.0,
            latency_ms=1.0,
        ),
    )
    monkeypatch.setattr(pipeline.flash_cache, "lookup", lambda *_args: None)
    monkeypatch.setattr(
        pipeline.mt_engine,
        "translate",
        lambda text, source_lang, target_lang: MTResult(
            source_text=text,
            translated_text="Kiểm tra mạch",
            source_lang=source_lang,
            target_lang=target_lang,
            latency_ms=1.0,
            first_token_ms=None,
            tokens_generated=3,
            from_cache=False,
        ),
    )

    def fail_tts(*_args, **_kwargs):
        raise RuntimeError("tts failed")

    monkeypatch.setattr(pipeline.tts_engine, "synthesize", fail_tts)

    with pytest.raises(RuntimeError, match="tts failed"):
        pipeline.translate_speech(
            np.zeros(1600, dtype=np.float32),
            source_lang="en",
            target_lang="vi",
        )

    assert pipeline.get_performance_stats()["total_translations"] == 0


def test_pipeline_uses_startup_text_only_mode_without_tts_dispatch(
    monkeypatch,
    mark_pipeline_ready,
):
    pipeline = MediVoicePipeline(config_path="configs/pipeline_config.yaml")
    mark_pipeline_ready(pipeline)
    pipeline.tts_engine._is_loaded = False
    pipeline.tts_engine._voices = {}
    pipeline._tts_startup_degradation_code = "tts_artifact_unavailable"
    monkeypatch.setattr(
        pipeline.audio_frontend.denoiser,
        "suppress",
        lambda audio, _sample_rate: audio,
    )
    monkeypatch.setattr(
        pipeline.asr_engine,
        "transcribe",
        lambda *_args, **_kwargs: SimpleNamespace(
            text="Check the pulse",
            language="en",
            confidence=1.0,
            latency_ms=1.0,
        ),
    )
    monkeypatch.setattr(pipeline.flash_cache, "lookup", lambda *_args: None)
    monkeypatch.setattr(
        pipeline.mt_engine,
        "translate",
        lambda text, source_lang, target_lang: MTResult(
            source_text=text,
            translated_text="Kiểm tra mạch",
            source_lang=source_lang,
            target_lang=target_lang,
            latency_ms=1.0,
            first_token_ms=None,
            tokens_generated=3,
            from_cache=False,
        ),
    )

    def unexpected_synthesis(*_args, **_kwargs):
        raise AssertionError("Unready TTS must not be dispatched")

    monkeypatch.setattr(pipeline.tts_engine, "synthesize", unexpected_synthesis)

    result = pipeline.translate_speech(
        np.zeros(1600, dtype=np.float32),
        source_lang="en",
        target_lang="vi",
    )

    assert result.safety_passed
    assert result.translated_text == "Kiểm tra mạch"
    assert result.output_audio is None
    assert result.degraded_mode == "text_only"
    assert result.degradation_code == "tts_artifact_unavailable"
    assert pipeline.get_performance_stats()["text_only_tts_fallbacks"] == 1


def test_vieneu_chunk_over_full_scale_is_scaled_not_rejected():
    import numpy as np

    from src.pipeline.tts_engine import _within_full_scale, validate_tts_audio

    loud = np.array([0.2, -1.3, 0.5], dtype=np.float32)
    out = _within_full_scale(loud)
    assert abs(float(np.max(np.abs(out))) - 0.99) < 1e-6
    validate_tts_audio(out, 48000)  # no ValueError
    ok = np.array([0.2, -0.5], dtype=np.float32)
    assert np.array_equal(_within_full_scale(ok), ok)
    assert np.isnan(_within_full_scale(np.array([np.nan], dtype=np.float32))).all()


# --------------------------------------------------------------------------- streaming engine
# Fakes only: no model, no sound card (28/11/2026, docs/submission/TTS_RESULTS_2026-11.md).
import threading  # noqa: E402
import time as _time  # noqa: E402

from src.pipeline.tts_engine import (  # noqa: E402
    SpeakStats,
    StreamingVoiceTTS,
    _AudioCache,
    streaming_pieces,
    time_stretch,
    trim_stream_silence,
)

RATE = 8000


def tone(seconds: float = 0.2, level: float = 0.3, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class PieceVoice:
    """A Piper-like voice: one chunk per synthesized piece; remembers what it was asked."""

    def __init__(self, seconds: float = 0.2, bad_on: str | None = None):
        self.calls: list[str] = []
        self.seconds = seconds
        self.bad_on = bad_on
        self.asked = threading.Event()  # set when a second piece is requested

    def synthesize(self, text: str):
        self.calls.append(text)
        if len(self.calls) >= 2:
            self.asked.set()
        audio = tone(self.seconds)
        if self.bad_on and self.bad_on in text:
            audio = audio.copy()
            audio[3] = np.nan
        yield SimpleNamespace(sample_rate=RATE, audio_float_array=audio)


class FakeOutput:
    """Stands in for the sounddevice module; records what would have been played."""

    def __init__(self, on_write=None):
        self.written: list[np.ndarray] = []
        self.events: list[str] = []
        self.on_write = on_write
        self.opened = 0

    def OutputStream(self, samplerate, channels, dtype):  # noqa: N802 - sounddevice's name
        out = self
        out.opened += 1
        out.rate = samplerate

        class _Stream:
            def start(self):
                out.events.append("start")

            def write(self, data):
                if out.on_write is not None:
                    out.on_write(data)
                out.written.append(np.asarray(data).reshape(-1).copy())

            def stop(self):
                out.events.append("stop")

            def abort(self):
                out.events.append("abort")

            def close(self):
                out.events.append("close")

        return _Stream()

    @property
    def seconds(self) -> float:
        return sum(len(w) for w in self.written) / RATE


def streaming_engine(voice, monkeypatch, output: FakeOutput | None = None, **kwargs):
    engine = StreamingVoiceTTS(
        en_voices={"female": "f.onnx", "male": "m.onnx"}, vi_fallback_model_path="vi.onnx", **kwargs
    )
    engine._piper = {"en:female": voice, "en:male": voice, "vi:fallback": voice}
    engine._vi_backend = "piper"
    engine._is_loaded = True
    output = output or FakeOutput()
    monkeypatch.setitem(sys.modules, "sounddevice", output)
    monkeypatch.delenv("MEDIVOICE_MUTE_AUDIO", raising=False)
    for name in ("MEDIVOICE_TTS_PREFETCH", "MEDIVOICE_TTS_CLAUSES", "MEDIVOICE_TTS_TRIM",
                 "MEDIVOICE_TTS_CACHE_MB", "MEDIVOICE_VOICE_TEXT", "MEDIVOICE_TTS_PREOPEN"):
        monkeypatch.delenv(name, raising=False)
    return engine, output


LONG_EN = "Take metformin five hundred milligrams, twice a day, right after meals."


def test_streaming_pieces_put_the_first_clause_first_and_keep_the_text():
    pieces = streaming_pieces(LONG_EN)
    assert pieces == ["Take metformin five hundred milligrams,", "twice a day, right after meals."]
    assert streaming_pieces("Okay, thank you.") == ["Okay, thank you."]
    assert streaming_pieces("Where do I go for the ultrasound") == ["Where do I go for the ultrasound"]
    text = ("The baby has a fever of thirty-nine degrees, give Efferalgan one hundred fifty milligrams. "
            "Use Panadol for headaches, at most eight tablets a day.")
    pieces = streaming_pieces(text)
    assert " ".join(pieces) == text and len(pieces) >= 2
    assert len(pieces[0].split()) <= len(pieces[1].split())  # later pieces may grow, the first is short


def test_speech_starts_after_the_first_clause_and_later_text_is_synthesized_meanwhile(monkeypatch):
    voice = PieceVoice()
    seen: list[bool] = []
    output = FakeOutput(on_write=lambda _data: seen.append(voice.asked.wait(timeout=2.0)) if not seen else None)
    engine, output = streaming_engine(voice, monkeypatch, output)

    stats = engine.speak(LONG_EN, language="en")

    assert voice.calls == ["Take metformin five hundred milligrams,", "twice a day, right after meals."]
    assert seen == [True]  # the second piece was requested while the first was still being written
    assert isinstance(stats, SpeakStats) and stats.first_audio_ms >= stats.synth_first_ms >= 0.0
    assert stats.audio_seconds == pytest.approx(output.seconds) and not stats.cached and not stats.stopped
    assert output.events == ["start", "stop", "close"] and output.opened == 1


def test_on_a_busy_cpu_the_first_clause_waits_instead_of_stalling_mid_sentence(monkeypatch):
    """The first piece goes out at once only if the next one can be ready before it has played."""

    class TimedVoice(PieceVoice):
        def __init__(self, first_piece_takes: float):
            super().__init__(seconds=0.2)
            self.first_piece_takes = first_piece_takes
            self.first_written = threading.Event()
            self.second_saw_playback: list[bool] = []

        def synthesize(self, text: str):
            if not self.calls:
                _time.sleep(self.first_piece_takes)
            else:  # the second piece: was the first one already being played?
                self.second_saw_playback.append(self.first_written.wait(timeout=0.4))
            yield from super().synthesize(text)

    for takes, expect_early_start in ((0.0, True), (0.6, False)):  # 0.6 s for 0.2 s of audio: too slow
        voice = TimedVoice(takes)
        output = FakeOutput(on_write=lambda _data, v=voice: v.first_written.set())
        engine, output = streaming_engine(voice, monkeypatch, output)
        monkeypatch.setenv("MEDIVOICE_TTS_CACHE_MB", "0")

        stats = engine.speak(LONG_EN, language="en")

        assert voice.second_saw_playback == [expect_early_start]
        assert len(voice.calls) == 2 and stats.audio_seconds == pytest.approx(0.4, abs=0.02)  # nothing lost


def test_prefetch_and_clause_switches_restore_the_previous_behaviour(monkeypatch):
    voice = PieceVoice()
    seen: list[bool] = []
    output = FakeOutput(on_write=lambda _data: seen.append(voice.asked.wait(timeout=0.2)) if not seen else None)
    engine, output = streaming_engine(voice, monkeypatch, output)
    monkeypatch.setenv("MEDIVOICE_TTS_PREFETCH", "0")

    engine.speak(LONG_EN, language="en")
    assert seen == [False]  # nothing is synthesized while audio is being written
    assert len(voice.calls) == 2

    voice.calls.clear()
    monkeypatch.setenv("MEDIVOICE_TTS_CLAUSES", "0")
    monkeypatch.setenv("MEDIVOICE_TTS_CACHE_MB", "0")
    engine.speak(LONG_EN, language="en")
    assert voice.calls == [LONG_EN]  # the whole sentence in one synthesis, as before


def test_every_chunk_is_validated_before_it_reaches_the_device(monkeypatch):
    voice = PieceVoice(bad_on="twice")
    engine, output = streaming_engine(voice, monkeypatch)

    with pytest.raises(ValueError, match="finite"):
        engine.speak(LONG_EN, language="en")

    assert all(np.isfinite(block).all() for block in output.written)
    assert output.seconds <= 0.2 + 1e-6  # only the valid first piece was written
    assert output.events[-1] == "close"
    assert engine.cache_info()["entries"] == 0  # a failed sentence is not remembered


def test_text_and_duration_limits_hold_for_the_streaming_engine(monkeypatch):
    voice = PieceVoice()
    engine, output = streaming_engine(voice, monkeypatch, max_text_characters=10)
    with pytest.raises(ValueError, match="limit is 10"):
        engine.speak("a" * 11, language="en")
    with pytest.raises(ValueError, match="control characters"):
        engine.speak("Hi.\x00", language="en")
    with pytest.raises(ValueError, match="rate"):
        engine.speak("Hi.", language="en", rate=float("nan"))
    assert voice.calls == [] and output.written == []

    engine, output = streaming_engine(PieceVoice(seconds=0.5), monkeypatch, max_duration_seconds=0.3)
    with pytest.raises(RuntimeError, match="duration exceeds limit"):
        engine.speak("Stable.", language="en")
    assert output.written == []


def test_the_voice_gets_spoken_forms_but_the_caller_text_is_not_changed(monkeypatch):
    voice = PieceVoice()
    engine, _output = streaming_engine(voice, monkeypatch)
    text = "Give 5 mg IV."

    engine.speak(text, language="en")
    assert voice.calls == ["Give five milligrams I V."] and text == "Give 5 mg IV."

    voice.calls.clear()
    monkeypatch.setenv("MEDIVOICE_VOICE_TEXT", "0")
    monkeypatch.setenv("MEDIVOICE_TTS_CACHE_MB", "0")
    engine.speak(text, language="en")
    assert voice.calls == [text]


def test_a_repeated_sentence_is_replayed_from_the_bounded_cache(monkeypatch):
    voice = PieceVoice()
    engine, output = streaming_engine(voice, monkeypatch)

    first = engine.speak("Stable.", language="en")
    again = engine.speak("Stable.", language="en")

    assert voice.calls == ["Stable."]  # synthesized once
    assert not first.cached and again.cached
    assert again.audio_seconds == pytest.approx(first.audio_seconds)
    assert output.seconds == pytest.approx(2 * first.audio_seconds)
    assert np.allclose(output.written[0], output.written[len(output.written) // 2], atol=1e-4)

    engine.set_gender("male")  # another voice is another entry
    engine.speak("Stable.", language="en")
    assert len(voice.calls) == 2

    monkeypatch.setenv("MEDIVOICE_TTS_CACHE_MB", "0")
    engine.speak("Stable.", language="en")
    assert len(voice.calls) == 3

    cache = _AudioCache()
    one_second = tone(1.0)
    for index in range(5):
        cache.put(("v", "en", f"s{index}"), RATE, one_second, max_bytes=3 * one_second.size * 2 + 10)
    assert len(cache) == 3 and cache.nbytes <= 3 * one_second.size * 2 + 10  # oldest entries dropped
    assert cache.get(("v", "en", "s0")) is None and cache.get(("v", "en", "s4")) is not None
    cache.put(("v", "en", "huge"), RATE, tone(3.0), max_bytes=3 * one_second.size * 2 + 10)
    assert cache.get(("v", "en", "huge")) is None  # one sentence may not take over the cache


def test_stop_interrupts_the_sentence_and_does_not_cache_it(monkeypatch):
    voice = PieceVoice(seconds=1.0)
    engine_box: list[StreamingVoiceTTS] = []
    output = FakeOutput(on_write=lambda _data: engine_box[0].stop() if len(output.written) == 1 else None)
    engine, output = streaming_engine(voice, monkeypatch, output)
    engine_box.append(engine)

    stats = engine.speak(LONG_EN, language="en")

    assert stats.stopped and stats.played_seconds < 0.5
    assert "abort" in output.events and "stop" not in output.events and output.events[-1] == "close"
    assert engine.cache_info()["entries"] == 0
    after = engine.speak("Stable.", language="en")  # the next sentence plays normally
    assert not after.stopped and after.played_seconds == pytest.approx(1.0)


def test_slow_rate_plays_the_whole_sentence_stretched_and_reports_the_normal_length(monkeypatch):
    voice = PieceVoice(seconds=1.0)
    engine, output = streaming_engine(voice, monkeypatch)

    slow = engine.speak(LONG_EN, language="en", rate=0.75)

    assert voice.calls == [LONG_EN]  # one synthesis of the whole sentence
    assert slow.rate == 0.75 and slow.audio_seconds == pytest.approx(1.0)
    assert slow.played_seconds == pytest.approx(1.0 / 0.75, abs=0.02) == pytest.approx(output.seconds, abs=0.02)
    normal = engine.speak(LONG_EN, language="en")  # same sentence at normal speed: from the cache
    assert normal.cached and len(voice.calls) == 1
    assert np.array_equal(time_stretch(tone(1.0), 1.0, RATE), tone(1.0))


def test_output_device_is_opened_while_the_first_chunk_is_synthesized(monkeypatch):
    class KnownRateVoice(PieceVoice):
        """Like Piper: the sample rate is known before anything is synthesized."""

        def __init__(self, declared_rate: int):
            super().__init__()
            self.config = SimpleNamespace(sample_rate=declared_rate)
            self.device_was_open: list[bool] = []
            self.opened = threading.Event()

        def synthesize(self, text: str):
            self.device_was_open.append(self.opened.wait(timeout=2.0))
            yield from super().synthesize(text)

    voice = KnownRateVoice(RATE)
    output = FakeOutput()
    start_stream = output.OutputStream

    def opening(samplerate, channels, dtype):
        stream = start_stream(samplerate, channels, dtype)
        voice.opened.set()
        return stream

    output.OutputStream = opening
    engine, output = streaming_engine(voice, monkeypatch, output)

    stats = engine.speak("Stable.", language="en")
    assert voice.device_was_open == [True] and output.opened == 1  # opened before the first chunk existed
    assert stats.first_audio_ms >= stats.synth_first_ms

    # A voice that delivers another rate than announced (the fallback spoke): reopened, not mis-played.
    other = KnownRateVoice(16000)
    other.opened.set()
    engine, output = streaming_engine(other, monkeypatch)
    engine.speak("Stable.", language="en")
    assert output.opened == 2 and output.rate == RATE and output.events.count("close") == 2

    # Switch off: the device is opened only when the first chunk is there, as before.
    late = KnownRateVoice(RATE)
    engine, output = streaming_engine(late, monkeypatch)
    monkeypatch.setenv("MEDIVOICE_TTS_PREOPEN", "0")
    late_seen: list[bool] = []
    late.synthesize = lambda text: (late_seen.append(output.opened > 0) or iter(PieceVoice.synthesize(late, text)))
    engine.speak("Stable.", language="en")
    assert late_seen == [False] and output.opened == 1


def test_muted_run_synthesizes_without_touching_the_sound_card(monkeypatch):
    voice = PieceVoice()
    engine, output = streaming_engine(voice, monkeypatch)
    monkeypatch.setenv("MEDIVOICE_MUTE_AUDIO", "1")

    stats = engine.speak(LONG_EN, language="en")

    assert output.opened == 0 and output.written == []
    assert stats.audio_seconds == pytest.approx(0.4) and stats.device_open_ms == 0.0


def test_pause_between_piper_pieces_is_a_clause_pause_not_the_voice_closing_silence(monkeypatch):
    class TrailingVoice(PieceVoice):
        """Piper closes a piece that ends in a comma with a long silence (measured: up to ~1 s)."""

        def synthesize(self, text: str):
            self.calls.append(text)
            yield SimpleNamespace(sample_rate=RATE, audio_float_array=np.concatenate(
                [tone(0.3), np.zeros(int(0.6 * RATE), dtype=np.float32)]))

    engine, output = streaming_engine(TrailingVoice(), monkeypatch)
    monkeypatch.setenv("MEDIVOICE_TTS_CACHE_MB", "0")

    stats = engine.speak(LONG_EN, language="en")  # two pieces, joined at a comma
    assert stats.audio_seconds == pytest.approx(0.3 + 0.20 + 0.3 + 0.08, abs=0.02)

    two = engine.speak("Stable now. Go home today, please.", language="en")  # joined at a sentence end
    assert two.audio_seconds == pytest.approx(0.3 + 0.08, abs=0.02)  # too short to split: one piece

    monkeypatch.setenv("MEDIVOICE_TTS_TRIM", "0")
    assert engine.speak(LONG_EN, language="en").audio_seconds == pytest.approx(1.8, abs=0.02)  # as the voice returned it


def test_silence_level_follows_the_voice_loudness():
    """Piper is normalized to full scale and ends in a noise floor near -45 dBFS: silence is
    40 dB under the loudest sample, never lower than -50 dBFS."""
    from src.pipeline.tts_engine import trim_edges

    rng = np.random.default_rng(0)
    floor = (0.006 * rng.uniform(-1, 1, int(0.5 * RATE))).astype(np.float32)  # -44 dBFS noise
    loud = np.concatenate([tone(0.3, level=0.9), floor])
    assert len(trim_edges(loud, RATE, 0.04, 0.08)) / RATE == pytest.approx(0.3 + 0.08, abs=0.01)
    quiet = np.concatenate([tone(0.3, level=0.15), floor])  # a quiet voice: the same floor is sound
    assert len(trim_edges(quiet, RATE, 0.04, 0.08)) == len(quiet)
    chunks = list(trim_stream_silence(iter([(RATE, tone(0.3, level=0.9)), (RATE, floor)])))
    assert sum(len(c) for _r, c in chunks) / RATE == pytest.approx(0.3 + 0.08, abs=0.02)


def test_edge_silence_is_trimmed_without_waiting_for_the_next_chunk():
    silence = np.zeros(int(0.5 * RATE), dtype=np.float32)
    first = np.concatenate([silence, tone(0.3), silence])  # 0.5 s silent lead, 0.5 s pause after
    second = np.concatenate([tone(0.3), silence])

    stream = trim_stream_silence(iter([(RATE, first), (RATE, second)]))
    rate, head = next(stream)  # available before the second chunk exists
    assert rate == RATE and 0.3 <= len(head) / RATE <= 0.3 + 0.04 + 0.08 + 1e-3
    rest = [chunk for _rate, chunk in stream]
    total = (len(head) + sum(len(c) for c in rest)) / RATE
    # lead and final tail are gone, the 0.5 s pause between the two sounds is still there
    assert total == pytest.approx(0.04 + 0.3 + 0.5 + 0.3 + 0.08, abs=0.02)
    only_silence = list(trim_stream_silence(iter([(RATE, silence), (RATE, silence)])))
    assert len(only_silence) == 1 and len(only_silence[0][1]) == int(0.08 * RATE)  # still an utterance, a short one


class FailingVieNeu:
    sample_rate = RATE

    def __init__(self, fail_after: int = 0):
        self.fail_after = fail_after
        self.is_ready = True
        self.restarts = 0
        self.restarted = threading.Event()

    def stream(self, text, voice=None):
        for _ in range(self.fail_after):
            yield tone(0.2)
        self.is_ready = False
        raise RuntimeError("VieNeu TTS gave no audio for 20 s")

    def restart(self):
        self.restarts += 1
        self.is_ready = True
        self.restarted.set()

    def close(self):
        pass


def test_dead_vieneu_server_falls_back_to_piper_for_the_sentence_and_restarts(monkeypatch):
    fallback = PieceVoice()
    client = FailingVieNeu()
    engine, output = streaming_engine(
        fallback, monkeypatch, vi_vieneu_voices={"female": "A", "male": "B"}, vieneu_client=client
    )
    engine._vi_backend = "vieneu"

    engine.speak("Bệnh nhân ổn định.", language="vi")

    assert fallback.calls == ["Bệnh nhân ổn định."] and output.seconds == pytest.approx(0.2)
    assert client.restarted.wait(timeout=2.0) and client.restarts == 1


def test_vieneu_failure_in_mid_sentence_is_an_error_not_a_second_reading(monkeypatch):
    fallback = PieceVoice()
    client = FailingVieNeu(fail_after=1)
    engine, _output = streaming_engine(
        fallback, monkeypatch, vi_vieneu_voices={"female": "A", "male": "B"}, vieneu_client=client
    )
    engine._vi_backend = "vieneu"

    with pytest.raises(RuntimeError, match="no audio"):
        engine.speak("Bệnh nhân ổn định.", language="vi")

    assert fallback.calls == []  # the sentence is not started again with another voice


def test_client_speak_phrase_returns_duration_and_stop_reaches_the_engine(monkeypatch):
    from src.desktop.pipeline_client import SubprocessPipelineClient
    from src.pipeline.tts_engine import SpokenPhrase

    voice = PieceVoice(seconds=1.0)
    engine, _output = streaming_engine(voice, monkeypatch)
    client = SubprocessPipelineClient()
    monkeypatch.setattr(client, "_ensure_tts_engine", lambda on_loading=None: engine)
    client._tts_engine = engine

    spoken = client.speak_phrase("Where does it hurt?", "en")
    assert isinstance(spoken, SpokenPhrase) and spoken.rate == 1.0 and not spoken.cached
    assert spoken.audio_seconds == pytest.approx(1.0) == pytest.approx(spoken.played_seconds)

    slow = client.speak_phrase("Where does it hurt?", "en", rate=0.75)
    assert slow.cached and slow.audio_seconds == pytest.approx(1.0)  # the pace reference stays the normal length
    assert slow.played_seconds == pytest.approx(1.0 / 0.75, abs=0.02)
    assert voice.calls == ["Where does it hurt?"]
    assert client.speak_text("Where does it hurt?", "en") == pytest.approx(client.last_tts_stats.first_audio_ms)

    client.stop_audio_playback()
    assert engine._stop.is_set()


def test_learning_module_speaks_through_the_public_client_api(tmp_path, monkeypatch):
    """LearnAdapter.speak(): normal and slow playback go through client.speak_phrase, and the
    phrase's normal-speed length comes back as the pace reference. No private engine access."""
    from src.pipeline.tts_engine import SpokenPhrase
    from src.web.learn_adapter import SLOW_RATE, ActivityGuard, LearnAdapter
    from test_learn_fixtures import Clock, write_content

    class Client:
        model_states = {"asr": "READY", "tts": "READY"}
        language_pair = ("vi", "en")
        is_busy = False
        last_tts_stats = None

        def __init__(self):
            self.calls: list[tuple[str, str, float]] = []

        def supported_pairs(self):
            return ["vi-en"]

        def speak_phrase(self, text, lang, *, rate=1.0):
            self.calls.append((text, lang, rate))
            return SpokenPhrase(first_audio_ms=250.0, audio_seconds=2.4, played_seconds=2.4 / rate,
                                rate=rate, voice="test", cached=len(self.calls) > 1)

        def _ensure_tts_engine(self):
            raise AssertionError("the learning module must not reach into the client's engine")

    client = Client()
    state = SimpleNamespace(stage="IDLE", continuous_active=False, tts_degraded_reason="")
    controller = SimpleNamespace(client=client, state=state, project_root=tmp_path, worker_lock=threading.RLock(), recorder=None)
    learn = LearnAdapter(controller, ActivityGuard(controller), fake=False,
                         phrasebook_path=write_content(tmp_path / "content"), today=Clock())

    assert learn.speak("Tôi bị đau đầu.", "vi") == {"ok": True, "first_audio_ms": 250.0, "slow": False, "seconds": 2.4}
    slow = learn.speak("Tôi bị đau đầu.", "vi", slow=True)
    assert slow == {"ok": True, "first_audio_ms": 250.0, "slow": True, "seconds": 2.4}  # reference = normal speed
    assert client.calls == [("Tôi bị đau đầu.", "vi", 1.0), ("Tôi bị đau đầu.", "vi", SLOW_RATE)]


_STUB_VIENEU = """
import os, time
import numpy as np


class Vieneu:
    sample_rate = 8000

    def __init__(self, precision="int8"):
        if os.environ.get("STUB_VIENEU_HANG_START") == "1":
            time.sleep(60)

    def infer(self, text):
        return np.zeros(8, dtype=np.float32)

    def list_preset_voices(self):
        return [("x", "Voice A")]

    def infer_stream(self, text, voice=None):
        if text == "hang":
            time.sleep(60)
        if text == "die":
            os._exit(3)
        if text == "fail":
            raise ValueError("boom")
        for i in range(40 if text == "long" else 2):
            if text == "long":
                time.sleep(0.05)
            yield np.full(16, 0.5 if text == "long" else 0.1 * (i + 1), dtype=np.float32)
"""


@pytest.fixture
def vieneu_server(tmp_path, monkeypatch):
    """The real scripts/vieneu_tts_server.py with a stub ``vieneu`` package: no model."""
    from pathlib import Path

    from src.pipeline.vieneu_client import DEFAULT_SERVER, VieNeuClient

    (tmp_path / "vieneu.py").write_text(_STUB_VIENEU, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    clients: list[VieNeuClient] = []

    def make(**kwargs) -> VieNeuClient:
        client = VieNeuClient(python=Path(sys.executable), server=DEFAULT_SERVER, hf_home=tmp_path, **kwargs)
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.close()


def test_vieneu_client_streams_chunks_and_survives_a_failed_sentence(vieneu_server):
    client = vieneu_server()
    client.start()
    assert client.is_ready and client.sample_rate == 8000 and client.voices == ["Voice A"]

    chunks = list(client.stream("xin chào", voice="Voice A"))
    assert [len(c) for c in chunks] == [16, 16] and chunks[1][0] == pytest.approx(0.2)
    with pytest.raises(RuntimeError, match="boom"):
        list(client.stream("fail"))
    assert len(list(client.stream("xin chào"))) == 2  # the server keeps serving after an error


def test_vieneu_client_times_out_instead_of_waiting_forever(vieneu_server):
    psutil = pytest.importorskip("psutil")
    client = vieneu_server(first_chunk_timeout_s=0.5)
    client.start()
    proc = client.proc
    family = [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)]

    started = _time.perf_counter()
    with pytest.raises(RuntimeError, match="no audio"):
        list(client.stream("hang"))

    assert _time.perf_counter() - started < 5.0
    assert not client.is_ready and proc.poll() is not None  # the hung server was killed
    _gone, alive = psutil.wait_procs(family, timeout=5)
    assert alive == []  # ... with the interpreter a venv launcher starts as its child
    with pytest.raises(RuntimeError, match="not running"):
        list(client.stream("xin chào"))
    client.restart()
    assert client.is_ready and len(list(client.stream("xin chào"))) == 2


def test_vieneu_client_reports_a_server_that_exits(vieneu_server):
    client = vieneu_server()
    client.start()
    with pytest.raises(RuntimeError, match="exited"):
        list(client.stream("die"))
    assert not client.is_ready


def test_vieneu_is_never_read_ahead_of_the_listener(vieneu_server, monkeypatch):
    """VieNeu sizes its chunks by back-pressure on its output: the client reads a packet only
    when asked, and the engine keeps at most one finished chunk waiting."""
    from src.pipeline.tts_engine import _Prefetch

    client = vieneu_server()
    client.start()
    stream = client.stream("long")  # 40 chunks, one every 50 ms
    next(stream)
    _time.sleep(0.5)  # ten more chunks are ready on the server side by now
    assert client._packets.qsize() == 0  # none of them was taken off the pipe
    stream.close()

    pulled: list[int] = []

    def source():
        for index in range(20):
            pulled.append(index)
            yield index

    paced = _Prefetch(source(), ahead=1)
    chunks = iter(paced)
    assert next(chunks) == 0
    _time.sleep(0.4)
    assert len(pulled) <= 3  # one played, one waiting, one in the worker's hand
    paced.close()

    pulled.clear()
    eager = _Prefetch(source())  # Piper / MeloTTS / Supertonic pieces: everything, at once
    assert next(iter(eager)) == 0
    _time.sleep(0.2)
    assert len(pulled) == 20


def test_vieneu_client_cancels_an_abandoned_sentence(vieneu_server):
    client = vieneu_server()
    client.start()

    stream = client.stream("long")  # 40 chunks, 2 s
    assert next(stream)[0] == pytest.approx(0.5)
    stream.close()  # Stop pressed
    started = _time.perf_counter()
    chunks = list(client.stream("xin chào"))  # must not get the tail of the cancelled sentence

    assert [float(c[0]) for c in chunks] == [pytest.approx(0.1), pytest.approx(0.2)]
    assert _time.perf_counter() - started < 1.5  # the server stopped the long sentence early


def test_clause_pieces_lose_the_voice_own_edge_silence(tmp_path, monkeypatch):
    """Supertonic returns ~0.4 s of silence before and ~0.6 s after every piece."""
    from src.pipeline.pairs.tts import SherpaTTS
    from src.pipeline.tts_engine import trim_edges

    rate = 8000
    silence = lambda seconds: np.zeros(int(seconds * rate), dtype=np.float32)  # noqa: E731
    padded = np.concatenate([silence(0.4), tone(0.5), silence(0.6)])
    voice = SherpaTTS("melo", tmp_path)
    voice._tts = SimpleNamespace(sample_rate=rate, generate=lambda text, sid, speed: SimpleNamespace(samples=padded))
    monkeypatch.delenv("MEDIVOICE_TTS_TRIM", raising=False)

    pieces = list(voice.stream("이 약 드셔보세요, 8시간마다 드세요. 물과 함께 드세요."))

    assert len(pieces) == 3
    seconds = [len(p) / rate for p in pieces]
    # short lead, then a comma pause, a sentence pause, and a short tail at the very end
    assert seconds[0] == pytest.approx(0.04 + 0.5 + 0.20, abs=0.01)
    assert seconds[1] == pytest.approx(0.04 + 0.5 + 0.35, abs=0.01)
    assert seconds[2] == pytest.approx(0.04 + 0.5 + 0.08, abs=0.01)
    assert sum(seconds) < 3 * 1.5 - 1.5  # more than 1.5 s of dead air removed from 4.5 s
    assert trim_edges(tone(0.5), rate, 0.04, 0.08).size == tone(0.5).size  # nothing to cut: unchanged
    assert trim_edges(silence(0.3), rate, 0.04, 0.08).size == 0

    monkeypatch.setenv("MEDIVOICE_TTS_TRIM", "0")
    assert [len(p) for p in voice.stream("이 약 드셔보세요, 8시간마다 드세요.")] == [padded.size, padded.size]


def test_vieneu_client_start_timeout(vieneu_server, monkeypatch):
    monkeypatch.setenv("STUB_VIENEU_HANG_START", "1")
    client = vieneu_server(startup_timeout_s=1.0)
    with pytest.raises(RuntimeError, match="did not start"):
        client.start()
    assert not client.is_ready
