"""Leading/trailing trim of prepare_recorded_audio (src/desktop/audio_capture.py): the
threshold that marks the edge of speech and the cap on what a low threshold may keep."""

from __future__ import annotations

import numpy as np

from src.desktop import audio_capture
from src.desktop.audio_capture import SAMPLE_RATE, prepare_recorded_audio

SR = SAMPLE_RATE


def _tone(seconds: float, amp: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def _seconds(audio: np.ndarray) -> float:
    return audio.size / SR


def test_legacy_threshold_keeps_200_ms_before_the_loud_part() -> None:
    # 1.5 s at 4 % of the peak (room noise or a soft onset), 1 s loud, 1.2 s at 4 %.
    audio = np.concatenate([_tone(1.5, 0.02), _tone(1.0, 0.5), _tone(1.2, 0.02)])
    out = prepare_recorded_audio(audio, trim_threshold=0.08)
    assert abs(_seconds(out) - (0.20 + 1.0 + 0.25)) < 0.02
    assert abs(float(np.max(np.abs(out))) - 0.85) < 1e-3


def test_low_threshold_keeps_soft_edges_but_is_capped() -> None:
    audio = np.concatenate([_tone(1.5, 0.02), _tone(1.0, 0.5), _tone(1.2, 0.02)])
    out = prepare_recorded_audio(audio, trim_threshold=0.02, max_lead_seconds=0.8, max_trail_seconds=0.6)
    # everything is above 2 % of the peak: only the caps around the loud second apply
    assert abs(_seconds(out) - (0.8 + 1.0 + 0.6)) < 0.02
    uncapped = prepare_recorded_audio(audio, trim_threshold=0.02, max_lead_seconds=0, max_trail_seconds=0)
    assert abs(_seconds(uncapped) - _seconds(audio)) < 0.02


def test_low_threshold_does_not_cut_a_soft_onset() -> None:
    # digital silence, then a 0.4 s onset at 3 % of the peak, then the loud part
    audio = np.concatenate([np.zeros(SR, np.float32), _tone(0.4, 0.015), _tone(1.0, 0.5), np.zeros(SR, np.float32)])
    old = prepare_recorded_audio(audio, trim_threshold=0.08)
    new = prepare_recorded_audio(audio, trim_threshold=0.02, max_lead_seconds=0.8, max_trail_seconds=0.6)
    assert abs(_seconds(old) - (0.20 + 1.0 + 0.25)) < 0.02      # half of the soft onset is gone
    assert abs(_seconds(new) - (0.20 + 0.4 + 1.0 + 0.25)) < 0.02  # onset kept, silence still trimmed


def test_clean_recordings_are_trimmed_alike_by_both_thresholds() -> None:
    audio = np.concatenate([np.zeros(2 * SR, np.float32), _tone(1.0, 0.5), np.zeros(2 * SR, np.float32)])
    old = prepare_recorded_audio(audio, trim_threshold=0.08)
    new = prepare_recorded_audio(audio, trim_threshold=0.02)
    assert abs(_seconds(old) - _seconds(new)) < 0.01


def test_defaults_come_from_the_module_constants(monkeypatch) -> None:
    audio = np.concatenate([_tone(1.5, 0.02), _tone(1.0, 0.5), _tone(1.2, 0.02)])
    monkeypatch.setattr(audio_capture, "TRIM_THRESHOLD", 0.08)
    assert abs(_seconds(prepare_recorded_audio(audio)) - 1.45) < 0.02
    monkeypatch.setattr(audio_capture, "TRIM_THRESHOLD", 0.02)
    monkeypatch.setattr(audio_capture, "TRIM_MAX_LEAD_S", 0.8)
    monkeypatch.setattr(audio_capture, "TRIM_MAX_TRAIL_S", 0.6)
    assert abs(_seconds(prepare_recorded_audio(audio)) - 2.4) < 0.02


def test_files_keep_the_tight_trim_and_microphone_turns_get_the_gentle_one() -> None:
    """Files / eval mode: the rule used all along. Live microphone turns: the gentle rule."""
    assert audio_capture.trim_threshold_for(False) == audio_capture.TRIM_THRESHOLD == 0.08
    assert audio_capture.trim_threshold_for(True) == audio_capture.MIC_TRIM_THRESHOLD == 0.02
    assert audio_capture.keeps_lead_in(0.02) and not audio_capture.keeps_lead_in(0.08)
    audio = np.concatenate([_tone(1.5, 0.02), _tone(1.0, 0.5), _tone(1.2, 0.02)])
    assert abs(_seconds(prepare_recorded_audio(audio)) - 1.45) < 0.02  # default = file
    mic = prepare_recorded_audio(audio, trim_threshold=audio_capture.trim_threshold_for(True))
    assert abs(_seconds(mic) - 2.4) < 0.02


def test_client_tells_the_worker_only_for_microphone_turns(monkeypatch) -> None:
    """transcribe_audio(microphone=True) sends gentle audio with gentle_trimmed; the default
    (files, eval mode) sends the tight audio without the flag."""
    from src.desktop.pipeline_client import SubprocessPipelineClient

    client = SubprocessPipelineClient()
    sent: list[dict] = []
    seconds: list[float] = []

    class _Proc:
        stdin = object()

        @staticmethod
        def poll():
            return None

    def fake_write(request):
        sent.append(dict(request))
        seconds.append(np.load(request["npy_path"]).size / SR)
        return False  # "could not send": transcribe_audio returns at once and cleans up

    monkeypatch.setattr(client, "proc", _Proc())
    monkeypatch.setattr(client, "_write_stdin", fake_write)
    audio = np.concatenate([_tone(1.5, 0.02), _tone(1.0, 0.5), _tone(1.2, 0.02)])
    client.transcribe_audio(audio, lang="en", timeout=0.2)
    client.transcribe_audio(audio, lang="en", timeout=0.2, microphone=True)
    assert "gentle_trimmed" not in sent[0] and abs(seconds[0] - 1.45) < 0.02
    assert sent[1].get("gentle_trimmed") is True and abs(seconds[1] - 2.4) < 0.02


def test_controller_marks_its_turns_as_microphone(tmp_path) -> None:
    from unittest.mock import MagicMock

    from src.desktop.controller import DesktopController
    from src.desktop.pipeline_client import SubprocessPipelineClient

    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.return_value = {
        "ok": True, "text": "Anh có sốt không?", "confidence": 0.9, "asr_ms": 100.0, "lang": "vi",
        "detected_lang": "vi", "lang_prob_vi": 0.9, "error_code": None, "error_message": None,
    }
    recorder = MagicMock()
    recorder.stop.return_value = ([_tone(1.0, 0.2)], 1.0)
    recorder.is_recording = True
    recorder.auto_stopped_due_to_silence = False
    recorder.auto_stopped_due_to_limit = False
    ctrl = DesktopController(project_root=tmp_path, client=client, recorder=recorder, start_worker=False)
    ctrl.state.auto_translate_after_asr = False
    ctrl.state.stage = "RECORDING_MIC"
    ctrl.stop_recording_and_transcribe(run_async=False)
    assert client.transcribe_audio.call_args.kwargs["microphone"] is True
