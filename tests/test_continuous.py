"""Continuous listening: many sentences in a row; half-duplex gate instead of an echo filter."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from src.desktop.controller import DesktopController
from src.desktop.pipeline_client import SubprocessPipelineClient
from src.desktop.state import DesktopTranslationOutcome, compute_source_revision

TONE = (0.2 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)


class FakeRecorder:
    """Each start() 'hears' one sentence and auto-stops shortly after."""

    def __init__(self) -> None:
        self.is_recording = False
        self.on_auto_stop = None
        self.auto_stopped_due_to_silence = False
        self.auto_stopped_due_to_limit = False
        self._speech_started = True
        self.starts = 0
        self.opened_while_speaking = 0
        self.controller: DesktopController | None = None

    def start(self):
        self.starts += 1
        if self.controller is not None and self.controller._speaking.is_set():
            self.opened_while_speaking += 1
        self.is_recording = True
        self.auto_stopped_due_to_silence = True

        def _end():
            time.sleep(0.05)
            self.is_recording = False
            if self.on_auto_stop:
                self.on_auto_stop()

        threading.Thread(target=_end, daemon=True).start()
        return True, None

    def stop(self):
        self.is_recording = False
        return [TONE], 1.0


def _controller(tmp_path: Path):
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.return_value = {
        "ok": True, "text": "Xin chào", "confidence": 0.9, "asr_ms": 10.0,
        "error_code": None, "error_message": None,
    }

    def _translate(text, direction, tier, **_kw):
        return DesktopTranslationOutcome(
            request_id=1, origin="MODEL_RESULT", source_text=text, source_lang="vi",
            target_lang="en", translated_text="Hello", raw_model_text="Hello",
            safety_passed=True, safety_issue_codes=(), requires_confirmation=True,
            confirmed_by_user=False, from_cache=False, mt_ms=5.0, norm_ms=0.1,
            engine_label="test", source_revision=compute_source_revision(text, direction, tier),
        )

    client.translate.side_effect = _translate

    def _speak(*_a, **_k):
        time.sleep(0.15)  # the speaker is busy for a while
        return True, "ok"

    client.synthesize_and_play_verified.side_effect = _speak
    client.last_tts_stats = None
    rec = FakeRecorder()
    ctrl = DesktopController(project_root=tmp_path, client=client, recorder=rec, start_worker=False)
    ctrl.state.model_tier = "vinai_ct2"
    rec.controller = ctrl
    rec.on_auto_stop = ctrl._on_recorder_auto_stopped
    return ctrl, client, rec


def test_continuous_keeps_listening_while_translating_and_speaking(tmp_path: Path):
    """The next speaker may start as soon as a sentence is cut: the mic reopens at once,
    even while the previous translation is being spoken (user request 12/11/2026)."""
    ctrl, client, rec = _controller(tmp_path)
    assert ctrl.start_continuous() is True
    assert ctrl.state.continuous_active is True
    time.sleep(1.5)
    ctrl.stop_continuous()
    assert ctrl.state.continuous_active is False
    assert client.synthesize_and_play_verified.call_count >= 3
    assert rec.opened_while_speaking > 0
    assert rec.starts > client.synthesize_and_play_verified.call_count


def test_repeated_translation_text_is_still_translated(tmp_path: Path):
    """The transcript-similarity echo filter was removed (user request 12/11/2026): a real
    sentence that happens to repeat the last translation is translated like any other."""
    ctrl, client, _rec = _controller(tmp_path)
    client.transcribe_audio.return_value = {
        "ok": True, "text": "Hello, how are you", "confidence": 0.9, "asr_ms": 10.0,
        "error_code": None, "error_message": None,
    }
    ctrl.state.continuous_active = True  # continuous rules without the capture threads
    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False)
    assert client.translate.call_count == 1
    assert not hasattr(ctrl, "_is_echo")
    ctrl.state.continuous_active = False


def test_half_duplex_gate_closes_while_speaking_and_for_the_tail(tmp_path: Path):
    ctrl, _client, _rec = _controller(tmp_path)
    ctrl.half_duplex_tail_s = 0.2
    assert ctrl.mic_open_for_new_sentence() is True
    ctrl._speaking.set()
    assert ctrl.mic_open_for_new_sentence() is False
    ctrl._end_speaking()
    assert ctrl.mic_open_for_new_sentence() is False  # tail after playback
    time.sleep(0.25)
    assert ctrl.mic_open_for_new_sentence() is True
    ctrl.half_duplex = False
    ctrl._speaking.set()
    assert ctrl.mic_open_for_new_sentence() is True


def test_continuous_mode_wires_the_gate_into_the_recorder(tmp_path: Path):
    ctrl, _client, rec = _controller(tmp_path)
    ctrl.start_continuous()
    time.sleep(0.2)
    assert rec.input_gate == ctrl.mic_open_for_new_sentence
    assert rec.keep_stream_open is True
    ctrl.stop_continuous()
    time.sleep(0.2)
    assert rec.input_gate is None
    assert rec.keep_stream_open is False


def test_speculative_transcript_is_reused(tmp_path: Path):
    """Semantic endpointing already transcribed the sentence at the pause: no second ASR."""
    ctrl, client, _rec = _controller(tmp_path)
    ctrl.state.continuous_active = True
    pre = {"ok": True, "text": "Xin chào, tôi bị đau bụng từ tối qua.", "confidence": 0.9, "asr_ms": 10.0, "lang": "vi",
           "detected_lang": "vi", "error_code": None, "error_message": None, "_lang_req": "auto"}
    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False, precomputed=pre)
    client.transcribe_audio.assert_not_called()
    assert client.translate.call_count == 1
    # Made for another language request (Từng câu, fixed language): transcribed again.
    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False,
                               precomputed={**pre, "_lang_req": "en"})
    assert client.transcribe_audio.call_count == 1
    ctrl.state.continuous_active = False


def test_filler_only_sentence_is_dropped(tmp_path: Path):
    ctrl, client, _rec = _controller(tmp_path)
    client.transcribe_audio.return_value = {
        "ok": True, "text": "Oh.", "confidence": 0.5, "asr_ms": 10.0,
        "error_code": None, "error_message": None,
    }
    ctrl.start_continuous()
    time.sleep(0.6)
    ctrl.stop_continuous()
    assert client.transcribe_audio.call_count >= 1
    client.translate.assert_not_called()


def test_stop_continuous_is_idempotent(tmp_path: Path):
    ctrl, _client, _rec = _controller(tmp_path)
    ctrl.stop_continuous()
    ctrl.start_continuous()
    ctrl.start_continuous()
    ctrl.stop_continuous()
    ctrl.stop_continuous()
    assert ctrl.state.continuous_active is False
