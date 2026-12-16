"""Speed-first mode: a translation that passes the safety gate is spoken without extra clicks."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from src.desktop.controller import DesktopController
from src.desktop.pipeline_client import SubprocessPipelineClient
from src.desktop.state import DesktopAppState, DesktopTranslationOutcome, compute_source_revision

SRC = "Uống 500mg paracetamol"


def _outcome(*, safe: bool) -> DesktopTranslationOutcome:
    return DesktopTranslationOutcome(
        request_id=5,
        origin="MODEL_RESULT" if safe else "BLOCKED",
        source_text=SRC,
        source_lang="vi",
        target_lang="en",
        translated_text="Take 500mg paracetamol" if safe else "",
        raw_model_text="Take 500mg paracetamol" if safe else "Take 50mg paracetamol",
        safety_passed=safe,
        safety_issue_codes=() if safe else ("number_mismatch",),
        requires_confirmation=True,
        confirmed_by_user=False,
        from_cache=False,
        mt_ms=30.0,
        norm_ms=0.1,
        engine_label="VinAI",
        source_revision=compute_source_revision(SRC, "vi_to_en", "vinai_ct2"),
    )


def _controller(tmp_path: Path, outcome: DesktopTranslationOutcome):
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.translate.return_value = outcome
    client.synthesize_and_play_verified.return_value = (True, "Đã phát bản dịch.")
    client.last_tts_stats = None
    controller = DesktopController(project_root=tmp_path, client=client, start_worker=False)
    controller.state.model_tier = "vinai_ct2"
    return controller, client


def test_auto_play_is_on_by_default() -> None:
    assert DesktopAppState().auto_play_after_translate is True


def test_safe_translation_is_spoken_without_confirm_click(tmp_path: Path) -> None:
    controller, client = _controller(tmp_path, _outcome(safe=True))
    plays: list[bool] = []
    controller.play_verified_audio = lambda run_async=False: plays.append(run_async) or (True, "")

    stage = controller.translate_current_transcript(SRC, run_async=False)

    assert stage == "READY_TO_PLAY"
    assert controller.state.last_outcome.confirmed_by_user is True
    assert plays == [True]  # played on a background thread, UI not blocked


def test_blocked_translation_is_never_spoken(tmp_path: Path) -> None:
    controller, client = _controller(tmp_path, _outcome(safe=False))
    plays: list[bool] = []
    controller.play_verified_audio = lambda run_async=False: plays.append(run_async) or (True, "")

    stage = controller.translate_current_transcript(SRC, run_async=False)

    assert stage == "SAFETY_BLOCKED"
    assert plays == []
    client.synthesize_and_play_verified.assert_not_called()


def test_turning_auto_play_off_restores_confirm_step(tmp_path: Path) -> None:
    controller, _client = _controller(tmp_path, _outcome(safe=True))
    controller.state.auto_play_after_translate = False

    stage = controller.translate_current_transcript(SRC, run_async=False)

    assert stage == "AWAITING_CONFIRMATION"
    assert controller.state.last_outcome.confirmed_by_user is False


def test_turn_log_says_where_the_time_to_first_audio_went(tmp_path: Path) -> None:
    import json

    from src.pipeline.tts_engine import SpeakStats

    outcome = _outcome(safe=True).with_confirmation(True)
    controller, client = _controller(tmp_path, outcome)
    controller.state.last_outcome = outcome
    controller.state.current_source_revision = outcome.source_revision
    client.last_tts_stats = SpeakStats(
        first_audio_ms=412.0, total_ms=3100.0, audio_seconds=2.6, voice="Piper · test",
        synth_first_ms=395.5, device_open_ms=16.5, gap_ms=0.0, cached=False,
    )

    played, _msg = controller.play_verified_audio(run_async=False)

    assert played
    rows = [json.loads(line) for line in controller.turn_log.path.read_text(encoding="utf-8").splitlines()]
    tts = [row for row in rows if row["event"] == "tts"][-1]
    assert tts["first_audio_ms"] == 412.0 and tts["synth_first_ms"] == 395.5
    assert tts["device_open_ms"] == 16.5 and tts["gap_ms"] == 0.0 and "tts_cached" not in tts
    assert not controller.speaking.is_set()  # the microphone gate is released after playback


def test_stop_button_reaches_the_client_audio_path(tmp_path: Path) -> None:
    controller, client = _controller(tmp_path, _outcome(safe=True))
    controller.state.stage = "PLAYING_TTS"

    controller.stop_audio()

    client.stop_audio_playback.assert_called_once()
    assert controller.state.stage == "READY_TO_PLAY"
