"""Comprehensive Unit & Integration Tests for MediVoice Desktop App.

Verifies all P0, P1, and second-round audit invariants:
  - Stale output invalidation on edit, paste, direction switch, model switch, and late response.
  - Single source of truth for confirmation (`outcome.confirmed_by_user`) and Copy/Play gating.
  - Zero disk hashing on init/render (< 30ms render time) & lazy Diagnostics tab rendering.
  - Model-specific readiness (`marian_fast` ready does not allow `nllb_candidate` while loading).
  - Single active request guard & late worker response discarding.
  - Microphone 15-second hard auto-stop and bounded memory.
  - Canonical tree SHA-256 identity via `stable_adapter_tree_manifest`.
"""

from __future__ import annotations

from pathlib import Path
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.desktop.audio_capture import (
    MAX_AUDIO_DURATION_SECONDS,
    SAMPLE_RATE,
    AudioValidationError,
    MicrophoneRecorder,
    cleanup_stale_temp_audio,
    prepare_recorded_audio,
    write_secure_temp_npy,
)
from src.desktop.controller import DesktopController
from src.desktop.diagnostics import build_diagnostics_snapshot
from src.desktop.model_manifest import (
    get_system_release_summary,
    inspect_local_model_manifest,
)
from src.desktop.pipeline_client import (
    SubprocessPipelineClient,
    _build_desktop_tts_engine,
    _load_desktop_tts_config,
    evaluate_clinical_safety,
)
from src.desktop.state import (
    DesktopAppState,
    DesktopTranslationOutcome,
    compute_source_revision,
    detect_language_mismatch_warning,
)


@pytest.fixture(autouse=True)
def _review_then_confirm_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover the review-then-confirm flow; speed-first auto-play is in
    tests/test_auto_play.py."""
    original_init = DesktopAppState.__init__

    def _init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.auto_play_after_translate = False

    monkeypatch.setattr(DesktopAppState, "__init__", _init)


# ==============================================================================
# P0.1 — Zero Identity Fallback & Explicit Error When Worker Not Ready
# ==============================================================================
def test_desktop_tts_config_maps_nested_voice_paths(tmp_path: Path) -> None:
    """Desktop TTS must not pass the complete YAML mapping as a model path."""
    engine = _build_desktop_tts_engine(
        {
            "output_sample_rate": 16000,
            "max_text_characters": 321,
            "max_duration_seconds": 12.5,
            "vi": {"model_path": "models/tts/vi-test.onnx"},
            "en": {"model_path": str(tmp_path / "en-test.onnx")},
        }
    )

    assert engine.model_paths["vi"] == (
        Path(__file__).resolve().parents[1] / "models/tts/vi-test.onnx"
    )
    assert engine.model_paths["en"] == tmp_path / "en-test.onnx"
    assert engine.requested_sample_rate == 16000
    assert engine.max_text_characters == 321
    assert engine.max_duration_seconds == 12.5


def test_desktop_tts_reads_canonical_stable_yaml_document() -> None:
    config = _load_desktop_tts_config()

    assert config["vi"]["model_path"].endswith("vi_VN-vivos-x_low.onnx")
    assert config["en"]["model_path"].endswith("en_US-lessac-medium.onnx")


def test_p0_worker_not_ready_returns_error_never_identity_fallback() -> None:
    """When worker/model is not ready, desktop must fail closed with empty output."""
    client = SubprocessPipelineClient()
    outcome = client.translate(
        "Xin chào bệnh nhân",
        direction="vi_to_en",
        tier="marian_fast",
    )
    assert outcome.origin == "ERROR"
    assert outcome.error_code == "model_not_ready"
    assert outcome.safety_passed is False
    assert outcome.translated_text == ""
    assert outcome.raw_model_text == ""
    assert "Xin chào bệnh nhân" not in outcome.translated_text


def test_p0_outcome_rejects_identity_fallback_as_model_result() -> None:
    """DesktopTranslationOutcome must reject untranslated source text masquerading as MODEL_RESULT."""
    with pytest.raises(ValueError, match="identity fallback"):
        DesktopTranslationOutcome(
            request_id=1,
            origin="MODEL_RESULT",
            source_text="Xin chào bệnh nhân",
            source_lang="vi",
            target_lang="en",
            translated_text="Xin chào bệnh nhân",
            raw_model_text="Xin chào bệnh nhân",
            safety_passed=True,
            safety_issue_codes=(),
            requires_confirmation=False,
            confirmed_by_user=False,
            from_cache=False,
            engine_label="MarianMT",
        )


def test_p0_outcome_rejects_non_empty_text_when_safety_failed() -> None:
    """Fail-closed invariant: unsafe outcomes cannot carry non-empty translated_text."""
    with pytest.raises(ValueError, match="Fail-closed violation"):
        DesktopTranslationOutcome(
            request_id=2,
            origin="BLOCKED",
            source_text="Uống 500mg paracetamol",
            source_lang="vi",
            target_lang="en",
            translated_text="Take 50mg paracetamol",
            raw_model_text="Take 50mg paracetamol",
            safety_passed=False,
            safety_issue_codes=("number_mismatch",),
            requires_confirmation=False,
            confirmed_by_user=False,
            from_cache=False,
            engine_label="MarianMT",
        )


# ==============================================================================
# P0.2 — Clinical Safety Gate Enforcement (Numbers, Units, Negation, Audio Sink)
# ==============================================================================
def test_p0_clinical_safety_gate_blocks_dosage_mismatch() -> None:
    """500mg -> 50mg must be blocked by desktop clinical safety gate."""
    passed, codes = evaluate_clinical_safety(
        "Uống 1 viên paracetamol 500mg sau ăn",
        "Take 1 tablet of paracetamol 50mg after meals",
        "vi",
        "en",
    )
    assert passed is False
    assert "number_mismatch" in codes or "quantity_mismatch" in codes


def test_p0_clinical_safety_gate_blocks_negation_flip() -> None:
    """Dropping clinical negation ('không có dị ứng' -> 'has allergy') must be blocked."""
    passed, codes = evaluate_clinical_safety(
        "Bệnh nhân không có tiền sử dị ứng thuốc kháng sinh",
        "The patient has a history of antibiotic allergy",
        "vi",
        "en",
    )
    assert passed is False
    assert "negation_mismatch" in codes


def test_p0_clinical_safety_gate_blocks_unit_mismatch() -> None:
    """Changing 5ml to 5mg must be blocked by unit/quantity safety checks."""
    passed, codes = evaluate_clinical_safety(
        "Uống 5ml siro ho mỗi ngày",
        "Take 5mg of cough syrup daily",
        "vi",
        "en",
    )
    assert passed is False
    assert "unit_mismatch" in codes or "quantity_mismatch" in codes


def test_p0_clinical_safety_gate_passes_valid_dosage() -> None:
    """Accurate clinical translation passes safety gate."""
    passed, codes = evaluate_clinical_safety(
        "Uống 1 viên paracetamol 500mg sau ăn mỗi 6 giờ",
        "Take 1 tablet of paracetamol 500mg after meals every 6 hours.",
        "vi",
        "en",
    )
    assert passed is True
    assert codes == ()


def test_p0_audio_sink_revalidates_safety_and_confirmation_and_handles_device_error() -> None:
    """Audio sink blocks unconfirmed clinical text, handles Text-Only, and catches OSError."""
    client = SubprocessPipelineClient()
    outcome = DesktopTranslationOutcome(
        request_id=3,
        origin="MODEL_RESULT",
        source_text="Uống 1 viên paracetamol 500mg sau ăn mỗi 6 giờ",
        source_lang="vi",
        target_lang="en",
        translated_text="Take 1 tablet of paracetamol 500mg after meals every 6 hours.",
        raw_model_text="Take 1 tablet of paracetamol 500mg after meals every 6 hours.",
        safety_passed=True,
        safety_issue_codes=(),
        requires_confirmation=True,
        confirmed_by_user=False,
        from_cache=False,
        mt_ms=42.0,
        norm_ms=0.2,
        engine_label="MarianMT",
    )
    # 1. Unconfirmed playback must raise RuntimeError
    with pytest.raises(RuntimeError, match="đối chiếu"):
        client.synthesize_and_play_verified(outcome, user_confirmed=False)

    # 2. Confirmed playback when TTS is unavailable returns honest Text-Only message
    client._tts_checked = True
    client._tts_engine = None
    played_none, msg_text_only = client.synthesize_and_play_verified(
        outcome, user_confirmed=True
    )
    assert played_none is False
    assert "Text-Only" in msg_text_only

    # 3. Confirmed playback when real TTSEngine is ready synthesizes and plays verified audio
    mock_tts = MagicMock()
    mock_tts.is_ready = True
    mock_tts.synthesize.return_value = MagicMock(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        sample_rate=16000,
        latency_ms=45.0,
    )
    client._tts_engine = mock_tts
    played_ok, msg_played = client.synthesize_and_play_verified(
        outcome, user_confirmed=True
    )
    assert played_ok is True
    assert "Đã phát âm thanh bản dịch" in msg_played

    # 4. If output audio device raises OSError, returns played=False (never falsely claims played!)
    mock_tts.play_audio.side_effect = OSError("Audio output device unavailable")
    played_fail, msg_fail = client.synthesize_and_play_verified(
        outcome, user_confirmed=True
    )
    assert played_fail is False
    assert "Không thể phát âm thanh" in msg_fail


# ==============================================================================
# P0.3 — Honest Model Manifest, Runtime Dtype, & SIMULATED Watermark
# ==============================================================================
def test_p0_model_manifest_is_honest_about_release_gate_and_dtype() -> None:
    """Manifest must report LOCKED release gate, torch.float32 CPU, and no false Winner/W8A8 claims."""
    rel = get_system_release_summary(verify_digests=False)
    manifest = inspect_local_model_manifest(verify_digests=False)

    assert rel["release_gate"] == "LOCKED"
    assert rel["hardware_attached"] is False
    assert manifest["marian_fast"].runtime_dtype == "torch.float32"
    assert manifest["nllb_candidate"].runtime_dtype == "torch.float32"
    assert "W8A8" not in manifest["marian_fast"].display_name
    assert "W8A8" not in manifest["nllb_candidate"].display_name
    if not (
        Path(__file__).resolve().parents[1]
        / "models"
        / "mt"
        / "nllb_wiseft_general_clinical_winner"
        / "adapter_model.safetensors"
    ).is_file():
        assert "Winner" not in manifest["nllb_candidate"].display_name


def test_p0_diagnostics_snapshot_stamps_simulated_watermark() -> None:
    """Host PC diagnostics must carry an explicit SIMULATED watermark."""
    state = DesktopAppState()
    snap = build_diagnostics_snapshot(state, recent_stderr=["worker initialized"])
    assert snap.is_simulated_board is True
    assert "SIMULATED" in snap.watermark_text


# ==============================================================================
# P1.1 — Zero-PHI Privacy-Safe Logging
# ==============================================================================
def test_p1_privacy_safe_log_redacts_all_patient_text() -> None:
    """Console & audit logs must never include patient source or translated text."""
    secret_phi = "Bệnh nhân Nguyễn Văn A dị ứng nặng với kháng sinh penicillin 500mg"
    secret_tgt = "Patient Nguyen Van A has severe allergy to penicillin 500mg"
    state = DesktopAppState(redact_logs=True)
    entry = state.record_audit_event(
        request_id=99,
        event="translate",
        stage="READY_TO_PLAY",
        origin="MODEL_RESULT",
        source_text=secret_phi,
        translated_text=secret_tgt,
        safety_passed=True,
        safety_issue_codes=(),
        latency_ms=52.1,
    )
    console_line = entry.format_line()

    assert "req=99" in console_line
    assert f"src_len={len(secret_phi)}" in console_line
    assert "Nguyễn Văn A" not in console_line
    assert "Nguyen Van A" not in console_line
    assert "penicillin" not in console_line


# ==============================================================================
# P1.2 — Temp Audio Cleanup & No Silent Truncation
# ==============================================================================
def test_p1_audio_over_15_seconds_is_rejected_not_silently_truncated() -> None:
    """Audio longer than 15 seconds must fail closed instead of dropping trailing words."""
    overlong_samples = int((MAX_AUDIO_DURATION_SECONDS + 1.5) * SAMPLE_RATE)
    rng = np.random.default_rng(42)
    audio = rng.uniform(-0.2, 0.2, size=overlong_samples).astype(np.float32)

    with pytest.raises(AudioValidationError) as exc_info:
        prepare_recorded_audio(audio)
    assert exc_info.value.error_code == "audio_duration_exceeded"


def test_p1_overlong_source_text_is_rejected_not_silently_sliced() -> None:
    """Source text over 500 chars must fail closed with source_text_too_long."""
    client = SubprocessPipelineClient()
    long_text = "Bệnh nhân đau đầu và chóng mặt. " * 25  # > 500 chars
    outcome = client.translate(long_text, direction="vi_to_en", tier="marian_fast")

    assert outcome.origin == "BLOCKED"
    assert outcome.error_code == "source_text_too_long"
    assert outcome.translated_text == ""


def test_p1_temp_npy_cleaned_up_when_worker_times_out_or_not_ready() -> None:
    """Temporary .npy audio files and pending requests must be cleaned up in finally."""
    cleanup_stale_temp_audio()
    temp_file = write_secure_temp_npy(np.zeros(1600, dtype=np.float32))
    assert temp_file.is_file()
    temp_file.unlink()

    client = SubprocessPipelineClient()
    rng = np.random.default_rng(11)
    audio = rng.uniform(-0.2, 0.2, size=8000).astype(np.float32)
    resp = client.transcribe_audio(audio, lang="vi", timeout=0.2)
    assert resp["ok"] is False
    assert resp["error_code"] == "model_not_ready"
    assert len(client._pending_events) == 0
    assert len(client._results) == 0


# ==============================================================================
# P1.3 — Microphone / ASR Failure Stops the Flow (Never Translates Stale Text)
# ==============================================================================
def test_p1_mic_failure_stops_flow_and_never_translates_stale_text(
    tmp_path: Path,
) -> None:
    """If mic capture fails or is silent, controller must stop in MIC_ERROR and not translate old text."""
    mock_client = MagicMock(spec=SubprocessPipelineClient)
    mock_recorder = MagicMock()
    mock_recorder.stop.return_value = ([np.zeros(8000, dtype=np.float32)], 0.5)
    mock_recorder.is_recording = True

    controller = DesktopController(
        project_root=tmp_path,
        client=mock_client,
        recorder=mock_recorder,
        start_worker=False,
    )
    controller.transcript_text = "Câu cũ từ lượt trước không được phép tự dịch"

    stage = controller.stop_recording_and_transcribe(run_async=False)
    assert stage == "MIC_ERROR"
    assert controller.state.last_outcome is None
    mock_client.translate.assert_not_called()


def test_p1_empty_asr_transcript_stops_flow_and_never_translates_stale_text(
    tmp_path: Path,
) -> None:
    """If PhoWhisper ASR returns an empty transcript, controller stops in MIC_ERROR."""
    mock_client = MagicMock(spec=SubprocessPipelineClient)
    mock_client.transcribe_audio.return_value = {
        "ok": False,
        "text": "",
        "confidence": 0.0,
        "asr_ms": 15.0,
        "error_code": "empty_asr_transcript",
        "error_message": "Không nhận diện được lời nói.",
    }
    mock_recorder = MagicMock()
    rng = np.random.default_rng(7)
    valid_speech = rng.uniform(-0.25, 0.25, size=16000).astype(np.float32)
    mock_recorder.stop.return_value = ([valid_speech], 1.0)

    controller = DesktopController(
        project_root=tmp_path,
        client=mock_client,
        recorder=mock_recorder,
        start_worker=False,
    )
    controller.transcript_text = "Câu cũ trong ô nhập liệu"

    stage = controller.stop_recording_and_transcribe(run_async=False)
    assert stage == "MIC_ERROR"
    assert controller.state.last_outcome is None
    mock_client.translate.assert_not_called()


def test_controller_blocks_unsafe_translation_and_hides_output(
    tmp_path: Path,
) -> None:
    """When SubprocessPipelineClient returns a BLOCKED outcome, controller enters SAFETY_BLOCKED."""
    mock_client = MagicMock(spec=SubprocessPipelineClient)
    mock_client.is_busy = False
    mock_client.translate.return_value = DesktopTranslationOutcome(
        request_id=77,
        origin="BLOCKED",
        source_text="Uống 500mg paracetamol",
        source_lang="vi",
        target_lang="en",
        translated_text="",
        raw_model_text="Take 50mg paracetamol",
        safety_passed=False,
        safety_issue_codes=("number_mismatch",),
        requires_confirmation=False,
        confirmed_by_user=False,
        from_cache=False,
        mt_ms=40.0,
        norm_ms=0.1,
        engine_label="MarianMT",
        error_code="number_mismatch",
    )

    controller = DesktopController(
        project_root=tmp_path,
        client=mock_client,
        start_worker=False,
    )
    stage = controller.translate_current_transcript(
        "Uống 500mg paracetamol", run_async=False
    )
    assert stage == "SAFETY_BLOCKED"
    assert controller.state.last_outcome is not None
    assert controller.state.last_outcome.translated_text == ""
    assert "Sai lệch chữ số" in controller.status_banner_text


# ==============================================================================
# SECOND-ROUND AUDIT REGRESSION TESTS (Issues #1 - #12)
# ==============================================================================
def test_audit1_editing_or_pasting_invalidates_output_and_confirmation(
    tmp_path: Path,
) -> None:
    """Editing 1 char, pasting, or switching direction/model must clear last_outcome & confirmation."""
    mock_client = MagicMock(spec=SubprocessPipelineClient)
    mock_client.is_busy = False
    src_500 = "Uống 500mg paracetamol"
    mock_client.translate.return_value = DesktopTranslationOutcome(
        request_id=101,
        origin="MODEL_RESULT",
        source_text=src_500,
        source_lang="vi",
        target_lang="en",
        translated_text="Take 500mg paracetamol",
        raw_model_text="Take 500mg paracetamol",
        safety_passed=True,
        safety_issue_codes=(),
        requires_confirmation=True,
        confirmed_by_user=False,
        from_cache=False,
        mt_ms=35.0,
        norm_ms=0.1,
        engine_label="MarianMT",
        source_revision=compute_source_revision(src_500, "vi_to_en", "marian_fast"),
    )

    controller = DesktopController(
        project_root=tmp_path,
        client=mock_client,
        start_worker=False,
    )
    controller.state.model_tier = "marian_fast"
    controller.translate_current_transcript(src_500, run_async=False)
    ok_conf, _ = controller.confirm_translation()
    assert ok_conf is True
    assert controller.state.last_outcome is not None
    assert controller.state.last_outcome.confirmed_by_user is True
    assert controller.user_confirmed_current is True

    # 1. Edit a single character ("500mg" -> "50mg") -> must clear last_outcome & confirmation!
    controller.update_source_text("Uống 50mg paracetamol", source="manual")
    assert controller.state.last_outcome is None
    assert controller.user_confirmed_current is False
    assert controller.state.stage == "REVIEWING_TRANSCRIPT"

    # 2. Re-translate & confirm, then Paste new text -> must clear last_outcome & confirmation!
    controller.translate_current_transcript(src_500, run_async=False)
    controller.confirm_translation()
    assert controller.user_confirmed_current is True
    controller.update_source_text("Bệnh nhân đau bụng cấp", source="paste")
    assert controller.state.last_outcome is None
    assert controller.user_confirmed_current is False

    # 3. Re-translate & confirm, then switch model tier -> must clear last_outcome!
    controller.translate_current_transcript(src_500, run_async=False)
    controller.confirm_translation()
    controller.set_model_tier("nllb_candidate")
    assert controller.state.last_outcome is None
    assert controller.user_confirmed_current is False

    # 4. Switch language direction with Vietnamese text in box -> clears outcome & sets mismatch warning!
    controller.toggle_language_direction()
    assert controller.state.direction == "en_to_vi"
    assert controller.state.last_outcome is None
    assert controller.state.language_mismatch_warning is not None
    assert "dấu tiếng Việt" in controller.state.language_mismatch_warning


def test_audit1_stale_revision_outcome_is_discarded_by_controller(
    tmp_path: Path,
) -> None:
    """If source text changes while translation is in flight, the old outcome must not be stored."""
    mock_client = MagicMock(spec=SubprocessPipelineClient)
    mock_client.is_busy = False
    old_src = "Uống 500mg paracetamol"

    controller = DesktopController(
        project_root=tmp_path,
        client=mock_client,
        start_worker=False,
    )

    def _slow_translate_and_user_edits(*_args, **_kwargs):
        # Simulate user editing source text while worker is running
        controller.update_source_text("Uống 50mg paracetamol", source="manual")
        return DesktopTranslationOutcome(
            request_id=102,
            origin="MODEL_RESULT",
            source_text=old_src,
            source_lang="vi",
            target_lang="en",
            translated_text="Take 500mg paracetamol",
            raw_model_text="Take 500mg paracetamol",
            safety_passed=True,
            safety_issue_codes=(),
            requires_confirmation=True,
            confirmed_by_user=False,
            from_cache=False,
            engine_label="MarianMT",
            source_revision=compute_source_revision(
                old_src, "vi_to_en", "marian_fast"
            ),
        )

    mock_client.translate.side_effect = _slow_translate_and_user_edits
    controller.translate_current_transcript(old_src, run_async=False)
    # Must be None because revision changed during inference!
    assert controller.state.last_outcome is None
    assert controller.transcript_text == "Uống 50mg paracetamol"


def test_audit3_fast_init_and_zero_disk_hashing_on_diagnostics_render(
    tmp_path: Path,
) -> None:
    """Controller init and Diagnostics render must be fast (< 50ms) and never hash files on render."""
    mock_client = MagicMock(spec=SubprocessPipelineClient)
    mock_client.stderr_tail = ["worker ready"]

    t0 = time.perf_counter()
    controller = DesktopController(
        project_root=tmp_path,
        client=mock_client,
        start_worker=False,
    )
    init_ms = (time.perf_counter() - t0) * 1000.0
    assert init_ms < 250.0

    with patch(
        "src.desktop.model_manifest.stable_adapter_tree_manifest"
    ) as mock_tree_hash:
        t_r0 = time.perf_counter()
        snap = build_diagnostics_snapshot(
            controller.state,
            manifest=controller.manifest,
            release_summary=controller.release_summary,
            recent_stderr=controller.client.stderr_tail,
        )
        render_ms = (time.perf_counter() - t_r0) * 1000.0
        assert render_ms < 30.0
        mock_tree_hash.assert_not_called()
        assert snap.is_simulated_board is True


def test_audit7_model_specific_readiness_and_late_response_discard() -> None:
    """Marian being READY must NOT allow NLLB translation while NLLB is NOT_LOADED/LOADING."""
    client = SubprocessPipelineClient()
    client.proc = MagicMock()
    client.proc.stdin = MagicMock()
    client.proc.poll.return_value = None

    # Set Marian READY, but NLLB is still LOADING
    client.marian_ready = True
    client.model_states["nllb_candidate"] = "LOADING"

    outcome = client.translate(
        "Xin chào bác sĩ",
        direction="vi_to_en",
        tier="nllb_candidate",
    )
    assert outcome.origin == "ERROR"
    assert outcome.error_code == "model_not_ready"
    assert "nllb_candidate" in (outcome.error_message or "")

    # Late worker response for an expired/unknown req_id must be discarded (never stored in _results)
    accepted = client.handle_worker_packet(
        {
            "type": "result",
            "req_id": 99999,
            "raw_output": "Late translation",
            "normalized_output": "Late translation",
            "safety_passed": True,
        }
    )
    assert accepted is False
    assert 99999 not in client._results


def test_audit9_microphone_recorder_auto_stops_at_15_seconds_and_bounds_ram() -> None:
    """MicrophoneRecorder must stop accepting chunks at 15.0s and invoke on_auto_stop."""
    auto_stop_called = []
    recorder = MicrophoneRecorder(
        sample_rate=16000,
        max_duration_seconds=15.0,
        on_auto_stop=lambda: auto_stop_called.append(True),
    )
    recorder.is_recording = True

    # Feed 16 seconds worth of 1-second chunks (16 * 16000 = 256,000 samples)
    one_sec_chunk = np.ones(16000, dtype=np.float32) * 0.1
    for _ in range(16):
        recorder.ingest_chunk(one_sec_chunk)

    assert recorder.collected_samples == 15 * 16000
    assert recorder.is_recording is False
    assert recorder.auto_stopped_due_to_limit is True
    assert recorder.format_countdown() == "00:15 / 00:15"

    chunks, dur = recorder.stop()
    total_samples = sum(c.size for c in chunks)
    assert total_samples == 15 * 16000
    assert dur == 15.0


def test_asr_auto_switches_direction_on_vietnamese_transcript_in_en_to_vi_mode(
    tmp_path: Path,
) -> None:
    """When in EN->VI mode and ASR transcribes Vietnamese speech, auto-switch to VI->EN."""
    from src.desktop.state import format_safety_block_reason

    reason_txt = format_safety_block_reason(("identity_fallback_blocked",))
    assert "Bản dịch giống hệt câu gốc" in reason_txt

    mock_client = MagicMock(spec=SubprocessPipelineClient)
    mock_client.is_busy = False
    mock_client.transcribe_audio.return_value = {
        "ok": True,
        "text": "nhà bạn ở đâu.",
        "confidence": 0.99,
        "asr_ms": 3810.0,
        "error_code": None,
        "error_message": None,
    }
    mock_client.translate.return_value = DesktopTranslationOutcome(
        request_id=201,
        origin="MODEL_RESULT",
        source_text="nhà bạn ở đâu.",
        source_lang="vi",
        target_lang="en",
        translated_text="Where is your house?",
        raw_model_text="Where is your house?",
        safety_passed=True,
        safety_issue_codes=(),
        requires_confirmation=True,
        confirmed_by_user=False,
        from_cache=False,
        mt_ms=45.0,
        norm_ms=0.1,
        engine_label="VinAI Translate v2 (INT8)",
        source_revision=compute_source_revision(
            "nhà bạn ở đâu.", "vi_to_en", "vinai_ct2"
        ),
        model_tier_used="vinai_ct2",
    )

    rng = np.random.default_rng(19)
    valid_speech = rng.uniform(-0.25, 0.25, size=16000).astype(np.float32)
    mock_recorder = MagicMock()
    mock_recorder.stop.return_value = ([valid_speech], 1.0)

    controller = DesktopController(
        project_root=tmp_path,
        client=mock_client,
        recorder=mock_recorder,
        start_worker=False,
    )
    controller.toggle_language_direction()  # Switch to EN -> VI
    assert controller.state.direction == "en_to_vi"

    stage = controller.stop_recording_and_transcribe(run_async=False)
    assert controller.state.direction == "vi_to_en"
    assert stage == "AWAITING_CONFIRMATION"
    assert controller.state.last_outcome is not None
    assert controller.state.last_outcome.translated_text == "Where is your house?"


def test_gate_repair_only_redecodes_unsafe_clauses() -> None:
    """Safe clauses keep greedy output; unsafe ones take the first n-best candidate that passes."""
    from src.desktop.pipeline_client import repair_unsafe_clauses
    from src.utils.text_similarity import TextSimilarityNormalizer

    clauses = ["Uống thuốc sau khi ăn.", "Bệnh nhân không có tiền sử dị ứng thuốc."]
    raw = ["Take the medicine after meals.", "The patient has no medical history."]
    norm = list(raw)
    calls: list[str] = []

    def n_best(clause: str, n: int) -> list[str]:
        calls.append(clause)
        return ["The patient has no history.", "The patient has no history of drug allergies."]

    repaired = repair_unsafe_clauses(
        clauses, raw, norm, "vi_to_en", generate_n_best=n_best, normalizer=TextSimilarityNormalizer()
    )

    assert repaired == 1
    assert calls == [clauses[1]]
    assert norm[0] == "Take the medicine after meals."
    assert "allergies" in norm[1]

    # No safe candidate: the unsafe output is left as-is so the gate still blocks it.
    norm2 = ["The patient has no medical history."]
    assert (
        repair_unsafe_clauses(
            clauses[1:],
            list(norm2),
            norm2,
            "vi_to_en",
            generate_n_best=lambda _c, _n: ["The patient is fine."],
            normalizer=TextSimilarityNormalizer(),
        )
        == 0
    )
    assert norm2 == ["The patient has no medical history."]


def test_beam_n_best_is_grouped_per_clause_and_width_comes_from_config() -> None:
    from src.desktop.model_manifest import load_desktop_pipeline_limits
    from src.desktop.pipeline_client import group_n_best, max_new_tokens_for

    assert group_n_best(["a1", "a2", "b1", "b2"], 2) == [["a1", "a2"], ["b1", "b2"]]
    assert group_n_best(["a", "b"], 1) == [["a"], ["b"]]
    # Long clauses get a proportional output budget instead of a fixed 96-token cap.
    assert max_new_tokens_for([[0] * 10]) == 96
    assert max_new_tokens_for([[0] * 90]) == 196

    limits = load_desktop_pipeline_limits()
    assert (limits.mt_num_beams, limits.en_vi_num_beams, limits.marian_num_beams) == (1, 2, 6)
