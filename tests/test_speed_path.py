"""Speed path: Whisper window choice, spoken-language-ID direction switch, board status label."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from src.desktop.controller import DesktopController
from src.desktop.model_manifest import get_system_release_summary
from src.desktop.pipeline_client import SubprocessPipelineClient
from src.pipeline.fast_whisper_asr import pick_window


def test_window_never_below_10_s_and_fits_audio():
    assert pick_window(3.2) == 10
    assert pick_window(9.0) == 10
    assert pick_window(9.5) == 15
    assert pick_window(18.9) == 20
    assert pick_window(25.0) == 30
    assert pick_window(4.0, mode="30") == 30


TONE = (0.2 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)


def _asr_reply(text: str, lang: str, conf: float = 0.9) -> dict:
    return {
        "ok": True, "text": text, "confidence": conf, "asr_ms": 900.0,
        "lang": lang, "detected_lang": lang, "lang_prob_vi": 0.5,
        "error_code": None, "error_message": None,
    }


def _ctrl(tmp_path: Path, client):
    recorder = MagicMock()
    recorder.stop.return_value = ([TONE], 1.0)
    recorder.is_recording = True
    recorder.auto_stopped_due_to_silence = False
    recorder.auto_stopped_due_to_limit = False
    ctrl = DesktopController(project_root=tmp_path, client=client, recorder=recorder, start_worker=False)
    ctrl.state.auto_translate_after_asr = False
    ctrl.state.auto_detect_language = True
    return ctrl


def test_detected_english_switches_direction_in_conversation_mode(tmp_path: Path):
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.return_value = _asr_reply("Where is the pharmacy?", "en")
    ctrl = _ctrl(tmp_path, client)
    ctrl.state.continuous_active = True  # Hội thoại
    assert ctrl.state.direction == "vi_to_en"

    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False)

    assert client.transcribe_audio.call_args.kwargs["lang"] == "auto"
    assert ctrl.state.direction == "en_to_vi"
    assert ctrl.transcript_text == "Where is the pharmacy?"
    ctrl.state.continuous_active = False


def test_single_sentence_mode_keeps_the_users_direction(tmp_path: Path):
    """Từng câu: the user chooses the direction with F2; language ID never overrides it."""
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.return_value = _asr_reply("Anh có sốt không?", "vi")
    ctrl = _ctrl(tmp_path, client)
    ctrl.state.stage = "RECORDING_MIC"

    ctrl.stop_recording_and_transcribe(run_async=False)

    assert client.transcribe_audio.call_args.kwargs["lang"] == "vi"
    assert ctrl.state.direction == "vi_to_en"


def test_english_misheard_as_vietnamese_is_transcribed_again(tmp_path: Path):
    """Live demo 12/11: Vietnamese-accented English went to PhoWhisper ("Hai harper guinea
    park ben in my store màu xanh lát này"). Few Vietnamese letters -> retry as English."""
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.side_effect = [
        _asr_reply("Hai harper guinea park ben in my store màu xanh lát này.", "vi", conf=0.42),
        _asr_reply("Hi, I have a really bad pain in my stomach since last night.", "en", conf=0.71),
    ]
    ctrl = _ctrl(tmp_path, client)
    ctrl.state.continuous_active = True

    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False)

    langs = [c.kwargs["lang"] for c in client.transcribe_audio.call_args_list]
    assert langs == ["auto", "en"]
    assert ctrl.state.direction == "en_to_vi"
    assert ctrl.transcript_text.startswith("Hi, I have a really bad pain")
    ctrl.state.continuous_active = False


def test_short_english_tail_misheard_as_vietnamese_is_fixed(tmp_path: Path):
    """Live demo 12/11: "I get a rash" (3 words, right after an English sentence) came out
    as Vietnamese "Vì thất ban". Short sentences get both languages; the English one wins."""
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.side_effect = [
        _asr_reply("Vì thất ban.", "vi", conf=0.48),
        _asr_reply("I get a rash.", "en", conf=0.52),
    ]
    ctrl = _ctrl(tmp_path, client)
    ctrl.state.continuous_active = True
    ctrl._note_language("en")  # the previous sentence was English, a moment ago

    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False)

    assert [c.kwargs["lang"] for c in client.transcribe_audio.call_args_list] == ["auto", "en"]
    assert ctrl.state.direction == "en_to_vi"
    assert ctrl.transcript_text == "I get a rash."
    ctrl.state.continuous_active = False


def test_short_reply_in_the_other_language_is_kept(tmp_path: Path):
    """A quick 'Vâng ạ' answer to an English sentence must stay Vietnamese when the
    Vietnamese reading is clearly more confident."""
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.side_effect = [
        _asr_reply("Vâng, cảm ơn.", "vi", conf=0.80),
        _asr_reply("Fun, come on.", "en", conf=0.40),
    ]
    ctrl = _ctrl(tmp_path, client)
    ctrl.state.continuous_active = True
    ctrl._note_language("en")

    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False)

    assert ctrl.state.direction == "vi_to_en"
    assert ctrl.transcript_text == "Vâng, cảm ơn."
    ctrl.state.continuous_active = False


def test_f2_does_nothing_in_conversation_mode(tmp_path: Path):
    """Hội thoại: fixed 'both languages', direction is never toggled by hand."""
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    ctrl = _ctrl(tmp_path, client)
    ctrl.state.continuous_active = True
    assert ctrl.toggle_language_direction() == "vi_to_en"
    assert ctrl.state.direction == "vi_to_en"
    ctrl.state.continuous_active = False
    assert ctrl.toggle_language_direction() == "en_to_vi"  # Từng câu: F2 works


def test_real_vietnamese_is_not_transcribed_twice(tmp_path: Path):
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.transcribe_audio.return_value = _asr_reply(
        "Chào anh tôi là điều dưỡng trực cấp cứu tôi có thể giúp gì cho anh.", "vi"
    )
    ctrl = _ctrl(tmp_path, client)
    ctrl.state.continuous_active = True

    ctrl._transcribe_validated(np.concatenate([TONE, TONE]), run_async=False)

    assert client.transcribe_audio.call_count == 1
    assert ctrl.state.direction == "vi_to_en"
    ctrl.state.continuous_active = False


def test_release_summary_reports_local_cpu(tmp_path: Path):
    summary = get_system_release_summary(tmp_path, manifest={})
    assert summary["hardware_attached"] is False
    assert summary["telemetry_mode"] == "MEASURED_LOCAL"
