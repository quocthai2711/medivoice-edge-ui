"""VI<->ZH / VI<->KO wiring: pair selection, direction handling, routing (mock models only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.desktop.controller import DesktopController
from src.desktop.pipeline_client import (
    SubprocessPipelineClient,
    evaluate_clinical_safety,
    request_timeout_seconds,
)
from src.desktop.state import (
    PAIR_MT_TIER,
    DesktopAppState,
    DesktopTranslationOutcome,
    compute_source_revision,
    detect_language_mismatch_warning,
    parse_language_pair,
    resolve_mt_tier,
    split_direction,
)
from src.pipeline.asr.router import PairSpeechRecognizer
from src.pipeline.pairs.bridge import PairASREngine, RouterASRDelegate
from src.pipeline.safety_guard import validate_translation
from src.pipeline.tts_engine import StreamingVoiceTTS


# --------------------------------------------------------------------------- state
def test_direction_helpers_cover_every_pair() -> None:
    assert split_direction("zh_to_vi") == ("zh", "vi")
    assert split_direction("vi_to_ko") == ("vi", "ko")
    assert split_direction("garbage") == ("vi", "en")
    assert parse_language_pair("ko-vi") == ("vi", "ko")
    assert parse_language_pair(("vi", "zh")) == ("vi", "zh")
    with pytest.raises(ValueError):
        parse_language_pair("en-zh")
    with pytest.raises(ValueError):
        parse_language_pair("vi-fr")
    assert resolve_mt_tier("vi_to_zh", "vinai_ct2") == PAIR_MT_TIER
    assert resolve_mt_tier("ko_to_vi", "marian_fast") == PAIR_MT_TIER
    assert resolve_mt_tier("en_to_vi", "vinai_ct2") == "vinai_ct2"
    st = DesktopAppState()
    st.direction = "ko_to_vi"
    assert (st.source_lang, st.target_lang, st.effective_mt_tier) == ("ko", "vi", PAIR_MT_TIER)
    assert compute_source_revision("abc", "vi_to_zh") != compute_source_revision("abc", "vi_to_ko")


def test_outcome_revision_uses_its_own_languages() -> None:
    out = DesktopTranslationOutcome(
        request_id=1, origin="MODEL_RESULT", source_text="Anh đau ở đâu?", source_lang="vi",
        target_lang="ko", translated_text="어디가 아프세요?", raw_model_text="어디가 아프세요?",
        safety_passed=True, safety_issue_codes=(), requires_confirmation=True,
        confirmed_by_user=False, from_cache=False, model_tier_used=PAIR_MT_TIER,
    )
    assert out.source_revision == compute_source_revision("Anh đau ở đâu?", "vi_to_ko", PAIR_MT_TIER)


def test_mismatch_warning_uses_the_script_for_zh_ko() -> None:
    assert detect_language_mismatch_warning("我头疼", "vi_to_zh")
    assert detect_language_mismatch_warning("Tôi bị đau đầu", "ko_to_vi")
    assert detect_language_mismatch_warning("머리가 아파요", "ko_to_vi") is None
    assert detect_language_mismatch_warning("Tôi bị đau đầu", "vi_to_zh") is None


# --------------------------------------------------------------------------- controller
def _controller(tmp_path: Path, pairs=("vi-en", "vi-zh", "vi-ko")) -> tuple[DesktopController, Any]:
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.model_states = {}
    client.supported_pairs.return_value = list(pairs)
    client.set_language_pair.side_effect = lambda p: tuple(p)
    controller = DesktopController(project_root=tmp_path, client=client, start_worker=False)
    return controller, client


def test_set_language_pair_sets_direction_and_loads_models(tmp_path: Path) -> None:
    c, client = _controller(tmp_path)
    assert c.supported_pairs() == ["vi-en", "vi-zh", "vi-ko"]
    assert c.set_language_pair("vi-zh") == "vi-zh"
    client.set_language_pair.assert_called_once_with(("vi", "zh"))
    assert c.language_pair == c.asr_pair == ("vi", "zh")
    assert c.state.direction == "vi_to_zh"
    assert c.toggle_language_direction() == "zh_to_vi"
    # Switching pair keeps the foreign speaker as the source side.
    c.set_language_pair("vi-ko")
    assert c.state.direction == "ko_to_vi"
    c.set_language_pair("vi-en")
    assert c.state.direction == "en_to_vi"
    assert c.toggle_language_direction() == "vi_to_en"


def test_unsupported_pair_is_refused(tmp_path: Path) -> None:
    c, _client = _controller(tmp_path, pairs=("vi-en",))
    with pytest.raises(ValueError):
        c.set_language_pair("vi-ko")
    assert c.language_pair == ("vi", "en")


def test_public_lock_and_speaking_handles(tmp_path: Path) -> None:
    c, _client = _controller(tmp_path)
    assert c.worker_lock is c._worker_lock  # noqa: SLF001
    assert c.speaking is c._speaking  # noqa: SLF001
    assert c.request_timeout_s >= 5.0


def test_request_timeout_is_env_driven(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEDIVOICE_REQUEST_TIMEOUT_S", raising=False)
    assert request_timeout_seconds() == 45.0
    monkeypatch.setenv("MEDIVOICE_REQUEST_TIMEOUT_S", "90")
    assert request_timeout_seconds() == 90.0


def _translated(src: str, tgt_text: str, direction: str, *, safe: bool = True) -> DesktopTranslationOutcome:
    s, t = split_direction(direction)
    return DesktopTranslationOutcome(
        request_id=7, origin="MODEL_RESULT" if safe else "BLOCKED", source_text=src,
        source_lang=s, target_lang=t, translated_text=tgt_text if safe else "",
        raw_model_text=tgt_text, safety_passed=safe,
        safety_issue_codes=() if safe else ("negation_mismatch",), requires_confirmation=True,
        confirmed_by_user=False, from_cache=False, mt_ms=900.0,
        source_revision=compute_source_revision(src, direction, PAIR_MT_TIER),
        model_tier_used=PAIR_MT_TIER,
    )


def test_spoken_zh_in_conversation_sets_zh_to_vi_and_finishes_segment(tmp_path: Path) -> None:
    c, client = _controller(tmp_path)
    c.set_language_pair("vi-zh")
    c.state.auto_play_after_translate = False
    client.transcribe_audio.return_value = {
        "ok": True, "text": "你哪里疼？", "confidence": 1.0, "asr_ms": 300.0,
        "lang": "zh", "detected_lang": "zh", "engine": "SenseVoice-Small INT8", "lid_dual": False,
    }
    client.translate.side_effect = lambda text, direction, **kw: _translated(text, "Anh đau ở đâu?", direction)
    c.state.continuous_active = True
    seg = {"phase": "queued", "source_text": ""}
    c.state.live_segments = [seg]
    c._proc_seg = seg  # noqa: SLF001
    c._transcribe_validated(np.zeros(16000, dtype=np.float32), run_async=False)  # noqa: SLF001

    kwargs = client.transcribe_audio.call_args.kwargs
    assert kwargs["lang"] == "auto" and kwargs["pair"] == ("vi", "zh")
    assert client.translate.call_args.kwargs["direction"] == "zh_to_vi"
    assert client.translate.call_args.kwargs["timeout"] == c.request_timeout_s
    assert c.state.last_outcome.translated_text == "Anh đau ở đâu?"
    assert seg["phase"] == "done" and seg["direction"] == "zh_to_vi" and seg["request_id"] == 7
    # The VI-EN-only "other language" re-check never transcribes English in a zh pair.
    assert all(call.kwargs.get("lang") != "en" for call in client.transcribe_audio.call_args_list)


def test_blocked_segment_gets_final_blocked_phase(tmp_path: Path) -> None:
    c, client = _controller(tmp_path)
    c.set_language_pair("vi-ko")
    client.translate.side_effect = lambda text, direction, **kw: _translated(text, "", direction, safe=False)
    c.state.continuous_active = True
    seg = {"phase": "translating", "source_text": "술을 마시지 마세요."}
    c._proc_seg = seg  # noqa: SLF001
    c.state.direction = "ko_to_vi"
    c.state.current_source_revision = compute_source_revision("술을 마시지 마세요.", "ko_to_vi", PAIR_MT_TIER)
    job = c.state.next_job_id()
    c._run_translation_sync("술을 마시지 마세요.", job)  # noqa: SLF001
    assert seg["phase"] == "blocked"


# --------------------------------------------------------------------------- client
def test_client_supported_pairs_and_pair_preload(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.desktop.pipeline_client as pc

    monkeypatch.setattr(pc, "_PAIR_SUPPORT", {"ready": ["vi-zh"], "reasons": {"vi-ko": "thiếu model trên máy"}})
    client = SubprocessPipelineClient()
    sent: list[dict] = []
    monkeypatch.setattr(client, "_write_stdin", lambda payload: sent.append(payload) or True)
    monkeypatch.setattr(client, "_ensure_tts_engine", lambda on_loading=None: None)
    assert client.supported_pairs() == ["vi-en", "vi-zh"]
    with pytest.raises(ValueError, match="VI-KO"):
        client.set_language_pair("vi-ko")
    assert client.set_language_pair("vi-zh") == ("vi", "zh")
    assert sent == [{"cmd": "preload_pair", "pair": ["vi", "zh"]}]
    assert client.model_states[PAIR_MT_TIER] == "LOADING"
    client.handle_worker_packet({"type": "ready", "tier": PAIR_MT_TIER, "state": "READY"})
    assert client.is_tier_ready(PAIR_MT_TIER)


def test_client_translate_zh_waits_for_hy_mt_and_never_uses_vinai(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SubprocessPipelineClient()
    client.language_pair = ("vi", "zh")
    client._set_tier_state(PAIR_MT_TIER, "READY")  # noqa: SLF001
    proc = MagicMock()
    proc.poll.return_value = None
    client.proc = proc
    sent: list[dict] = []

    def _write(payload: dict) -> bool:
        sent.append(payload)
        client.handle_worker_packet({
            "type": "result", "req_id": payload["req_id"], "origin": "MODEL_RESULT",
            "raw_output": "你哪里疼？", "normalized_output": "你哪里疼？", "safety_passed": True,
            "safety_issue_codes": [], "requires_confirmation": True, "mt_ms": 800.0,
            "norm_ms": 0.2, "engine_used": "HY-MT1.5-1.8B Q4 (VI→ZH)",
        })
        return True

    monkeypatch.setattr(client, "_write_stdin", _write)
    out = client.translate("Anh đau ở đâu?", direction="vi_to_zh", tier="vinai_ct2", timeout=5)
    assert sent[0]["direction"] == "vi_to_zh" and sent[0]["tier"] == PAIR_MT_TIER
    assert out.translated_text == "你哪里疼？" and out.target_lang == "zh"
    assert out.model_tier_used == PAIR_MT_TIER


def test_speak_text_uses_the_tts_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SubprocessPipelineClient()
    eng = MagicMock()
    eng.is_ready = True
    eng.speak.return_value = MagicMock(first_audio_ms=321.0)
    monkeypatch.setattr(client, "_ensure_tts_engine", lambda on_loading=None: eng)
    assert client.speak_text("你好", "zh") == 321.0
    eng.speak.assert_called_once_with("你好", language="zh")


def test_streaming_tts_routes_zh_ko_to_pair_voices() -> None:
    class _Pairs:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def synthesize_stream(self, text: str, lang: str):
            self.calls.append((text, lang))
            yield np.zeros(441, dtype=np.float32), 44100

    pairs = _Pairs()
    tts = StreamingVoiceTTS(
        en_voices={"female": "f.onnx", "male": "m.onnx"}, extra_voices=lambda: pairs
    )
    chunks = list(tts._chunks("안녕하세요", "ko"))  # noqa: SLF001
    assert chunks[0][0] == 44100 and pairs.calls == [("안녕하세요", "ko")]
    assert tts.extra_languages == ("zh", "ko")
    no_pairs = StreamingVoiceTTS(en_voices={"female": "f.onnx", "male": "m.onnx"})
    with pytest.raises(ValueError):
        list(no_pairs._chunks("你好", "zh"))  # noqa: SLF001


# --------------------------------------------------------------------------- ASR routing
class _FakePairs:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def transcribe(self, audio, lang: str) -> dict:
        self.calls.append(lang)
        return {"text": {"zh": "你好。", "ko": "안녕하세요."}[lang], "confidence": 1.0, "ms": 12.0, "language": lang}


class _FakeVi:
    name = "fake-vi"
    language = "vi"
    supports_hotwords = False
    model_type = "transducer"

    def transcribe(self, audio):
        from src.pipeline.asr.base import ASRResult

        return ASRResult(text="xin chào", confidence=0.9, lang="vi", engine=self.name)


class _FakeLid:
    def __init__(self, share: float) -> None:
        self.share = share
        self.thresholds = {"vi-zh": 0.03, "vi-ko": 0.25}

    def detect_pair(self, audio, pair):
        thr = self.thresholds[f"{pair[0]}-{pair[1]}"]
        return (pair[0] if self.share >= thr else pair[1]), self.share


def _router(share: float) -> tuple[PairSpeechRecognizer, _FakePairs]:
    cfg = {"lid": {"dual_decode_band": {"vi-zh": [1.0, 0.0], "vi-ko": [1.0, 0.0]},
                   "dual_decode_max_seconds": {"default": 2.5, "vi-zh": 0, "vi-ko": 0}}}
    router = PairSpeechRecognizer(cfg, Path("."))
    router._lid, router._lid_tried = _FakeLid(share), True  # noqa: SLF001
    pairs = _FakePairs()
    router.set_engine("vi", _FakeVi())
    router.set_engine("zh", PairASREngine(pairs, "zh"))
    router.set_engine("ko", PairASREngine(pairs, "ko"))
    return router, pairs


def test_router_routes_zh_ko_with_pair_lid_and_no_dual_decode() -> None:
    audio = np.zeros(16000, dtype=np.float32)  # short: VI-EN would always dual-decode
    router, pairs = _router(share=0.01)
    res = router.transcribe(audio, "auto", pair=("vi", "zh"))
    assert res["detected_lang"] == "zh" and res["text"] == "你好。" and res["lid_dual"] is False
    assert pairs.calls == ["zh"]  # the Vietnamese engine was not also run
    router2, _ = _router(share=0.9)
    res = router2.transcribe(audio, "auto", pair=("vi", "ko"))
    assert res["detected_lang"] == "vi" and res["text"].startswith("Xin chào")
    fixed = router2.transcribe(audio, "ko", pair=("vi", "ko"))
    assert fixed["lang"] == "ko" and fixed["text"] == "안녕하세요."


def test_router_delegate_serves_vietnamese_to_pair_engines() -> None:
    router, _ = _router(share=0.9)
    out = RouterASRDelegate(router, "vi").transcribe(np.zeros(8000, dtype=np.float32), "vi")
    assert out["language"] == "vi" and out["text"].startswith("Xin chào")


# --------------------------------------------------------------------------- safety gate
@pytest.mark.parametrize(
    "src,tgt,sl,tl,safe",
    [
        ("Uống 2 viên mỗi ngày.", "每天服用2片。", "vi", "zh", True),
        ("Uống 2 viên mỗi ngày.", "每天服用两片。", "vi", "zh", True),
        ("Uống 2 viên mỗi ngày.", "每天服用3片。", "vi", "zh", False),
        ("Không được uống rượu.", "不要喝酒。", "vi", "zh", True),
        ("Không được uống rượu.", "要喝酒。", "vi", "zh", False),
        ("Anh có đau không?", "你疼不疼？", "vi", "zh", True),
        ("对不起，我不知道。", "Xin lỗi, tôi không biết.", "zh", "vi", True),
        ("8시간마다 2알씩 드세요.", "Uống 2 viên mỗi 8 tiếng.", "ko", "vi", True),
        ("술을 마시지 마세요.", "Đừng uống rượu.", "ko", "vi", True),
        ("Đừng uống rượu.", "술을 마시세요.", "vi", "ko", False),
        ("안녕하세요, 어디가 아프세요?", "Xin chào, anh đau ở đâu?", "ko", "vi", True),
    ],
)
def test_safety_gate_checks_digits_and_negation_for_zh_ko(src, tgt, sl, tl, safe) -> None:
    assert validate_translation(src, tgt, sl, tl).safe is safe


def test_clinical_safety_runs_for_zh_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDIVOICE_SAFETY_GATE", "block")
    assert evaluate_clinical_safety("Uống 2 viên.", "服用3片。", "vi", "zh") == (False, ("number_mismatch",))
    assert evaluate_clinical_safety("Uống 2 viên.", "服用2片。", "vi", "zh") == (True, ())
