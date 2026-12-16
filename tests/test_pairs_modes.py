"""Translation modes ("fast" | "accurate") of the zh/ko pairs: engines, worker client and
controller plumbing, with mocked models (no model files are loaded)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from src.desktop.controller import DesktopController
from src.desktop.pipeline_client import PairInfo, SubprocessPipelineClient, _backend_label
from src.desktop.state import PAIR_MT_TIER
from src.pipeline.pairs import PairEngines
from src.pipeline.pairs import mt as mt_mod
from src.pipeline.pairs.ensemble import ConsensusMT
from src.pipeline.pairs.textnorm import vi_asr_normalize, vi_lead_comma, vi_question_hint

ROOT = Path(__file__).resolve().parents[1]


class FakeMT:
    def __init__(self, family: str, out: str, n: int = 1):
        self.family, self.out, self.n = family, out, n
        self.loaded = False
        self.closed = False
        self.calls: list[tuple] = []

    def load(self):
        self.loaded = True

    def close(self):
        self.closed = True

    def tokenize(self, text):
        return list(text.replace(" ", ""))

    def translate(self, text, src, tgt, glossary=None, num_hypotheses=1, examples=None):
        self.calls.append((text, src, tgt, num_hypotheses))
        return [self.out if i == 0 else f"{self.out}#{i}" for i in range(num_hypotheses)]

    def translate_batch(self, items, num_hypotheses=1):
        return [self.translate(t, s, g, num_hypotheses=num_hypotheses) for t, s, g in items]


OUTS = {"m/fast": "빠른 번역이에요.", "m/big.gguf": "정확한 번역이에요.", "m/small.gguf": "정확한 번역이에요."}


def _build(spec, root):
    return FakeMT(spec["family"], OUTS.get(spec["path"], "x"))


def _files(tmp_path, skip=()):
    for p in ("m/fast/model.bin", "m/big.gguf", "m/small.gguf"):
        if p in skip:
            continue
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"x")


CFG = {
    "pairs": ["vi-ko", "ko-vi", "vi-zh", "zh-vi"],
    "mt": {
        "default": "small",
        "directions": {"vi-ko": "fast", "ko-vi": "fast"},
        "backends": {
            "fast": {"family": "nllb", "path": "m/fast"},
            "big": {"family": "hy-mt", "path": "m/big.gguf"},
            "small": {"family": "hy-mt", "path": "m/small.gguf"},
        },
        "modes": {
            "ko": {
                "default": "fast",
                "fast": {},
                "accurate": {"consensus": {"directions": ["vi-ko", "ko-vi"], "llm": "big", "extra_llms": ["small"],
                                           "direct": "fast", "direct_nbest": 2, "parallel": False}},
            }
        },
    },
}


def _engines(monkeypatch, tmp_path, cfg=CFG, skip=()):
    _files(tmp_path, skip)
    monkeypatch.setattr(mt_mod, "build_translator", _build)
    return PairEngines(cfg, root=tmp_path)


def test_modes_listing_and_default(monkeypatch, tmp_path):
    eng = _engines(monkeypatch, tmp_path)
    assert eng.modes("ko") == ["fast", "accurate"] and eng.mode("ko") == "fast"
    assert eng.modes("zh") == ["fast"] and eng.mode("zh") == "fast"
    sup = eng.supported()
    assert sup["modes"]["ko"] == {"available": ["fast", "accurate"], "active": "fast", "notes": {}}
    assert sup["mt"]["vi-ko"] and "vi-ko" in sup["ready_pairs"] or not sup["tts"]["ko"]


def test_accurate_mode_missing_model_is_not_offered(monkeypatch, tmp_path):
    eng = _engines(monkeypatch, tmp_path, skip=("m/big.gguf",))
    assert eng.modes("ko") == ["fast"]
    assert eng.modes("ko", installed_only=False) == ["fast", "accurate"]


def test_translate_per_mode_and_backend_names(monkeypatch, tmp_path):
    eng = _engines(monkeypatch, tmp_path)
    fast = eng.translate("Xin chào", "vi", "ko")
    assert fast["backend"] == "fast" and fast["mode"] == "fast" and fast["text"] == "빠른 번역이에요."
    acc = eng.translate("Xin chào", "vi", "ko", mode="accurate")
    assert acc["mode"] == "accurate" and acc["backend"].startswith("consensus:")
    # the two LLMs agree, so the vote picks one of them and names the real backend
    assert acc["backend"] in ("consensus:big", "consensus:small") and acc["text"] == "정확한 번역이에요."
    systems = {c["system"] for c in acc["candidates"]}
    assert systems == {"llm", "small", "direct", "direct#2"}
    # explicit mode does not change the active one
    assert eng.mode("ko") == "fast"
    with pytest.raises(ValueError):
        eng.translate("Xin chào", "vi", "ko", mode="turbo")
    # zh is single-mode
    assert eng.translate("你好", "zh", "vi")["backend"] == "small"


def test_set_mode_frees_the_other_modes_models(monkeypatch, tmp_path):
    cfg = {**CFG, "pairs": ["vi-ko", "ko-vi"]}
    eng = _engines(monkeypatch, tmp_path, cfg)
    eng.translate("Xin chào", "vi", "ko")
    assert [k[0] for k in eng._instances] == ["mt"]
    assert eng.set_mode("ko", "accurate") == []  # NLLB is also the accurate vote's direct member
    eng.preload_mode("ko")
    names = {k for k in eng._instances if k[0] == "mt"}
    assert len(names) == 3 and all(i.loaded for k, i in eng._instances.items() if k[0] == "mt")
    out = eng.translate("Xin chào", "vi", "ko")
    assert out["mode"] == "accurate"
    released = eng.set_mode("ko", "fast")
    assert sorted(released) == ["big", "small"]
    assert [k[0] for k in eng._instances] == ["mt"]  # only NLLB, no consensus wrapper
    with pytest.raises(ValueError):
        eng.set_mode("ko", "turbo")


def test_release_mt_covers_every_mode(monkeypatch, tmp_path):
    eng = _engines(monkeypatch, tmp_path)
    eng.set_mode("ko", "accurate")
    eng.translate("Xin chào", "vi", "ko")
    eng.translate("你好", "zh", "vi")  # HY "small" is shared with zh
    dropped = eng.release_mt("ko")
    assert "big" in dropped and "fast" in dropped and "small" not in dropped


def test_consensus_extra_llms_and_nbest():
    big, small, nl = FakeMT("hy-mt", "A B C"), FakeMT("hy-mt", "A B D"), FakeMT("nllb", "A B C")
    c = ConsensusMT(big, nl, None, parallel=False, extra_llms=[("small", small)], direct_nbest=3,
                    names={"llm": "big", "direct": "nl"})
    res = c.translate_full("x", "vi", "ko")
    assert nl.calls[-1][3] == 3
    assert [x["system"] for x in res["candidates"]].count("direct#2") == 1
    assert res["selected_backend"] in ("big", "nl") and res["text"] == "A B C"
    c.load()
    assert big.loaded and small.loaded and nl.loaded


# ------------------------------------------------------------------ text normaliser
def test_vi_lead_comma_and_question():
    assert vi_lead_comma("Vâng anh dùng gì ạ.") == "Vâng, anh dùng gì ạ."
    assert vi_lead_comma("Xin lỗi tôi đánh mất hộ chiếu rồi.") == "Xin lỗi, tôi đánh mất hộ chiếu rồi."
    for keep in ("Xin lỗi anh nhé.", "Xin lỗi vì đến muộn.", "Cảm ơn anh.", "Chào bác.", "Vâng ạ.",
                 "Vâng, được.", "Vâng", "Tôi rất vui.", "Xin lỗi bắt anh chị đợi."):
        assert vi_lead_comma(keep) == keep
    assert vi_question_hint("Anh từ đâu tới vậy.") == "Anh từ đâu tới vậy?"
    for keep in ("Không có gì đâu do mệt nên vậy.", "Tôi cũng nghĩ vậy.", "Có vẻ không phải bệnh gì đâu vậy."):
        assert vi_question_hint(keep) == keep
    assert vi_asr_normalize("Vâng anh dùng gì ạ.") == "Vâng, anh dùng gì ạ?"
    # numbers stay words by default (NLLB reads them; "20.000" became "20만")
    assert vi_asr_normalize("Giá là tám mươi đô.") == "Giá là tám mươi đô."
    assert vi_asr_normalize("Giá là tám mươi đô.", numbers=True) == "Giá là 80 đô."


def test_normaliser_applies_to_nllb_vietnamese_source(monkeypatch, tmp_path):
    seen = []

    def build(spec, root):
        m = _build(spec, root)
        orig = m.translate

        def rec(text, *a, **k):
            seen.append(text)
            return orig(text, *a, **k)

        m.translate = rec
        return m

    cfg = {**CFG, "preprocess": {"vi_question_hint": True, "vi_lead_comma": True}}
    _files(tmp_path)
    monkeypatch.setattr(mt_mod, "build_translator", build)
    eng = PairEngines(cfg, root=tmp_path)
    eng.translate("Vâng anh dùng gì ạ.", "vi", "ko")
    eng.translate("Vâng anh dùng gì ạ.", "vi", "zh")  # HY-MT alone (VI->ZH): untouched
    assert seen == ["Vâng, anh dùng gì ạ?", "Vâng anh dùng gì ạ."]


# ------------------------------------------------------------------ shipped config
def test_shipped_config_has_fast_and_accurate_korean_modes():
    cfg = yaml.safe_load((ROOT / "configs" / "pairs.yaml").read_text(encoding="utf-8"))
    modes = cfg["mt"]["modes"]["ko"]
    assert modes["default"] == "fast" and set(modes) >= {"fast", "accurate"}
    # fast = the top-level directions (NLLB-200 1.3B)
    assert cfg["mt"]["directions"] == {"vi-ko": "nllb-1.3b", "ko-vi": "nllb-1.3b"}
    acc = modes["accurate"]
    names = set((acc.get("directions") or {}).values())
    cons = acc.get("consensus") or {}
    names |= {n for n in [cons.get("llm"), cons.get("direct"), cons.get("pivot_en"), *(cons.get("extra_llms") or [])] if n}
    assert names and names <= set(cfg["mt"]["backends"])
    assert cfg["preprocess"]["vi_lead_comma"] is True


# ------------------------------------------------------------------ client
def test_pair_info_is_a_string_with_modes():
    info = PairInfo("vi-ko", ["fast", "accurate"], "accurate", {"accurate": "chậm hơn"})
    assert info == "vi-ko" and "vi-ko" in [info] and {info} == {"vi-ko"} and info != "vi-zh"
    assert info["modes"] == ["fast", "accurate"] and info["mode"] == "accurate" and info["pair"] == "vi-ko"
    assert str(info) == "vi-ko" and info["id"] == "vi-ko" and isinstance(info, dict)
    assert info.modes == ["fast", "accurate"] and info["mode_notes"] == {"accurate": "chậm hơn"}


def test_backend_label_names_the_real_backend():
    assert _backend_label("nllb-1.3b") == "NLLB-200 1.3B"
    assert _backend_label("consensus:rosetta-4b") == "Bỏ phiếu MBR → Rosetta-4B Q4"
    assert _backend_label("rosetta-4b") == "Rosetta-4B Q4"
    assert _backend_label("consensus") == "Bỏ phiếu MBR"


def test_client_supported_pairs_modes_and_set_pair_mode(monkeypatch):
    import src.desktop.pipeline_client as pc

    monkeypatch.setattr(pc, "_PAIR_SUPPORT", {"ready": ["vi-zh", "vi-ko"], "reasons": {},
                                              "modes": {"zh": ["fast"], "ko": ["fast", "accurate"]}})
    client = SubprocessPipelineClient()
    sent: list[dict] = []
    monkeypatch.setattr(client, "_write_stdin", lambda payload: sent.append(payload) or True)
    pairs = client.supported_pairs()
    assert pairs == ["vi-en", "vi-zh", "vi-ko"]
    assert [p["modes"] for p in pairs] == [["fast"], ["fast"], ["fast", "accurate"]]
    assert pairs[2]["mode"] == "fast"
    with pytest.raises(ValueError):
        client.set_pair_mode("ko", "turbo")
    with pytest.raises(ValueError):
        client.set_pair_mode("zh", "accurate")
    with pytest.raises(ValueError):
        client.set_pair_mode("en", "fast")
    # no worker yet: remembered, nothing sent
    assert client.set_pair_mode("ko", "accurate") == "accurate" and sent == []
    assert client.supported_pairs()[2]["mode"] == "accurate"
    client.set_pair_mode("ko", "fast")
    client.proc = MagicMock()
    client.language_pair = ("vi", "ko")
    client.set_pair_mode("ko", "accurate")
    assert sent == [{"cmd": "set_pair_mode", "lang": "ko", "mode": "accurate", "preload": True}]
    assert client.model_states[PAIR_MT_TIER] == "LOADING"
    # the worker falls back to fast -> the client follows
    client.handle_worker_packet({"type": "pair_mode", "lang": "ko", "mode": "fast", "msg": "x"})
    assert client.pair_modes["ko"] == "fast"


def test_client_translate_request_carries_the_mode(monkeypatch):
    client = SubprocessPipelineClient()
    client.language_pair = ("vi", "ko")
    client.pair_modes["ko"] = "accurate"
    client._set_tier_state(PAIR_MT_TIER, "READY")  # noqa: SLF001
    proc = MagicMock()
    proc.poll.return_value = None
    client.proc = proc
    sent: list[dict] = []

    def _write(payload: dict) -> bool:
        sent.append(payload)
        rid = payload["req_id"]
        client.handle_worker_packet({"type": "result", "req_id": rid, "origin": "MODEL_RESULT",
                                     "raw_output": "안녕하세요", "normalized_output": "안녕하세요",
                                     "safety_passed": True, "safety_issue_codes": [],
                                     "requires_confirmation": True, "engine_used": "x", "mt_ms": 1.0})
        return True

    monkeypatch.setattr(client, "_write_stdin", _write)
    client.translate("Xin chào", "ko_to_vi", tier=PAIR_MT_TIER, timeout=2)
    assert sent and sent[0]["mode"] == "accurate"


# ------------------------------------------------------------------ controller
def _controller(tmp_path: Path) -> tuple[DesktopController, Any]:
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    client.model_states = {}
    client.supported_pairs.return_value = [PairInfo("vi-en"), PairInfo("vi-zh"),
                                           PairInfo("vi-ko", ["fast", "accurate"])]
    client.set_language_pair.side_effect = lambda p: tuple(p)
    client.set_pair_mode.side_effect = lambda lang, mode: mode
    return DesktopController(project_root=tmp_path, client=client, start_worker=False), client


def test_controller_set_translation_mode(tmp_path: Path) -> None:
    c, client = _controller(tmp_path)
    assert c.state.translation_modes == {"ko": "fast"}
    assert c.supported_pairs()[2]["modes"] == ["fast", "accurate"]
    c.set_language_pair("vi-ko")
    assert c.set_translation_mode("ko", "accurate") == "accurate"
    client.set_pair_mode.assert_called_once_with("ko", "accurate")
    assert c.state.translation_modes["ko"] == "accurate" and c.state.last_outcome is None
    for bad in (("ko", "turbo"), ("zh", "accurate"), ("en", "fast"), ("xx", "fast")):
        with pytest.raises(ValueError):
            c.set_translation_mode(*bad)
    # the worker's fallback message updates the state
    c._handle_worker_message({"type": "pair_mode", "lang": "ko", "mode": "fast", "msg": "dùng chế độ Nhanh"})  # noqa: SLF001
    assert c.state.translation_modes["ko"] == "fast"


def test_gemma_mt_prompts_follow_the_model_cards():
    from src.pipeline.pairs.mt import BACKENDS, GemmaMTTranslator, gemma_mt_prompt

    tg = gemma_mt_prompt(" Xin chào ", "vi", "ko", "translategemma")
    assert tg.startswith("<start_of_turn>user\nYou are a professional Vietnamese (vi) to Korean (ko) translator.")
    assert tg.endswith("into Korean:\n\n\nXin chào<end_of_turn>\n<start_of_turn>model\n")
    ro = gemma_mt_prompt("안녕", "ko", "vi", "rosetta")
    assert ro == ("<start_of_turn>instruction\nTranslate the user's text to Vietnamese.\nProvide the final "
                  "translation immediately without any other text.<end_of_turn>\n<start_of_turn>source\n안녕"
                  "<end_of_turn>\n<start_of_turn>translation\n")
    with pytest.raises(ValueError):
        gemma_mt_prompt("x", "vi", "ko", "other")
    assert BACKENDS["gemma-mt"] is GemmaMTTranslator


def test_llm_close_frees_the_model():
    from src.pipeline.pairs.mt import HYMTTranslator

    t = HYMTTranslator("missing.gguf")
    closed = []
    t._llm = type("L", (), {"close": lambda self: closed.append(1)})()
    t.close()
    assert t._llm is None and closed == [1] and not t.is_ready


# ------------------------------------------------------------------ vi-ko LID second opinion
def test_router_lid_verify_uses_sensevoice_language_id(tmp_path):
    import numpy as np

    from src.pipeline.asr.base import ASRResult
    from src.pipeline.asr.router import PairSpeechRecognizer, script_matches

    assert script_matches("전화가 왔어요.", "ko") and not script_matches("喺 저돌", "ko")
    assert not script_matches("And지 온통.", "ko") and not script_matches("", "ko")

    class Eng:
        punctuated = True

        def __init__(self, lang, detect=("", "")):
            self.lang, self.detected = lang, detect

        def transcribe(self, audio):
            return ASRResult(text=f"text-{self.lang}", confidence=0.9, lang=self.lang, engine="x", decode_ms=1.0)

        def detect_language(self, audio):
            return self.detected

    class LID:
        def __init__(self, share):
            self.share = share

        def detect_pair(self, audio, pair):
            return ("vi" if self.share >= 0.25 else "ko"), self.share

    cfg = {"lid": {"thresholds": {"vi-ko": 0.25}, "dual_decode_band": {"vi-ko": [1.0, 0.0]},
                   "dual_decode_max_seconds": {"vi-ko": 0},
                   "verify": {"vi-ko": {"lang": "ko", "hi": 0.5, "lo": 0.02}}}}
    audio = np.zeros(16000, dtype=np.float32)

    def run(share, detected):
        r = PairSpeechRecognizer(cfg, tmp_path)
        r.set_engine("vi", Eng("vi"))
        r.set_engine("ko", Eng("ko", detected))
        r._lid, r._lid_tried = LID(share), True
        return r.transcribe(audio, "auto", pair=("vi", "ko"))

    # short Korean clip that whisper-tiny calls Vietnamese (share 0.3): SenseVoice says ko
    out = run(0.30, ("ko", "너무 넓어."))
    assert out["lang"] == "ko" and out["lid_verify"]["agrees"]
    # strong Vietnamese evidence wins over SenseVoice
    assert run(0.9, ("ko", "너무 넓어."))["lang"] == "vi"
    # SenseVoice says another language / mixed script -> vi unless LID is near-certain of ko
    assert run(0.10, ("yue", "喺 저돌"))["lang"] == "vi"
    assert run(0.01, ("en", "hello"))["lang"] == "ko"
    # an engine without detect_language keeps the LID answer
    r = PairSpeechRecognizer(cfg, tmp_path)
    r.set_engine("vi", Eng("vi"))
    plain = Eng("ko")
    del Eng.detect_language
    r.set_engine("ko", plain)
    r._lid, r._lid_tried = LID(0.3), True
    assert r.transcribe(audio, "auto", pair=("vi", "ko"))["lang"] == "vi"


def test_ko_join_syllables():
    from src.pipeline.pairs.textnorm import ko_join_syllables

    assert ko_join_syllables("전 화가 왔어요.") == "전화가 왔어요."
    assert ko_join_syllables("찍 어 주세요") == "찍어주세요"
    for keep in ("전화가 왔어요.", "안녕하세요.", "", "A B"):
        assert ko_join_syllables(keep) == keep
    cfg = yaml.safe_load((ROOT / "configs" / "pairs.yaml").read_text(encoding="utf-8"))
    assert cfg["preprocess"]["ko_join_syllables"] is True


def test_accurate_failure_falls_back_to_fast_for_that_sentence(monkeypatch, tmp_path):
    cfg = {**CFG, "mt": {**CFG["mt"], "modes": {"ko": {"default": "fast", "fast": {},
                                                       "accurate": {"directions": {"vi-ko": "big", "ko-vi": "big"}}}}}}
    eng = _engines(monkeypatch, tmp_path, cfg)
    big = eng._backend("big")

    def boom(*a, **k):
        raise OSError("Windows Error 0xe06d7363")

    big.translate = boom
    out = eng.translate("Xin chào", "vi", "ko", mode="accurate")
    assert out["backend"] == "fast" and out["mode"] == "fast"
    assert out["fallback_from"]["mode"] == "accurate" and "0xe06d7363" in out["fallback_from"]["error"]
