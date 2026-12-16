"""Consensus (MBR) MT for VI<->KO: selection, hijack guard, pivot routing (mock models)."""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from src.pipeline.pairs import PairEngines
from src.pipeline.pairs import mt as mt_mod
from src.pipeline.pairs.ensemble import ConsensusMT, detok_en, llm_hijacked, mbr_select

ROOT = Path(__file__).resolve().parents[1]


def _chars(s: str) -> str:
    return " ".join(ch for ch in s if not ch.isspace())


def test_mbr_select_prefers_the_consensus_candidate():
    cands = ["버스에 에어컨이 있나요?", "버스는 에어컨이 있나요?", "남쪽에 거실이 없어요."]
    best, util = mbr_select(cands, _chars)
    assert best in (0, 1) and util[2] < min(util[0], util[1])
    # identical candidates tie -> the earliest wins
    assert mbr_select(["a b c", "a b c"], str)[0] == 0
    # a duplicated candidate reinforces itself
    assert mbr_select(["x y z", "p q r", "p q r"], str)[0] == 1


def test_detok_en():
    assert detok_en("You do n't have a south - facing lounge ?") == "You don't have a south-facing lounge?"
    assert detok_en("It 's 5 % off .") == "It's 5% off."


def test_llm_hijacked_rules():
    ok = llm_hijacked("Tôi muốn đặt chỗ", "예약하고 싶어요.", ["좌석을 예약하고 싶어요."])
    assert not ok["hijacked"]
    # a long clause split into two sentences is not a hijack
    assert not llm_hijacked("Có vẻ không nặng, do mệt mỏi", "심각하지 않아요. 피로 때문이에요.", ["피곤해서 그래요."])["hijacked"]
    lines = llm_hijacked("Có điện thoại đến.", "전화가 왔어요.\n길을 알려주실 수 있나요?", ["전화가 왔어요."])
    assert lines["hijacked"] and lines["reason"] == "extra_line"
    ex = [("Tôi muốn trả phòng hôm nay.", "오늘 체크아웃하고 싶어요.")]
    copied = llm_hijacked("Tôi muốn đặt phòng.", "오늘 체크아웃하고 싶어요.", ["방을 예약하고 싶어요."], ex)
    assert copied["hijacked"] and copied["reason"] == "copied_example"
    assert llm_hijacked("x", "", ["y"])["hijacked"]
    # chrF threshold is off by default, available on request
    assert llm_hijacked("x", "aaaa", ["zzzz"], min_chrf=20)["reason"] == "disagree"


class FakeLLM:
    family = "hy-mt"

    def __init__(self, out="버스에 에어컨이 있나요?", delay=0.0, fail=False):
        self.out, self.delay, self.fail, self.calls = out, delay, fail, []
        self.loaded = False

    def load(self):
        self.loaded = True

    def translate(self, text, src, tgt, glossary=None, num_hypotheses=1, examples=None):
        self.calls.append((text, src, tgt, glossary, examples))
        if self.fail:
            raise RuntimeError("boom")
        time.sleep(self.delay)
        return [self.out]


class FakeNLLB:
    family = "nllb"

    def __init__(self):
        self.batches, self.loaded = [], False

    def load(self):
        self.loaded = True

    def tokenize(self, text):
        return list(text.replace(" ", ""))

    def translate(self, text, src, tgt, **kw):
        return self.translate_batch([(text, src, tgt)])[0]

    def translate_batch(self, items, num_hypotheses=1):
        self.batches.append(list(items))
        out = {"ko": "버스는 에어컨이 있나요?", "en": "Does the bus have air conditioning?",
               "vi": "Xe buýt có điều hòa không?"}
        return [[out[tgt]] for _, _, tgt in items]


class FakeVinAI:
    family = "vinai"

    def __init__(self):
        self.calls, self.loaded = [], False

    def load(self):
        self.loaded = True

    def translate(self, text, src, tgt, **kw):
        self.calls.append((text, src, tgt))
        return ["Does the bus have air conditioning?"] if tgt == "en" else ["Xe buýt có máy lạnh không?"]


def test_consensus_vi_to_ko_routes_pivot_and_votes():
    llm, nllb, vinai = FakeLLM(), FakeNLLB(), FakeVinAI()
    c = ConsensusMT(llm, nllb, vinai)
    c.load()
    assert llm.loaded and nllb.loaded and vinai.loaded
    res = c.translate_full("Xe buýt có máy lạnh không?", "vi", "ko", examples=[("a", "b")])
    assert vinai.calls == [("Xe buýt có máy lạnh không?", "vi", "en")]
    # direct and pivot legs share one NLLB decode
    assert nllb.batches == [[("Xe buýt có máy lạnh không?", "vi", "ko"), ("Does the bus have air conditioning?", "en", "ko")]]
    assert llm.calls[0][4] == [("a", "b")]
    assert res["selected"] in ("direct", "pivot") and res["text"] == "버스는 에어컨이 있나요?"
    assert {x["system"] for x in res["candidates"]} == {"llm", "direct", "pivot"}
    assert res["pivot_en"] == "Does the bus have air conditioning?"
    c.close()


def test_consensus_ko_to_vi_pivot_and_postprocess():
    llm, nllb, vinai = FakeLLM(out="Xe buýt có máy lạnh không?"), FakeNLLB(), FakeVinAI()
    res = ConsensusMT(llm, nllb, vinai, parallel=False).translate_full(
        "버스에 에어컨이 있나요?", "ko", "vi", postprocess=lambda s: s.upper())
    assert nllb.batches == [[("버스에 에어컨이 있나요?", "ko", "vi"), ("버스에 에어컨이 있나요?", "ko", "en")]]
    assert vinai.calls == [("Does the bus have air conditioning?", "en", "vi")]
    # LLM and pivot agree -> one of them wins; every candidate went through postprocess
    assert res["text"] == "XE BUÝT CÓ MÁY LẠNH KHÔNG?" and res["selected"] == "llm"
    assert all(x["text"].isupper() for x in res["candidates"])


def test_consensus_drops_hijacked_llm_and_survives_failures():
    nllb, vinai = FakeNLLB(), FakeVinAI()
    hij = FakeLLM(out="전화가 왔어요.\n남향 방이 없나요?")
    res = ConsensusMT(hij, nllb, vinai).translate_full("Xe buýt có máy lạnh không?", "vi", "ko", examples=[("x", "y")])
    assert res["example_guard"]["hijacked"] and "llm" not in {x["system"] for x in res["candidates"]}
    assert res["text"] == "버스는 에어컨이 있나요?"
    res = ConsensusMT(FakeLLM(fail=True), nllb, vinai).translate_full("Xe buýt có máy lạnh không?", "vi", "ko")
    assert res["text"] and {x["system"] for x in res["candidates"]} == {"direct", "pivot"}


def test_consensus_runs_llm_in_parallel():
    llm, nllb, vinai = FakeLLM(delay=0.3), FakeNLLB(), FakeVinAI()

    class SlowNLLB(FakeNLLB):
        def translate_batch(self, items, num_hypotheses=1):
            time.sleep(0.3)
            return super().translate_batch(items, num_hypotheses)

    c = ConsensusMT(llm, SlowNLLB(), vinai)
    t = time.perf_counter()
    c.translate_full("Xe buýt có máy lạnh không?", "vi", "ko")
    assert time.perf_counter() - t < 0.55
    c.close()


def _files(tmp_path):
    for p in ("m/hy.gguf", "m/nllb/model.bin", "m/v1/model.bin", "m/v2/model.bin"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"x")


CFG = {
    "pairs": ["vi-ko", "ko-vi", "vi-zh"],
    "mt": {"default": "hy", "directions": {},
           "backends": {"hy": {"family": "hy-mt", "path": "m/hy.gguf"},
                        "nl": {"family": "nllb", "path": "m/nllb"},
                        "vn": {"family": "vinai", "vi_to_en": "m/v1", "en_to_vi": "m/v2"}},
           "consensus": {"directions": ["vi-ko", "ko-vi"], "llm": "hy", "direct": "nl", "pivot_en": "vn"}},
    "postprocess": {"ko_style": "haeyo"},
}


def _fake_build(spec, root):
    return {"hy-mt": lambda: FakeLLM(out="버스에 에어컨이 있습니다."), "nllb": FakeNLLB, "vinai": FakeVinAI}[spec["family"]]()


def test_pair_engines_consensus_directions(monkeypatch, tmp_path):
    _files(tmp_path)
    monkeypatch.setattr(mt_mod, "build_translator", _fake_build)
    eng = PairEngines(CFG, root=tmp_path)
    out = eng.translate("Xe buýt có máy lạnh không?", "vi", "ko")
    assert out["backend"].startswith("consensus:") and len(out["candidates"]) == 3
    # the 해요체 rewrite is applied to every candidate before the vote
    assert "버스에 에어컨이 있어요." in [c["text"] for c in out["candidates"]]
    assert eng.translate("你好", "zh", "vi")["backend"] == "hy"  # not a consensus direction
    # members are shared: one NLLB / VinAI / HY instance for both consensus directions
    eng.translate("버스에 에어컨이 있나요?", "ko", "vi")
    kinds = [k[0] for k in eng._instances]
    assert kinds.count("mt") == 3 and kinds.count("mt-consensus") == 1
    assert eng.supported()["mt"] == {"vi-ko": True, "ko-vi": True, "vi-zh": True}
    eng._mt("vi", "ko")[1].load()  # what the desktop worker calls when a pair is selected
    eng.close()


def test_pair_engines_consensus_falls_back_when_a_member_is_missing(monkeypatch, tmp_path):
    _files(tmp_path)
    (tmp_path / "m/v2/model.bin").unlink()
    monkeypatch.setattr(mt_mod, "build_translator", _fake_build)
    eng = PairEngines(CFG, root=tmp_path)
    assert eng.translate("Xe buýt có máy lạnh không?", "vi", "ko")["backend"] == "hy"


def test_nllb_translate_batch_mixed_targets(monkeypatch):
    class Tok:
        eos_token = "</s>"
        src_lang = None

        def encode(self, text):
            return [self.src_lang, text]

        def convert_ids_to_tokens(self, ids):
            return ids

        def convert_tokens_to_ids(self, toks):
            return toks

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(ids)

    class Res:
        def __init__(self, hyps):
            self.hypotheses = hyps

    class TR:
        def translate_batch(self, sources, target_prefix, **kw):
            self.sources, self.prefix, self.kw = sources, target_prefix, kw
            return [Res([[p[0], "out", src[0], "</s>"]]) for src, p in zip(sources, target_prefix)] [:-1] + \
                [Res([[target_prefix[-1][0], "cut"]])]  # last one hits max length: dropped

    t = mt_mod.NLLBTranslator("x", repetition_penalty=1.1, no_repeat_ngram_size=3)
    t._tr, t._tok = TR(), Tok()
    out = t.translate_batch([("xin chào", "vi", "ko"), ("hello", "en", "ko"), ("안녕", "ko", "en")])
    assert t._tr.prefix == [["kor_Hang"], ["kor_Hang"], ["eng_Latn"]]
    assert [s[0] for s in t._tr.sources] == ["vie_Latn", "eng_Latn", "kor_Hang"]
    assert out == [["out vie_Latn"], ["out eng_Latn"], []]
    assert t._tr.kw["repetition_penalty"] == 1.1 and t._tr.kw["no_repeat_ngram_size"] == 3


def test_shipped_config_vi_ko_routing():
    cfg = yaml.safe_load((ROOT / "configs" / "pairs.yaml").read_text(encoding="utf-8"))
    mt = cfg["mt"]
    # VI<->KO: NLLB direct (won on the TEST split), drug sentences -> HY-MT glossary prompt
    assert mt["directions"] == {"vi-ko": "nllb-1.3b", "ko-vi": "nllb-1.3b"}
    assert mt["backends"][mt["term_backend"]]["family"] == "hy-mt"
    assert mt["backends"]["nllb-1.3b"].get("repetition_penalty", 1.0) == 1.0  # keeps digits
    # consensus mode stays declared (members exist) but is off
    assert mt["consensus"]["directions"] == []
    for key in ("llm", "direct", "pivot_en"):
        assert mt["consensus"][key] in mt["backends"]
    assert cfg["memory"]["exact"] is False


def test_release_mt_frees_consensus_members_but_keeps_shared_llm(monkeypatch, tmp_path):
    from src.pipeline.pairs.bridge import release_language

    _files(tmp_path)
    monkeypatch.setattr(mt_mod, "build_translator", _fake_build)
    cfg = dict(CFG, pairs=["vi-ko", "ko-vi", "vi-zh", "zh-vi"])
    eng = PairEngines(cfg, root=tmp_path)
    eng.translate("Xe buýt có máy lạnh không?", "vi", "ko")
    eng.translate("你好", "zh", "vi")
    assert sorted(eng.release_mt("ko")) == ["nl", "vn"]
    kinds = [k[0] for k in eng._instances]
    assert kinds == ["mt"]  # only HY-MT (also used by zh) is left
    eng.translate("Xe buýt có máy lạnh không?", "vi", "ko")  # reloads on demand
    release_language(eng, "ko")
    assert [k[0] for k in eng._instances] == ["mt"]


def test_single_char_cjk_glossary_terms_need_a_number():
    from src.pipeline.pairs.glossary import Glossary

    g = Glossary([{"id": "sachet", "vi": ["gói"], "zh": ["袋"], "ko": ["포"]}])
    assert g.match("아니면 포장하실 건가요?", "ko", "vi") == []
    assert g.match("아침 식사 포함인가요?", "ko", "vi") == []
    assert g.match("하루 2포 드세요", "ko", "vi") == [("포", "gói")]
    assert g.match("一天两袋", "zh", "vi") == [("袋", "gói")] and g.match("口袋里", "zh", "vi") == []


def test_term_backend_routes_drug_sentences_to_the_llm(monkeypatch, tmp_path, ):
    _files(tmp_path)
    monkeypatch.setattr(mt_mod, "build_translator", _fake_build)
    lex = tmp_path / "lex.json"
    lex.write_text('{"entries": [{"id": "paracetamol", "vi": ["paracetamol"], "ko": ["아세트아미노펜"]}]}', encoding="utf-8")
    cfg = {**CFG, "glossary": {"path": str(lex)},
           "mt": {**CFG["mt"], "consensus": {}, "directions": {"vi-ko": "nl", "ko-vi": "nl"}, "term_backend": "hy"}}
    eng = PairEngines(cfg, root=tmp_path)
    assert eng.translate("Xe buýt có máy lạnh không?", "vi", "ko")["backend"] == "nl"
    out = eng.translate("Uống paracetamol", "vi", "ko")
    assert out["backend"] == "hy" and out["glossary"] == [["paracetamol", "아세트아미노펜"]]


def test_vi_question_hint():
    from src.pipeline.pairs.textnorm import vi_question_hint as q

    assert q("Có lý do gì không ạ.") == "Có lý do gì không ạ?"
    assert q("Điện thoại ai vậy.") == "Điện thoại ai vậy?"
    for keep in ("Cảm ơn ạ.", "Không sao ạ.", "Tôi hiểu rồi ạ.", "Anh đi đâu?", "Vâng ạ.", ""):
        assert q(keep) == keep


def test_question_hint_applies_to_nllb_vietnamese_source_only(monkeypatch, tmp_path):
    _files(tmp_path)
    seen = []

    class RecNLLB(FakeNLLB):
        def translate(self, text, src, tgt, **kw):
            seen.append(text)
            return ["x"]

    monkeypatch.setattr(mt_mod, "build_translator",
                        lambda spec, root: RecNLLB() if spec["family"] == "nllb" else _fake_build(spec, root))
    cfg = {**CFG, "preprocess": {"vi_question_hint": True},
           "mt": {**CFG["mt"], "consensus": {}, "directions": {"vi-ko": "nl", "ko-vi": "nl"}}}
    eng = PairEngines(cfg, root=tmp_path)
    eng.translate("Có lý do gì không ạ.", "vi", "ko")
    eng.translate("Có lý do gì không ạ.", "ko", "vi")  # not a Vietnamese source: untouched
    assert seen == ["Có lý do gì không ạ?", "Có lý do gì không ạ."]
