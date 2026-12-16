"""Tests for src/pipeline/pairs (VI<->ZH / VI<->KO). Heavy models are mocked."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from src.pipeline import pairs as pairs_pkg
from src.pipeline.pairs import PairEngines
from src.pipeline.pairs import mt as mt_mod
from src.pipeline.pairs.glossary import Glossary
from src.pipeline.pairs.ko_style import to_haeyo
from src.pipeline.pairs.memory import TranslationMemory
from src.pipeline.pairs.mt import clean_llm_output, hy_prompt
from src.pipeline.pairs.numbers import ko_native, ko_sino, tts_text, verbalize_ko
from src.pipeline.pairs.samples import convert_pair, load_samples, read_xlsx_rows
from src.pipeline.pairs.textnorm import bleu_tokenizer, cer_normalize
from src.pipeline.pairs.tts import split_clauses


# ---------------------------------------------------------------- numbers
@pytest.mark.parametrize("n,expected", [(0, "영"), (5, "오"), (10, "십"), (15, "십오"), (813, "팔백십삼"),
                                        (15000, "만 오천"), (20000, "이만"), (1_000_000, "백만")])
def test_ko_sino(n, expected):
    assert ko_sino(n) == expected


@pytest.mark.parametrize("n,expected", [(1, "한"), (2, "두"), (8, "여덟"), (20, "스무"), (21, "스물 한")])
def test_ko_native(n, expected):
    assert ko_native(n) == expected


@pytest.mark.parametrize("text,expected", [
    ("15,000원이에요.", "만 오천 원이에요."),
    ("8시간마다 2알씩 드세요.", "여덟 시간마다 두 알씩 드세요."),
    ("5번 정류장에서 내리세요.", "오 번 정류장에서 내리세요."),
    ("보통 6월에 시작해요.", "보통 유월에 시작해요."),
    ("813호인데요.", "팔백십삼 호인데요."),
    ("체온이 38.5도예요.", "체온이 삼십팔 점 오 도예요."),
    ("숫자 없음", "숫자 없음"),
])
def test_verbalize_ko(text, expected):
    assert verbalize_ko(text) == expected


def test_tts_text_only_rewrites_korean():
    assert tts_text("每8小时吃2片", "zh") == "每8小时吃2片"
    assert "두" in tts_text("2알", "ko")


@pytest.mark.parametrize("text,expected", [
    ("전화가 왔습니다.", "전화가 왔어요."),
    ("좋습니다!", "좋아요!"),
    ("몇 번을 전화해야 합니까?", "몇 번을 전화해야 해요?"),
    ("80달러입니다.", "80달러예요."),
    ("학생입니다", "학생이에요"),
    ("어떻게 됩니까?", "어떻게 돼요?"),
    ("기다립니다", "기다려요"),
    ("아픕니다", "아파요"),
    ("이 약을 드십시오.", "이 약을 드세요."),
    ("잘 알겠습니다, 바로 드리겠습니다.", "잘 알겠어요, 바로 드릴게요."),  # humble offer -> -ㄹ게요 (28/11)
    ("감사합니다.", "감사합니다."),   # set phrase stays formal
    ("모릅니다", "모릅니다"),         # 르-irregular left alone
    ("덥습니다", "덥습니다"),         # ㅂ-irregular left alone
    ("습니다만 괜찮아요", "습니다만 괜찮아요"),  # not sentence-final
    ("제발, 정확한 위치를 알려주세요.", "정확한 위치를 알려주세요."),
    ("제발 그만해!", "제발 그만해!"),  # no polite request ending: keep
])
def test_to_haeyo(text, expected):
    assert to_haeyo(text) == expected


# ---------------------------------------------------------------- text helpers
def test_split_clauses_cjk_and_korean():
    assert split_clauses("请问您哪里不舒服？这种药每八小时吃两片，饭后服用。") == [
        "请问您哪里不舒服？", "这种药每八小时吃两片，饭后服用。"]  # short tail merged
    ko = split_clauses("심각한 건 아닌 것 같아요. 피로와 스트레스 때문이에요.")
    assert ko == ["심각한 건 아닌 것 같아요.", "피로와 스트레스 때문이에요."]
    assert split_clauses("체온은 38.5도예요") == ["체온은 38.5도예요"]
    assert split_clauses("好。") == ["好。"]


def test_cer_normalize_and_tokenizers():
    assert cer_normalize("남향 방 없나요?") == "남향방없나요"
    assert cer_normalize("请问，您好！") == "请问您好"
    assert bleu_tokenizer("zh") == "zh" and bleu_tokenizer("ko") == "flores200" and bleu_tokenizer("vi") == "13a"


def test_hy_prompt_templates_and_cleanup():
    p = hy_prompt("Anh đau ở đâu?", "vi", "zh")
    assert p.startswith("将以下文本翻译为中文") and p.endswith("Anh đau ở đâu?")
    p = hy_prompt("Anh đau ở đâu?", "vi", "ko")
    assert p.startswith("Translate the following segment into Korean")
    p = hy_prompt("Uống paracetamol", "vi", "ko", glossary=[("paracetamol", "아세트아미노펜")])
    assert "paracetamol 翻译成 아세트아미노펜" in p and "韩语" in p
    assert clean_llm_output("<think>x</think>\n“你好”") == "你好"
    assert clean_llm_output("안녕하세요.\n\n(설명)") == "안녕하세요."


def test_hy_prompt_with_examples():
    p = hy_prompt("Anh đau ở đâu?", "vi", "ko", examples=[("Anh ở đâu?", "어디 계세요?")])
    assert p.startswith("Anh ở đâu?\n어디 계세요?\n参考上面的信息") and "韩语" in p
    assert p.endswith("\nAnh đau ở đâu?")


def test_translation_memory_lookup_and_exact():
    tm = TranslationMemory([
        {"id": "a", "vi": "Anh ở phòng nào?", "ko": "몇 호실에 계세요?"},
        {"id": "b", "vi": "Hôm nay tôi muốn trả phòng.", "ko": "오늘 체크아웃하고 싶어요."},
        {"id": "c", "vi": "Xin chào", "zh": "你好"},
    ])
    hits = tm.lookup("Hôm nay tôi muốn đổi phòng.", "vi", "ko", k=1, min_sim=0.1)
    assert hits and hits[0][2] == "오늘 체크아웃하고 싶어요."
    assert tm.lookup("Hôm nay tôi muốn đổi phòng.", "vi", "ko", k=1, min_sim=0.1, exclude_ids={"b"})[0][2] != hits[0][2]
    assert tm.exact("xin chào!", "vi", "zh") == "你好"
    assert tm.exact("xin chào!", "vi", "zh", exclude_ids={"c"}) is None
    assert tm.exact("Xin chào", "vi", "ko") is None
    # A sentence identical to a sample never gets that sample (its reference) as an example.
    same = tm.lookup("Hôm nay tôi muốn trả phòng!", "vi", "ko", k=2, min_sim=0.0, skip_identical=True)
    assert all(t != "오늘 체크아웃하고 싶어요." for _, _, t in same)


def test_example_hijack_guard():
    from src.pipeline.pairs.memory import example_hijacked

    # Translated an example instead of the input.
    assert example_hijacked("Bạn có chị gái không?", "你还有别的想要的东西吗？", "你有没有姐姐呢？")["hijacked"]
    # Appended an unrelated sentence.
    r = example_hijacked("네, 알려드릴게요.", "Vâng, tôi sẽ cho anh biết. Tôi sẽ giảm 20.120 đồng.",
                         "Vâng, tôi sẽ cho anh biết.")
    assert r["hijacked"] and r["reason"] == "extra_sentence"
    # Same meaning, different style: keep the example-guided output.
    assert not example_hijacked("Tôi muốn mua 4 cân táo.", "我想买4斤苹果。", "我想要购买4斤苹果。")["hijacked"]
    assert example_hijacked("x", "", "y")["hijacked"]


def test_translate_falls_back_to_plain_output_when_examples_hijack(tmp_path):
    from src.pipeline.pairs import PairEngines

    class FakeHY:
        family = "hy-mt"

        def translate(self, text, src, tgt, glossary=None, num_hypotheses=1, examples=None):
            return ["你还有别的想要的东西吗？"] if examples else ["你有姐姐吗？"]

    eng = PairEngines.__new__(PairEngines)
    eng.cfg = {}
    eng.memory_cfg = {"k": 2, "min_sim": 0.0, "exact": False, "enabled": True, "guard": True, "guard_min_chrf": 20.0}
    eng.memory = TranslationMemory([{"id": "a", "vi": "Bạn có anh trai không?", "zh": "你有哥哥吗？"}])
    eng.glossary = type("G", (), {"match": staticmethod(lambda *a: [])})()
    eng._mt = lambda src, tgt, mode=None: ("hy-mt", FakeHY())
    out = eng.translate("Bạn có chị gái không?", "vi", "zh")
    assert out["text"] == "你有姐姐吗？" and out["example_guard"]["hijacked"]


def test_shipped_pairs_config_disables_reference_lookup():
    import yaml
    from pathlib import Path

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "pairs.yaml").read_text(encoding="utf-8"))
    assert cfg["memory"]["exact"] is False


# ---------------------------------------------------------------- glossary
@pytest.fixture()
def lexicon(tmp_path):
    data = {"entries": [
        {"id": "paracetamol", "vi": ["paracetamol"], "zh": ["对乙酰氨基酚"], "ko": ["아세트아미노펜", "파라세타몰"]},
        {"id": "aspirin", "vi": ["aspirin"], "zh": ["阿司匹林"], "ko": ["아스피린"]},
    ], "phrases": [{"id": "ointment", "vi": ["thuốc mỡ"], "zh": ["软膏"], "ko": ["연고"]}]}
    path = tmp_path / "lex.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_glossary_match(lexicon):
    g = Glossary.from_file(lexicon)
    assert g.match("Uống Paracetamol và bôi thuốc mỡ", "vi", "ko") == [("Paracetamol", "아세트아미노펜"), ("thuốc mỡ", "연고")]
    assert g.match("파라세타몰 드세요", "ko", "zh") == [("파라세타몰", "对乙酰氨基酚")]
    assert g.match("aspirinx", "vi", "zh") == []  # whole words only for Latin script


# ---------------------------------------------------------------- samples
def _write_xlsx(path, rows):
    shared = sorted({c for r in rows for c in r})
    idx = {s: i for i, s in enumerate(shared)}
    sst = "".join(f"<si><t>{s}</t></si>" for s in shared)
    xml_rows = "".join(
        f'<row r="{ri + 1}">' + "".join(
            f'<c r="{chr(65 + ci)}{ri + 1}" t="s"><v>{idx[c]}</v></c>' for ci, c in enumerate(r)) + "</row>"
        for ri, r in enumerate(rows))
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", f"<sst {ns}>{sst}</sst>")
        zf.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{xml_rows}</sheetData></worksheet>")


def test_read_xlsx_and_convert(tmp_path):
    d = tmp_path / "vi_ko"
    (d / "Kor_text").mkdir(parents=True)
    (d / "Kor_voice").mkdir()
    _write_xlsx(d / "s.xlsx", [["id", "vie_text", "kor_text"], ["VK-0001", "Xin chào", "안녕하세요"],
                               ["VK-0002", "Cảm ơn", "감사합니다"]])
    assert read_xlsx_rows(d / "s.xlsx")[1] == ["VK-0001", "Xin chào", "안녕하세요"]
    (d / "Kor_text" / "VK-0002.txt").write_text("﻿고맙습니다\n", encoding="utf-8")
    (d / "Kor_voice" / "VK-0002.wav").write_bytes(b"RIFF")
    convert_pair("vi_ko", base=tmp_path)
    rows = {r["id"]: r for r in load_samples("vi_ko", base=tmp_path)}
    assert rows["VK-0001"]["ko"] == "안녕하세요" and rows["VK-0001"]["ko_audio"] is None
    assert rows["VK-0002"]["ko"] == "고맙습니다" and rows["VK-0002"]["ko_audio"] == "Kor_voice/VK-0002.wav"


# ---------------------------------------------------------------- PairEngines
class FakeASR:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, lang):
        self.calls.append((len(audio), lang))
        return {"text": f"text-{lang}", "confidence": 0.9, "avg_logprob": None, "ms": 1.0}


class FakeVoice:
    sample_rate = 16000

    def __init__(self):
        self.texts = []

    def stream(self, text):
        self.texts.append(text)
        yield np.zeros(10, dtype=np.float32)
        yield np.ones(5, dtype=np.float32)


class FakeTranslator:
    family = "hy-mt"
    built = 0

    def __init__(self, spec):
        FakeTranslator.built += 1
        self.calls = []

    def load(self):
        pass

    def translate(self, text, src, tgt, glossary=None, num_hypotheses=1, examples=None):
        self.calls.append((text, src, tgt, glossary, examples))
        return [f"{tgt}:{text}"]


CFG = {
    "pairs": ["vi-zh", "zh-vi", "vi-ko", "ko-vi"],
    "asr": {"zh": {"family": "sensevoice", "path": "m/sv"}, "ko": {"family": "sensevoice", "path": "m/sv"}},
    "mt": {"default": "a", "directions": {"vi-zh": "b"},
           "backends": {"a": {"family": "hy-mt", "path": "m/a.gguf"}, "b": {"family": "nllb", "path": "m/b"}}},
    "tts": {"zh": {"family": "melo", "path": "m/melo"}, "ko": {"family": "supertonic", "path": "m/st", "lang": "ko"}},
}


@pytest.fixture()
def engines(monkeypatch, lexicon, tmp_path):
    FakeTranslator.built = 0
    monkeypatch.setattr(mt_mod, "build_translator", lambda spec, root: FakeTranslator(spec))
    cfg = dict(CFG, glossary={"path": str(lexicon)})
    asr, voice = FakeASR(), FakeVoice()
    eng = PairEngines(cfg, root=tmp_path, delegates={"asr": {"zh": asr, "ko": asr, "vi": asr},
                                                      "tts": {"zh": voice, "ko": voice}})
    return eng, asr, voice


def test_transcribe_delegates(engines):
    eng, asr, _ = engines
    out = eng.transcribe([0.0] * 1600, "ko")
    assert out["text"] == "text-ko" and out["language"] == "ko" and asr.calls == [(1600, "ko")]


def test_translate_routes_and_shares_backends(engines):
    eng, _, _ = engines
    a = eng.translate("Uống paracetamol", "vi", "ko")
    assert a["text"] == "ko:Uống paracetamol" and a["backend"] == "a"
    assert a["glossary"] == [["paracetamol", "아세트아미노펜"]]
    assert eng.translate("你好", "zh", "vi")["backend"] == "a"
    assert eng.translate("Xin chào", "vi", "zh")["backend"] == "b"
    assert FakeTranslator.built == 2  # one instance per backend, shared across directions
    assert eng.translate("", "vi", "ko")["text"] == ""
    assert eng.translate("x", "ko", "ko")["backend"] == "identity"


def test_translate_uses_memory(monkeypatch, tmp_path):
    monkeypatch.setattr(mt_mod, "build_translator", lambda spec, root: FakeTranslator(spec))
    tm = tmp_path / "tm.jsonl"
    tm.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        {"id": "VK-1", "vi": "Hôm nay tôi muốn trả phòng.", "ko": "오늘 체크아웃하고 싶어요."},
        {"id": "VK-2", "vi": "Ngày mai tôi muốn trả phòng sớm.", "ko": "내일 일찍 체크아웃하고 싶어요."}]), encoding="utf-8")
    eng = PairEngines(dict(CFG, memory={"paths": [str(tm)], "k": 1, "min_sim": 0.1}), root=tmp_path)
    hit = eng.translate("hôm nay tôi muốn trả phòng", "vi", "ko")
    assert hit["backend"] == "memory" and hit["text"] == "오늘 체크아웃하고 싶어요."
    out = eng.translate("hôm nay tôi muốn trả phòng", "vi", "ko", exclude_ids={"VK-1"})
    assert out["backend"] == "a" and out["examples"] == 1
    tr = next(i for k, i in eng._instances.items() if k[0] == "mt")
    # The example-guided call, then the hijack guard's plain call (no examples).
    assert tr.calls[-2][4] == [("Ngày mai tôi muốn trả phòng sớm.", "내일 일찍 체크아웃하고 싶어요.")]
    assert not tr.calls[-1][4]
    assert out["example_guard"] is not None


def test_synthesize_and_stream(engines):
    eng, _, voice = engines
    audio, sr = eng.synthesize("8시간마다 드세요", "ko")
    assert sr == 16000 and audio.shape == (15,)
    assert voice.texts[-1] == "여덟 시간마다 드세요"
    chunks = list(eng.synthesize_stream("你好", "zh"))
    assert len(chunks) == 2 and chunks[0][1] == 16000


def test_supported_reports_files(tmp_path, monkeypatch):
    for p in ("m/sv", "m/a.gguf", "m/melo"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x")
    eng = PairEngines(CFG, root=tmp_path)
    s = eng.supported()
    assert s["asr"]["zh"] and s["asr"]["ko"] and not s["asr"]["vi"]
    assert s["mt"]["zh-vi"] and not s["mt"]["vi-zh"]
    assert s["tts"]["zh"] and not s["tts"]["ko"]
    assert s["ready_pairs"] == []  # vi ASR / ko TTS missing


def test_supertonic_shared_across_languages(monkeypatch, tmp_path):
    from src.pipeline.pairs import tts as tts_mod

    built = []

    class FakeMulti:
        sample_rate = 44100

        def __init__(self):
            self.langs = []

        def load(self):
            pass

        def stream(self, text, lang=None):
            self.langs.append(lang)
            yield np.zeros(4, dtype=np.float32)

    def fake_build(spec, root):
        built.append(spec)
        return FakeMulti()

    monkeypatch.setattr(tts_mod, "build_tts", fake_build)
    st = {"family": "supertonic", "path": "m/st", "num_steps": 5}
    cfg = dict(CFG, tts={"ko": dict(st, lang="ko"), "vi": {"family": "vieneu", "fallback": dict(st, lang="vi")}})
    eng = PairEngines(cfg, root=tmp_path)  # no VieNeu bundle under tmp_path -> fallback
    eng.synthesize("안녕", "ko")
    eng.synthesize("xin chào", "vi")
    assert len(built) == 1 and "lang" not in built[0]
    voice = next(i for k, i in eng._instances.items() if k[0] == "tts")
    assert voice.langs == ["ko", "vi"]


def test_unknown_language_raises(engines):
    eng, _, _ = engines
    with pytest.raises(ValueError):
        eng.synthesize("hi", "ja")


def test_eval_scoring_helpers():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "eval_pairs", Path(__file__).resolve().parents[1] / "scripts" / "eval_pairs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s = mod._mt_scores(["你带护照了吗？"], ["你带护照了吗？"], "zh")
    assert s["bleu"] == 100.0 and s["bleu_tokenize"] == "zh" and "tok:zh" in s["signature"]
    assert mod._cer(["남향 방 없나요"], ["남향 방 없나요?"]) == 0.0
    assert mod._stats([1.0, 2.0, 3.0])["p50"] == 2.0


def test_default_config_parses():
    cfg = pairs_pkg.load_config()
    assert set(cfg["pairs"]) == {"vi-zh", "zh-vi", "vi-ko", "ko-vi"}
    for lang in ("zh", "ko", "vi"):
        assert lang in cfg["asr"] and lang in cfg["tts"]
    assert cfg["mt"]["default"] in cfg["mt"]["backends"]
