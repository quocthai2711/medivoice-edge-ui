"""Pair-aware ASR routing (src/pipeline/asr): pair-restricted language ID, dual decode,
pluggable engines (zh/ko from the pairs module), fallback, transcript finalisation and the
medical-term hook. Uses fake engines, no models."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.asr.base import ASRResult, create_engine, engine_types, register_engine_type
from src.pipeline.asr.postprocess import finalize_transcript
from src.pipeline.asr.router import PairSpeechRecognizer
from src.pipeline.language_id import SpokenLanguageID

AUDIO = np.zeros(4 * 16000, dtype=np.float32)  # longer than the always-dual limit
SHORT = np.zeros(16000, dtype=np.float32)


class FakeEngine:
    def __init__(self, lang: str, text: str, conf: float, punctuated: bool = True) -> None:
        self.language = lang
        self.name = f"fake-{lang}"
        self.text = text
        self.conf = conf
        self.punctuated = punctuated
        self.calls = 0

    @property
    def supports_hotwords(self) -> bool:
        return False

    def transcribe(self, audio):
        self.calls += 1
        return ASRResult(text=self.text, confidence=self.conf, lang=self.language, engine=self.name)


class FakeLID:
    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs
        self.real = SpokenLanguageID("unused", thresholds={"vi-en": 0.06})

    def detect_pair(self, audio, pair):
        return self.real.decide(self.probs, pair)


def _router(probs, engines, bands=None) -> PairSpeechRecognizer:
    cfg = {"lid": {"model_dir": "missing"}}
    if bands:
        cfg["lid"]["dual_decode_band"] = bands
    r = PairSpeechRecognizer(cfg, Path("."), threads=1)
    r._lid, r._lid_tried = FakeLID(probs), True
    for lang, eng in engines.items():
        r.set_engine(lang, eng)
    return r


def test_lid_picks_the_engine_within_the_pair():
    vi = FakeEngine("vi", "tôi bị đau đầu", 0.9, punctuated=False)
    en = FakeEngine("en", "I have a headache.", 0.9)
    r = _router({"vi": 0.001, "en": 0.9, "zh": 0.05}, {"vi": vi, "en": en}, bands={"vi-en": [0.3, 0.4]})
    out = r.transcribe(AUDIO, "auto", pair=("vi", "en"))
    assert out["lang"] == "en" and out["text"] == "I have a headache."
    assert vi.calls == 0 and en.calls == 1
    assert out["lid_dual"] is False


def test_vietnamese_transcript_is_cased_and_punctuated():
    vi = FakeEngine("vi", "anh có thấy đau không", 0.9, punctuated=False)
    r = _router({"vi": 0.5, "en": 0.5}, {"vi": vi, "en": FakeEngine("en", "x", 0.1)}, bands={"vi-en": [0.99, 1.0]})
    out = r.transcribe(AUDIO, "vi")
    assert out["text"] == "Anh có thấy đau không?"
    out = r.transcribe(AUDIO, "auto")
    assert out["lang"] == "vi"


def test_ambiguous_share_decodes_both_and_keeps_the_more_confident():
    vi = FakeEngine("vi", "hai hà pơ", 0.35, punctuated=False)
    en = FakeEngine("en", "Hi, I have a pain.", 0.8)
    r = _router({"vi": 0.3, "en": 0.7}, {"vi": vi, "en": en})
    out = r.transcribe(AUDIO, "auto", pair=("vi", "en"))
    assert out["lid_dual"] is True and out["lang"] == "en"
    assert vi.calls == 1 and en.calls == 1  # the chosen transcript is not recomputed


def test_short_utterances_are_always_decoded_in_both_languages():
    """whisper-tiny is unreliable on ~1 s clips (it was confidently wrong on 16/49
    Vietnamese 1 s cuts), so short replies are decoded by both engines."""
    vi = FakeEngine("vi", "vâng ạ", 0.95, punctuated=False)
    en = FakeEngine("en", "Fun ah.", 0.40)
    r = _router({"vi": 0.001, "en": 0.99}, {"vi": vi, "en": en})
    out = r.transcribe(SHORT, "auto", pair=("vi", "en"))
    assert out["lid_dual"] is True and out["lang"] == "vi"
    assert out["alt"]["lang"] == "en" and out["alt"]["lid_choice"] == "en"


def test_other_pairs_use_their_own_engines():
    zh = FakeEngine("zh", "我头疼。", 0.9)
    vi = FakeEngine("vi", "tôi đau đầu", 0.9, punctuated=False)
    r = _router({"vi": 0.02, "zh": 0.9, "en": 0.05}, {"vi": vi, "zh": zh})
    out = r.transcribe(AUDIO, "auto", pair=("vi", "zh"))
    assert out["lang"] == "zh" and out["text"] == "我头疼。"


def test_pair_thresholds():
    lid = SpokenLanguageID("unused", thresholds={"vi-en": 0.06, "vi-ko": 0.5})
    assert lid.decide({"vi": 0.07, "en": 0.93}, ("vi", "en"))[0] == "vi"
    assert lid.decide({"vi": 0.03, "en": 0.97}, ("vi", "en"))[0] == "en"
    # reversed pair order uses the complementary threshold
    assert lid.decide({"vi": 0.07, "en": 0.93}, ("en", "vi"))[0] == "vi"
    assert lid.decide({"vi": 0.4, "ko": 0.6}, ("vi", "ko"))[0] == "ko"
    assert lid.decide({}, ("vi", "zh"))[0] in ("vi", "zh")


def test_missing_primary_engine_falls_back(monkeypatch):
    calls = []

    def broken(spec, root):
        raise FileNotFoundError("no model")

    def ok(spec, root):
        calls.append(spec["language"])
        return FakeEngine(spec["language"], "fallback text", 0.5)

    register_engine_type("test_broken", broken)
    register_engine_type("test_ok", ok)
    r = PairSpeechRecognizer(
        {"engines": {"en": {"type": "test_broken"}}, "fallback": {"en": {"type": "test_ok"}}}, Path("."), threads=1
    )
    eng = r.engine("en")
    assert eng is not None and eng.name == "fake-en" and calls == ["en"]
    assert "test_ok" in engine_types()
    with pytest.raises(KeyError):
        create_engine({"type": "nope"}, Path("."))


def test_engine_thread_count_comes_from_its_spec_unless_the_env_sets_it(monkeypatch):
    """asr.engines.<lang>.num_threads (gipformer is faster on 2 threads than on 4) wins over
    the router default; MEDIVOICE_ASR_THREADS, when set, wins over both."""
    seen = {}

    def factory(spec, root):
        seen[spec["language"]] = spec["num_threads"]
        return FakeEngine(spec["language"], "x", 0.5)

    register_engine_type("test_threads", factory)
    cfg = {"engines": {"vi": {"type": "test_threads", "num_threads": 2}, "en": {"type": "test_threads"}}}
    monkeypatch.delenv("MEDIVOICE_ASR_THREADS", raising=False)
    r = PairSpeechRecognizer(cfg, Path("."), threads=4)
    r.engine("vi"), r.engine("en")
    assert seen == {"vi": 2, "en": 4}
    monkeypatch.setenv("MEDIVOICE_ASR_THREADS", "3")
    r = PairSpeechRecognizer(cfg, Path("."), threads=3)
    r.engine("vi"), r.engine("en")
    assert seen == {"vi": 3, "en": 3}


def test_whisper_env_switch_uses_the_fallback(monkeypatch):
    monkeypatch.setenv("MEDIVOICE_ASR_ENGINE", "whisper")
    r = PairSpeechRecognizer({"engines": {"vi": {"type": "sherpa_transducer"}}}, Path("."), threads=1)
    assert r.engine_specs == {}


def test_medical_term_hook_is_applied_to_final_transcripts(monkeypatch):
    mod = types.ModuleType("src.pipeline.medical_terms")
    mod.correct_asr_terms = lambda text, lang: (text.replace("para xê ta môn", "paracetamol"), ["paracetamol"])
    monkeypatch.setitem(sys.modules, "src.pipeline.medical_terms", mod)
    text, hits = finalize_transcript("uống para xê ta môn hai viên", "vi", punctuated=False)
    assert text == "Uống paracetamol hai viên." and hits == ["paracetamol"]


def test_term_hook_failure_never_loses_the_transcript(monkeypatch):
    mod = types.ModuleType("src.pipeline.medical_terms")

    def boom(text, lang):
        raise ValueError("bug")

    mod.correct_asr_terms = boom
    monkeypatch.setitem(sys.modules, "src.pipeline.medical_terms", mod)
    text, hits = finalize_transcript("I have a fever.", "en", punctuated=True)
    assert text == "I have a fever." and hits == []


def build_fake_zh(spec, root):  # used by the "import" engine type test below
    return FakeEngine(spec["language"], "我头疼。", 0.9)


def test_import_engine_type_builds_engines_from_any_module():
    r = PairSpeechRecognizer(
        {"engines": {"zh": {"type": "import", "factory": "tests.test_asr_router:build_fake_zh"}}}, Path("."), threads=1
    )
    eng = r.engine("zh")
    assert eng is not None and eng.language == "zh"


def test_dual_decode_skips_the_second_engine_when_the_first_settles_it(monkeypatch):
    """Short Vietnamese reply, language ID says Vietnamese, gipformer is confident: whatever
    the English engine could answer, pick_dual keeps Vietnamese, so English is not decoded."""
    vi = FakeEngine("vi", "vâng ạ", 0.97, punctuated=False)
    en = FakeEngine("en", "Fun ah.", 0.40)
    r = _router({"vi": 0.9, "en": 0.1}, {"vi": vi, "en": en})
    out = r.transcribe(SHORT, "auto", pair=("vi", "en"))
    assert out["lang"] == "vi" and out["lid_dual"] is True and out["dual_second_skipped"] is True
    assert vi.calls == 1 and en.calls == 0
    # same in the other direction: language ID says English and Parakeet is confident
    vi2 = FakeEngine("vi", "ai ghét ờ rát", 0.5, punctuated=False)
    en2 = FakeEngine("en", "I get a rash.", 0.99)
    r2 = _router({"vi": 0.0005, "en": 0.9995}, {"vi": vi2, "en": en2})
    out2 = r2.transcribe(SHORT, "auto", pair=("vi", "en"))
    assert out2["lang"] == "en" and en2.calls == 1 and vi2.calls == 0
    # an unsure first transcript still gets the second opinion
    vi3 = FakeEngine("vi", "hai hà pơ", 0.35, punctuated=False)
    en3 = FakeEngine("en", "Hi, I have a pain.", 0.8)
    r3 = _router({"vi": 0.9, "en": 0.1}, {"vi": vi3, "en": en3})
    assert r3.transcribe(SHORT, "auto", pair=("vi", "en"))["dual_second_skipped"] is False
    assert vi3.calls == 1 and en3.calls == 1
    # the switch decodes both every time
    monkeypatch.setenv("MEDIVOICE_DUAL_EARLY_EXIT", "0")
    out = r.transcribe(SHORT, "auto", pair=("vi", "en"))
    assert out["lang"] == "vi" and en.calls == 1


def test_dual_early_exit_never_changes_the_decision():
    """For every language-ID share and pair of confidences, skipping the second decode gives
    the language the full rule would give."""
    r = _router({"vi": 0.5, "en": 0.5}, {"vi": FakeEngine("vi", "a", 0.5), "en": FakeEngine("en", "b", 0.5)})
    pair = ("vi", "en")
    grid = [0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    skipped = 0
    for share in (0.0005, 0.01, 0.05, 0.06, 0.1, 0.3, 0.6, 0.9, 0.99, 0.999):
        for conf_vi in grid:
            for conf_en in grid:
                pre = {"vi": ASRResult("a", conf_vi, "vi", "x"), "en": ASRResult("b", conf_en, "en", "y")}
                full = r.pick_dual(pre, pair, "vi", share)
                for first in pair:
                    if r.dual_settled(first, pre[first], pair, share):
                        skipped += 1
                        assert full == first, (share, conf_vi, conf_en, first)
    assert skipped > 100  # the shortcut does fire
    assert r.dual_settled("vi", ASRResult("", 0.0, "vi", "x"), pair, 0.9) is False  # no text: never


def test_only_natural_lead_in_engines_hear_the_gentle_trim():
    """Gently trimmed audio (soft lead-in kept) reaches the engines marked natural_lead_in as
    it is; language ID and the other engines get the tight trim they always had."""
    sr = 16000
    t = np.arange(sr) / sr
    loud = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    soft = (0.02 * np.sin(2 * np.pi * 220 * t[: int(0.7 * sr)])).astype(np.float32)  # 4 % of the peak
    gentle = np.concatenate([soft, loud, soft])  # 2.4 s; the tight trim keeps 0.2 + 1.0 + 0.25 s

    class Recorder(FakeEngine):
        def transcribe(self, audio):
            self.heard = int(np.asarray(audio).size)
            return super().transcribe(audio)

    class RecordingLID(FakeLID):
        def detect_pair(self, audio, pair):
            self.heard = int(np.asarray(audio).size)
            return super().detect_pair(audio, pair)

    vi, en = Recorder("vi", "xin chào", 0.9, punctuated=False), Recorder("en", "Hello.", 0.9)
    cfg = {"lid": {"model_dir": "missing"},
           "engines": {"vi": {"type": "x"}, "en": {"type": "x", "natural_lead_in": True}}}
    r = PairSpeechRecognizer(cfg, Path("."), threads=1)
    assert r.natural_lead_in == {"en"}
    lid = RecordingLID({"vi": 0.5, "en": 0.5})
    r._lid, r._lid_tried = lid, True
    r.set_engine("vi", vi)
    r.set_engine("en", en)
    tight = int(1.45 * sr)
    r.transcribe(gentle, "en", gentle_trimmed=True)
    r.transcribe(gentle, "vi", gentle_trimmed=True)
    assert en.heard == gentle.size and abs(vi.heard - tight) < 0.02 * sr
    out = r.transcribe(gentle, "auto", pair=("vi", "en"), gentle_trimmed=True)  # 1.45 s: dual decode
    assert out["lid_dual"] is True and abs(lid.heard - tight) < 0.02 * sr
    assert en.heard == gentle.size and abs(vi.heard - tight) < 0.02 * sr
    # audio that was not prepared gently is passed through untouched (evaluation scripts)
    r.transcribe(gentle, "vi")
    assert vi.heard == gentle.size


def test_warm_up_decodes_once_per_loaded_engine(monkeypatch):
    """The worker warms every engine before READY so the first sentence is not the runtime's
    slow first run; an engine is warmed once, again after it is replaced, never when off."""
    vi = FakeEngine("vi", "", 0.0, punctuated=False)
    en = FakeEngine("en", "", 0.0)
    r = _router({"vi": 0.5, "en": 0.5}, {"vi": vi, "en": en})
    spent = r.warm_up(("vi", "en"))
    assert set(spent) == {"vi", "en"} and vi.calls == 1 and en.calls == 1
    assert r.warm_up(("vi", "en")) == {} and vi.calls == 1  # already warm
    assert r.warm_up(("vi", "zh")) == {}  # zh is not loaded: nothing is built for a warm-up
    en2 = FakeEngine("en", "", 0.0)
    r.set_engine("en", en2)
    assert set(r.warm_up()) == {"en"} and en2.calls == 1

    class Broken(FakeEngine):
        def transcribe(self, audio):
            raise RuntimeError("no model")

    r.set_engine("ko", Broken("ko", "", 0.0))
    assert r.warm_up(("ko",)) == {}  # a failing warm-up never raises
    monkeypatch.setenv("MEDIVOICE_ASR_WARMUP", "0")
    r.set_engine("vi", vi)
    assert r.warm_up() == {} and vi.calls == 1


def test_hotword_lists_merge_lexicon_spoken_forms(tmp_path):
    from types import SimpleNamespace

    from src.pipeline.asr.sherpa_engines import SherpaTransducerASR

    (tmp_path / "hot.txt").write_text("# drugs\nParacetamol\nPanadol\n", encoding="utf-8")
    lex = tmp_path / "lex.json"
    lex.write_text('{"entries": [{"id": "panadol", "vi_spoken": ["pa na đôn", "Panadol"]}]}', encoding="utf-8")
    extra = SherpaTransducerASR._lexicon_hotwords(tmp_path, {"hotwords_lexicon_keys": ["vi_spoken"], "hotwords_lexicon": str(lex)})
    assert extra == ["pa na đôn", "Panadol"]
    upper = SimpleNamespace(uppercase_vocab=True, model_dir=tmp_path)
    out = SherpaTransducerASR._prepared_hotwords(upper, tmp_path / "hot.txt", extra)
    assert out.read_text(encoding="utf-8").split("\n")[:3] == ["PARACETAMOL", "PANADOL", "PA NA ĐÔN"]
    natural = SimpleNamespace(uppercase_vocab=False, model_dir=tmp_path)
    assert SherpaTransducerASR._prepared_hotwords(natural, tmp_path / "hot.txt", []) == tmp_path / "hot.txt"
