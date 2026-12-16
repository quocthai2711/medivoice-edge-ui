"""MT changes of 28/11/2026 (docs/submission/MT_RESULTS_2026-11.md), with mocked models:
reply-word comma restoration, the lazy example-hijack guard, the session cache of exact
repeats and the load-time warm-up of the GGUF translators."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.pipeline.ct2_translator import CT2Translator
from src.pipeline.pairs import PairEngines
from src.pipeline.pairs import mt as mt_mod
from src.pipeline.pairs.memory import TranslationMemory, example_copy_score
from src.pipeline.pairs.mt import HYMTTranslator
from src.pipeline.pairs.textnorm import vi_asr_normalize, vi_reply_comma


# ------------------------------------------------------------------ reply-word comma
@pytest.mark.parametrize("text,expected", [
    ("Được tôi thử trước nhé.", "Được, tôi thử trước nhé."),
    ("Có tôi thêm một viên pin.", "Có, tôi thêm một viên pin."),
    ("Đúng tôi đứng ngay dưới biển đó.", "Đúng, tôi đứng ngay dưới biển đó."),
    ("Được chúng tôi sẽ đi sau bữa tối.", "Được, chúng tôi sẽ đi sau bữa tối."),
    ("Được cảm ơn anh đã hỗ trợ.", "Được, cảm ơn anh đã hỗ trợ."),
    ("Có nhưng bác sĩ sẽ chọn sau khi khám.", "Có, nhưng bác sĩ sẽ chọn sau khi khám."),
    ("Được rồi tôi vào được rồi.", "Được rồi, tôi vào được rồi."),
    ("Được hẹn gặp lại.", "Được, hẹn gặp lại."),
    ("Không tôi không bị dị ứng thuốc.", "Không, tôi không bị dị ứng thuốc."),
    ("Chưa tôi chưa uống thuốc.", "Chưa, tôi chưa uống thuốc."),
    ("Cảm ơn chị tôi qua đó nhé.", "Cảm ơn chị, tôi qua đó nhé."),
    ("Xin lỗi anh tôi đến muộn.", "Xin lỗi anh, tôi đến muộn."),
    ("Không sao tôi tự làm được.", "Không sao, tôi tự làm được."),
])
def test_vi_reply_comma_restores_the_comma(text, expected):
    assert vi_reply_comma(text) == expected


@pytest.mark.parametrize("text", [
    "Có biển màu xanh ngay trước cửa.",   # "there is a blue sign", not a reply
    "Đúng từ bảy đến chín giờ tối.",
    "Được nghỉ hai ngày.",                 # permission, not a reply
    "Được nhờ gọi trước khi đến.",
    "Có mình tôi thôi.",                   # "only me"
    "Không có gì.", "Có tôi.", "Được rồi đấy.", "Cảm ơn anh nhiều.", "Dạ vâng ạ.",
    "Được, tôi thử trước nhé.",            # already punctuated
    "Tôi được nghỉ hai ngày.", "", "Vâng",
])
def test_vi_reply_comma_leaves_other_sentences_alone(text):
    assert vi_reply_comma(text) == text


@pytest.mark.parametrize("text,expected", [
    ("Tiêm bắp adrenalin không phẩy năm miligam ngay khi sốc phản vệ.", "Tiêm bắp adrenalin 0,5 miligam ngay khi sốc phản vệ."),
    ("Pha ceftriaxon với mười ml nước cất.", "Pha ceftriaxon với 10 ml nước cất."),
    ("Bác uống bisoprolol hai phẩy năm miligam mỗi sáng.", "Bác uống bisoprolol 2,5 miligam mỗi sáng."),
    ("Bé sốt ba mươi chín độ, cho uống Efferalgan một trăm năm mươi miligam.", "Bé sốt 39 độ, cho uống Efferalgan 150 miligam."),
    ("không phẩy hai lăm miligam", "0,25 miligam"), ("một phẩy hai năm gam", "1,25 gam"),
    ("nặng năm mươi hai ký", "nặng 52 ký"), ("giảm hai mươi phần trăm", "giảm 20 phần trăm"),
    # counts, times and money stay words; a bare "không" is the negator
    ("uống hai viên, ngày ba lần", "uống hai viên, ngày ba lần"), ("sau năm phút", "sau năm phút"),
    ("hai trăm năm mươi nghìn đồng", "hai trăm năm mươi nghìn đồng"),
    ("Tôi không cân được.", "Tôi không cân được."), ("Anh không độ lượng.", "Anh không độ lượng."),
    ("huyết áp một trăm bốn mươi trên chín mươi", "huyết áp một trăm bốn mươi trên chín mươi"), ("", ""),
])
def test_vi_measure_digits(text, expected):
    from src.pipeline.pairs.textnorm import vi_measure_digits

    assert vi_measure_digits(text) == expected


def test_vi_asr_normalize_reply_comma_is_opt_in_and_runs_before_the_lead_in_rule():
    assert vi_asr_normalize("Được tôi thử trước nhé.") == "Được tôi thử trước nhé."
    assert vi_asr_normalize("Được tôi thử trước nhé.", reply_comma=True) == "Được, tôi thử trước nhé."
    # two-word reply kept together, then the existing "Dạ," lead-in rule
    assert vi_asr_normalize("Dạ được tôi sẽ làm ngay.", reply_comma=True) == "Dạ, được, tôi sẽ làm ngay."
    assert vi_asr_normalize("Vâng anh dùng gì ạ.", reply_comma=True) == "Vâng, anh dùng gì ạ?"


# ------------------------------------------------------------------ spoken-source clean-up (VI<->EN)
def test_spoken_source_cleanup_changes_only_what_the_model_reads(monkeypatch):
    from src.pipeline import ct2_translator as ct2

    monkeypatch.setenv("MEDIVOICE_DRUG_TERMS", "0")
    monkeypatch.delenv("MEDIVOICE_MT_SPOKEN_SOURCE", raising=False)      # on by default
    assert ct2.CT2Translator._model_source("Được tôi thử trước nhé.", "vi_to_en") == "Được, tôi thử trước nhé."
    assert ct2.CT2Translator._model_source("Xin lỗi tàu này có đi về trung tâm không?", "vi_to_en") \
        == "Xin lỗi, tàu này có đi về trung tâm không?"
    # written text, other sentences and the English source pass through untouched (removing
    # "um" / "uh" from the English source was measured and rejected)
    for text, direction in (("Anh uống thuốc sau ăn.", "vi_to_en"), ("Take one tablet after meals.", "en_to_vi"),
                            ("Được, tôi thử trước nhé.", "vi_to_en"), ("And uh please wait here.", "en_to_vi")):
        assert ct2.CT2Translator._model_source(text, direction) == text
    # spelled-out dose before a unit -> digits for the model; MEDIVOICE_VI_ITN=0 keeps the words
    assert ct2.CT2Translator._model_source("Tiêm adrenalin không phẩy năm miligam.", "vi_to_en") \
        == "Tiêm adrenalin 0,5 miligam."
    assert ct2.CT2Translator._model_source("Pha với mười ml nước cất.", "en_to_vi") == "Pha với mười ml nước cất."
    monkeypatch.setenv("MEDIVOICE_VI_ITN", "0")
    assert ct2.CT2Translator._model_source("Được tôi tiêm không phẩy năm miligam.", "vi_to_en") \
        == "Được, tôi tiêm không phẩy năm miligam."
    monkeypatch.delenv("MEDIVOICE_VI_ITN")
    monkeypatch.setenv("MEDIVOICE_MT_SPOKEN_SOURCE", "0")
    assert ct2.CT2Translator._model_source("Tiêm adrenalin không phẩy năm miligam.", "vi_to_en") \
        == "Tiêm adrenalin không phẩy năm miligam."
    assert ct2.CT2Translator._model_source("Được tôi thử trước nhé.", "vi_to_en") == "Được tôi thử trước nhé."


@pytest.mark.parametrize("source,output,expected", [
    ("Um put your parts into this one.", "Um đặt các bộ phận của bạn vào trong này.", "Ừm đặt các bộ phận của bạn vào trong này."),
    ("and uh please put it there", "và uh xin vui lòng đặt nó ở đó", "và ờ xin vui lòng đặt nó ở đó"),
    ("about um the look that um the remote has", "về um giao diện mà um điều khiển có", "về ừm giao diện mà ừm điều khiển có"),
    # no filler in the English source: the Vietnamese text is never touched
    ("The garden is overgrown.", "Khu vườn um tùm.", "Khu vườn um tùm."),
    ("Um the garden is overgrown.", "Khu vườn um tùm.", "Khu vườn um tùm."),
    ("Please wait here.", "Vui lòng đợi ở đây.", "Vui lòng đợi ở đây."),
])
def test_copied_english_filler_becomes_the_vietnamese_hesitation_sound(source, output, expected):
    from src.pipeline.ct2_translator import vietnamese_fillers

    assert vietnamese_fillers(output, source, "en_to_vi") == expected
    assert vietnamese_fillers(output, source, "vi_to_en") == output


def test_filler_post_edit_runs_on_every_hypothesis_and_can_be_switched_off(monkeypatch):
    from src.pipeline import ct2_translator as ct2

    monkeypatch.setenv("MEDIVOICE_DRUG_TERMS", "0")
    monkeypatch.delenv("MEDIVOICE_MT_FILLER_OUT", raising=False)
    hyps = [ct2.CT2Hypothesis("Um đặt nó vào đây.", 6), ct2.CT2Hypothesis("Đặt nó vào đây um.", 6)]
    out = ct2.CT2Translator._finish_hypotheses(list(hyps), "Um put it in here.", "en_to_vi")
    assert [h.text for h in out] == ["Ừm đặt nó vào đây.", "Đặt nó vào đây ừm."]
    monkeypatch.setenv("MEDIVOICE_MT_FILLER_OUT", "0")
    out = ct2.CT2Translator._finish_hypotheses(list(hyps), "Um put it in here.", "en_to_vi")
    assert [h.text for h in out] == [h.text for h in hyps]


# ------------------------------------------------------------------ address prior (VI->EN n-best)
def test_address_prior_prefers_a_hypothesis_that_speaks_to_the_listener():
    from src.pipeline.ct2_translator import address_prior_order

    src = "Anh uống paracetamol năm trăm miligam, ngày ba lần."
    hyps = ["He took paracetamol 500 milligrams three times a day.", "He takes paracetamol 500 mg three times a day.",
            "You take paracetamol 500 milligrams three times a day."]
    assert address_prior_order(hyps, src, "vi_to_en") == [2, 0, 1]
    # already second person / imperative: model order
    assert address_prior_order(hyps[::-1], src, "vi_to_en") == [0, 1, 2]
    # no alternative in the n-best: model order
    assert address_prior_order(hyps[:2], src, "vi_to_en") == [0, 1]
    # the opener is a third person or a noun phrase: model order
    for other in ("Anh ấy uống paracetamol ngày ba lần.", "Anh tôi uống paracetamol ngày ba lần.",
                  "Bác sĩ kê paracetamol ngày ba lần.", "Cô giáo uống thuốc rồi.", "Em bé uống thuốc rồi.",
                  "Bệnh nhân uống paracetamol ngày ba lần."):
        assert address_prior_order(hyps, other, "vi_to_en") == [0, 1, 2]
    assert address_prior_order(hyps, "Chị pha một viên sủi vào nửa cốc nước rồi uống.", "vi_to_en") == [2, 0, 1]
    assert address_prior_order(hyps, src, "en_to_vi") == [0, 1, 2]


def test_address_prior_is_applied_in_finish_hypotheses_when_enabled(monkeypatch):
    from src.pipeline import ct2_translator as ct2

    monkeypatch.setenv("MEDIVOICE_DRUG_TERMS", "0")
    hyps = [ct2.CT2Hypothesis("He took the tablet after meals.", 8), ct2.CT2Hypothesis("You take the tablet after meals.", 8)]
    monkeypatch.setenv("MEDIVOICE_MT_ADDRESS_PRIOR", "1")
    out = ct2.CT2Translator._finish_hypotheses(list(hyps), "Anh uống thuốc sau ăn.", "vi_to_en")
    assert [h.text for h in out] == ["You take the tablet after meals.", "He took the tablet after meals."]
    monkeypatch.setenv("MEDIVOICE_MT_ADDRESS_PRIOR", "0")
    out = ct2.CT2Translator._finish_hypotheses(list(hyps), "Anh uống thuốc sau ăn.", "vi_to_en")
    assert [h.text for h in out] == [h.text for h in hyps]


class _AddressTok:
    """Tokenizer stand-in that keeps the words, so the fake model can see the address word."""

    eos_token = "</s>"
    src_lang = None

    def encode(self, text):
        return text.split()

    def convert_ids_to_tokens(self, ids):
        return list(ids)

    def convert_tokens_to_ids(self, tokens):
        return tokens

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class _AddressCT2:
    """'Bạn ...' is read as the second person; a bare 'Anh ...' as a third-person story."""

    def __init__(self):
        self.sources: list[list[str]] = []

    def translate_batch(self, batch, **kwargs):
        out = []
        for tokens in batch:
            self.sources.append(list(tokens))
            if tokens[0] == "Bạn":
                hyps = [["en_XX", "You", "take", "it", "</s>"], ["en_XX", "Take", "it", "</s>"]]
            elif tokens[0] == "Anh":
                hyps = [["en_XX", "He", "took", "it", "</s>"], ["en_XX", "He", "takes", "it", "</s>"]]
            else:
                hyps = [["en_XX", "The", "patient", "took", "it", "</s>"]]
            out.append(SimpleNamespace(hypotheses=hyps))
        return out


def test_address_repair_decodes_again_only_when_every_hypothesis_is_third_person(monkeypatch):
    from src.pipeline import ct2_translator as ct2

    assert ct2.address_as_you("Anh uống thuốc sau ăn.") == "Bạn uống thuốc sau ăn."
    assert ct2.address_as_you("Anh chị xách hộ tôi nhé.") == "Các bạn xách hộ tôi nhé."
    assert ct2.address_as_you("Bệnh nhân uống thuốc.") == "Bệnh nhân uống thuốc."
    monkeypatch.setenv("MEDIVOICE_DRUG_TERMS", "0")
    monkeypatch.setenv("MEDIVOICE_MT_SPOKEN_SOURCE", "0")

    def build():
        tr = CT2Translator("mbart_directional", {"vi_to_en": "unused"}, repeat_cache=0)
        fake = _AddressCT2()
        tr._translators = {"vi_to_en": fake}
        tr._tokenizers = {"vi_to_en": _AddressTok()}
        return tr, fake

    monkeypatch.setenv("MEDIVOICE_MT_ADDRESS_PRIOR", "1")
    tr, fake = build()
    out = tr.translate_many(["Anh uống thuốc sau ăn.", "Bệnh nhân uống thuốc sau ăn.", "Anh ấy uống thuốc rồi."],
                            "vi_to_en", beam_size=2, num_hypotheses=2)
    assert [h.text for h in out[0]] == ["You take it", "Take it"]        # repaired
    assert [h.text for h in out[1]] == ["The patient took it"]            # no address word: untouched
    assert [h.text for h in out[2]] == ["He took it", "He takes it"]      # "Anh ấy" is a third person
    assert [s[0] for s in fake.sources] == ["Anh", "Bệnh", "Anh", "Bạn"]  # one extra decode, for clause 0 only
    monkeypatch.setenv("MEDIVOICE_MT_ADDRESS_PRIOR", "0")
    tr, fake = build()
    out = tr.translate_many(["Anh uống thuốc sau ăn."], "vi_to_en", beam_size=2, num_hypotheses=2)
    assert [h.text for h in out[0]] == ["He took it", "He takes it"] and len(fake.sources) == 1


# ------------------------------------------------------------------ Korean first-person offers
@pytest.mark.parametrize("text,expected", [
    ("오늘 제가 지불하겠습니다.", "오늘 제가 지불할게요."),          # first-person subject
    ("2만 동 깎아 드리겠습니다.", "2만 동 깎아 드릴게요."),          # humble 드리다
    ("네, 알려드리겠습니다", "네, 알려드릴게요"),
    ("제가 먹겠습니다", "제가 먹을게요"),
    ("제가 만들겠습니다.", "제가 만들게요."),
    # everything else keeps -겠어요: states, guesses, honorific questions, irregular stems,
    # and a promise without an explicit first-person subject
    ("알겠습니다", "알겠어요"), ("모르겠습니다", "모르겠어요"), ("비가 오겠습니다", "비가 오겠어요"),
    ("저는 괜찮겠습니다", "저는 괜찮겠어요"), ("주문하시겠습니까?", "주문하시겠어요?"),
    ("제가 듣겠습니다", "제가 듣겠어요"), ("네, 보고하겠습니다.", "네, 보고하겠어요."),
    ("제가 하겠습니까?", "제가 하겠어요?"),
])
def test_to_haeyo_first_person_offers(text, expected):
    from src.pipeline.pairs.ko_style import to_haeyo

    assert to_haeyo(text) == expected


# ------------------------------------------------------------------ lazy example guard
def test_example_copy_score():
    ex = [("Các bạn muốn uống mấy bát canh trứng gà?", "你们想喝几碗鸡蛋汤？"), ("Bạn còn muốn cái khác không?", "你还要别的吗？")]
    assert example_copy_score("你们想喝几碗鸡蛋汤呢？", ex) > 60      # copied an example
    assert example_copy_score("我想买4斤苹果。", ex) < 20             # borrowed nothing
    assert example_copy_score("", ex) == 100.0 and example_copy_score("x", []) == 0.0


class _GuardHY:
    family = "hy-mt"

    def __init__(self, guided: str, plain: str):
        self.guided, self.plain = guided, plain
        self.calls: list[bool] = []

    def translate(self, text, src, tgt, glossary=None, num_hypotheses=1, examples=None):
        self.calls.append(bool(examples))
        return [self.guided if examples else self.plain]


def _guard_engine(tr, mode: str) -> PairEngines:
    eng = PairEngines.__new__(PairEngines)
    eng.cfg = {}
    eng.memory_cfg = {"k": 2, "min_sim": 0.0, "exact": False, "enabled": True, "guard": True, "guard_min_chrf": 20.0,
                      "guard_mode": mode, "guard_lazy_min": 20.0, "guard_copy_chrf": 60.0, "guard_copy_agree": 50.0}
    eng.memory = TranslationMemory([
        {"id": "a", "vi": "Các bạn muốn uống mấy bát canh trứng gà?", "zh": "你们想喝几碗鸡蛋汤？"},
        {"id": "b", "vi": "Bạn còn muốn cái khác không?", "zh": "你还要别的吗？"}])
    eng.glossary = type("G", (), {"match": staticmethod(lambda *a: [])})()
    eng._mt = lambda src, tgt, mode=None: ("hy-mt", tr)
    return eng


def test_lazy_guard_skips_the_second_decode_when_nothing_is_borrowed():
    tr = _GuardHY("我想买4斤苹果。", "我想要购买4斤苹果。")
    out = _guard_engine(tr, "lazy").translate("Tôi muốn mua 4 cân táo.", "vi", "zh")
    assert out["text"] == "我想买4斤苹果。" and tr.calls == [True]          # one decode
    assert out["example_guard"]["checked"] is False and not out["example_guard"]["hijacked"]
    # "always" (the previous behaviour) decodes twice for the same sentence
    tr2 = _GuardHY("我想买4斤苹果。", "我想要购买4斤苹果。")
    out2 = _guard_engine(tr2, "always").translate("Tôi muốn mua 4 cân táo.", "vi", "zh")
    assert out2["text"] == "我想买4斤苹果。" and tr2.calls == [True, False]


def test_lazy_guard_still_replaces_a_copied_example():
    tr = _GuardHY("你们想喝几碗鸡蛋汤呢？", "你想喝一点咖啡吗？")
    out = _guard_engine(tr, "lazy").translate("Bạn muốn uống chút café không?", "vi", "zh")
    assert out["text"] == "你想喝一点咖啡吗？" and tr.calls == [True, False]
    assert out["example_guard"]["hijacked"] and out["example_guard"]["checked"] and out["example_guard"]["copy"] > 60


def test_lazy_guard_asks_for_closer_agreement_from_a_near_copy():
    # chrF(guided, plain) is about 20: kept by the 20 threshold, replaced when the output is a
    # near copy of an example reference (threshold 50).
    guided, plain = "是的，他是我的医生。", "他是我父亲的朋友，他是一名医生。"
    eng = _guard_engine(_GuardHY(guided, plain), "lazy")
    eng.memory = TranslationMemory([{"id": "a", "vi": "Phải, ông ta là bác sỹ của tôi.", "zh": "对，他是我的医生。"}])
    out = eng.translate("Ông ta là bạn của bố tôi, ông ta là bác sỹ.", "vi", "zh")
    assert out["text"] == plain and out["example_guard"]["hijacked"]


def test_lazy_guard_checks_an_empty_guided_output():
    tr = _GuardHY("", "你好。")
    out = _guard_engine(tr, "lazy").translate("Xin chào các bạn.", "vi", "zh")
    assert out["text"] == "你好。" and tr.calls == [True, False]


def test_guard_mode_can_be_set_per_direction():
    mode = {"default": "always", "vi-zh": "lazy"}
    tr = _GuardHY("我想买4斤苹果。", "我想要购买4斤苹果。")
    eng = _guard_engine(tr, mode)
    assert eng._guard_mode("vi", "zh") == "lazy"
    assert eng._guard_mode("zh", "vi") == "always" and eng._guard_mode("vi", "ko") == "always"
    eng.translate("Tôi muốn mua 4 cân táo.", "vi", "zh")
    assert tr.calls == [True]                                   # vi->zh is lazy: one decode
    tr2 = _GuardHY("Tôi muốn mua 4 cân táo.", "Tôi muốn mua bốn cân táo.")
    _guard_engine(tr2, mode).translate("你们想喝几碗鸡蛋汤吗？", "zh", "vi")
    assert tr2.calls == [True, False]                           # zh->vi stays "always"
    # one plain string still sets every direction; an unknown value falls back to "always"
    assert _guard_engine(tr, "lazy")._guard_mode("zh", "vi") == "lazy"
    assert _guard_engine(tr, "sometimes")._guard_mode("vi", "zh") == "always"


def test_shipped_config_is_lazy_for_vi_zh_only():
    from src.pipeline.pairs import load_config

    eng = _guard_engine(_GuardHY("", ""), load_config()["memory"]["guard_mode"])
    assert eng._guard_mode("vi", "zh") == "lazy"
    assert [eng._guard_mode(s, t) for s, t in (("zh", "vi"), ("vi", "ko"), ("ko", "vi"))] == ["always"] * 3


# ------------------------------------------------------------------ session cache of repeats
class _CountingMT:
    family = "nllb"

    def __init__(self, spec):
        self.calls = 0

    def load(self):
        pass

    def translate(self, text, src, tgt, glossary=None, num_hypotheses=1, examples=None):
        self.calls += 1
        return [f"{tgt}:{text}:{self.calls}"]


_CACHE_CFG = {"pairs": ["vi-ko", "ko-vi"],
              "mt": {"default": "a", "repeat_cache": 2, "backends": {"a": {"family": "nllb", "path": "m/a"}}}}


def test_pair_engines_repeat_cache_serves_exact_repeats(monkeypatch, tmp_path):
    monkeypatch.setattr(mt_mod, "build_translator", lambda spec, root: _CountingMT(spec))
    eng = PairEngines(_CACHE_CFG, root=tmp_path)
    first = eng.translate("Cảm ơn.", "vi", "ko")
    again = eng.translate("  Cảm ơn. ", "vi", "ko")          # same sentence, spacing differs
    assert again["text"] == first["text"] == "ko:Cảm ơn.:1" and again["repeat"] is True and "repeat" not in first
    assert eng.translate("Cảm ơn.", "ko", "vi")["text"].endswith(":2")      # other direction: decoded
    again["n_best"].append("mutated")                                       # a copy, not the cached object
    assert eng.translate("Cảm ơn.", "vi", "ko")["n_best"] == ["ko:Cảm ơn.:1"]
    # leave-one-out evaluation never uses the cache
    assert eng.translate("Cảm ơn.", "vi", "ko", exclude_ids={"VK-1"})["text"].endswith(":3")
    # least recently used entry is dropped at the size limit (2)
    eng.translate("Vâng.", "vi", "ko")
    eng.translate("Chào.", "vi", "ko")
    assert len(eng._repeat) == 2


def test_pair_engines_repeat_cache_is_off_without_the_config_key(monkeypatch, tmp_path):
    monkeypatch.setattr(mt_mod, "build_translator", lambda spec, root: _CountingMT(spec))
    cfg = json.loads(json.dumps(_CACHE_CFG))
    del cfg["mt"]["repeat_cache"]
    eng = PairEngines(cfg, root=tmp_path)
    assert eng.translate("Cảm ơn.", "vi", "ko")["text"].endswith(":1")
    assert eng.translate("Cảm ơn.", "vi", "ko")["text"].endswith(":2")


class _Tok:
    eos_token = "</s>"
    src_lang = None

    def encode(self, text):
        return list(range(len(text.split()) + 2))

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def convert_tokens_to_ids(self, tokens):
        return tokens

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class _CT2:
    def __init__(self):
        self.calls = 0

    def translate_batch(self, batch, **kwargs):
        self.calls += 1
        return [SimpleNamespace(hypotheses=[["en_XX", "Hello", f"n{self.calls}", "</s>"]])]


def _ct2(repeat_cache):
    tr = CT2Translator("mbart_directional", {"vi_to_en": "unused"}, repeat_cache=repeat_cache)
    fake = _CT2()
    tr._translators = {"vi_to_en": fake}
    tr._tokenizers = {"vi_to_en": _Tok()}
    return tr, fake


def test_ct2_translator_repeat_cache_reuses_the_nbest_of_an_exact_repeat(monkeypatch):
    monkeypatch.setenv("MEDIVOICE_DRUG_TERMS", "0")
    tr, fake = _ct2(repeat_cache=2)
    a = tr.translate("Chào bác sĩ", "vi_to_en", beam_size=5, num_hypotheses=1)
    b = tr.translate("Chào bác sĩ", "vi_to_en", beam_size=5, num_hypotheses=1)
    assert [h.text for h in a] == [h.text for h in b] == ["Hello n1"] and fake.calls == 1 and tr.repeat_hits == 1
    assert a[0] is not b[0]                                  # fresh objects each time
    tr.translate("Chào bác sĩ", "vi_to_en", beam_size=2, num_hypotheses=1)   # other decoding settings: decoded
    tr.translate("Chào bác sĩ ạ", "vi_to_en", beam_size=5, num_hypotheses=1)  # other source: decoded
    assert fake.calls == 3 and len(tr._repeat) == 2


def test_ct2_translator_repeat_cache_can_be_switched_off(monkeypatch):
    tr, fake = _ct2(repeat_cache=0)
    tr.translate("Chào bác sĩ", "vi_to_en")
    tr.translate("Chào bác sĩ", "vi_to_en")
    assert fake.calls == 2
    monkeypatch.setenv("MEDIVOICE_MT_REPEAT_CACHE", "0")
    assert CT2Translator("mbart_directional", {"vi_to_en": "unused"})._repeat_max == 0
    monkeypatch.setenv("MEDIVOICE_MT_REPEAT_CACHE", "junk")
    assert CT2Translator("mbart_directional", {"vi_to_en": "unused"})._repeat_max == 64


class _BatchCT2:
    """Echoes each source's first token so results can be matched to inputs."""

    def __init__(self):
        self.batches: list[dict] = []

    def translate_batch(self, batch, **kwargs):
        self.batches.append({"n": len(batch), **kwargs})
        return [SimpleNamespace(hypotheses=[["en_XX", f"out{len(tokens)}", "</s>"], ["en_XX", "cut"]]) for tokens in batch]


def test_ct2_translate_many_decodes_the_clauses_of_an_utterance_in_one_batch(monkeypatch):
    monkeypatch.setenv("MEDIVOICE_DRUG_TERMS", "0")
    tr = CT2Translator("mbart_directional", {"vi_to_en": "unused"}, repeat_cache=8)
    fake = _BatchCT2()
    tr._translators = {"vi_to_en": fake}
    tr._tokenizers = {"vi_to_en": _Tok()}
    clauses = ["Chào bác sĩ.", "Tôi bị đau đầu từ hôm qua.", "Chào bác sĩ."]
    out = tr.translate_many(clauses, "vi_to_en", beam_size=5, num_hypotheses=5, max_decoding_lengths=[96, 120, 96])
    assert [[h.text for h in hyps] for hyps in out] == [["out5"], ["out9"], ["out5"]]   # truncated hypothesis dropped
    assert len(fake.batches) == 1 and fake.batches[0]["n"] == 2                          # duplicate clause decoded once
    assert fake.batches[0]["max_decoding_length"] == 120 and fake.batches[0]["target_prefix"] == [["en_XX"]] * 2
    # a later turn repeating one clause decodes only the new one
    tr.translate_many(["Chào bác sĩ.", "Cảm ơn."], "vi_to_en", beam_size=5, num_hypotheses=5, max_decoding_lengths=[96, 96])
    assert fake.batches[1]["n"] == 1
    # translate() is the single-clause case of the same path
    assert [h.text for h in tr.translate("Cảm ơn.", "vi_to_en", beam_size=5, num_hypotheses=5, max_decoding_length=96)] == ["out4"]
    assert len(fake.batches) == 2
    with pytest.raises(ValueError):
        tr.translate_many(["x"], "en_to_vi")
    # the switch back to clause-by-clause decoding
    monkeypatch.setenv("MEDIVOICE_MT_BATCH_CLAUSES", "0")
    single = CT2Translator("mbart_directional", {"vi_to_en": "unused"}, repeat_cache=0)
    one_by_one = _BatchCT2()
    single._translators = {"vi_to_en": one_by_one}
    single._tokenizers = {"vi_to_en": _Tok()}
    out = single.translate_many(clauses, "vi_to_en", beam_size=5, num_hypotheses=5, max_decoding_lengths=[96, 120, 96])
    assert [[h.text for h in hyps] for hyps in out] == [["out5"], ["out9"], ["out5"]]
    assert [b["n"] for b in one_by_one.batches] == [1, 1, 1]
    assert [b["max_decoding_length"] for b in one_by_one.batches] == [96, 120, 96]


# ------------------------------------------------------------------ load-time warm-up
class _FakeLlama:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def tokenize(self, data, add_bos=True, special=False):
        return [1, 2, 3]

    def create_completion(self, tokens, **kw):
        if self.fail:
            raise RuntimeError("boom")
        self.calls.append((list(tokens), kw))
        return {"choices": [{"text": ""}]}


def test_llm_warm_up_runs_one_token_and_never_fails_the_load():
    t = HYMTTranslator("m/x.gguf")
    assert t.warmup is False and t.n_threads_batch == t.n_threads      # opt-in, off by default
    assert HYMTTranslator("m/x.gguf", warmup=True).warmup is True
    t._llm = _FakeLlama()
    t._warm()
    assert t._llm.calls and t._llm.calls[0][1]["max_tokens"] == 1
    t._llm = _FakeLlama(fail=True)
    t._warm()                                                # logged, not raised
    assert HYMTTranslator("m/x.gguf", n_threads=4, n_threads_batch=6, warmup=False).n_threads_batch == 6


def test_prompt_threads_are_capped_at_the_logical_cores(monkeypatch):
    monkeypatch.setattr(mt_mod.os, "cpu_count", lambda: 8)
    assert HYMTTranslator("m/x.gguf", n_threads=4, n_threads_batch=12).n_threads_batch == 8
    assert HYMTTranslator("m/x.gguf", n_threads=4, n_threads_batch=6).n_threads_batch == 6
    assert HYMTTranslator("m/x.gguf", n_threads=4).n_threads_batch == 4          # default: as before
    monkeypatch.setattr(mt_mod.os, "cpu_count", lambda: None)
    assert HYMTTranslator("m/x.gguf", n_threads=4, n_threads_batch=12).n_threads_batch == 12


def test_shipped_config_gives_hy_mt_more_prompt_threads_only():
    from src.pipeline.pairs import load_config

    spec = load_config()["mt"]["backends"]["hy-mt"]
    assert spec["n_threads"] == 4 and spec["n_threads_batch"] == 12
