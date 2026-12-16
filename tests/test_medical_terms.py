"""Drug lexicon, post-ASR drug-name correction, MT drug-name repair and the safety check."""

from __future__ import annotations

import json
import time

import pytest

from src.pipeline.ct2_translator import CT2Hypothesis, CT2Translator
from src.pipeline.medical_terms import (
    correct_asr_terms,
    drug_term_issues,
    fix_drug_terms,
    load_lexicon,
    phonetic_key,
    protect_drug_terms,
    rank_hypotheses,
)
from src.pipeline.medical_terms.lexicon import parse_lexicon
from src.pipeline.mt_engine import MedicalLexicon
from src.pipeline.safety_guard import validate_translation


def test_lexicon_is_language_extensible():
    lex = load_lexicon()
    assert len(lex.drugs) >= 60
    amox = lex.by_id("amoxicillin")
    assert amox.canonical("en") == "amoxicillin"
    assert amox.canonical("vi") == "amoxicilin"
    assert amox.canonical("zh") == "阿莫西林"
    assert amox.canonical("ko") == "아목시실린"
    assert lex.by_id("panadol").generic == "paracetamol"
    generics = [e for e in lex.drugs if e.kind == "generic"]
    assert all(e.forms("zh") and e.forms("ko") for e in generics)


def test_missing_lexicon_is_harmless(tmp_path):
    lex = load_lexicon(tmp_path / "missing.json")
    assert lex.is_empty
    text = "Uống a mốc xi xi lin ngày hai lần."
    assert correct_asr_terms(text, "vi", lexicon=lex) == (text, [])
    assert fix_drug_terms("Take amoxicilin.", "Uống amoxicilin.", "vi_to_en", lexicon=lex) == "Take amoxicilin."
    assert drug_term_issues("Uống amoxicilin.", "Take it.", "vi", "en", lexicon=lex) == []


def test_parse_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        parse_lexicon({"entries": [{"id": "x", "en": ["x"]}, {"id": "x", "en": ["y"]}]})


@pytest.mark.parametrize(
    "spoken, written",
    [
        ("a mốc xi xi lin", "amoxicillin"),
        ("ô mê pra dôn", "omeprazole"),
        ("xan bu ta môn", "salbutamol"),
        ("clô pi đô grên", "clopidogrel"),
        ("pa ra xê ta môn", "paracetamol"),
    ],
)
def test_vietnamese_pronunciation_and_inn_share_a_key(spoken, written):
    assert phonetic_key(spoken) == phonetic_key(written)


@pytest.mark.parametrize(
    "text, lang, expected",
    [
        ("Anh uống a mốc xi xi lin năm trăm miligam.", "vi", "Anh uống amoxicilin năm trăm miligam."),
        ("Uống mét phọc min sau ăn.", "vi", "Uống metformin sau ăn."),
        ("Ô mê pra dôn uống lúc đói.", "vi", "Omeprazol uống lúc đói."),
        ("Bác uống am lô đi pin mỗi sáng.", "vi", "Bác uống amlodipin mỗi sáng."),
        ("Uống amoxicilline ngày hai lần.", "vi", "Uống amoxicilin ngày hai lần."),
        ("take amlo dipine five milligrams", "en", "take amlodipine five milligrams"),
        # Drug slot (after "uống"/"dùng"): a looser match of Vietnamese syllables.
        ("Uống phô rô sờ mít bốn mươi miligam vào buổi sáng.", "vi", "Uống furosemid bốn mươi miligam vào buổi sáng."),
        ("Trẻ em dưới mười sáu tuổi không được dùng áp pí rinh.", "vi", "Trẻ em dưới mười sáu tuổi không được dùng aspirin."),
        ("Take Clopadogel 75 milligrams once a day.", "en", "Take Clopidogrel 75 milligrams once a day."),
        ("Are you taking any other medicines besides Amadipine?", "en", "Are you taking any other medicines besides Amlodipine?"),
    ],
)
def test_correct_asr_terms_fixes_misheard_drug_names(text, lang, expected):
    out, corrections = correct_asr_terms(text, lang)
    assert out == expected
    assert corrections and {"start", "end", "original", "replacement", "term_id"} <= set(corrections[0])


@pytest.mark.parametrize(
    "text, lang",
    [
        ("Anh uống amoxicilin năm trăm miligam.", "vi"),
        ("Bác sĩ kê paracetamol và Panadol.", "vi"),
        ("Tôi muốn thuê xe đạp khoảng hai tiếng.", "vi"),
        ("Bao lâu thì có đồ uống?", "vi"),
        ("Anh cần thêm dây không?", "vi"),
        ("Uống nước ấm và nghỉ ngơi nhiều.", "vi"),
        ("take amlodipine five milligrams every morning", "en"),
        ("play only all music released between the year one thousand nine hundred", "en"),
        ("did i remember to set a reminder alarm for my next doctor's appointment", "en"),
        ("give me the remote control please", "en"),
        # Real drugs that are not in the lexicon, and ordinary words, stay as they are.
        ("Uống prednisone năm miligam mỗi sáng.", "vi"),
        ("Không uống caffeine khi đang dùng thuốc.", "vi"),
        ("Uống liều duy nhất trước khi ngủ.", "vi"),
        ("Thận lọc các thành phần của thuốc.", "vi"),
        ("Tỷ lệ non tháng dùng thuốc cao.", "vi"),
        ("take cephalexin five hundred milligrams", "en"),
        ("he was performing the dose calculation", "en"),
    ],
)
def test_correct_asr_terms_leaves_correct_sentences_alone(text, lang):
    assert correct_asr_terms(text, lang) == (text, [])


def test_correct_asr_terms_is_fast():
    text = "Bác sĩ kê a mốc xi xi lin năm trăm miligam, ngày uống hai lần, uống trong bảy ngày, nếu không đỡ thì quay lại khám."
    correct_asr_terms(text, "vi")
    timings = []
    for _ in range(20):
        start = time.perf_counter()
        correct_asr_terms(text, "vi")
        timings.append(time.perf_counter() - start)
    assert sorted(timings)[10] < 0.005


def test_protect_drug_terms_writes_inn_for_vi_to_en_only():
    text, mapping = protect_drug_terms("Omeprazol uống lúc đói, amoxicilin và Panadol.", "vi_to_en")
    assert text == "Omeprazole uống lúc đói, amoxicillin và Panadol."
    assert mapping == {"amoxicilin": "amoxicillin", "Omeprazol": "Omeprazole"}
    assert protect_drug_terms("take amoxicillin", "en_to_vi") == ("take amoxicillin", {})


def test_fix_drug_terms_replaces_leaked_vietnamese_spelling():
    out = fix_drug_terms("Do not drive after taking cetirizin.", "Không lái xe sau khi uống cetirizin.", "vi_to_en")
    assert out == "Do not drive after taking cetirizine."
    out = fix_drug_terms("Omeprazol is taken before breakfast.", "Omeprazol uống trước ăn sáng.", "vi_to_en")
    assert out == "Omeprazole is taken before breakfast."


def test_fix_drug_terms_repairs_near_miss_and_keeps_other_drugs():
    out = fix_drug_terms(
        "Take aspirin and atorvastin after dinner.",
        "Uống atorvastatin và aspirin sau bữa tối.",
        "vi_to_en",
    )
    assert out == "Take aspirin and atorvastatin after dinner."


def test_fix_drug_terms_never_overwrites_a_word_copied_from_the_source():
    # amoxicilin was dropped; ampicillin (also in the source, not in the lexicon) stays.
    out = fix_drug_terms("Take ampicillin and rest.", "Uống amoxicilin và ampicillin rồi nghỉ.", "vi_to_en")
    assert out == "Take ampicillin and rest."
    assert drug_term_issues("Uống amoxicilin và ampicillin rồi nghỉ.", out, "vi", "en") == [
        "drug_name_missing:amoxicillin"
    ]


def test_fix_drug_terms_accepts_inn_in_vietnamese_output():
    out = fix_drug_terms("uống amoxicillin ngày hai lần", "take amoxicillin twice a day", "en_to_vi")
    assert out == "uống amoxicillin ngày hai lần"


def test_drug_term_issues_flags_drop_and_swap():
    assert drug_term_issues("Uống amlodipin mỗi sáng.", "Take amlodipine every morning.", "vi", "en") == []
    assert drug_term_issues("Uống amlodipin mỗi sáng.", "Take it every morning.", "vi", "en") == [
        "drug_name_missing:amlodipine"
    ]
    issues = drug_term_issues("Uống amlodipin mỗi sáng.", "Take losartan every morning.", "vi", "en")
    assert "drug_name_missing:amlodipine" in issues and "drug_name_unexpected:losartan" in issues
    # Brand and generic of the same drug are not a swap.
    assert drug_term_issues("Uống Panadol khi sốt.", "Take Panadol (paracetamol) for fever.", "vi", "en") == []


def test_safety_gate_reports_dropped_drug_name():
    check = validate_translation("Uống clopidogrel mỗi ngày.", "Take it every day.", "vi", "en")
    assert not check.safe
    assert "drug_name_missing:clopidogrel" in check.issues


def test_drug_terms_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("MEDIVOICE_DRUG_TERMS", "0")
    check = validate_translation("Uống clopidogrel mỗi ngày.", "Take it every day.", "vi", "en")
    assert not any(issue.startswith("drug_name") for issue in check.issues)
    assert CT2Translator._model_source("Uống amoxicilin.", "vi_to_en") == "Uống amoxicilin."


def test_rank_hypotheses_prefers_candidate_that_keeps_the_drug():
    hyps = ["Take it twice a day.", "Take metformin twice a day.", "Take metformin two times."]
    assert rank_hypotheses(hyps, "Uống metformin ngày hai lần.", "vi_to_en")[0] == 1
    # Top-1 already complete: model order is kept.
    hyps = ["Take metformin twice a day.", "Take it twice a day."]
    assert rank_hypotheses(hyps, "Uống metformin ngày hai lần.", "vi_to_en") == [0, 1]
    # No drug or dosage phrase in the source: never reorder.
    assert rank_hypotheses(["a", "b"], "Xin chào.", "vi_to_en") == [0, 1]


def test_ct2_hypotheses_are_repaired_and_reranked():
    hyps = [CT2Hypothesis("Take it after meals.", 9), CT2Hypothesis("Take cefixim after meals.", 10)]
    out = CT2Translator._finish_hypotheses(hyps, "Uống cefixim sau ăn.", "vi_to_en")
    assert out[0].text == "Take cefixime after meals."
    assert CT2Translator._model_source("Uống cefixim sau ăn.", "vi_to_en") == "Uống cefixime sau ăn."


def test_mt_post_process_repairs_drug_names():
    lexicon = MedicalLexicon()
    out = lexicon.post_process("Take doxycyclin with water.", "vi_to_en", "Uống doxycyclin với nước.")
    assert out == "Take doxycycline with water."


def test_hotword_files_list_canonical_spellings():
    from src.pipeline.medical_terms.hotwords import hotwords

    vi, en = hotwords("vi"), hotwords("en")
    assert "amoxicilin" in vi and "Panadol" in vi
    assert "amoxicillin" in en and "omeprazole" in en


def test_challenge_set_is_well_formed():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data" / "challenge" / "drugs"
    lex = load_lexicon()
    vi_rows = [json.loads(l) for l in (root / "vi_to_en_drugs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    en_rows = [json.loads(l) for l in (root / "en_to_vi_drugs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(vi_rows) >= 150 and len(en_rows) >= 75
    assert len({r["id"] for r in vi_rows + en_rows}) == len(vi_rows) + len(en_rows)
    with_drug = sum(bool(lex.find(r["vi"], "vi", langs=["vi", "en"])) for r in vi_rows)
    assert with_drug >= 120
    # BTC references never contain digits.
    assert not any(ch.isdigit() for r in vi_rows for ch in r["en_ref"])
    assert not any(ch.isdigit() for r in en_rows for ch in r["vi_ref"] + r["en"])


def test_safety_gate_reads_spelled_out_vietnamese_units():
    check = validate_translation(
        "take paracetamol five hundred milligrams", "uống paracetamol năm trăm miligam", "en", "vi"
    )
    assert check.safe, check.issues
    check = validate_translation(
        "pha với hai trăm mililit nước", "mix with two hundred milliliters of water", "vi", "en"
    )
    assert check.safe, check.issues
    check = validate_translation(
        "take paracetamol five hundred milligrams", "uống paracetamol năm mươi miligam", "en", "vi"
    )
    assert not check.safe
