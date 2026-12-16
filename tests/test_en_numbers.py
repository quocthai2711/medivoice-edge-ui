"""English number handling on the EN->VI path (28/11/2026 error analysis, organizers' observe
data: 6 of 21 EN->VI number items lost; see docs/submission/NUMBERS_RESULTS_2026-11.md)."""

from src.pipeline.number_verbalizer import en_number_words_to_digits, verbalize_numbers
from src.pipeline.safety_guard import _number_word_spans


def values(text: str) -> list[str]:
    return [v for v, _, _ in _number_word_spans(text, "en")]


def test_run_of_number_words_splits_into_separate_numbers():
    # was 993000: "and" joined two numbers
    assert values("between one thousand nine hundred and ninety and two thousand") == ["1990", "2000"]
    assert values("two three") == ["2", "3"]
    assert values("a hundred and twenty") == ["120"]
    assert values("twenty one days") == ["21"]
    assert values("three hundred thousand") == ["300000"]
    assert values("two million three hundred thousand") == ["2300000"]


def test_spoken_years():
    assert values("born in nineteen eighty") == ["1980"]  # was 99
    assert values("twenty twenty four") == ["2024"]
    assert values("nineteen eighty five") == ["1985"]
    # not a year: other heads stay separate numbers (ranges, times)
    assert values("fifteen twenty minutes") == ["15", "20"]
    assert values("at eight thirty") == ["8", "30"]


def test_en_itn_before_mt():
    f = en_number_words_to_digits
    assert f("between the years one thousand nine hundred and ninety and two thousand.") == \
        "between the years 1990 and 2000."
    assert f("my date of birth is the 20th of the fourth, nineteen eighty.") == \
        "my date of birth is the 20th of the fourth, 1980."
    assert f("I only have nine hundred in cash") == "I only have 900 in cash"
    assert f("give zero point five milligrams") == "give 0.5 milligrams"
    assert f("a hundred and twenty") == "120"
    # 5+ digits keep a thousands separator (a bare run is read digit by digit, like a code)
    assert f("three hundred thousand dollars") == "300,000 dollars"
    # single words stay words: "one" is often a pronoun, "twenty" is safe either way
    assert f("one of them is a big one") == "one of them is a big one"
    assert f("I am twenty") == "I am twenty"
    assert f("take one tablet two times a day") == "take one tablet two times a day"


def test_en_itn_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("MEDIVOICE_EN_ITN", "0")
    assert en_number_words_to_digits("nine hundred") == "nine hundred"


def test_vietnamese_clock_times_with_space_after_colon():
    # VinAI writes "5: 30"; was read "năm: ba mươi"
    assert verbalize_numbers("lúc 5: 30 sáng", "vi") == "lúc năm giờ ba mươi phút sáng"
    assert verbalize_numbers("lúc 8:30", "vi") == "lúc tám giờ ba mươi phút"


def test_vietnamese_dates_and_fractions():
    assert verbalize_numbers("Ngày sinh của tôi là 20/4/1980.", "vi") == \
        "Ngày sinh của tôi là ngày hai mươi tháng tư năm một nghìn chín trăm tám mươi."
    assert verbalize_numbers("ngày 20/4", "vi") == "ngày hai mươi tháng tư"
    # without a year and without "ngày" it is a fraction (half a tablet), not a date
    assert verbalize_numbers("uống 1/2 viên", "vi") == "uống một phần hai viên"


def test_sentence_starting_with_a_number_is_capitalised():
    assert verbalize_numbers("734 Đường chính, Oregon.", "vi") == "Bảy trăm ba mươi bốn Đường chính, Oregon."
    assert verbalize_numbers("Uống 2 viên. 3 lần mỗi ngày.", "vi") == "Uống hai viên. Ba lần mỗi ngày."


def test_gate_compares_spoken_numbers():
    from src.pipeline.safety_guard import validate_translation

    def codes(src, tgt):
        return sorted({i.partition(":")[0] for i in validate_translation(src, tgt, "en", "vi").issues})

    # number errors the digit-only check missed on the observe data (v2.0.0 output)
    assert "spoken_number_mismatch" in codes("I only have nine hundred in cash.", "Tôi chỉ có chín nghìn tiền mặt.")
    assert "spoken_number_mismatch" in codes("born in nineteen eighty", "sinh năm một nghìn tám trăm tám mươi")
    # correct spelled-out translations pass
    assert codes("I only have nine hundred in cash.", "Tôi chỉ có chín trăm tiền mặt.") == []
    assert codes("born in nineteen eighty", "sinh năm một nghìn chín trăm tám mươi") == []
    assert codes("take one tablet", "uống một viên") == []
    # "phần trăm" is percent, not 100
    from src.pipeline.safety_guard import validate_translation as v
    assert not v("Mẫu này giảm hai mươi phần trăm.", "This sample is down twenty percent.", "vi", "en").issues
