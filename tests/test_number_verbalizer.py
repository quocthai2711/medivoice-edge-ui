"""Numbers are served in words, matching the BTC reference style."""

from src.desktop.pipeline_client import sentence_case
from src.pipeline.number_verbalizer import en_int, verbalize_numbers, vi_int


def test_sentence_case_for_lowercase_asr():
    assert sentence_case("anh đang ở phòng nào? tôi kiểm tra nhé.") == "Anh đang ở phòng nào? Tôi kiểm tra nhé."
    assert sentence_case("Đã viết hoa rồi.") == "Đã viết hoa rồi."


def test_vietnamese_integers():
    assert vi_int(5) == "năm"
    assert vi_int(10) == "mười"
    assert vi_int(15) == "mười lăm"
    assert vi_int(21) == "hai mươi mốt"
    assert vi_int(24) == "hai mươi bốn"
    assert vi_int(105) == "một trăm lẻ năm"
    assert vi_int(734) == "bảy trăm ba mươi bốn"
    assert vi_int(1990) == "một nghìn chín trăm chín mươi"
    assert vi_int(2000) == "hai nghìn"
    assert vi_int(2005) == "hai nghìn không trăm lẻ năm"


def test_english_integers():
    assert en_int(10) == "ten"
    assert en_int(37) == "thirty seven"
    assert en_int(734) == "seven hundred thirty four"
    assert en_int(1900) == "one thousand nine hundred"


def test_sentences():
    assert verbalize_numbers("Khoảng 10 giờ tối qua, sau bữa tối.", "vi") == "Khoảng mười giờ tối qua, sau bữa tối."
    assert verbalize_numbers("Tôi 37 tuổi.", "vi") == "Tôi ba mươi bảy tuổi."
    assert verbalize_numbers("nhiệt độ 38,2 độ", "vi") == "nhiệt độ ba mươi tám phẩy hai độ"
    assert verbalize_numbers("lúc 8:00 sáng", "vi") == "lúc tám giờ sáng"
    assert verbalize_numbers("You'll need roughly $10.", "en") == "You'll need roughly ten dollars."
    assert verbalize_numbers("Mỗi viên 400 mg", "vi") == "Mỗi viên bốn trăm miligam"
    assert verbalize_numbers("zip 67297", "en") == "zip six seven two nine seven"
    assert verbalize_numbers("năm 1990 và 2000", "vi") == "năm một nghìn chín trăm chín mươi và hai nghìn"
    assert verbalize_numbers("no digits here", "en") == "no digits here"


def test_dose_units_after_numbers_are_spelled():
    from src.pipeline.number_verbalizer import spell_dose_units

    assert verbalize_numbers("Uống 500 mg ngày hai lần", "vi") == "Uống năm trăm miligam ngày hai lần"
    assert verbalize_numbers("pha với hai trăm ml nước, bốn gram", "vi") == "pha với hai trăm mililit nước, bốn gam"
    assert verbalize_numbers("Take 5 ml twice a day.", "en") == "Take five milliliters twice a day."
    assert spell_dose_units("one mg of morphine", "en") == "one milligram of morphine"
    assert spell_dose_units("eighty-one mg and twenty one mg", "en") == "eighty-one milligrams and twenty one milligrams"
    # Not after a number: untouched.
    assert spell_dose_units("the MG level and ml/h rate", "en") == "the MG level and ml/h rate"
    assert spell_dose_units("ghi mg vào sổ", "vi") == "ghi mg vào sổ"


def test_letter_digit_tokens_keep_their_digits():
    # Used to come out as "SpOtwo", "Bmười hai", "kg/mtwo".
    assert verbalize_numbers("SpO2 is 95 now", "en") == "SpO2 is ninety five now"
    assert verbalize_numbers("vitamin B12, T3 and T4", "en") == "vitamin B12, T3 and T4"
    assert verbalize_numbers("vitamin B12 và HbA1c", "vi") == "vitamin B12 và HbA1c"
    assert verbalize_numbers("BMI 27.4 kg/m2", "en") == "BMI twenty seven point four kg/m2"
    assert verbalize_numbers("You'll need roughly $10.", "en") == "You'll need roughly ten dollars."


def test_number_glued_to_its_unit_is_read_like_the_spaced_form():
    assert verbalize_numbers("Take 500mg now", "en") == verbalize_numbers("Take 500 mg now", "en")
    assert verbalize_numbers("Uống 500mg", "vi") == "Uống năm trăm miligam"
    assert verbalize_numbers("Tiêm 0,25mg", "vi") == "Tiêm không phẩy hai năm miligam"
    assert verbalize_numbers("5mmHg", "en") == "5mmHg"  # not a known glued unit: untouched


def test_ascending_ranges_are_read_as_ranges():
    assert verbalize_numbers("Take 1-2 tablets, 2-3 times a day.", "en") == "Take one to two tablets, two to three times a day."
    assert verbalize_numbers("Uống 1-2 viên, 2-3 lần mỗi ngày.", "vi") == "Uống một đến hai viên, hai đến ba lần mỗi ngày."
    assert verbalize_numbers("từ 7-9 giờ tối", "vi") == "từ bảy đến chín giờ tối"
    assert verbalize_numbers("aged 18–65", "en") == "aged eighteen to sixty five"
    # Not ranges: a score, a blood pressure, a date, a phone number, a code, arithmetic.
    for text, lang in (("tỉ số 3-2", "vi"), ("huyết áp 140-90", "vi"), ("ngày 5-12", "vi"), ("ngày 20-4-1980", "vi"),
                       ("090-123-4567", "en"), ("room 05-10", "en"), ("3 - 5 = -2", "en")):
        spoken = verbalize_numbers(text, lang)
        assert " to " not in spoken and " đến " not in spoken, spoken


def test_phone_numbers_in_groups_are_read_digit_by_digit():
    # Used to be "không chín một hai ba trăm bốn mươi lăm sáu trăm bảy mươi tám".
    assert verbalize_numbers("Gọi số 0912 345 678.", "vi") == "Gọi số không chín một hai ba bốn năm sáu bảy tám."
    assert verbalize_numbers("Call 0912 345 678.", "en") == "Call zero nine one two three four five six seven eight."
    assert verbalize_numbers("02-123-4567", "en") == "Zero two one two three four five six seven"
    # Not phone numbers: no leading 0 or +, or fewer than three groups.
    assert "ba trăm" in verbalize_numbers("Mã 912 345 678", "vi")
    assert verbalize_numbers("Phòng 05, giường 12", "vi") == "Phòng không năm, giường mười hai"


def test_vietnamese_clock_shorthand_and_blood_pressure_fraction():
    assert verbalize_numbers("lúc 14h30", "vi") == "lúc mười bốn giờ ba mươi phút"
    assert verbalize_numbers("lúc 7h sáng, 14h00 và 9h05", "vi") == "lúc bảy giờ sáng, mười bốn giờ và chín giờ năm phút"
    assert verbalize_numbers("mua 2 hộp", "vi") == "mua hai hộp"
    assert verbalize_numbers("Huyết áp 90/60.", "vi") == "Huyết áp chín mươi trên sáu mươi."
    assert verbalize_numbers("uống 1/2 viên", "vi") == "uống một phần hai viên"


def test_voice_text_reads_units_rates_and_symbols():
    from src.pipeline.number_verbalizer import voice_text

    served = verbalize_numbers("Huyết áp 140/90 mmHg, nhiệt độ 38,5°C, SpO2 95%.", "vi")
    assert served == "Huyết áp một trăm bốn mươi/chín mươi mmHg, nhiệt độ ba mươi tám phẩy năm°C, SpO2 chín mươi lăm%."
    assert voice_text(served, "vi") == (
        "Huyết áp một trăm bốn mươi trên chín mươi mi li mét thủy ngân, nhiệt độ ba mươi tám phẩy năm độ xê, "
        "SpO2 chín mươi lăm phần trăm."
    )
    assert voice_text("Anh uống paracetamol năm trăm miligam, pha với hai trăm mililit nước.", "vi") == (
        "Anh uống paracetamol năm trăm mi li gam, pha với hai trăm mi li lít nước."
    )
    assert voice_text("Truyền 10 mcg/kg/phút, mạch 72 lần/phút, nặng 70 kg, cao 1,65 m.", "vi") == (
        "Truyền mười mi cờ rô gam trên ki lô gam mỗi phút, mạch bảy mươi hai lần mỗi phút, "
        "nặng bảy mươi ki lô gam, cao một phẩy sáu năm mét."
    )
    assert voice_text("Blood pressure is one hundred forty/ninety mmHg, temperature 38.5°C, SpO2 95%.", "en") == (
        "Blood pressure is one hundred forty over ninety millimeters of mercury, "
        "temperature thirty eight point five degrees Celsius, SpO2 ninety five percent."
    )
    assert voice_text("Heart rate 72 bpm, weight 70 kg, BMI 27.4 kg/m2, give 1 mg and 10 IU.", "en") == (
        "Heart rate seventy two beats per minute, weight seventy kilograms, "
        "BMI twenty seven point four kilograms per square meter, give one milligram and ten international units."
    )
    assert voice_text("Take two tablets/day for three to five days.", "en") == "Take two tablets per day for three to five days."


def test_voice_text_abbreviations_titles_and_phone_numbers():
    from src.pipeline.number_verbalizer import voice_text

    assert voice_text("Give ten mcg/kg/min IV.", "en") == "Give ten micrograms per kilogram per minute I V."
    assert voice_text("Dr. Smith will see Mr. Lee at three p m. He has type II diabetes and stage IV COPD.", "en") == (
        "Doctor Smith will see Mister Lee at three PM. He has type two diabetes and stage four C O P D."
    )
    assert voice_text("Inject it at seven thirty a m", "en") == "Inject it at seven thirty AM"
    assert voice_text("Take 1/2 tablet twice a day.", "en") == "Take half a tablet twice a day."
    assert voice_text("Call 115 or 0912 345 678.", "en") == "Call one one five or zero nine one two, three four five, six seven eight."
    assert voice_text("Gọi số 0912 345 678 hoặc gọi 115.", "vi") == (
        "Gọi số không chín một hai, ba bốn năm, sáu bảy tám hoặc gọi một một năm."
    )
    assert voice_text("Chụp MRI và CT, tiêm 10 IU.", "vi", engine="piper") == "Chụp M R I và C T, tiêm mười đơn vị."
    assert voice_text("Chụp MRI và CT.", "vi", engine="vieneu") == "Chụp MRI và CT."  # VieNeu spells capitals itself


def test_voice_text_leaves_plain_sentences_and_other_readings_alone(monkeypatch):
    from src.pipeline.number_verbalizer import voice_text

    for text, lang in (("Bệnh nhân ổn định.", "vi"), ("The patient is stable, and/or resting.", "en"),
                       ("Pha thuốc với nước và/hoặc sữa.", "vi"), ("On twenty/four/two thousand twenty six.", "en"),
                       ("Take three/four tablet.", "en"), ("Mạng 5G, giá 4 M.", "vi"), ("每8小时吃2片", "zh"), ("", "vi")):
        expected = text if lang == "zh" or not any(c.isdigit() for c in text) else None
        if expected is not None:
            assert voice_text(text, lang) == expected
    assert voice_text("Mạng 5G.", "vi") == "Mạng 5G."
    monkeypatch.setenv("MEDIVOICE_VOICE_TEXT", "0")
    assert voice_text("Give 5 mg IV.", "en") == "Give 5 mg IV."


def test_korean_voice_text_reads_units_times_ranges_and_phone_numbers(monkeypatch):
    from src.pipeline.pairs.numbers import tts_text

    assert tts_text("매일 아침 아스피린 100mg을 드세요.", "ko") == "매일 아침 아스피린 백 밀리그램을 드세요."
    assert tts_text("혈압은 140/90 mmHg이고 체온은 38.5°C, 산소포화도는 95%입니다.", "ko") == (
        "혈압은 백사십 에 구십 밀리미터 수은주이고 체온은 삼십팔 점 오 도, 산소포화도는 구십오 퍼센트입니다."
    )
    assert tts_text("오전 8:30에 인슐린 0.5ml를 주사하세요. 14:00에 다시 오세요.", "ko") == (
        "오전 여덟 시 삼십 분에 인슐린 영 점 오 밀리리터를 주사하세요. 십사 시에 다시 오세요."
    )
    assert tts_text("하루에 2~3번, 1-2알씩 드세요.", "ko") == "하루에 두 번에서 세 번, 한 알에서 두 알씩 드세요."
    assert tts_text("010-1234-5678로 전화하세요.", "ko") == "공일공 일이삼사 오육칠팔로 전화하세요."
    assert tts_text("2026-11-28에 오세요.", "ko") == "이천이십육 년 십일 월 이십팔 일에 오세요."
    assert tts_text("Paracetamol 500mg을 드세요.", "ko") == "아세트아미노펜 오백 밀리그램을 드세요."  # lexicon name
    assert tts_text("체중 70kg, 5G 통신", "ko") == "체중 칠십 킬로그램, 오 G 통신"
    # The organizer-sample readings are unchanged.
    assert tts_text("이 약 드셔보세요. 8시간마다 2알씩 드세요.", "ko") == "이 약 드셔보세요. 여덟 시간마다 두 알씩 드세요."
    assert tts_text("15,000원이에요.", "ko") == "만 오천 원이에요."
    monkeypatch.setenv("MEDIVOICE_VOICE_TEXT", "0")
    assert "mg" in tts_text("아스피린 100mg을 드세요.", "ko")  # numbers only, as before


def test_chinese_voice_text_covers_what_the_voice_cannot_read(monkeypatch):
    from src.pipeline.pairs.numbers import tts_text

    assert tts_text("请每天早上服用阿司匹林100mg。", "zh") == "请每天早上服用阿司匹林100毫克。"
    assert tts_text("血压140/90 mmHg，体温38.5°C，血氧95%。", "zh") == "血压140、90毫米汞柱，体温38.5摄氏度，血氧百分之95。"
    assert tts_text("早上7:30注射胰岛素0.5ml，14:00再来。", "zh") == "早上7点30分注射胰岛素0.5毫升，14点再来。"
    assert tts_text("每天2-3次，每次1~2片。", "zh") == "每天2到3次，每次1到2片。"
    assert tts_text("2026-11-28来复诊。", "zh") == "2026年11月28日来复诊。"
    assert tts_text("请服用Paracetamol 500mg。", "zh") == "请服用对乙酰氨基酚 500毫克。"
    for unchanged in ("这种药每8小时吃2片，饭后服用。", "比分3-2，电话138-0013-8000。", "体重70公斤，5G网络。"):
        assert tts_text(unchanged, "zh") == unchanged
    monkeypatch.setenv("MEDIVOICE_VOICE_TEXT", "0")
    assert tts_text("阿司匹林100mg。", "zh") == "阿司匹林100mg。"
