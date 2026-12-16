"""Bilingual visit summary (src/clinical/visit_summary.py) and its QR codes
(src/clinical/summary_qr.py), on realistic VI<->EN, VI<->ZH and VI<->KO sentences."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.clinical.summary_qr import MAX_BYTES, compose, make_qr, matrix
from src.clinical.visit_summary import build_summary, parse_dose, parse_followup, parse_vitals


def T(rid: int, sl: str, tl: str, src: str, tgt: str, kind: str = "ok", **extra) -> dict:
    return {
        "request_id": rid,
        "time": f"09:{rid:02d}:00",
        "source_lang": sl,
        "target_lang": tl,
        "source_text": src,
        "translated_text": tgt,
        "kind": kind,
        **extra,
    }


def items_of(summary: dict, section: str) -> list[dict]:
    return next(s for s in summary["sections"] if s["id"] == section)["items"]


VI_EN = [
    T(1, "en", "vi", "I have had a headache since yesterday morning.", "Tôi bị đau đầu từ sáng hôm qua."),
    T(2, "vi", "en",
      "Anh uống amoxicilin năm trăm mi li gam, ngày ba lần sau ăn, trong bảy ngày, không được tự ngừng thuốc.",
      "Take amoxicillin five hundred milligrams three times a day after meals for seven days, do not stop the medicine on your own."),
    T(3, "vi", "en", "Uống một viên paracetamol sau khi ăn, không quá bốn viên một ngày.",
      "Take one paracetamol tablet after meals, no more than four tablets a day."),
    T(4, "vi", "en", "Huyết áp của chị là một trăm năm mươi trên chín mươi lăm, mạch tám mươi hai.",
      "Your blood pressure is 150 over 95, pulse 82."),
    T(5, "vi", "en", "Không uống rượu khi đang dùng thuốc.", "Do not drink alcohol while taking the medicine."),
    T(6, "vi", "en", "Thứ Năm tuần sau tám giờ sáng quay lại tái khám.", "Come back for a follow-up next Thursday at 8 am."),
    T(7, "vi", "en", "Nếu đau ngực hoặc khó thở thì quay lại ngay.",
      "If you have chest pain or trouble breathing, come back immediately."),
    T(8, "en", "vi", "I am allergic to amoxicillin.", "Tôi bị dị ứng với amoxicilin."),
    T(9, "vi", "en", "Tiêm hai mươi đơn vị insulin trước bữa tối.", "", "blocked"),
    T(10, "vi", "en", "Chị có đang dùng aspirin không?", "Are you taking aspirin?"),
    T(11, "en", "vi", "I take five hundred milligrams of metformin twice a day.",
      "Tôi uống năm trăm miligam metformin hai lần một ngày.", "advisory", reasons=["Sai lệch chữ số"]),
    T(12, "vi", "en", "Đừng uống ibuprofen.", "Do not take ibuprofen."),
    T(13, "en", "vi", "My temperature was thirty-eight point five degrees.", "Nhiệt độ của tôi là ba mươi tám phẩy năm độ."),
    T(14, "vi", "en", "Chào chị, hôm nay chị thấy trong người thế nào?", "Hello, how are you feeling today?"),
]


@pytest.fixture(scope="module")
def vi_en() -> dict:
    return build_summary(VI_EN, pair="vi-en")


def test_medicines_with_dose_frequency_timing_route_duration(vi_en: dict) -> None:
    drugs = {it["drug"]["id"]: it for it in items_of(vi_en, "drugs")}
    amox = drugs["amoxicillin"]
    assert amox["turn"] == 2
    assert amox["summary"]["vi"] == "Amoxicilin · 500 mg · ngày 3 lần · sau ăn · đường uống · trong 7 ngày"
    assert amox["summary"]["en"] == "Amoxicillin · 500 mg · 3 times a day · after meals · by mouth · for 7 days"
    # Both languages of the pair: the sentence as spoken and its translation.
    assert amox["text"]["vi"].startswith("Anh uống amoxicilin") and amox["text"]["en"].startswith("Take amoxicillin")
    para = drugs["paracetamol"]
    keys = {row["key"]: row["values"] for row in para["fields"]}
    assert keys["dose"] == {"vi": "1 viên", "en": "1 tablet"}
    assert keys["max"] == {"vi": "tối đa 4 viên/ngày", "en": "max 4 tablets a day"}
    assert keys["timing"]["en"] == "after meals"
    # Advisory turn: kept, marked, and the translation does not fill gaps.
    met = drugs["metformin"]
    assert met["kind"] == "advisory" and met["check"]
    assert met["summary"]["en"] == "Metformin · 500 mg · twice a day"


def test_negation_allergy_and_do_not_stop_are_never_turned_into_doses(vi_en: dict) -> None:
    advice = items_of(vi_en, "advice")
    by_turn = {it["turn"]: it for it in advice}
    assert by_turn[8]["tag"] == "Dị ứng" and by_turn[8]["summary"]["en"] == "Allergy: Amoxicillin"
    assert by_turn[12]["tag"] == "Không dùng" and by_turn[12]["summary"]["vi"] == "Không dùng: Ibuprofen"
    assert by_turn[5]["tag"] == "Cảnh báo"  # "Không uống rượu"
    assert by_turn[7]["tag"] == "Cảnh báo"  # return-if condition
    # Warnings come before plain advice.
    assert advice[0].get("level") == "warning"
    # Allergy / do-not-use medicines are not listed as medicines to take.
    assert {it["drug"]["id"] for it in items_of(vi_en, "drugs")} == {"amoxicillin", "paracetamol", "metformin"}


def test_vitals_follow_up_symptoms(vi_en: dict) -> None:
    vitals = {it["vital"]["kind"]: it for it in items_of(vi_en, "vitals")}
    assert vitals["bp"]["summary"] == {"vi": "Huyết áp 150/95 mmHg", "en": "Blood pressure 150/95 mmHg"}
    assert vitals["pulse"]["summary"]["en"] == "Pulse 82 beats/min"
    assert vitals["temp"]["summary"] == {"en": "Temperature 38.5 °C", "vi": "Nhiệt độ 38,5 °C"}
    fu = items_of(vi_en, "followup")
    assert [it["turn"] for it in fu] == [6]
    assert fu[0]["summary"] == {"vi": "Thứ Năm tuần sau · 8:00 sáng", "en": "Next Thursday · 8:00 AM"}
    symptoms = items_of(vi_en, "symptoms")
    assert [it["turn"] for it in symptoms] == [1]


def test_blocked_turns_and_questions_are_excluded(vi_en: dict) -> None:
    assert [e["turn"] for e in vi_en["excluded"]] == [9]
    every = [it for s in vi_en["sections"] for it in s["items"]]
    assert 9 not in {it["turn"] for it in every}  # insulin dose of a blocked turn
    assert 10 not in {it["turn"] for it in every}  # a question is not a fact
    assert 14 not in {it["turn"] for it in every}  # small talk
    assert all(it["include"] for it in every)
    assert vi_en["notice"]["vi"] == "Bản dịch máy — cần nhân viên y tế xác nhận"
    assert vi_en["time_from"] == "09:01" and vi_en["time_to"] == "09:14"


def test_vi_zh_pair() -> None:
    s = build_summary([
        T(1, "zh", "vi", "我头痛，还有点发烧。", "Tôi bị đau đầu và hơi sốt."),
        T(2, "vi", "zh", "Uống paracetamol 500 mg, ngày 3 lần sau ăn.", "对乙酰氨基酚500毫克，每天3次，饭后服用。"),
        T(3, "vi", "zh", "Không uống rượu.", "不要喝酒。"),
        T(4, "vi", "zh", "Huyết áp 140/90.", "血压140/90。"),
        T(5, "vi", "zh", "Sau 7 ngày quay lại tái khám.", "7天后回来复诊。"),
        T(6, "zh", "vi", "我对阿莫西林过敏。", "Tôi dị ứng với amoxicilin."),
        T(7, "zh", "vi", "每天吃两片，饭前吃。", "Mỗi ngày uống hai viên, trước bữa ăn."),
    ], pair="vi-zh")
    drug = items_of(s, "drugs")[0]
    assert drug["summary"]["zh"] == "对乙酰氨基酚 · 500 mg · 每天3次 · 饭后 · 口服"
    assert drug["notes"] == []
    assert items_of(s, "vitals")[0]["summary"]["zh"] == "血压 140/90 mmHg"
    assert items_of(s, "followup")[0]["summary"] == {"vi": "Sau 7 ngày", "zh": "7天后"}
    allergy = [it for it in items_of(s, "advice") if it["tag"] == "Dị ứng"][0]
    assert allergy["summary"]["zh"] == "过敏: 阿莫西林"
    assert [it["turn"] for it in items_of(s, "symptoms")] == [1]


def test_vi_ko_pair() -> None:
    s = build_summary([
        T(1, "ko", "vi", "어제부터 배가 아파요.", "Tôi bị đau bụng từ hôm qua."),
        T(2, "vi", "ko", "Uống amoxicilin 500 mg, ngày 2 lần sau ăn, trong 5 ngày.",
          "아목시실린 500mg을 하루 2회 식후에 5일간 복용하세요."),
        T(3, "vi", "ko", "Không hút thuốc lá.", "담배를 피우지 마세요."),
        T(4, "vi", "ko", "Thứ Hai tuần sau quay lại tái khám lúc 9 giờ sáng.", "다음 주 월요일 오전 9시에 재진 오세요."),
        T(5, "ko", "vi", "체온이 38.5도예요.", "Nhiệt độ của tôi là 38,5 độ."),
    ], pair="vi-ko")
    drug = items_of(s, "drugs")[0]
    assert drug["summary"]["ko"] == "아목시실린 · 500 mg · 하루 2회 · 식후 · 경구 · 5일간"
    assert drug["summary"]["vi"] == "Amoxicilin · 500 mg · ngày 2 lần · sau ăn · đường uống · trong 5 ngày"
    assert items_of(s, "followup")[0]["summary"] == {"vi": "Thứ Hai tuần sau · 9:00 sáng", "ko": "다음 주 월요일 · 오전 9:00"}
    assert items_of(s, "vitals")[0]["summary"]["ko"] == "체온 38.5 °C"
    assert items_of(s, "advice")[0]["tag"] == "Cảnh báo"


def test_conservative_field_rules() -> None:
    # Disagreeing dose between the sentence and its translation: the field is dropped.
    s = build_summary([T(1, "vi", "en", "Uống paracetamol 500 mg ngày 2 lần.", "Take paracetamol 250 mg twice a day.")])
    drug = items_of(s, "drugs")[0]
    assert "strength" not in {r["key"] for r in drug["fields"]}
    assert any("hàm lượng" in n for n in drug["notes"])
    assert drug["summary"]["en"] == "Paracetamol · twice a day · by mouth"
    # Two medicines in one sentence: doses only bound clause by clause.
    s = build_summary([T(1, "vi", "en", "Uống paracetamol 500 mg khi sốt và omeprazol 20 mg trước ăn sáng.",
                         "Take paracetamol 500 mg when you have a fever and omeprazole 20 mg before breakfast.")])
    drugs = {it["drug"]["id"]: it for it in items_of(s, "drugs")}
    assert drugs["paracetamol"]["summary"]["vi"].startswith("Paracetamol · 500 mg")
    assert drugs["omeprazole"]["summary"]["en"] == "Omeprazole · 20 mg · before meals"
    # Declarative negation is a note, "stop taking" is its own tag, "do not stop" stays a sentence.
    s = build_summary([
        T(1, "vi", "en", "Tôi chưa uống paracetamol.", "I haven't taken paracetamol."),
        T(2, "vi", "en", "Ngừng uống aspirin từ hôm nay.", "Stop taking aspirin from today."),
        T(3, "vi", "en", "Không được tự ý ngừng amoxicilin.", "Do not stop amoxicillin on your own."),
    ])
    tags = {it["turn"]: it["tag"] for it in items_of(s, "advice")}
    assert tags == {1: "Lưu ý", 2: "Ngừng dùng", 3: "Cảnh báo"}
    assert items_of(s, "drugs") == []


def test_parsers_on_spoken_numbers() -> None:
    f = parse_dose("Uống hai viên mỗi sáu giờ khi cần, không quá tám viên một ngày", "vi")
    assert f.dose == (2.0, "tablet") and f.freq == ("every_hours", 6) and f.max == (8.0, "tablet", True)
    assert "as_needed" in f.timing
    f = parse_dose("Take 2 puffs twice a day for 5 days", "en")
    assert f.dose == (2.0, "puff") and f.freq == ("per_day", 2) and f.duration == (5, "day")
    f = parse_dose("2 lần trong 1 ngày", "vi")
    assert f.freq == ("per_day", 2) and f.duration is None
    assert parse_vitals("Đường huyết lúc đói 7,8 mmol/L", "vi") == {"glucose": (7.8, "mmol/L")}
    assert parse_vitals("血压一百四十/九十，脉搏八十", "zh") == {"bp": (140, 90), "pulse": 80}
    assert parse_vitals("혈압 130/80, 맥박 76", "ko") == {"bp": (130, 80), "pulse": 76}
    assert parse_vitals("Tiêm tĩnh mạch 100 ml", "vi") == {}  # "tĩnh mạch" is not the pulse
    assert parse_followup("Ngày 20/11 quay lại tái khám", "vi") == {"date": (20, 11)}
    assert parse_followup("下周三上午九点复诊", "zh") == {"weekday": 2, "next_week": True, "time": (9, 0, True)}
    assert parse_followup("Come back in two weeks", "en") == {"relative": (2, "week")}


# ------------------------------------------------------------------------------ QR
def _decode(text: str) -> str:
    """Render the generated QR (quiet zone 4) and decode it with OpenCV.

    OpenCV's finder-pattern detection on a perfect synthetic image is pickier than a phone
    camera app (ZXing / ML Kit / iOS), so a few renderings are tried: 3-8 px per module,
    sharp and slightly blurred, ArUco-based and classic detector. Any decoding must equal the
    text byte for byte."""
    m = np.array(matrix(make_qr(text)), dtype=np.uint8)
    base = np.pad((1 - m) * 255, 4, constant_values=255).astype(np.uint8)
    for scale in (6, 4, 8, 5, 3):
        img = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        for variant in (cv2.GaussianBlur(img, (3, 3), 0), img):
            for det in (cv2.QRCodeDetectorAruco(), cv2.QRCodeDetector()):
                found = det.detectAndDecode(variant)[0]
                if found:
                    return found
    return ""


def test_qr_carries_the_summary_as_utf8_text_and_decodes(vi_en: dict) -> None:
    items = [it for s in vi_en["sections"] for it in s["items"]]
    meta = {"date": vi_en["date"], "time_from": vi_en["time_from"], "time_to": vi_en["time_to"],
            "langs": vi_en["langs"], "patient": "Nguyễn Thị Hồng"}
    res = compose(items, meta)
    assert 1 <= len(res["parts"]) <= 3
    for part in res["parts"]:
        assert part["bytes"] <= MAX_BYTES < 1000
        assert part["version"] <= 21
        assert part["text"].startswith(f"MediVoice Edge {part['index']}/{part['total']}")
        assert part["svg"].startswith("<svg") and "<script" not in part["svg"]
        decoded = _decode(part["text"])
        assert decoded == part["text"]  # Vietnamese diacritics survive byte for byte
    joined = "\n".join(p["text"] for p in res["parts"])
    assert "Amoxicilin · 500 mg · ngày 3 lần · sau ăn" in joined
    assert "Bản dịch máy, cần NVYT xác nhận" in joined
    assert "BN/Pt: Nguyễn Thị Hồng" in joined
    # Medicines come first.
    assert res["parts"][0]["text"].split("\n")[3].startswith("THUỐC / MEDICINES")
    assert "insulin" not in joined.lower()  # blocked turn never reaches the QR


def test_qr_respects_unticked_items_and_reports_what_was_left_out(vi_en: dict) -> None:
    items = [dict(it) for s in vi_en["sections"] for it in s["items"]]
    for it in items:
        if it["section"] == "symptoms":
            it["include"] = False
    meta = {"date": "13/11/2026", "langs": ["vi", "en"]}
    res = compose(items, meta)
    assert "đau đầu" not in "\n".join(p["text"] for p in res["parts"])
    # Too much for one code: the lowest-priority items are dropped and named.
    many = [{"section": "symptoms", "text": {"vi": "Tôi bị ho và đau họng kéo dài " * 3, "en": "I have a cough " * 4}}] * 40
    drug = {"section": "drugs", "summary": {"vi": "Paracetamol · 500 mg", "en": "Paracetamol · 500 mg"}}
    res = compose([drug] + many, meta, max_parts=2)
    assert len(res["parts"]) == 2
    assert res["omitted"]["symptoms"] > 0 and "triệu chứng" in res["omitted_note"]
    assert "Paracetamol · 500 mg" in res["parts"][0]["text"]
    assert _decode(res["parts"][1]["text"]) == res["parts"][1]["text"]


def test_chinese_and_korean_text_in_qr_decodes() -> None:
    s = build_summary([
        T(1, "vi", "zh", "Uống paracetamol 500 mg, ngày 3 lần sau ăn.", "对乙酰氨基酚500毫克，每天3次，饭后服用。"),
    ], pair="vi-zh")
    res = compose([it for sec in s["sections"] for it in sec["items"]], {"date": "13/11/2026", "langs": ["vi", "zh"]})
    assert _decode(res["parts"][0]["text"]) == res["parts"][0]["text"]
    s = build_summary([
        T(1, "vi", "ko", "Uống amoxicilin 500 mg, ngày 2 lần sau ăn.", "아목시실린 500mg을 하루 2회 식후에 복용하세요."),
    ], pair="vi-ko")
    res = compose([it for sec in s["sections"] for it in sec["items"]], {"date": "13/11/2026", "langs": ["vi", "ko"]})
    assert "아목시실린" in res["parts"][0]["text"]
    assert _decode(res["parts"][0]["text"]) == res["parts"][0]["text"]
