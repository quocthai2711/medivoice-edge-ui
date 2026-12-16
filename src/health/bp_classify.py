"""Blood-pressure category and pulse flags (rule-based, offline).

Guideline: ESH 2023 office blood-pressure classification
(Mancia G. et al., "2023 ESH Guidelines for the management of arterial
hypertension", J Hypertens 2023;41:1874-2071). The Vietnamese
Society of Hypertension / Vietnam Heart Association 2022 recommendation
uses the same cut-offs (optimal / normal / high-normal / grade 1-3,
isolated systolic hypertension). The category is set by the higher of the
systolic and diastolic categories. "Low" (< 90/60 mmHg) is not an ESH
category; it is a screening flag carried over from VieGrand.

severity: 0 = within range, 1 = keep watching, 2 = should see a health
worker (non-urgent), 3 = needs assessment the same day.

This is decision support for self-measurement, not a diagnosis: one
reading never establishes hypertension (ESH requires repeated office
readings or out-of-office confirmation; the home-measurement threshold is
135/85 mmHg).
"""

from __future__ import annotations

GUIDELINE = "ESH 2023 (J Hypertens 2023;41:1874) office BP classification; cut-offs as VNHA/VSH 2022"
GUIDELINE_VI = (
    "Phân loại huyết áp theo Hướng dẫn ESH 2023 (Hội Tăng huyết áp châu Âu), cùng ngưỡng với "
    "khuyến cáo của Hội Tim mạch học Việt Nam / Phân hội Tăng huyết áp Việt Nam 2022."
)
DISCLAIMER_VI = (
    "Kết quả chỉ để tham khảo, không phải chẩn đoán. Một lần đo chưa đủ để kết luận tăng huyết áp; "
    "hãy đo lại khi nghỉ ngơi và hỏi ý kiến nhân viên y tế."
)

_RECHECK = "Ngồi nghỉ 5 phút, đo lại 2 lần cách nhau 1–2 phút và lấy trung bình."
_URGENT = (
    "Nếu kèm đau ngực, khó thở, yếu liệt tay chân, nói khó, méo miệng, nhìn mờ hoặc đau đầu dữ dội: "
    "gọi 115 hoặc đến cơ sở y tế gần nhất ngay."
)

_CATS = {
    # code: (label_vi, label_en, severity, advice_vi)
    "optimal": ("Huyết áp tối ưu", "Optimal", 0,
                "Huyết áp trong ngưỡng tối ưu. Duy trì ăn nhạt, vận động đều và đo định kỳ."),
    "normal": ("Huyết áp bình thường", "Normal", 0,
               "Huyết áp trong ngưỡng bình thường. Duy trì lối sống lành mạnh và đo định kỳ."),
    "high_normal": ("Huyết áp bình thường cao", "High-normal", 1,
                    "Huyết áp ở mức bình thường cao. Giảm muối, hạn chế rượu bia, vận động đều; "
                    "đo lại vào các ngày khác và trao đổi với nhân viên y tế ở lần khám tới."),
    "grade1": ("Tăng huyết áp độ 1", "Grade 1 hypertension", 2,
               _RECHECK + " Nếu nhiều lần đo vẫn ≥ 140/90 mmHg, nên đi khám để được tư vấn."),
    "grade2": ("Tăng huyết áp độ 2", "Grade 2 hypertension", 2,
               _RECHECK + " Nếu vẫn ≥ 160/100 mmHg, nên đi khám trong vài ngày tới. " + _URGENT),
    "grade3": ("Tăng huyết áp độ 3", "Grade 3 hypertension", 3,
               "Huyết áp rất cao. " + _RECHECK + " Nếu vẫn ≥ 180/110 mmHg, cần được nhân viên y tế "
               "đánh giá ngay trong ngày. " + _URGENT),
    "isolated_systolic": ("Tăng huyết áp tâm thu đơn độc", "Isolated systolic hypertension", 2,
                          _RECHECK + " Tâm thu cao nhưng tâm trương < 90 mmHg — thường gặp ở người lớn tuổi; "
                          "nên đi khám để được tư vấn."),
    "low": ("Huyết áp thấp", "Low blood pressure", 1,
            "Huyết áp thấp hơn 90/60 mmHg. Nếu có chóng mặt, choáng, ngất, vã mồ hôi hoặc mệt nhiều, "
            "hãy nằm nghỉ, uống nước và báo nhân viên y tế. Nếu không có triệu chứng, đo lại khi nghỉ ngơi."),
    "invalid": ("Số đo chưa hợp lệ", "Invalid reading", 0,
                "Số đo không hợp lý (tâm thu phải lớn hơn tâm trương). Kiểm tra lại các số hoặc đo lại."),
}

_ORDER = ["optimal", "normal", "high_normal", "grade1", "grade2", "grade3"]


def _sys_cat(s: float) -> str:
    if s >= 180:
        return "grade3"
    if s >= 160:
        return "grade2"
    if s >= 140:
        return "grade1"
    if s >= 130:
        return "high_normal"
    if s >= 120:
        return "normal"
    return "optimal"


def _dia_cat(d: float) -> str:
    if d >= 110:
        return "grade3"
    if d >= 100:
        return "grade2"
    if d >= 90:
        return "grade1"
    if d >= 85:
        return "high_normal"
    if d >= 80:
        return "normal"
    return "optimal"


def pulse_flag(pulse: int | float | None) -> dict | None:
    """Resting pulse flag (adult). 60-100 bpm is the usual adult resting range."""
    if pulse is None:
        return None
    p = float(pulse)
    if p < 20 or p > 250:
        return {"code": "invalid", "label_vi": "Nhịp tim chưa hợp lệ", "severity": 0,
                "advice_vi": "Kiểm tra lại số nhịp tim."}
    if p < 40:
        return {"code": "very_low", "label_vi": "Nhịp tim rất chậm", "severity": 2,
                "advice_vi": "Nhịp tim dưới 40 lần/phút. Nếu chóng mặt, mệt, khó thở hoặc ngất: báo nhân viên y tế ngay."}
    if p < 50:
        return {"code": "low", "label_vi": "Nhịp tim chậm", "severity": 1,
                "advice_vi": "Nhịp tim dưới 50 lần/phút. Có thể bình thường ở người tập luyện hoặc do thuốc; "
                             "nếu có triệu chứng, hãy hỏi nhân viên y tế."}
    if p < 60:
        return {"code": "low_normal", "label_vi": "Nhịp tim hơi chậm", "severity": 0,
                "advice_vi": "Nhịp tim 50–59 lần/phút, thường không đáng lo nếu không có triệu chứng."}
    if p <= 100:
        return {"code": "normal", "label_vi": "Nhịp tim bình thường", "severity": 0,
                "advice_vi": "Nhịp tim lúc nghỉ trong khoảng 60–100 lần/phút."}
    if p <= 120:
        return {"code": "high", "label_vi": "Nhịp tim nhanh", "severity": 1,
                "advice_vi": "Nhịp tim trên 100 lần/phút. Ngồi nghỉ 5 phút rồi đo lại; "
                             "sốt, lo lắng, cà phê hoặc vừa vận động có thể làm tim đập nhanh."}
    return {"code": "very_high", "label_vi": "Nhịp tim rất nhanh", "severity": 2,
            "advice_vi": "Nhịp tim trên 120 lần/phút khi nghỉ. Nếu kèm hồi hộp, đau ngực, khó thở hoặc choáng: "
                         "báo nhân viên y tế ngay."}


def classify_bp(systolic: int, diastolic: int, pulse: int | None = None) -> dict:
    """Classify one BP reading. Never raises for out-of-range numbers: returns code "invalid"."""
    try:
        s = float(systolic)
        d = float(diastolic)
    except (TypeError, ValueError):
        s = d = float("nan")
    base = {"guideline": GUIDELINE, "guideline_vi": GUIDELINE_VI, "disclaimer_vi": DISCLAIMER_VI,
            "pulse_flag": pulse_flag(pulse)}
    if not (50 <= s <= 300 and 20 <= d <= 200 and s > d):
        lab_vi, lab_en, sev, adv = _CATS["invalid"]
        return {"code": "invalid", "label_vi": lab_vi, "label_en": lab_en, "severity": sev, "advice_vi": adv,
                "systolic_category": None, "diastolic_category": None, "trigger": None, **base}

    sc, dc = _sys_cat(s), _dia_cat(d)
    code = max(sc, dc, key=_ORDER.index)
    if code in ("grade1", "grade2", "grade3") and s >= 140 and d < 90:
        grade = sc
        lab_vi, lab_en, _, adv = _CATS["isolated_systolic"]
        sev = {"grade1": 2, "grade2": 2, "grade3": 3}[grade]
        if grade == "grade3":
            adv = _CATS["grade3"][3]
        elif grade == "grade2":
            adv = _CATS["grade2"][3]
        out = {"code": "isolated_systolic", "label_vi": f"{lab_vi} (mức độ {grade[-1]})",
               "label_en": f"{lab_en} (grade {grade[-1]})", "severity": sev, "advice_vi": adv,
               "grade": int(grade[-1])}
    elif code in ("optimal", "normal") and (s < 90 or d < 60):
        lab_vi, lab_en, sev, adv = _CATS["low"]
        if s < 80 or d < 50:
            sev = 2
        out = {"code": "low", "label_vi": lab_vi, "label_en": lab_en, "severity": sev, "advice_vi": adv}
    else:
        lab_vi, lab_en, sev, adv = _CATS[code]
        out = {"code": code, "label_vi": lab_vi, "label_en": lab_en, "severity": sev, "advice_vi": adv}
        if code.startswith("grade"):
            out["grade"] = int(code[-1])
    trigger = "both" if sc == dc else ("systolic" if _ORDER.index(sc) > _ORDER.index(dc) else "diastolic")
    out.update({"systolic_category": sc, "diastolic_category": dc, "trigger": trigger, **base})
    pf = base["pulse_flag"]
    if pf and pf["severity"] > out["severity"]:
        out["severity_with_pulse"] = pf["severity"]
    return out
