"""Tests for the offline health-station module (src/health)."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import pytest

from src.health import BleError, BleVitals, HealthStore, classify_bp, read_bp_monitor
from src.health import gatt
from src.health.trend import compute_trend

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "health" / "samples"


# --------------------------------------------------------------------- BP OCR

def _samples():
    return [json.loads(line) for line in (SAMPLES / "labels.jsonl").read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("lab", _samples(), ids=lambda lab: lab["file"])
def test_read_bp_monitor_sample_photos(lab):
    res = read_bp_monitor((SAMPLES / lab["file"]).read_bytes())
    assert (res["systolic"], res["diastolic"], res["pulse"]) == (lab["systolic"], lab["diastolic"], lab["pulse"])
    assert res["ok"] is True and res["needs_retake"] is False
    assert res["confidence"] in ("high", "medium")
    fields = {b["field"] for b in res["boxes"]}
    assert {"systolic", "diastolic"} <= fields
    for b in res["boxes"]:
        assert set(b) == {"field", "x", "y", "w", "h"}
        assert b["w"] > 0 and b["h"] > 0
    assert isinstance(res["ms"], float)


def test_read_bp_monitor_contract_keys_on_failure():
    for payload in (b"", b"not an image", b"\xff\xd8\xff\xe0" + b"\x00" * 50):
        res = read_bp_monitor(payload)
        for k in ("ok", "systolic", "diastolic", "pulse", "confidence", "needs_retake", "reason_vi", "boxes", "ms"):
            assert k in res
        assert res["ok"] is False and res["needs_retake"] is True
        assert res["confidence"] == "low" and res["reason_vi"]


def test_read_bp_monitor_blank_image_asks_for_retake():
    import cv2
    import numpy as np

    blank = np.full((600, 800, 3), 200, np.uint8)
    ok, enc = cv2.imencode(".png", blank)
    res = read_bp_monitor(enc.tobytes())
    assert res["needs_retake"] is True and res["systolic"] is None
    assert "chụp" in res["reason_vi"].lower()


def test_read_bp_monitor_box_lands_on_digits():
    lab = _samples()[0]
    import cv2
    import numpy as np

    data = (SAMPLES / lab["file"]).read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    res = read_bp_monitor(data)
    sys_box = next(b for b in res["boxes"] if b["field"] == "systolic")
    dia_box = next(b for b in res["boxes"] if b["field"] == "diastolic")
    assert sys_box["y"] < dia_box["y"]  # SYS above DIA
    assert sys_box["x"] + sys_box["w"] <= img.shape[1] + 1 and sys_box["y"] + sys_box["h"] <= img.shape[0] + 1


def test_synthetic_renderer_is_deterministic():
    from src.health.synth_lcd import make_eval_set

    a = make_eval_set(2, seed=5)
    b = make_eval_set(2, seed=5)
    assert [x[1] for x in a] == [x[1] for x in b]
    assert a[0][0] == b[0][0]


# ------------------------------------------------------------ classification

@pytest.mark.parametrize("s,d,code,sev", [
    (115, 75, "optimal", 0),
    (125, 82, "normal", 0),
    (135, 80, "high_normal", 1),
    (130, 70, "high_normal", 1),
    (145, 92, "grade1", 2),
    (165, 105, "grade2", 2),
    (150, 102, "grade2", 2),      # higher of the two decides
    (185, 115, "grade3", 3),
    (182, 95, "grade3", 3),
    (150, 80, "isolated_systolic", 2),
    (170, 85, "isolated_systolic", 2),
    (195, 85, "isolated_systolic", 3),
    (85, 55, "low", 1),
    (75, 45, "low", 2),
    (80, 90, "invalid", 0),
    (400, 90, "invalid", 0),
])
def test_classify_bp_esh_2023(s, d, code, sev):
    r = classify_bp(s, d)
    assert r["code"] == code
    assert r["severity"] == sev
    for k in ("code", "label_vi", "label_en", "severity", "advice_vi", "guideline"):
        assert k in r
    assert "ESH 2023" in r["guideline"]


def test_classify_bp_pulse_flag():
    assert classify_bp(120, 80, 72)["pulse_flag"]["code"] == "normal"
    assert classify_bp(120, 80, 45)["pulse_flag"]["code"] == "low"
    r = classify_bp(120, 80, 130)
    assert r["pulse_flag"]["code"] == "very_high"
    assert r["severity_with_pulse"] == 2
    assert classify_bp(120, 80)["pulse_flag"] is None


def test_grade3_advice_mentions_emergency():
    assert "115" in classify_bp(190, 120)["advice_vi"]


# ------------------------------------------------------------------- store

def test_store_add_list_and_validate(tmp_path):
    st = HealthStore(tmp_path / "h.sqlite3")
    r = st.add_reading("bp", {"systolic": "132", "diastolic": 84, "pulse": 71.4}, "camera", ts=1000.0)
    assert r["id"] > 0 and r["values"] == {"systolic": 132, "diastolic": 84, "pulse": 71}
    assert r["assessment"]["code"] == "high_normal"
    st.add_reading("hr", {"bpm": 66, "rr_ms": [900, 910]}, "ble", ts=1001.0)
    st.add_reading("spo2", {"spo2": 97, "pulse": 70}, "manual", ts=1002.0)
    assert [x["kind"] for x in st.list_readings()] == ["spo2", "hr", "bp"]
    assert len(st.list_readings("bp")) == 1
    with pytest.raises(ValueError):
        st.add_reading("bp", {"systolic": 80, "diastolic": 90}, "manual")
    with pytest.raises(ValueError):
        st.add_reading("bp", {"systolic": 120, "diastolic": 80}, "fax")
    with pytest.raises(ValueError):
        st.add_reading("glucose", {"value": 5}, "manual")
    assert st.delete_reading(r["id"]) is True
    assert len(st.list_readings("bp")) == 0


def test_store_is_per_person(tmp_path):
    a = HealthStore(tmp_path / "h.sqlite3", person="a")
    b = HealthStore(tmp_path / "h.sqlite3", person="b")
    a.add_reading("hr", {"bpm": 60}, "manual")
    assert b.list_readings() == []


# ------------------------------------------------------------------- trend

def _series(days, base_sys=122, jump_from=None, jump=0.0, seed=1):
    import random

    rnd = random.Random(seed)
    t0 = 1_700_000_000.0
    out = []
    for i in range(days):
        s = base_sys + rnd.gauss(0, 4) + (jump if jump_from is not None and i >= jump_from else 0)
        out.append({"ts": t0 + i * 86400, "values": {"systolic": s, "diastolic": 78 + rnd.gauss(0, 2),
                                                     "pulse": 70 + rnd.gauss(0, 2)}})
    return out


def test_trend_cold_start_and_stable():
    tr = compute_trend(_series(3), "bp", tz_offset_s=0)
    assert tr["status"] == "cold_start" and tr["alerts"] == []
    tr = compute_trend(_series(25), "bp", tz_offset_s=0)
    assert tr["status"] == "ok"
    assert tr["level"] <= 1 and tr["alerts"] == []
    assert tr["indicators"]["systolic"]["baseline_ready"] is True
    assert 110 < tr["indicators"]["systolic"]["baseline"] < 135


def test_trend_alerts_once_on_shift_with_vietnamese_why():
    tr = compute_trend(_series(30, jump_from=22, jump=24), "bp", tz_offset_s=0)
    assert len(tr["alerts"]) >= 1
    first = tr["alerts"][0]
    assert first["level"] >= 2 and "systolic" in first["indicators"]
    assert any("Huyết áp tâm thu" in s for s in first["why_vi"])
    # refractory: no alert on consecutive days for one shift
    days = sorted({a["date"] for a in tr["alerts"]})
    assert len(days) == len(tr["alerts"])


def test_trend_averages_same_day_readings():
    rows = [{"ts": 1_700_000_000.0 + k * 60, "values": {"systolic": 120 + k, "diastolic": 80}} for k in range(3)]
    tr = compute_trend(rows, "bp", tz_offset_s=0)
    assert tr["n_days"] == 1 and tr["series"][0]["systolic"] == 121.0


def test_store_trend_end_to_end(tmp_path):
    st = HealthStore(tmp_path / "h.sqlite3")
    for r in _series(20, jump_from=15, jump=30):
        st.add_reading("bp", r["values"], "manual", ts=r["ts"])
    tr = st.trend("bp")
    assert tr["kind"] == "bp" and tr["latest"]["kind"] == "bp" and tr["alerts"]
    assert st.trend("hr")["kind"] == "hr"  # BP pulse feeds the resting-pulse trend
    assert st.trend("spo2")["status"] == "empty"


# --------------------------------------------------------------------- GATT

def test_sfloat():
    assert gatt.sfloat(0x0078) == 120.0
    assert gatt.sfloat(gatt.encode_sfloat(97.5, -1)) == 97.5
    assert gatt.sfloat(0x07FF) is None and gatt.sfloat(0x0800) is None
    assert gatt.sfloat(0xF000 | 0x03E8) == 100.0  # 1000 * 10^-1


def test_parse_heart_rate():
    r = gatt.parse_heart_rate(bytes([0x16, 72, 0x00, 0x04]))  # uint8, contact detected, RR present
    assert r == {"kind": "hr", "bpm": 72, "sensor_contact": True, "rr_ms": [1000.0]}
    assert gatt.parse_heart_rate(bytes([0x01]) + struct.pack("<H", 180))["bpm"] == 180


def test_parse_blood_pressure_mmhg_with_pulse_and_status():
    # flags: timestamp + pulse + user id + status
    payload = bytes([0x1E]) + struct.pack("<HHH", 128, 82, 97) + struct.pack("<HBBBBB", 2026, 11, 12, 8, 30, 0) \
        + struct.pack("<H", 74) + bytes([1]) + struct.pack("<H", 0x0004)
    r = gatt.parse_blood_pressure(payload)
    assert (r["systolic"], r["diastolic"], r["pulse"]) == (128, 82, 74)
    assert r["device_time"] == "2026-11-12T08:30:00" and r["status"]["irregular_pulse"] is True
    assert r["user_id"] == 1


def test_parse_blood_pressure_kpa():
    k = gatt.encode_sfloat(16.0, -1)
    r = gatt.parse_blood_pressure(bytes([0x01]) + struct.pack("<HHH", k, gatt.encode_sfloat(10.7, -1), 0x07FF))
    assert r["systolic"] == 120 and r["diastolic"] == 80 and r["mean_arterial"] is None


def test_parse_plx():
    r = gatt.parse_plx_continuous(bytes([0]) + struct.pack("<HH", gatt.encode_sfloat(97), gatt.encode_sfloat(68)))
    assert r == {"kind": "spo2", "spo2": 97.0, "pulse": 68}


# ---------------------------------------------------------------------- BLE

def test_ble_degrades_without_bleak(monkeypatch):
    from src.health import ble

    monkeypatch.setattr(ble, "_bleak", lambda: None)
    b = BleVitals(simulate=False)
    try:
        assert b.available() is False
        assert b.scan(0.1) == []
        with pytest.raises(BleError) as e:
            b.connect("AA:BB:CC:DD:EE:FF")
        assert e.value.message_vi
        st = b.status()
        assert st["available"] is False and st["connected"] is False and st["message_vi"]
    finally:
        b.close()


def test_ble_simulator_emits_parsed_readings():
    b = BleVitals(simulate=True)
    got = []
    b.subscribe(got.append)
    try:
        devs = b.scan()
        assert devs and devs[0]["simulated"] is True
        b.connect(devs[0]["address"])
        deadline = time.time() + 6
        while time.time() < deadline and not any(r["kind"] == "bp" for r in got):
            time.sleep(0.1)
        assert any(r["kind"] == "hr" and 60 <= r["bpm"] <= 90 for r in got)
        bp = next(r for r in got if r["kind"] == "bp")
        assert (bp["systolic"], bp["diastolic"], bp["pulse"]) == (128, 82, 74)
        assert all(r["simulated"] and r["source"] == "ble" for r in got)
    finally:
        b.disconnect()
        b.close()


# ------------------------------------------------- reader internals (real-photo fixes)

def _render(text: str, h: int = 80, spacing: float = 0.28, thick: float = 0.13, gap: float = 0.02):
    import numpy as np

    from src.health.synth_lcd import DigitStyle, draw_number

    st = DigitStyle(width_ratio=0.5, thick=thick, gap=gap, slant=0.0, shape="hex", spacing=spacing)
    img = np.zeros((h + 40, int(len(text) * h * 0.9) + 60), np.uint8)
    draw_number(img, None, len(text), img.shape[1] - 20, 20, h, st, 255, None, text=text)
    return img


def test_solid_blob_is_not_an_eight():
    import numpy as np

    from src.health.bp_ocr import _decode_blob

    assert _decode_blob(np.ones((60, 30), np.uint8), (0, 0, 30, 60), 8.0) == (None, 0.0)


def test_touching_digits_are_read_by_cells():
    import cv2
    import numpy as np

    from src.health.bp_ocr import _numbers_in_mask

    # thick, blurred strokes: neighbouring digits fuse, the blob reader gives up,
    # the digit-cell reader still reads the row
    mask = cv2.dilate((_render("126", spacing=0.1) > 127).astype("uint8"), np.ones((5, 5), np.uint8))
    _, blob_numbers, numbers = _numbers_in_mask(mask)
    assert 126 not in [n.value for n in blob_numbers]
    assert 126 in [n.value for n in numbers]


def test_gapped_led_one_is_one_digit():
    from src.health.bp_ocr import _numbers_in_mask

    mask = (_render("118", gap=0.05) > 127).astype("uint8")  # LED-like gaps between segments
    _, _, numbers = _numbers_in_mask(mask)
    assert 118 in [n.value for n in numbers]


def test_second_reader_reads_a_number_crop():
    import cv2

    from src.health.digit_ocr import MODEL_PATH, DigitRecognizer

    if not MODEL_PATH.exists():
        pytest.skip("models/health/ppocrv4_rec.onnx not installed")
    img = 255 - _render("128")
    text, score = DigitRecognizer().read([cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)])[0]
    assert text == "128" and score > 0.8


def test_retake_reason_when_screen_is_tiny():
    import cv2
    import numpy as np

    big = np.full((1200, 1600, 3), 210, np.uint8)
    small = cv2.cvtColor(255 - _render("120", h=30), cv2.COLOR_GRAY2BGR)
    big[600:600 + small.shape[0], 700:700 + small.shape[1]] = small
    ok, enc = cv2.imencode(".png", big)
    res = read_bp_monitor(enc.tobytes())
    assert res["needs_retake"] is True and res["confidence"] == "low"
