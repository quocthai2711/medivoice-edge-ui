"""Parsers for standard Bluetooth SIG GATT health characteristics.

  0x2A37 Heart Rate Measurement        (Heart Rate service 0x180D)
  0x2A35 Blood Pressure Measurement    (Blood Pressure service 0x1810)
  0x2A5F PLX Continuous Measurement    (Pulse Oximeter service 0x1822)
  0x2A5E PLX Spot-Check Measurement    (Pulse Oximeter service 0x1822)

Values use IEEE-11073 16-bit SFLOAT where the spec says so.
Pure functions, no Bluetooth stack needed (unit-tested with byte fixtures).
"""

from __future__ import annotations

import struct


def _uuid16(u: int) -> str:
    return f"0000{u:04x}-0000-1000-8000-00805f9b34fb"


SERVICES = {
    _uuid16(0x180D): "heart_rate",
    _uuid16(0x1810): "blood_pressure",
    _uuid16(0x1822): "pulse_oximeter",
}
CHAR_HR = _uuid16(0x2A37)
CHAR_BP = _uuid16(0x2A35)
CHAR_PLX_CONT = _uuid16(0x2A5F)
CHAR_PLX_SPOT = _uuid16(0x2A5E)

KPA_TO_MMHG = 7.50062

_SFLOAT_SPECIAL = {0x07FF: None, 0x0800: None, 0x07FE: float("inf"), 0x0802: float("-inf"), 0x0801: None}


def sfloat(raw: int) -> float | None:
    """IEEE-11073 16-bit SFLOAT: 4-bit signed exponent, 12-bit signed mantissa.

    NaN / NRes / reserved -> None; +/-INFINITY -> float inf."""
    raw &= 0xFFFF
    mant = raw & 0x0FFF
    if mant in _SFLOAT_SPECIAL and (raw >> 12) == 0:
        return _SFLOAT_SPECIAL[mant]
    exp = raw >> 12
    if exp >= 0x8:
        exp -= 0x10
    if mant >= 0x0800:
        mant -= 0x1000
    return round(mant * (10.0 ** exp), 6)


def encode_sfloat(value: float, exponent: int = 0) -> int:
    """Inverse of sfloat (for test fixtures and the simulator)."""
    mant = int(round(value / (10.0 ** exponent)))
    if not -2046 <= mant <= 2045:
        raise ValueError("mantissa out of range")
    return ((exponent & 0xF) << 12) | (mant & 0x0FFF)


def parse_heart_rate(data: bytes) -> dict:
    b = bytes(data)
    if len(b) < 2:
        raise ValueError("heart rate measurement too short")
    flags = b[0]
    i = 1
    if flags & 0x01:
        bpm = struct.unpack_from("<H", b, i)[0]
        i += 2
    else:
        bpm = b[i]
        i += 1
    out: dict = {"kind": "hr", "bpm": int(bpm)}
    contact_supported = bool(flags & 0x04)
    if contact_supported:
        out["sensor_contact"] = bool(flags & 0x02)
    if flags & 0x08 and len(b) >= i + 2:
        out["energy_kj"] = struct.unpack_from("<H", b, i)[0]
        i += 2
    if flags & 0x10:
        rr = []
        while len(b) >= i + 2:
            rr.append(round(struct.unpack_from("<H", b, i)[0] * 1000.0 / 1024.0, 1))
            i += 2
        out["rr_ms"] = rr
    return out


def _timestamp(b: bytes, i: int) -> str:
    y, mo, d, h, mi, s = struct.unpack_from("<HBBBBB", b, i)
    return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}"


def parse_blood_pressure(data: bytes) -> dict:
    b = bytes(data)
    if len(b) < 7:
        raise ValueError("blood pressure measurement too short")
    flags = b[0]
    sys_, dia, mean = (sfloat(v) for v in struct.unpack_from("<HHH", b, 1))
    i = 7
    kpa = bool(flags & 0x01)
    conv = KPA_TO_MMHG if kpa else 1.0

    def mm(v):
        return None if v is None or v in (float("inf"), float("-inf")) else int(round(v * conv))

    out: dict = {"kind": "bp", "systolic": mm(sys_), "diastolic": mm(dia), "mean_arterial": mm(mean),
                 "unit_reported": "kPa" if kpa else "mmHg"}
    if flags & 0x02 and len(b) >= i + 7:
        out["device_time"] = _timestamp(b, i)
        i += 7
    if flags & 0x04 and len(b) >= i + 2:
        pr = sfloat(struct.unpack_from("<H", b, i)[0])
        out["pulse"] = None if pr is None or pr in (float("inf"), float("-inf")) else int(round(pr))
        i += 2
    if flags & 0x08 and len(b) >= i + 1:
        out["user_id"] = b[i]
        i += 1
    if flags & 0x10 and len(b) >= i + 2:
        st = struct.unpack_from("<H", b, i)[0]
        out["status"] = {
            "body_movement": bool(st & 0x0001),
            "cuff_too_loose": bool(st & 0x0002),
            "irregular_pulse": bool(st & 0x0004),
            "pulse_rate_out_of_range": (st >> 3) & 0x03,
            "improper_position": bool(st & 0x0020),
        }
    return out


def parse_plx_continuous(data: bytes) -> dict:
    b = bytes(data)
    if len(b) < 5:
        raise ValueError("PLX continuous measurement too short")
    spo2, pr = (sfloat(v) for v in struct.unpack_from("<HH", b, 1))
    return {"kind": "spo2", "spo2": None if spo2 is None else round(spo2, 1),
            "pulse": None if pr is None else int(round(pr))}


def parse_plx_spot(data: bytes) -> dict:
    b = bytes(data)
    if len(b) < 5:
        raise ValueError("PLX spot-check measurement too short")
    flags = b[0]
    spo2, pr = (sfloat(v) for v in struct.unpack_from("<HH", b, 1))
    out = {"kind": "spo2", "spo2": None if spo2 is None else round(spo2, 1),
           "pulse": None if pr is None else int(round(pr))}
    if flags & 0x01 and len(b) >= 12:
        out["device_time"] = _timestamp(b, 5)
    return out


PARSERS = {CHAR_HR: parse_heart_rate, CHAR_BP: parse_blood_pressure,
           CHAR_PLX_CONT: parse_plx_continuous, CHAR_PLX_SPOT: parse_plx_spot}
