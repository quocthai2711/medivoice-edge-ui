"""Trạm Xa health-station module for MediVoice Edge (offline).

Not a medical device. Readings are decision support for self-measurement;
nothing here makes a diagnosis.

Public API (kept stable for the web UI):
    read_bp_monitor(image_bytes) -> dict
    classify_bp(systolic, diastolic, pulse=None) -> dict
    HealthStore(path=None).add_reading / list_readings / trend
    BleVitals().available / scan / connect / disconnect / subscribe
"""

from .bp_classify import GUIDELINE, classify_bp, pulse_flag
from .ble import BleError, BleVitals
from .store import HealthStore


def read_bp_monitor(image_bytes: bytes) -> dict:
    """Read SYS / DIA / PULSE from a photo of a BP monitor screen (offline OCR)."""
    from .bp_ocr import read_bp_monitor as _read  # lazy: imports OpenCV

    return _read(image_bytes)


__all__ = ["read_bp_monitor", "classify_bp", "pulse_flag", "GUIDELINE", "HealthStore", "BleVitals", "BleError"]
