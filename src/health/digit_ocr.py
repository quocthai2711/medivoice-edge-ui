"""Second reader for number crops: PaddleOCR PP-OCRv4 text recogniser (ONNX, offline).

Our CV pipeline finds where the numbers are; this model reads a crop of one number
row. It is used two ways (see bp_ocr.read_bp_monitor):

* verification - a value is "high" confidence only when the seven-segment decoder and
  this recogniser read the same number;
* rescue - when the CV decoder found a row (or the pulse region) but could not decode
  it, the recogniser's reading is offered at "medium" confidence for the user to check.

Model: ch_PP-OCRv4_rec (PaddleOCR, Apache-2.0), the ONNX export shipped by
RapidOCR (rapidocr-onnxruntime 1.x, Apache-2.0). File: models/health/ppocrv4_rec.onnx
(10.9 MB, sha256 48fc40f2...683b), not in git - distributed with the offline package;
`python -m src.health.digit_ocr --install <rapidocr models dir>` copies it.
Only onnxruntime (already a runtime dependency) is needed; decoding is restricted
to the ten digits so a seven-segment "1" cannot come back as "I" or "l".
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "health" / "ppocrv4_rec.onnx"
MODEL_SHA256 = "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"
REC_H = 48

_lock = threading.Lock()
_reader = None
_tried = False


class DigitRecognizer:
    def __init__(self, path: Path = MODEL_PATH, threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        chars = self.sess.get_modelmeta().custom_metadata_map["character"].splitlines()
        # output index = list index + 1 (CTC blank is 0)
        self.digit_idx = np.array([chars.index(c) + 1 for c in "0123456789"])
        self.input = self.sess.get_inputs()[0].name

    def read(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Digits read from each BGR crop, with the mean per-character probability."""
        if not crops:
            return []
        ratios = [c.shape[1] / max(1, c.shape[0]) for c in crops]
        width = int(REC_H * max(max(ratios), 4.0))
        batch = np.zeros((len(crops), 3, REC_H, width), np.float32)
        for i, c in enumerate(crops):
            if c.ndim == 2:
                c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
            w = min(width, max(1, int(np.ceil(REC_H * ratios[i]))))
            r = cv2.resize(c, (w, REC_H)).astype(np.float32).transpose(2, 0, 1) / 255.0
            batch[i, :, :, :w] = (r - 0.5) / 0.5
        probs = self.sess.run(None, {self.input: batch})[0]  # (N, T, C)
        out = []
        for p in probs:
            sub = np.concatenate([p[:, :1], p[:, self.digit_idx]], axis=1)  # blank + digits
            best = sub.argmax(axis=1)
            text, scores, prev = [], [], 0
            for t, k in enumerate(best):
                if k != 0 and k != prev:
                    text.append(str(k - 1))
                    scores.append(float(sub[t, k]))
                prev = k
            out.append(("".join(text), float(np.mean(scores)) if scores else 0.0))
        return out


def get_recognizer() -> DigitRecognizer | None:
    """Shared instance, or None when the model file is missing (CV-only mode)."""
    global _reader, _tried
    if os.environ.get("MEDIVOICE_HEALTH_OCR", "1") == "0":
        return None
    with _lock:
        if not _tried:
            _tried = True
            try:
                if MODEL_PATH.exists():
                    _reader = DigitRecognizer()
            except Exception:  # broken model / runtime: fall back to CV only
                _reader = None
        return _reader


def _install(src_dir: str) -> None:
    src = Path(src_dir) / "ch_PP-OCRv4_rec_infer.onnx"
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise SystemExit("unexpected model file (sha256 mismatch)")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_bytes(data)
    print("installed", MODEL_PATH)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--install", required=True, help="folder containing ch_PP-OCRv4_rec_infer.onnx")
    _install(ap.parse_args().install)
