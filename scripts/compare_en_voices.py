"""Render the same clinical English lines with every candidate English voice for a listening test.

Writes data/voice_samples/en/<voice>.wav (+ index.json with license, first-audio ms, RTF).
    .venv\\Scripts\\python.exe scripts\\compare_en_voices.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEXT = (
    "Please take two tablets of paracetamol, five hundred milligrams, after breakfast. "
    "Do not drive today, and come back if the fever lasts more than three days."
)

PIPER = [
    ("en_US-ryan-high", "models/tts/en_US-ryan-high.onnx", "CC BY-NC-SA 4.0 (phi thương mại) — giọng nam hiện tại"),
    ("en_GB-cori-high", "models/tts/en_GB-cori-high.onnx", "public domain — giọng nữ hiện tại (để so)"),
    ("en_US-joe-medium", "models/tts/candidates/en_US-joe-medium.onnx", "CC0 — dùng thương mại được"),
    ("en_US-john-medium", "models/tts/candidates/en_US-john-medium.onnx", "public domain (LibriVox)"),
    ("en_US-norman-medium", "models/tts/candidates/en_US-norman-medium.onnx", "public domain (LibriVox)"),
    ("en_US-bryce-medium", "models/tts/candidates/en_US-bryce-medium.onnx", "public domain"),
    ("en_GB-northern_english_male-medium", "models/tts/candidates/en_GB-northern_english_male-medium.onnx",
     "CC BY-SA 4.0 — dùng thương mại được (ghi công, chia sẻ tương tự)"),
]


def piper_voice(path: Path):
    from piper import PiperVoice

    return PiperVoice.load(str(path))


def render_piper(voice, text: str) -> tuple[np.ndarray, int, float]:
    t0 = time.perf_counter()
    first = None
    chunks = []
    for chunk in voice.synthesize(text):
        if first is None:
            first = (time.perf_counter() - t0) * 1000
        chunks.append(chunk.audio_float_array)
    return np.concatenate(chunks), voice.config.sample_rate, float(first or 0.0)


def main() -> int:
    out = ROOT / "data" / "voice_samples" / "en"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for name, rel, lic in PIPER:
        path = ROOT / rel
        if not path.is_file():
            print("missing", rel)
            continue
        voice = piper_voice(path)
        render_piper(voice, "Warm up.")
        t0 = time.perf_counter()
        audio, sr, first_ms = render_piper(voice, TEXT)
        total = time.perf_counter() - t0
        sf.write(out / f"{name}.wav", audio, sr)
        rtf = total / (len(audio) / sr)
        index.append({"voice": name, "license": lic, "first_audio_ms": round(first_ms), "rtf": round(rtf, 3),
                      "seconds": round(len(audio) / sr, 2), "file": f"{name}.wav"})
        print(json.dumps(index[-1], ensure_ascii=False))
    (out / "index.json").write_text(json.dumps({"text": TEXT, "voices": index}, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
