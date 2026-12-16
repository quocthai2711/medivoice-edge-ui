"""Record evaluation clips with the real demo microphone and speaker accent.

Shows one sentence at a time, records until the speaker stops (same end-of-speech detector
as the app), and saves WAV + a manifest with the sentence as the reference transcript.
Used to choose ASR settings for the people who will actually talk to the device, which the
BTC samples (native speakers, studio audio) cannot tell us.

  python scripts/record_eval_clips.py --lang en --out data/eval_user/en
  python scripts/record_eval_clips.py --lang vi --out data/eval_user/vi
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

EN_LINES = [
    "Hi, I'm an emergency nurse. What can I do for you?",
    "Hi, I have a really bad pain in my stomach since last night.",
    "My name is Mark Wilson, I am thirty-seven years old.",
    "Right here, on the lower right side of my belly.",
    "I threw up twice this morning, and I feel a bit hot.",
    "Yes, I'm allergic to penicillin. I get a rash.",
    "I took ibuprofen, four hundred milligrams, at six this morning.",
    "Can I eat before the ultrasound?",
    "I'm a little scared. Is it a big surgery?",
    "Please call my wife, her number is in my phone.",
    "I'd like to rent a bicycle for about two hours.",
    "Do you need a basic camera or a professional one?",
]
VI_LINES = [
    "Chào anh, tôi là điều dưỡng trực cấp cứu. Tôi có thể giúp gì cho anh?",
    "Anh đau ở đâu? Anh chỉ vào chỗ đau giúp tôi.",
    "Anh có sốt, buồn nôn hay nôn không?",
    "Anh có bị dị ứng với thuốc nào không?",
    "Huyết áp của anh là một trăm hai mươi trên tám mươi.",
    "Kết quả xét nghiệm máu có sau khoảng ba mươi phút.",
    "Anh không được ăn gì cho đến khi có kết quả xét nghiệm.",
    "Mỗi lần anh uống hai viên, ngày ba lần, sau bữa ăn.",
    "Anh giải thích lại chậm hơn được không?",
    "Tôi cần hỏi về đồ thất lạc.",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "vi"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speaker", default="user")
    args = ap.parse_args()

    import numpy as np

    from src.desktop.audio_capture import MicrophoneRecorder

    lines = EN_LINES if args.lang == "en" else VI_LINES
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = (args.out / "manifest.jsonl").open("a", encoding="utf-8")
    for i, text in enumerate(lines, 1):
        print(f"\n[{i}/{len(lines)}] Đọc câu này (Enter để bắt đầu, s = bỏ qua, q = dừng):\n    {text}")
        key = input().strip().lower()
        if key == "q":
            break
        if key == "s":
            continue
        rec = MicrophoneRecorder()
        ok, err = rec.start()
        if not ok:
            print("Không mở được mic:", err)
            return 1
        print("  ● đang thu… nói xong thì im 1 giây")
        t0 = time.time()
        while rec.is_recording and time.time() - t0 < 16:
            time.sleep(0.05)
        chunks, dur = rec.stop()
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        name = f"{args.speaker}_{args.lang}_{int(time.time())}_{i:02d}.wav"
        with wave.open(str(args.out / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        manifest.write(json.dumps({"audio_filename": name, "lang": args.lang, "text": text,
                                   "speaker": args.speaker, "seconds": round(dur, 2)}, ensure_ascii=False) + "\n")
        manifest.flush()
        print(f"  đã lưu {name} ({dur:.1f} s)")
    manifest.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
