"""Record the user's own voice reading the inpatient scenario (or any TSV script) for ASR fine-tuning & evaluation.

    .venv\\Scripts\\python.exe scripts\\record_dataset.py [--speaker bao] [--lang all|vi|en] [--takes 1] [--start S001]

Keys (no Enter needed):
  SPACE = start / stop a take (also stops automatically after 1.2 s of silence once speech starts)
  R     = redo the take just recorded
  P     = play back the take just recorded to check microphone clarity
  S     = skip the current sentence
  Q     = quit (progress is saved; run again to continue right where you stopped)

Audio: 16 kHz mono 16-bit WAV in data/user_recordings/<speaker>/, one line per take in
manifest.jsonl (coexists cleanly with earlier U001..U090 takes). Nothing leaves this computer.
"""

from __future__ import annotations

import argparse
import csv
import json
import msvcrt
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPT = ROOT / "data" / "user_recordings" / "script_inpatient_150.tsv"
FALLBACK_SCRIPT = ROOT / "data" / "user_recordings" / "script_30min.tsv"
SR = 16000
BLOCK = 1600  # 100 ms


def load_script(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def flush_keys() -> None:
    while msvcrt.kbhit():
        msvcrt.getwch()


def key() -> str | None:
    if msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0") and msvcrt.kbhit():
            msvcrt.getwch()
            return None
        return ch.lower()
    return None


def wait_key(allowed: str | None = None) -> str:
    while True:
        k = key()
        if k is not None and (allowed is None or k in allowed):
            return k
        time.sleep(0.03)


def ambient_level(seconds: float = 0.6) -> float:
    rec = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return float(np.sqrt(np.mean(rec ** 2)) + 1e-6)


def record_take(noise: float, max_s: float = 22.0) -> tuple[np.ndarray, str]:
    """Record until SPACE, or 1.2 s of silence after speech, or max_s."""
    flush_keys()
    thresh = max(noise * 3.0, 0.004)
    blocks: list[np.ndarray] = []
    spoke = False
    silent = 0.0
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK) as stream:
        t0 = time.monotonic()
        while True:
            data, _ = stream.read(BLOCK)
            blocks.append(data[:, 0].copy())
            rms = float(np.sqrt(np.mean(data ** 2)))
            bar = "#" * min(40, int(rms / thresh * 8))
            print(f"\r  ● ĐANG THU {time.monotonic() - t0:4.1f}s |{bar:<40}|", end="", flush=True)
            if rms > thresh:
                spoke, silent = True, 0.0
            else:
                silent += BLOCK / SR
            k = key()
            if k == " ":
                reason = "space"
                break
            if k == "q":
                reason = "quit"
                break
            if spoke and silent >= 1.2:
                reason = "silence"
                break
            if time.monotonic() - t0 > max_s:
                reason = "max"
                break
    print()
    audio = np.concatenate(blocks) if blocks else np.zeros(0, np.float32)
    return audio, reason if spoke or reason == "quit" else "no_speech"


def main() -> int:
    default_path = DEFAULT_SCRIPT if DEFAULT_SCRIPT.is_file() else FALLBACK_SCRIPT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", default="bao", help="speaker folder under data/user_recordings/")
    ap.add_argument("--script", type=Path, default=default_path, help="TSV script file to read")
    ap.add_argument("--lang", choices=["all", "vi", "en"], default="all",
                    help="filter by language ('vi' = Vietnamese only for gipformer fine-tune)")
    ap.add_argument("--takes", type=int, default=1, help="number of takes per sentence (default: 1)")
    ap.add_argument("--start", default=None, help="start at this sentence id (default: first unfinished)")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass

    if not args.script.is_file():
        print(f"Không tìm thấy file kịch bản: {args.script}")
        return 1

    out = ROOT / "data" / "user_recordings" / args.speaker
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done: dict[str, int] = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = max(done.get(r["id"], 0), int(r["take"]))

    all_rows = load_script(args.script)
    if args.lang != "all":
        all_rows = [r for r in all_rows if r["lang"] == args.lang]
    total = len(all_rows)
    if total == 0:
        print("Không có câu nào khớp bộ lọc ngôn ngữ.")
        return 0

    index_of = {r["id"]: idx for idx, r in enumerate(all_rows, 1)}
    rows = all_rows
    if args.start:
        matches = [i for i, r in enumerate(all_rows) if r["id"].upper() == args.start.upper()]
        if not matches:
            print(f"Không tìm thấy mã câu --start {args.start}")
            return 1
        rows = all_rows[matches[0]:]

    remaining = sum(max(0, args.takes - done.get(r["id"], 0)) for r in rows)
    print("=" * 72)
    print(f"Kịch bản : {args.script.name} ({total} câu, lọc ngôn ngữ: {args.lang}, {args.takes} lần/câu)")
    print(f"Người đọc: {args.speaker} -> {out}")
    print(f"Còn lại  : {remaining} lượt thu âm chưa đọc")
    print(f"Micro    : {sd.query_devices(kind='input')['name']}")
    print("=" * 72)
    if remaining == 0:
        print("Bạn đã thu xong toàn bộ số lượt yêu cầu! (Muốn thu thêm lần 2, thêm --takes 2)")
        return 0

    print("Đang đo tiếng ồn nền, vui lòng giữ im lặng 1 giây...")
    noise = ambient_level()
    print(f"Mức ồn nền: {noise:.4f}")
    print("Phím tắt : SPACE = bắt đầu/dừng · R = thu lại · P = nghe lại · S = bỏ qua · Q = lưu & thoát\n")

    last_scene = ""
    for row in rows:
        have = done.get(row["id"], 0)
        if have >= args.takes:
            continue
        scene_label = row.get("scene") or row.get("category") or ""
        if scene_label and scene_label != last_scene:
            last_scene = scene_label
            print(f"\n─── {scene_label} ───")

        take = have + 1
        while take <= args.takes:
            n = index_of[row["id"]]
            is_vi = row["lang"] == "vi"
            lang_tag = "TIẾNG VIỆT" if is_vi else "ENGLISH"
            role_tag = f" · {row['speaker_role']}" if row.get("speaker_role") else ""
            print(f"[{n}/{total}] {row['id']} · {lang_tag}{role_tag} · lần {take}/{args.takes}")
            print(f"  >>  {row['text']}")
            print("  Nhấn SPACE để bắt đầu đọc (S = bỏ qua câu, Q = lưu & thoát)")
            flush_keys()
            k = wait_key(" sq")
            if k == "q":
                print("\nĐã lưu tiến độ. Chạy lại Ghi_Am_Du_Lieu.bat để thu tiếp từ câu này.")
                return 0
            if k == "s":
                break
            audio, reason = record_take(noise)
            if reason == "quit":
                print("\nĐã lưu tiến độ. Chạy lại Ghi_Am_Du_Lieu.bat để thu tiếp từ câu này.")
                return 0
            if reason == "no_speech":
                print("  (Chưa nghe thấy giọng nói, mời bạn nhấn SPACE đọc lại)")
                continue
            path = out / f"{row['id']}_t{take}.wav"
            sf.write(path, audio, SR, subtype="PCM_16")
            dur = len(audio) / SR

            while True:
                print(f"  ✓ Đã lưu {path.name} ({dur:.1f}s) — [SPACE/Enter] tiếp tục · [R] thu lại · [P] nghe lại · [Q] thoát")
                flush_keys()
                k2 = wait_key()
                if k2 == "p":
                    print("  ▶ Đang phát lại...")
                    sd.play(audio, SR)
                    sd.wait()
                    continue
                break

            if k2 == "r":
                continue
            with manifest.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "id": row["id"],
                    "take": take,
                    "lang": row["lang"],
                    "split": row["split"],
                    "category": row["category"],
                    "text": row["text"],
                    "wav": path.name,
                    "seconds": round(dur, 2),
                    "stop": reason,
                    "recorded_at": datetime.now().isoformat(timespec="seconds"),
                }, ensure_ascii=False) + "\n")
            done[row["id"]] = max(done.get(row["id"], 0), take)
            if k2 == "q":
                print("\nĐã lưu tiến độ. Chạy lại Ghi_Am_Du_Lieu.bat để thu tiếp từ câu kế tiếp.")
                return 0
            take += 1
        print()
    print("🎉 Đã thu xong toàn bộ kịch bản! Báo cho trợ lý để chạy fine-tune và thực nghiệm.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
