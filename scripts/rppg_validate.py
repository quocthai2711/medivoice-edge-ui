"""Validate the camera pulse (rPPG) of Trạm Xa against a reference pulse reading.

    .venv\\Scripts\\python.exe scripts\\rppg_validate.py record --person bao --light sang
    .venv\\Scripts\\python.exe scripts\\rppg_validate.py import-video clip.mp4 --ref 74 --person lan
    .venv\\Scripts\\python.exe scripts\\rppg_validate.py eval

record        Webcam preview with the app's measuring box. SPACE starts a 30 s take, Q quits.
              Keep a fingertip pulse oximeter (best) or a BP monitor on during the take; type
              its pulse afterwards (two numbers = start and end, averaged). The camera estimate
              is printed only after you typed the reference, so it cannot bias the reading.
import-video  Same, from a video file (e.g. recorded on a phone), with --ref given.
eval          Runs the exact in-app algorithm (src/health/rppg.py, checked against rppg.ts)
              on every take, plus variants, and writes data/rppg_validation/report.md.

Variants in the report:
  app        what the app does: fixed box, first 20 s, POS, app quality score
  app_30s    same box, the whole take
  skin       skin-coloured pixels inside the oval face guide (no model needed), first 20 s

Takes live in data/rppg_validation/<id>/ (face video + per-frame RGB). They are personal data:
git-ignored, never uploaded. Delete a folder to drop a take.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.health.rppg import (  # noqa: E402
    APP_ROI,
    APP_SECONDS,
    QUALITY_GOOD,
    QUALITY_SAVE,
    RgbSample,
    estimate_heart_rate,
    roi_mean,
)

import os  # noqa: E402

OUT = Path(os.environ.get("MEDIVOICE_RPPG_DIR") or ROOT / "data" / "rppg_validation")
VIDEO_W, VIDEO_H = 640, 360



# ----------------------------------------------------------------------------- capture

def _new_take_dir(person: str) -> Path:
    d = OUT / f"{datetime.now():%Y%m%d_%H%M%S}_{person}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def _draw_guide(frame: np.ndarray, text: str) -> np.ndarray:
    view = frame.copy()
    h, w = view.shape[:2]
    x, y, bw, bh = APP_ROI
    cv2.rectangle(view, (int(w * x), int(h * y)), (int(w * (x + bw)), int(h * (y + bh))), (0, 200, 0), 2)
    cv2.ellipse(view, (w // 2, int(h * 0.42)), (int(w * 0.17), int(h * 0.32)), 0, 0, 360, (255, 255, 255), 1)
    cv2.putText(view, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(view, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.flip(view, 1)  # mirrored like the app preview


def _ask_reference() -> list[float]:
    while True:
        raw = input("Số mạch trên máy đo (lần/phút; 2 số = đầu và cuối; Enter trống = bỏ take): ").strip()
        if not raw:
            return []
        try:
            vals = [float(v) for v in raw.replace(",", " ").split()]
        except ValueError:
            print("  Chỉ nhập số, ví dụ: 72  hoặc  70 74")
            continue
        if all(30 <= v <= 220 for v in vals):
            return vals
        print("  Số ngoài khoảng 30-220, nhập lại.")


def cmd_record(args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        sys.exit("Không mở được camera (đang bị app khác dùng? thử --camera 1).")
    win = "Kiem chung mach camera"
    print("Nhìn thẳng camera, mặt nằm trong khung oval, khung xanh trên trán-má. SPACE = bắt đầu, Q = thoát.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                sys.exit("Camera không trả khung hình.")
            cv2.imshow(win, _draw_guide(frame, "SPACE: bat dau do  |  Q: thoat"))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return
            if key == ord(" "):
                take = _record_take(cap, win, args)
                if take:
                    print(f"  Đã lưu {_rel(take)}. SPACE = đo tiếp, Q = thoát.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _record_take(cap: cv2.VideoCapture, win: str, args: argparse.Namespace) -> Path | None:
    take = _new_take_dir(args.person)
    writer = cv2.VideoWriter(str(take / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (VIDEO_W, VIDEO_H))
    samples, stamps = [], []
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        now = (time.perf_counter() - t0) * 1000
        if not ok:
            break
        r, g, b = roi_mean(frame)
        samples.append({"t": round(now, 3), "r": r, "g": g, "b": b})
        stamps.append(round(now, 3))
        writer.write(cv2.resize(frame, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA))
        left = args.seconds - now / 1000
        cv2.imshow(win, _draw_guide(frame, f"Giu yen mat... con {max(0, math.ceil(left))} s"))
        cv2.waitKey(1)
        if left <= 0:
            break
    writer.release()
    cv2.imshow(win, _draw_guide(frame, "Xong. Nhap so mach trong cua so lenh."))
    cv2.waitKey(1)
    refs = _ask_reference()
    if not refs:
        for p in take.iterdir():
            p.unlink()
        take.rmdir()
        print("  Đã bỏ take.")
        return None
    _write_take(take, samples, stamps, refs, args, source="webcam")
    est = estimate_heart_rate([RgbSample(**s) for s in samples if s["t"] <= APP_SECONDS * 1000])
    fps = (len(stamps) - 1) / (stamps[-1] / 1000) if len(stamps) > 1 else 0
    print(f"  Camera (giống app): {_fmt_bpm(est.bpm)} lần/phút, chất lượng {est.quality:.2f}; "
          f"máy đo {np.mean(refs):.0f}; camera thực tế {fps:.1f} khung/giây")
    return take


def _write_take(take: Path, samples, stamps, refs, args, source: str) -> None:
    (take / "samples_app_roi.jsonl").write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")
    (take / "frame_ms.json").write_text(json.dumps(stamps), encoding="utf-8")
    meta = {
        "person": args.person,
        "ref_bpm_readings": refs,
        "ref_bpm": float(np.mean(refs)),
        "ref_device": args.ref_device,
        "light": args.light,
        "activity": args.activity,
        "note": args.note,
        "source": source,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }
    (take / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_import(args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Không đọc được video {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    take = _new_take_dir(args.person)
    writer = cv2.VideoWriter(str(take / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (VIDEO_W, VIDEO_H))
    samples, stamps, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = round(i * 1000 / fps, 3)
        i += 1
        if t > args.seconds * 1000:
            break
        r, g, b = roi_mean(frame)
        samples.append({"t": t, "r": r, "g": g, "b": b})
        stamps.append(t)
        writer.write(cv2.resize(frame, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA))
    writer.release()
    if len(samples) < 2:
        sys.exit("Video quá ngắn.")
    _write_take(take, samples, stamps, args.ref, args, source=f"file:{Path(args.video).name}")
    print(f"Đã nhập {len(samples)} khung ({len(samples) / fps:.1f} s) vào {_rel(take)}")


# ----------------------------------------------------------------------------- variants

def _load_app_samples(take: Path) -> list[RgbSample]:
    lines = (take / "samples_app_roi.jsonl").read_text(encoding="utf-8").splitlines()
    return [RgbSample(**json.loads(x)) for x in lines if x.strip()]


def _skin_samples(take: Path) -> list[RgbSample] | None:
    """Skin-coloured pixels (YCrCb, Chai & Ngan 1999) inside the app's oval face guide.

    Needs no face-detection model (OpenCV 5 dropped the Haar cascades), and drops hair,
    background and eyes that the fixed box picks up when the face is off-centre.
    """
    video = take / "video.avi"
    if not video.exists():
        return None
    stamps = json.loads((take / "frame_ms.json").read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(video))
    oval = None
    out: list[RgbSample] = []
    for t in stamps:
        ok, frame = cap.read()
        if not ok or t > APP_SECONDS * 1000:
            break
        if oval is None:
            h, w = frame.shape[:2]
            oval = np.zeros((h, w), np.uint8)
            cv2.ellipse(oval, (w // 2, int(h * 0.42)), (int(w * 0.17), int(h * 0.32)), 0, 0, 360, 255, -1)
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))
        mask = cv2.bitwise_and(skin, oval) > 0
        if mask.sum() < 400:
            continue
        m = frame[mask].mean(axis=0)
        out.append(RgbSample(t=t, r=float(m[2]), g=float(m[1]), b=float(m[0])))
    cap.release()
    n = sum(1 for t in stamps if t <= APP_SECONDS * 1000)
    return out if n and len(out) / n >= 0.5 else None


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _fmt_bpm(v: float) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.0f}"


def _stats(rows: list[dict], key: str) -> dict:
    pairs = [(r["ref"], r[key]["bpm"]) for r in rows if r.get(key) and not math.isnan(r[key]["bpm"])]
    if not pairs:
        return {"n": 0}
    ref = np.array([p[0] for p in pairs])
    est = np.array([p[1] for p in pairs])
    err = est - ref
    out = {
        "n": len(pairs),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "within5": float((np.abs(err) <= 5).mean()),
        "within10": float((np.abs(err) <= 10).mean()),
    }
    if len(pairs) >= 3 and ref.std() > 0 and est.std() > 0:
        out["pearson_r"] = float(np.corrcoef(ref, est)[0, 1])
    return out


def cmd_eval(args: argparse.Namespace) -> None:
    takes = sorted(p for p in OUT.iterdir() if (p / "meta.json").exists()) if OUT.exists() else []
    if not takes:
        sys.exit(f"Chưa có take nào trong {_rel(OUT)}. Chạy 'record' trước.")
    rows = []
    for take in takes:
        meta = json.loads((take / "meta.json").read_text(encoding="utf-8"))
        samples = _load_app_samples(take)
        row = {"take": take.name, "ref": meta["ref_bpm"], "meta": meta}
        app = estimate_heart_rate([s for s in samples if s.t <= APP_SECONDS * 1000])
        full = estimate_heart_rate(samples)
        row["app"] = {"bpm": app.bpm, "quality": app.quality}
        row["app_30s"] = {"bpm": full.bpm, "quality": full.quality}
        if not args.no_skin:
            fs = _skin_samples(take)
            if fs:
                fe = estimate_heart_rate(fs)
                row["skin"] = {"bpm": fe.bpm, "quality": fe.quality}
        fps = (len(samples) - 1) / (samples[-1].t / 1000) if len(samples) > 1 and samples[-1].t else 0
        row["fps"] = fps
        rows.append(row)

    variants = ["app", "app_30s", "skin"]
    summary = {v: _stats(rows, v) for v in variants}
    accepted = [r for r in rows if r["app"]["quality"] >= QUALITY_SAVE]
    rejected = [r for r in rows if r["app"]["quality"] < QUALITY_SAVE]
    good = [r for r in rows if r["app"]["quality"] >= QUALITY_GOOD]
    gate = {
        "accepted": _stats(accepted, "app"),
        "rejected": _stats(rejected, "app"),
        "good": _stats(good, "app"),
        "accepted_off_by_more_than_10": sum(
            1 for r in accepted if not math.isnan(r["app"]["bpm"]) and abs(r["app"]["bpm"] - r["ref"]) > 10
        ),
    }
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"), "rows": rows, "summary": summary, "gate": gate}
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    md = _markdown(rows, summary, gate)
    (OUT / "report.md").write_text(md, encoding="utf-8")
    print(md)


def _markdown(rows, summary, gate) -> str:
    def s(d: dict) -> str:
        if not d.get("n"):
            return "n = 0"
        r = f", r = {d['pearson_r']:.2f}" if "pearson_r" in d else ""
        return (f"n = {d['n']}, MAE = {d['mae']:.1f}, RMSE = {d['rmse']:.1f}, lệch TB = {d['bias']:+.1f}, "
                f"trong ±5: {d['within5']:.0%}, trong ±10: {d['within10']:.0%}{r}")

    lines = [
        "# Kiểm chứng mạch bằng camera (rPPG)",
        "",
        f"{len(rows)} take. Sai số tính bằng lần/phút so với máy đo tham chiếu.",
        "",
        "| Biến thể | Kết quả |",
        "|---|---|",
        f"| app (giống hệt app: khung cố định, 20 s) | {s(summary['app'])} |",
        f"| app_30s (cùng khung, 30 s) | {s(summary['app_30s'])} |",
        f"| skin (điểm ảnh màu da trong khung oval, 20 s) | {s(summary['skin'])} |",
        "",
        "## Ngưỡng chất lượng của app",
        "",
        f"- Được phép lưu (chất lượng ≥ {QUALITY_SAVE}): {s(gate['accepted'])}",
        f"- Bị chặn (< {QUALITY_SAVE}): {s(gate['rejected'])}",
        f"- \"Tín hiệu tốt\" (≥ {QUALITY_GOOD}): {s(gate['good'])}",
        f"- Take được phép lưu nhưng lệch quá 10 lần/phút: {gate['accepted_off_by_more_than_10']}",
        "",
        "## Từng take",
        "",
        "| Take | Người | Ánh sáng | Hoạt động | Máy đo | app (chất lượng) | app_30s | skin | khung/s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        m = r["meta"]
        skin = r.get("skin")
        lines.append(
            f"| {r['take']} | {m['person']} | {m['light']} | {m['activity']} | {r['ref']:.0f} "
            f"| {_fmt_bpm(r['app']['bpm'])} ({r['app']['quality']:.2f}) | {_fmt_bpm(r['app_30s']['bpm'])} "
            f"| {_fmt_bpm(skin['bpm']) if skin else 'ít da'} | {r['fps']:.1f} |"
        )
    lines += ["", "Ít hơn khoảng 15 take thì các con số trên chỉ mang tính tham khảo.", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- cli

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def ctx(p):
        p.add_argument("--person", default="nguoi1", help="nhãn người đo (không cần tên thật)")
        p.add_argument("--ref-device", default="spo2", choices=["spo2", "huyet_ap", "dong_ho", "khac"])
        p.add_argument("--light", default="phong", help="vd: sang, phong, toi, ngoc_cua_so")
        p.add_argument("--activity", default="nghi", help="vd: nghi, sau_van_dong")
        p.add_argument("--note", default="")
        p.add_argument("--seconds", type=float, default=30.0)

    rec = sub.add_parser("record", help="ghi take từ webcam")
    ctx(rec)
    rec.add_argument("--camera", type=int, default=0)
    rec.set_defaults(func=cmd_record)

    imp = sub.add_parser("import-video", help="nhập take từ file video")
    imp.add_argument("video", type=Path)
    imp.add_argument("--ref", type=float, nargs="+", required=True, help="số mạch máy đo (1 hoặc 2 số)")
    ctx(imp)
    imp.set_defaults(func=cmd_import)

    ev = sub.add_parser("eval", help="tính sai số trên mọi take")
    ev.add_argument("--no-skin", action="store_true", help="bỏ biến thể lọc màu da (nhanh hơn)")
    ev.set_defaults(func=cmd_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
