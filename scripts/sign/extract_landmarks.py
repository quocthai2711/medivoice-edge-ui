"""Extract MediaPipe hand + upper-body landmarks from sign-language videos.

Same models and library version as the browser (models/mediapipe/*.task, mediapipe 1.2.3), so
the training data looks exactly like what the app sees live. One compressed .npz per video:

  hands  float16 (T, 2, 21, 3)  [0] = signer's LEFT hand, [1] = RIGHT; NaN when not seen
  hscore float16 (T, 2)
  pose   float16 (T, 13, 2)     POSE_KEEP points (web/src/sign/types.ts); NaN when not seen
  t      int32   (T,)           milliseconds
  wh     int32   (2,)           frame width, height

Usage (separate venv with mediapipe, see docs/NGON_NGU_KI_HIEU.md):
  python scripts/sign/extract_landmarks.py --videos <dir> --out <dir> [--workers 6] [--list files.txt]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models" / "mediapipe"
POSE_KEEP = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_SIDE = 640  # the browser camera runs ~640-1280 px; downscale big videos for speed
# every STEP-th frame (sign clips are resampled to 32 steps later; ~15 fps is plenty)
STEP = int(os.environ.get("SIGN_EXTRACT_STEP", "2"))

_hand = None
_pose = None
_offset = 0  # VIDEO mode needs increasing timestamps across the videos of one worker


def _init() -> None:
    global _hand, _pose
    import mediapipe as mp  # noqa: PLC0415

    os.environ.setdefault("GLOG_minloglevel", "2")
    v = mp.tasks.vision
    base = mp.tasks.BaseOptions
    _hand = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
        base_options=base(model_asset_path=str(MODELS / "hand_landmarker.task")),
        running_mode=v.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
    _pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
        base_options=base(model_asset_path=str(MODELS / "pose_landmarker_lite.task")),
        running_mode=v.RunningMode.VIDEO, num_poses=1))


def extract(job: tuple[str, str]) -> tuple[str, str]:
    src, dst = job
    import cv2  # noqa: PLC0415
    import mediapipe as mp  # noqa: PLC0415

    if os.path.exists(dst):
        return src, "skip"
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return src, "unreadable"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (5 <= fps <= 120):
        fps = 30.0
    global _offset
    if _hand is None:
        _init()
    hands, scores, poses, ts = [], [], [], []
    w = h = 0
    i = 0
    pr = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % STEP:
                i += 1
                continue
            h0, w0 = frame.shape[:2]
            s = min(1.0, MAX_SIDE / max(h0, w0))
            if s < 1.0:
                frame = cv2.resize(frame, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t = int(round(i * 1000.0 / fps))
            # a 5 s gap between videos: the trackers re-detect instead of following the last video
            hr = _hand.detect_for_video(img, _offset + t)
            # pose every other frame, the previous one reused in between: the same as the app
            # (web/src/sign/engine.ts), and half the cost
            pr = _pose.detect_for_video(img, _offset + t) if (i // STEP) % 2 == 0 else pr
            hh = np.full((2, 21, 3), np.nan, np.float32)
            sc = np.zeros(2, np.float32)
            for lm, hd in zip(hr.hand_landmarks or [], hr.handedness or []):
                side = 0 if hd[0].category_name == "Left" else 1
                if sc[side] >= hd[0].score:
                    continue  # two hands labelled the same: keep the surer one
                hh[side] = [[p.x, p.y, p.z] for p in lm]
                sc[side] = hd[0].score
            pp = np.full((13, 2), np.nan, np.float32)
            if pr is not None and pr.pose_landmarks:
                lm = pr.pose_landmarks[0]
                pp = np.array([[lm[k].x, lm[k].y] for k in POSE_KEEP], np.float32)
            hands.append(hh)
            scores.append(sc)
            poses.append(pp)
            ts.append(t)
            i += 1
    finally:
        cap.release()
        _offset += (ts[-1] if ts else 0) + 5000
    if not ts:
        return src, "empty"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp.npz"
    np.savez_compressed(tmp, hands=np.asarray(hands, np.float16), hscore=np.asarray(scores, np.float16),
                        pose=np.asarray(poses, np.float16), t=np.asarray(ts, np.int32), wh=np.array([w, h], np.int32))
    os.replace(tmp, dst)
    return src, f"ok {len(ts)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--list", help="text file of video paths relative to --videos (default: all videos)")
    args = ap.parse_args()
    root = Path(args.videos)
    if args.list:
        files = [root / line.strip() for line in Path(args.list).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    out = Path(args.out)
    jobs = [(str(f), str(out / f.relative_to(root).with_suffix(".npz"))) for f in files]
    print(f"{len(jobs)} videos, {args.workers} workers", flush=True)
    t0 = time.time()
    done = bad = 0
    with Pool(args.workers) as pool:
        for src, status in pool.imap_unordered(extract, jobs, chunksize=4):
            done += 1
            if not status.startswith(("ok", "skip")):
                bad += 1
                print("FAIL", status, src, flush=True)
            if done % 200 == 0:
                rate = done / (time.time() - t0)
                print(f"{done}/{len(jobs)}  {rate:.1f} videos/s  eta {(len(jobs) - done) / rate / 60:.0f} min", flush=True)
    print(f"done {done} ({bad} failed) in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
