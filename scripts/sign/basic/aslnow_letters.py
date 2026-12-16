"""ASL letters A-Z as clips, from ASLNow photos' hand landmarks placed on real bodies.

ASLNow (sid220/asl-now-fingerspelling, MIT): 2,123 photos of ASL letters by several people, each
stored as the 21 hand landmarks of MediaPipe's web hand landmarker (the app's own detector). There
is no public video data of ASL letters with landmarks small enough to use here, so every photo
becomes a short clip the recogniser can learn alongside words:

* body: head, shoulders and hips of a real ASL Citizen training clip (first frame, with sway);
* hand: the photo's hand, scaled to the body (palm = 0.27 shoulder widths, +-15 %), placed where
  fingerspelling happens (in front of the dominant shoulder, chest to chin height); it rises into
  place in 4-9 frames, is held 0.5-1.0 s with tremor and sometimes drops at the end; the arm's
  elbow and wrist points follow the hand;
* J and Z: the held hand draws the letter (J: down and hook with a wrist turn; Z: zig-zag).
* chirality: a photo whose curled fingers lie on the wrong side of the palm for a right hand
  (measured on ASL Citizen right hands) is mirrored, so every letter is a right hand; 12 % of the
  clips are signed left-handed.

ASLNow has no signer ids, so its split (80/10/10 by photo) is NOT signer-independent: letter test
numbers measure the handshape only. Writes <out>/aslnow_letters.npz (keys "<id>_hands|_pose|_t|_wh"
like convert_vsl102.py) and <out>/aslnow_index.jsonl.

  python aslnow_letters.py --aslc-index <aslc index.jsonl> --out <dir> [--per-photo 2]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

REPO = "sid220/asl-now-fingerspelling"
W, H = 640.0, 480.0  # ASLNow normalises by the webcam frame; 4:3 assumed
P_NOSE, P_LSH, P_RSH, P_LEL, P_REL, P_LWR, P_RWR, P_LHIP, P_RHIP = 0, 5, 6, 7, 8, 9, 10, 11, 12


def curl_side(px: np.ndarray) -> float:
    """Signed offset of the fingertips and middle joints from the palm plane, along
    (index knuckle - wrist) x (little knuckle - wrist). Its sign tells a right hand from a left
    one (curled fingers lie on the palm side); px: (21, 3) in pixels."""
    n = np.cross(px[5] - px[0], px[17] - px[0])
    nn = np.linalg.norm(n)
    if nn < 1e-9:
        return 0.0
    n /= nn
    palm = np.linalg.norm(px[9] - px[0]) + 1e-9
    pts = px[[4, 6, 8, 10, 12, 14, 16, 18, 20]] - px[0]
    return float((pts @ n).mean() / palm)


def load_aslnow(cache: Path) -> list[tuple[str, str, np.ndarray]]:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    root = Path(snapshot_download(REPO, repo_type="dataset", local_dir=str(cache), allow_patterns=["*/*.json"]))
    out = []
    for f in sorted(root.glob("*/*.json")):
        try:
            pts = json.loads(f.read_text(encoding="utf-8"))
            a = np.array([[p["x"] * W, p["y"] * H, p["z"] * W] for p in pts], np.float64)
        except (ValueError, KeyError, TypeError):
            continue
        if a.shape == (21, 3) and np.isfinite(a).all():
            out.append((f.stem, f.parent.name.upper(), a))
    return out


def bodies(aslc_index: Path, n: int, rng: random.Random) -> list[tuple[np.ndarray, np.ndarray]]:
    """(pose (13, 2) in pixels, wh) of the first frame of random ASL Citizen training clips."""
    recs = [json.loads(l) for l in aslc_index.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r["split"] == "train"]
    rng.shuffle(recs)
    packs: dict[str, np.lib.npyio.NpzFile] = {}
    out = []
    for r in recs:
        file, key = r["path"].split("#", 1)
        z = packs.setdefault(file, np.load(file))
        pose = z[f"{key}_pose"].astype(np.float64)
        wh = z[f"{key}_wh"].astype(np.float64)
        ok = ~np.isnan(pose[:, [P_NOSE, P_LSH, P_RSH, P_LHIP, P_RHIP], 0]).any(axis=1)
        if not ok.any():
            continue
        p = pose[int(np.argmax(ok))].copy()
        p[:, 0] *= wh[0]
        p[:, 1] *= wh[1]
        out.append((p, wh))
        if len(out) >= n:
            break
    return out


def right_hand_sign(aslc_index: Path, rng: random.Random, n: int = 400) -> tuple[float, float]:
    """Share of ASL Citizen right-slot / left-slot hands with a positive curl side."""
    recs = [json.loads(l) for l in aslc_index.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(recs)
    packs: dict[str, np.lib.npyio.NpzFile] = {}
    pos = {0: [], 1: []}
    for r in recs[:n]:
        file, key = r["path"].split("#", 1)
        z = packs.setdefault(file, np.load(file))
        hands = z[f"{key}_hands"].astype(np.float64)
        w = float(z[f"{key}_wh"][0])
        h = float(z[f"{key}_wh"][1])
        for s in (0, 1):
            for fr in hands[:, s]:
                if np.isnan(fr[0, 0]):
                    continue
                px = fr * [w, h, w]
                c = curl_side(px)
                if abs(c) > 0.05:
                    pos[s].append(c > 0)
    return float(np.mean(pos[1])) if pos[1] else 0.5, float(np.mean(pos[0])) if pos[0] else 0.5


def rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def make_clip(hand_px: np.ndarray, letter: str, body: tuple[np.ndarray, np.ndarray], rng: random.Random, left: bool) -> dict:
    pose0, wh = body
    w, h = float(wh[0]), float(wh[1])
    ls, rs = pose0[P_LSH], pose0[P_RSH]
    mid = (ls + rs) / 2
    unit = float(np.linalg.norm(ls - rs)) or 0.25 * w
    sh = ls if left else rs  # the signing shoulder (signer's own side)
    out_dir = (sh - mid) / (np.linalg.norm(sh - mid) + 1e-9)  # away from the body midline, image px
    up = np.array([0.0, -1.0])
    # hand in its own frame: wrist at 0, palm length 1
    hp = hand_px - hand_px[0]
    palm = np.linalg.norm(hp[9, :2]) + 1e-9
    hp = hp / palm
    if left:
        hp[:, 0] *= -1  # a left hand is the mirror image
    hp[:, :2] = hp[:, :2] @ rot2(rng.gauss(0, 0.15)).T
    scale = 0.27 * unit * rng.uniform(0.85, 1.15)
    target = sh + out_dir * rng.uniform(-0.15, 0.35) * unit + up * rng.uniform(-0.25, 0.55) * unit
    rise, hold = rng.randint(4, 9), rng.randint(15, 30)
    drop = rng.randint(3, 7) if rng.random() < 0.5 else 0
    T = rise + hold + drop
    start = target - up * rng.uniform(0.9, 1.5) * unit + out_dir * rng.uniform(-0.1, 0.2) * unit
    hands = np.full((T, 2, 21, 3), np.nan)
    pose = np.repeat(pose0[None], T, axis=0)
    sway = np.cumsum(np.array([[rng.gauss(0, 0.004), rng.gauss(0, 0.003)] for _ in range(T)]), axis=0) * unit
    for k in range(T):
        if k < rise:
            u = (k + 1) / rise
            u = u * u * (3 - 2 * u)
            pos = start + (target - start) * u
        elif k < rise + hold:
            pos = target + np.array([rng.gauss(0, 0.008), rng.gauss(0, 0.008)]) * unit
        else:
            u = (k - rise - hold + 1) / max(1, drop)
            pos = target - up * u * 0.9 * unit
        ang = 0.0
        if letter in ("J", "Z") and rise + 2 <= k < rise + hold:
            u = min(1.0, (k - rise - 2) / max(1, hold - 6))
            if letter == "J":  # little finger draws a J: down, then hook toward the body with a wrist turn
                d = np.array([0.0, 0.25]) * min(1.0, u / 0.6)
                if u > 0.6:
                    v = (u - 0.6) / 0.4
                    d = d - out_dir * 0.15 * v + up * 0.08 * v * v
                pos = pos + d * unit
                ang = -math.copysign(1.1 * u, out_dir[0])
            else:  # index draws a Z (from the signer's view): right, down-left, right
                pts = np.array([[-0.15, 0.0], [0.15, 0.0], [-0.15, 0.25], [0.15, 0.25]])
                seg = min(2, int(u * 3))
                f = u * 3 - seg
                p = pts[seg] + (pts[seg + 1] - pts[seg]) * f
                # +x of the drawing = toward the signer's right = image -x for a camera facing them
                pos = pos + np.array([-p[0], p[1]]) * unit
        R = rot2(ang)
        pts2 = (hp[:, :2] @ R.T) * scale + pos + sway[k]
        dz = hp[:, 2] * scale / w
        slot = 0 if left else 1
        hands[k, slot, :, 0] = pts2[:, 0] / w
        hands[k, slot, :, 1] = pts2[:, 1] / h
        hands[k, slot, :, 2] = dz
        # body follows: sway, signing wrist on the hand, elbow below and outside it, other arm at rest
        pose[k] = pose0 + sway[k]
        wr, el = (P_LWR, P_LEL) if left else (P_RWR, P_REL)
        owr, oel = (P_RWR, P_REL) if left else (P_LWR, P_LEL)
        pose[k, wr] = pts2[0]
        pose[k, el] = sh + (pts2[0] - sh) * 0.15 + out_dir * 0.35 * unit - up * 0.85 * unit
        osh = rs if left else ls
        ohip = pose0[P_RHIP if left else P_LHIP]
        pose[k, oel] = osh + (ohip - osh) * 0.55 + (osh - mid) / (np.linalg.norm(osh - mid) + 1e-9) * 0.1 * unit
        pose[k, owr] = ohip + (osh - mid) / (np.linalg.norm(osh - mid) + 1e-9) * 0.05 * unit
    t = (np.arange(T) * 1000.0 / 30.0).astype(np.int32)
    pn = pose.copy()
    pn[..., 0] /= w
    pn[..., 1] /= h
    return {"hands": hands.astype(np.float16), "pose": pn.astype(np.float16), "t": t, "wh": np.array([w, h], np.int32)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aslc-index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-photo", type=int, default=2, help="clips per training photo (val/test: 1)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    photos = load_aslnow(out / "aslnow_raw")
    print(f"ASLNow photos: {len(photos)}", collections.Counter(l for _, l, _ in photos).most_common(3), flush=True)
    r_pos, l_pos = right_hand_sign(Path(args.aslc_index), rng)
    print(f"curl side > 0: ASL Citizen right hands {r_pos:.0%}, left hands {l_pos:.0%}", flush=True)
    right_positive = r_pos >= 0.5
    sides = [curl_side(p) for _, _, p in photos]
    mirrored = 0
    for i, (sid, lab, p) in enumerate(photos):
        if abs(sides[i]) > 0.05 and (sides[i] > 0) != right_positive:
            q = p.copy()
            q[:, 0] = -q[:, 0]
            photos[i] = (sid, lab, q)
            mirrored += 1
    print(f"mirrored to right hands: {mirrored}/{len(photos)}", flush=True)
    body = bodies(Path(args.aslc_index), 300, rng)
    order = list(range(len(photos)))
    rng.shuffle(order)
    n = len(order)
    split_of = {}
    for k, i in enumerate(order):
        split_of[i] = "test" if k < 0.1 * n else ("val" if k < 0.2 * n else "train")
    arrays, rows = {}, []
    for i, (sid, lab, p) in enumerate(photos):
        sp = split_of[i]
        for j in range(args.per_photo if sp == "train" else 1):
            c = make_clip(p, lab, rng.choice(body), rng, left=rng.random() < 0.12)
            key = f"n{i}_{j}"
            for k2, v in c.items():
                arrays[f"{key}_{k2}"] = v
            rows.append({"path": f"{out / 'aslnow_letters.npz'}#{key}", "label": lab, "split": sp, "signer": "", "start": 0, "end": -1,
                         "source": "aslnow", "photo": sid})
    np.savez(out / "aslnow_letters.npz", **arrays)
    (out / "aslnow_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"letter clips: {len(rows)}", collections.Counter(r["split"] for r in rows), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
