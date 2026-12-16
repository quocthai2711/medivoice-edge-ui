"""Convert the Korean Sign Language pose dictionary (huggingface.co/datasets/Trotquonalize/
ksl-pose-dictionary-poc, CC BY-NC-SA 4.0: NIASL2021 gloss clips + the National Institute of
Korean Language sign dictionary, OpenPose-137 keypoints) into packed landmark clips + an index.

Each word has ONE example per source. Words found in both sources were signed by different
people, so they make the honest test: train on everything except the dictionary example of
those shared words; validate / test on half each of those held-out examples.

  python scripts/sign/convert_ksl_dict.py --root <KSL_dict dir> --out <dir> --index index.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

# OpenPose BODY_25 -> POSE_KEEP order (nose, l-eye, r-eye, mouth-l, mouth-r, l-sh, r-sh, l-el,
# r-el, l-wr, r-wr, l-hip, r-hip). BODY_25 has no mouth corners: the nose stands in.
B25 = [0, 16, 15, 0, 0, 5, 2, 6, 3, 7, 4, 12, 9]


def norm_gloss(g: str) -> str:
    g = unicodedata.normalize("NFC", g).strip()
    while g and g[-1].isdigit():  # "지역1" -> "지역" (homonym numbering)
        g = g[:-1]
    return g


def to_clip(lm: dict, w: float, h: float, fps: float) -> dict | None:
    pose = np.asarray(lm.get("pose") or [], np.float32)
    rh = np.asarray(lm.get("right_hand") or lm.get("hand_right") or [], np.float32)
    lh = np.asarray(lm.get("left_hand") or lm.get("hand_left") or [], np.float32)
    T = min(len(pose), len(rh), len(lh))
    if T < 4:
        return None
    pose, rh, lh = pose[:T].reshape(T, 25, 3), rh[:T].reshape(T, 21, 3), lh[:T].reshape(T, 21, 3)
    hands = np.full((T, 2, 21, 3), np.nan, np.float32)
    for s, hh in ((0, lh), (1, rh)):
        ok = hh[:, :, 2].mean(axis=1) > 0.25
        xy = hh[:, :, :2] / [w, h]
        hands[ok, s, :, :2] = xy[ok]
        hands[ok, s, :, 2] = 0.0  # no depth in OpenPose
    p = pose[:, B25]
    pk = np.full((T, 13, 2), np.nan, np.float32)
    okp = p[:, 5, 2] * p[:, 6, 2] > 0
    pk[okp] = (p[okp, :, :2] / [w, h])
    return {"hands": hands.astype(np.float16), "pose": pk.astype(np.float16),
            "t": (np.arange(T) * 1000.0 / (fps or 30.0)).astype(np.int32), "wh": np.array([int(w), int(h)], np.int32)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", required=True)
    args = ap.parse_args()
    root = Path(args.root) / "data"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    packed = out / "ksl_clips.npz"
    arrays: dict[str, np.ndarray] = {}
    items: list[dict] = []
    for src, folder in (("niasl", "niasl_keypoints"), ("sldict", "sldict_keypoints")):
        for f in sorted((root / folder).glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            gloss = norm_gloss(d.get("gloss_base") or d.get("gloss") or "")
            if not gloss:
                continue
            lm = d.get("landmarks") or {}
            w = float(d.get("width") or 0)
            h = float(d.get("height") or 0)
            if not w or not h:
                # NIASL clips carry no size: infer the frame from the largest coordinates
                xs = np.asarray(lm.get("pose") or [[0] * 75], np.float32).reshape(-1, 3)
                mx = float(np.nanmax(xs[:, 0])) if xs.size else 0
                w, h = (1920.0, 1080.0) if mx > 1000 else (1280.0, 720.0) if mx > 2 else (1.0, 1.0)
            c = to_clip(lm, w, h, float(d.get("fps") or 30.0))
            if c is None:
                continue
            key = f"k{len(items)}"
            for name, v in c.items():
                arrays[f"{key}_{name}"] = v
            items.append({"path": f"{packed}#{key}", "label": gloss, "source": src})
    np.savez(packed, **arrays)
    by_label: dict[str, set[str]] = {}
    for it in items:
        by_label.setdefault(it["label"], set()).add(it["source"])
    shared = sorted(l for l, s in by_label.items() if len(s) > 1)
    rng = random.Random(7)
    rng.shuffle(shared)
    val_words = set(shared[: len(shared) // 2])
    test_words = set(shared[len(shared) // 2:])
    rows = []
    for it in items:
        split = "train"
        if it["source"] == "sldict" and it["label"] in val_words:
            split = "val"
        elif it["source"] == "sldict" and it["label"] in test_words:
            split = "test"
        rows.append({"path": it["path"], "label": it["label"], "split": split, "signer": it["source"], "start": 0, "end": -1, "source": "ksl"})
    Path(args.index).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} clips, {len(by_label)} words, {len(shared)} in both sources, {dict(Counter(r['split'] for r in rows))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
