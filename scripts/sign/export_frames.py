"""Export landmark clips of an index as FrameObs JSON (web/src/sign/types.ts) so the
TypeScript recognisers (DTW classifier) can be evaluated on real data in Node.

  python scripts/sign/export_frames.py --index index.jsonl --out frames.json [--source viesign]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load_clip  # noqa: E402


def frames_of(c: dict) -> list[dict]:
    H, P, t, wh = c["hands"].astype(np.float32), c["pose"].astype(np.float32), c["t"], c["wh"]
    out = []
    for i in range(len(t)):
        hands = []
        for s, side in ((0, "L"), (1, "R")):
            if not np.isnan(H[i, s, 0, 0]):
                hands.append({"side": side, "score": 0.9, "lm": np.round(H[i, s], 4).tolist()})
        pose = None if np.isnan(P[i, 0, 0]) else np.round(P[i], 4).tolist()
        out.append({"t": int(t[i]), "w": int(wh[0]), "h": int(wh[1]), "hands": hands, "pose": pose})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source")
    args = ap.parse_args()
    clips = []
    for line in Path(args.index).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if args.source and r.get("source") != args.source:
            continue
        c = load_clip(r)
        if c is None:
            continue
        clips.append({"label": r["label"], "split": r["split"], "signer": r.get("signer", ""), "frames": frames_of(c)})
    Path(args.out).write_text(json.dumps(clips, ensure_ascii=False), encoding="utf-8")
    print(len(clips), "clips ->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
