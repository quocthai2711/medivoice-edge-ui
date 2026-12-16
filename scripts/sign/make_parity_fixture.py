"""Write web/tests/fixtures/sign_parity.json: a few real landmark clips and their model input
from scripts/sign/features.py, for the TypeScript port's parity test.

  python scripts/sign/make_parity_fixture.py <clip.npz> [<clip.npz> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import clip_features  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "web" / "tests" / "fixtures" / "sign_parity.json"


def nn(a):
    return None if np.isnan(a).any() else np.round(a.astype(np.float64), 6).tolist()


clips = []
for f in sys.argv[1:]:
    d = np.load(f)
    H, P, t, wh = d["hands"].astype(np.float32), d["pose"].astype(np.float32), d["t"], d["wh"]
    feat = clip_features(H, P, t, wh)
    if feat is None:
        continue
    # the fixture stores the float32-rounded values the features were computed from
    clips.append({
        "hands": [[nn(H[i, s]) for s in range(2)] for i in range(len(t))],
        "pose": [nn(P[i]) for i in range(len(t))],
        "t": t.tolist(), "wh": wh.tolist(),
        "features": np.round(clip_features(
            np.array([[np.full((21, 3), np.nan) if x is None else x for x in fr] for fr in [[nn(H[i, s]) for s in range(2)] for i in range(len(t))]], np.float64),
            np.array([np.full((13, 2), np.nan) if x is None else x for x in [nn(P[i]) for i in range(len(t))]], np.float64), t, wh).astype(np.float64), 5).tolist(),
    })
OUT.write_text(json.dumps({"clips": clips}), encoding="utf-8")
print(len(clips), "clips ->", OUT)
