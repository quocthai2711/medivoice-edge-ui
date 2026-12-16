"""Convert the 102-class VSL skeleton set (github.com/ThanhHai151/SIGN_LANGUAGE release
sstcn-dataset-v1: MediaPipe Holistic, 30 frames x 75 joints = 33 pose + 21 left + 21 right)
into the landmark-clip format of extract_landmarks.py, and write a training index.

The legacy .npy files hold a pickled {"keypoints": array, "label": int}. They are read with a
restricted unpickler that only rebuilds numpy arrays (no other object can be created).

  python scripts/sign/convert_vsl102.py --zips <dir with data_0*.zip, test_set.zip> --classes classes.json --out <dir> --index index.jsonl
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

POSE_KEEP = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module: str, name: str):  # noqa: ANN201
        try:
            from numpy._core import multiarray  # noqa: PLC0415
        except ImportError:  # numpy < 2
            from numpy.core import multiarray  # noqa: PLC0415

        allowed = {("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        for mod in ("numpy.core.multiarray", "numpy._core.multiarray"):
            allowed[(mod, "_reconstruct")] = multiarray._reconstruct
            allowed[(mod, "scalar")] = multiarray.scalar
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"forbidden: {module}.{name}")
        return allowed[(module, name)]


def read_sample(raw: bytes) -> tuple[np.ndarray, int | None]:
    f = io.BytesIO(raw)
    version = np.lib.format.read_magic(f)
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    _shape, _fortran, dtype = reader(f)
    if dtype.hasobject:
        value = _NumpyOnly(f).load()
        if isinstance(value, np.ndarray) and value.shape == ():
            value = value.item()
        if not isinstance(value, dict) or "keypoints" not in value:
            raise ValueError("not a keypoint sample")
        a, label = np.asarray(value["keypoints"], np.float32), value.get("label")
    else:
        a, label = np.load(io.BytesIO(raw), allow_pickle=False).astype(np.float32), None
    if a.ndim == 2 and a.shape[1] == 225:
        a = a.reshape(-1, 75, 3)
    elif a.ndim == 3 and a.shape[0] == 3 and a.shape[2] == 75:
        a = a.transpose(1, 2, 0)
    if a.ndim != 3 or a.shape[1:] != (75, 3):
        raise ValueError(f"shape {a.shape}")
    return a, (int(label) if label is not None else None)


def to_clip(a: np.ndarray) -> dict:
    T = len(a)
    pose = a[:, :33, :2][:, POSE_KEEP]
    hands = np.stack([a[:, 33:54], a[:, 54:75]], axis=1)  # [left, right]
    # zeros mean "not detected" in this set
    hmiss = np.abs(hands).sum(axis=(2, 3)) < 1e-6
    hands[hmiss] = np.nan
    pmiss = np.abs(pose).sum(axis=(1, 2)) < 1e-6
    pose[pmiss] = np.nan
    return {"hands": hands.astype(np.float16), "hscore": (~hmiss).astype(np.float16), "pose": pose.astype(np.float16),
            "t": (np.arange(T) * 66).astype(np.int32), "wh": np.array([640, 480], np.int32)}


NAME = re.compile(r"sign_(\d+)_vid_(\d+)_(\d+)", re.I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--val", type=float, default=0.15)
    args = ap.parse_args()
    classes = {c["index"]: c["label"] for c in json.loads(Path(args.classes).read_text(encoding="utf-8"))["classes"]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # one packed file (tens of thousands of tiny files are slow on a hard disk)
    packed = out / "vsl102_clips.npz"
    arrays: dict[str, np.ndarray] = {}
    recs: list[dict] = []
    bad = 0
    for z in sorted(Path(args.zips).glob("*.zip")):
        is_test = "test" in z.stem.lower()
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".npy"):
                    continue
                try:
                    a, label = read_sample(zf.read(info))
                except (ValueError, pickle.UnpicklingError, EOFError):
                    bad += 1
                    continue
                m = NAME.search(info.filename)
                if label is None and m:
                    label = int(m.group(1))
                if label is None or label not in classes:
                    bad += 1
                    continue
                group = f"{m.group(1)}_{m.group(2)}" if m else info.filename
                variant = int(m.group(3)) if m else 0
                key = f"c{len(recs)}"
                for name, v in to_clip(a).items():
                    if name != "hscore":
                        arrays[f"{key}_{name}"] = v
                recs.append({"path": f"{packed}#{key}", "label": classes[label], "group": group, "variant": variant, "test": is_test})
    np.savez(packed, **arrays)
    # train / val by video group (augmented copies stay with their original); test = test_set.zip
    rng = random.Random(42)
    by_label: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        if not r["test"] and r["group"] not in by_label[r["label"]]:
            by_label[r["label"]].append(r["group"])
    val_groups = set()
    for groups in by_label.values():
        rng.shuffle(groups)
        val_groups.update(groups[: max(1, int(round(len(groups) * args.val)))])
    rows = []
    for r in recs:
        split = "test" if r["test"] else ("val" if r["group"] in val_groups else "train")
        if split != "train" and r["variant"] != 0:
            continue  # evaluate only on original recordings
        rows.append({"path": r["path"], "label": r["label"], "split": split, "signer": "", "start": 0, "end": -1})
    Path(args.index).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    from collections import Counter  # noqa: PLC0415

    print(f"{len(rows)} clips ({bad} unreadable), {len({x['label'] for x in rows})} labels, {dict(Counter(x['split'] for x in rows))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
