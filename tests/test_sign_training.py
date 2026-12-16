"""Sign-model training tools (scripts/sign/): safe loading of downloaded skeleton files, the
model input, and a tiny end-to-end training run that exports ONNX."""

from __future__ import annotations

import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sign"))

import convert_vsl102  # noqa: E402
from features import DIM, T_OUT, clip_features, dominant_side  # noqa: E402


def _clip(T: int = 20, seed: int = 0, move_side: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    base[:, 2] = rng.normal(0, 0.02, 21)
    hands = np.full((T, 2, 21, 3), np.nan, np.float32)
    for i in range(T):
        hands[i, move_side] = base + [0.01 * i, 0.005 * i, 0]
        hands[i, 1 - move_side] = base + [-0.2, 0.1, 0]
    pose = np.tile(np.array([[0.5, 0.2]] * 13, np.float32), (T, 1, 1))
    pose[:, 5] = [0.62, 0.45]  # left shoulder (image right in a raw frame)
    pose[:, 6] = [0.38, 0.45]
    return {"hands": hands, "pose": pose, "t": np.arange(T) * 33, "wh": np.array([640, 480])}


def test_restricted_unpickler_refuses_code() -> None:
    class Evil:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwned",))

    with pytest.raises(pickle.UnpicklingError):
        convert_vsl102._NumpyOnly(io.BytesIO(pickle.dumps(Evil()))).load()


def test_legacy_dict_sample_is_read() -> None:
    a = np.random.default_rng(0).normal(size=(30, 75, 3)).astype(np.float32)
    buf = io.BytesIO()
    np.save(buf, {"keypoints": a, "label": 7}, allow_pickle=True)
    got, label = convert_vsl102.read_sample(buf.getvalue())
    assert label == 7 and got.shape == (30, 75, 3) and np.allclose(got, a)
    clip = convert_vsl102.to_clip(np.zeros((30, 75, 3), np.float32))
    assert np.isnan(clip["hands"].astype(np.float32)).all()  # zeros = not detected


def test_model_input_shape_and_invariance() -> None:
    c = _clip()
    f = clip_features(**c)
    assert f.shape == (T_OUT, DIM) and np.isfinite(f).all()
    # the same clip shifted in the frame gives the same input (body-relative coordinates)
    c2 = {**c, "hands": c["hands"] + [0.05, 0.03, 0], "pose": c["pose"] + [0.05, 0.03]}
    assert np.abs(clip_features(**c2) - f).max() < 1e-4
    # the moving hand is the dominant one, whichever side it is
    assert dominant_side(_clip(move_side=0)["hands"]) == 0
    assert dominant_side(_clip(move_side=1)["hands"]) == 1


def test_tiny_training_run_exports_onnx(tmp_path: Path) -> None:
    import train  # noqa: PLC0415

    rows = []
    for k in range(18):
        c = _clip(seed=k % 3, move_side=1)
        p = tmp_path / f"c{k}.npz"
        np.savez(p, hands=c["hands"].astype(np.float16), pose=c["pose"].astype(np.float16), t=c["t"].astype(np.int32), wh=c["wh"].astype(np.int32))
        rows.append({"path": str(p), "label": f"W{k % 3}", "split": ["train", "train", "val", "test"][k % 4] if k >= 6 else "train", "source": "x"})
    idx = tmp_path / "index.jsonl"
    idx.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "run"
    argv = sys.argv
    sys.argv = ["train.py", "--index", str(idx), "--out", str(out), "--epochs", "2", "--bs", "4", "--threads", "1", "--d", "32"]
    try:
        assert train.main() == 0
    finally:
        sys.argv = argv
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["labels"] == 3 and "x" in rep["test_by_source"]
    assert (out / "model.onnx").stat().st_size > 1000
    assert json.loads((out / "labels.json").read_text(encoding="utf-8")) == ["W0", "W1", "W2"]
