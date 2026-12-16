"""Average several trained runs into one ONNX model (one session in the browser), evaluate it
per source on the test split, calibrate, and install it for the app.

  python scripts/sign/ensemble.py --index index.jsonl --runs runA runB runC --out runs/ens --export-pack vsl --dataset ... --license ...
All runs must share the label list (same index and --min-train).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import DIM, T_OUT, clip_features  # noqa: E402
from train import SignNet, by_source, evaluate, export_pack, load_clip, load_index  # noqa: E402


class Mean(nn.Module):
    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # average of log-probabilities (a product of experts), returned as logits
        return torch.stack([torch.log_softmax(m(x), dim=-1) for m in self.models]).mean(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-train", type=int, default=1)
    ap.add_argument("--export-pack")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--license", default="")
    ap.add_argument("--si-source", default="")
    ap.add_argument("--tta", action="store_true", help="also report the app's test-time augmentation (clip + 8%% trimmed at either end)")
    ap.add_argument("--marks", help="basic/marks.json: runs trained with --marks; val/test clips of the listed signs get their added motion")
    ap.add_argument("--marks-pack", default="", help="pack key in --marks (default: --export-pack up to the first '_')")
    args = ap.parse_args()
    torch.set_num_threads(8)
    models, labels = [], None
    for run in args.runs:
        ck = torch.load(Path(run) / "model.pt", map_location="cpu")
        if labels is None:
            labels = ck["labels"]
        assert ck["labels"] == labels, f"{run}: different label list"
        m = SignNet(len(labels), d=ck.get("d", 192), blocks=ck.get("blocks", 4), layers=ck.get("layers", 2))
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(m)
    ens = Mean(models).eval()
    recs, labs = load_index(args.index, args.min_train)
    assert labs == labels, "index labels differ from the runs' labels"
    lab = {l: i for i, l in enumerate(labels)}
    marker = None
    if args.marks:
        from marks import Marker, load_marks  # noqa: PLC0415

        mpack = args.marks_pack or (args.export_pack or "").split("_")[0]
        bank_labels = set(load_marks(args.marks, mpack)["bank"])
        bank = [c for c in (load_clip(r) for r in recs if r["split"] == "train" and r["label"] in bank_labels) if c is not None]
        marker = Marker.for_pack(args.marks, mpack, labels, bank)
    args.marker_info = marker.info() if marker else None
    count = {"val": 0, "test": 0}
    sets = {"val": ([], [], []), "test": ([], [], [])}
    views = {"val": ([], []), "test": ([], [])}
    for r in recs:
        if r["split"] not in sets:
            continue
        c = load_clip(r)
        if c is not None and marker is not None:
            c = marker.fixed(c, lab[r["label"]], count[r["split"]])
            count[r["split"]] += 1
        f = None if c is None else clip_features(c["hands"], c["pose"], c["t"], c["wh"])
        if f is None:
            continue
        xs, ys, ss = sets[r["split"]]
        if args.tta:
            n = len(c["t"])
            cut = max(1, round(n * 0.08))
            va, vb = views[r["split"]]
            fa = clip_features(c["hands"][cut:], c["pose"][cut:], c["t"][cut:], c["wh"]) if n >= 12 else None
            fb = clip_features(c["hands"][:n - cut], c["pose"][:n - cut], c["t"][:n - cut], c["wh"]) if n >= 12 else None
            va.append(f if fa is None else fa)
            vb.append(f if fb is None else fb)
        xs.append(f)
        ys.append(lab[r["label"]])
        ss.append(r.get("source", ""))
    Xv, Yv = torch.tensor(np.stack(sets["val"][0])), torch.tensor(sets["val"][1])
    Xt, Yt, St = torch.tensor(np.stack(sets["test"][0])), torch.tensor(sets["test"][1]), sets["test"][2]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"labels": len(labels), "runs": args.runs, "marks": args.marks or None, "val": evaluate(ens, Xv, Yv), "test": evaluate(ens, Xt, Yt), "test_by_source": by_source(ens, Xt, Yt, St)}
    for i, m in enumerate(models):
        rep[f"single_{i}"] = by_source(m, Xt, Yt, St)
    if args.tta:
        class TTA(nn.Module):
            """Mean logits over the three views (as web/src/sign/neural.ts classify())."""

            def __init__(self, inner: nn.Module, a: torch.Tensor, b: torch.Tensor, full: torch.Tensor):
                super().__init__()
                self.inner, self.a, self.b, self.full = inner, a, b, full

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # x is a slice of the full-clip tensor: find its rows (same order) by position
                i = self._pos
                self._pos += len(x)
                return (self.inner(x) + self.inner(self.a[i:i + len(x)]) + self.inner(self.b[i:i + len(x)])) / 3

        tt = TTA(ens, torch.tensor(np.stack(views["test"][0])), torch.tensor(np.stack(views["test"][1])), Xt)
        tt._pos = 0
        rep["test_tta"] = evaluate(tt, Xt, Yt)
        tt._pos = 0
        rep["test_by_source_tta"] = by_source(tt, Xt, Yt, St)
        for src, m in rep["test_by_source_tta"].items():
            print(f"ensemble+TTA test[{src}] top1 {m['top1']:.3f} top5 {m['top5']:.3f} (own classes {m['top1_own']:.3f})", flush=True)
        print(f"ensemble+TTA test all top1 {rep['test_tta']['top1']:.4f} top5 {rep['test_tta']['top5']:.4f}  (no TTA {rep['test']['top1']:.4f})", flush=True)
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    for src, m in rep["test_by_source"].items():
        singles = " ".join(f"{rep[f'single_{i}'][src]['top1']:.3f}" for i in range(len(models)))
        print(f"ensemble test[{src}] top1 {m['top1']:.3f} top5 {m['top5']:.3f} (own classes {m['top1_own']:.3f}) | singles {singles}", flush=True)
    torch.onnx.export(ens, torch.zeros(1, T_OUT, DIM), str(out / "model.onnx"), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
    if args.export_pack:
        export_pack(ens, Xv, Yv, labels, rep, args, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
