"""Benchmark several trained sign models (ONNX, as the app runs them) on the same test clips.

Every model is scored only on the test clips whose label it knows, per data source, two ways:
  - "own": the prediction is restricted to the classes of that source's test set (the number
    comparable with the source benchmark, e.g. VieSign-SI447 = 447 classes),
  - "full": over the model's whole vocabulary (what the app actually does).
Metrics per the VieSign-SI447 protocol: top-1, top-5, top-10, macro-F1 (own classes).
With --tta the app's test-time augmentation is used (clip + 8% trimmed at either end).

  python scripts/sign/benchmark.py --index test.jsonl --model name=model.onnx[@labels.json] ... [--tta] [--md out.md]
labels: a labels.json list, or a pack .json with "labels" (default: next to the .onnx).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import clip_features  # noqa: E402
from combine_index import norm  # noqa: E402
from train import load_clip  # noqa: E402


def load_labels(onnx: Path, spec: str | None) -> list[str]:
    cands = [Path(spec)] if spec else [onnx.with_name("labels.json"), onnx.with_suffix(".json")]
    for c in cands:
        if c.exists():
            d = json.loads(c.read_text(encoding="utf-8"))
            return d["labels"] if isinstance(d, dict) else d
    raise SystemExit(f"no labels for {onnx}")


def views(c: dict, tta: bool) -> list[np.ndarray]:
    f = clip_features(c["hands"], c["pose"], c["t"], c["wh"])
    if f is None:
        return []
    out = [f]
    n = len(c["t"])
    if tta and n >= 12:
        cut = max(1, round(n * 0.08))
        for sl in (slice(cut, None), slice(0, n - cut)):
            g = clip_features(c["hands"][sl], c["pose"][sl], c["t"][sl], c["wh"])
            out.append(f if g is None else g)
    return out


def macro_f1(y: np.ndarray, p: np.ndarray, classes: np.ndarray) -> float:
    f1 = []
    for k in classes:
        tp = int(((p == k) & (y == k)).sum())
        fp = int(((p == k) & (y != k)).sum())
        fn = int(((p != k) & (y == k)).sum())
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path.onnx[@labels.json]")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--md")
    ap.add_argument("--json")
    args = ap.parse_args()
    import onnxruntime as ort  # noqa: PLC0415

    recs = [json.loads(l) for l in Path(args.index).read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r["split"] == args.split]
    clips = []
    for r in recs:
        c = load_clip(r)
        v = views(c, args.tta) if c is not None else []
        if v:
            clips.append((r.get("source", ""), norm(r["label"]), np.stack(v)))
    print(f"{len(clips)} {args.split} clips", flush=True)
    results = {}
    for spec in args.model:
        name, rest = spec.split("=", 1)
        path, _, lab = rest.partition("@")
        onnx = Path(path)
        labels = load_labels(onnx, lab or None)
        idx = {norm(l): i for i, l in enumerate(labels)}
        sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        by_src = defaultdict(list)
        for src, label, x in clips:
            if label in idx:
                by_src[src].append((idx[label], x))
        res = {}
        for src, items in sorted(by_src.items()):
            logits = []
            for _y, x in items:
                out = sess.run(None, {"x": x.astype(np.float32)})[0]
                logits.append(out.mean(0))
            L = np.stack(logits)
            Y = np.array([y for y, _ in items])
            own = np.unique(Y)
            mask = np.full(L.shape[1], -np.inf)
            mask[own] = 0
            row = {"n": int(len(Y)), "classes": int(len(own)), "vocab": len(labels)}
            for tag, M in (("own", L + mask), ("full", L)):
                order = np.argsort(-M, axis=1)
                for k in (1, 5, 10):
                    row[f"{tag}_top{k}"] = float((order[:, :k] == Y[:, None]).any(1).mean())
                row[f"{tag}_f1"] = macro_f1(Y, order[:, 0], own)
            res[src] = row
            print(f"{name:28s} {src:12s} n={row['n']:5d} cls={row['classes']:4d} | own top1 {row['own_top1']:.3f} top5 {row['own_top5']:.3f} "
                  f"top10 {row['own_top10']:.3f} F1 {row['own_f1']:.3f} | full({len(labels)}) top1 {row['full_top1']:.3f} top5 {row['full_top5']:.3f}", flush=True)
        allY = sum(r["n"] for r in res.values())
        res["_all"] = {"n": allY, "full_top1": sum(r["full_top1"] * r["n"] for r in res.values()) / max(1, allY),
                       "own_top1": sum(r["own_top1"] * r["n"] for r in res.values()) / max(1, allY)}
        print(f"{name:28s} ALL          n={allY:5d}           | own top1 {res['_all']['own_top1']:.3f} | full top1 {res['_all']['full_top1']:.3f}", flush=True)
        results[name] = res
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.md:
        lines = ["| Mô hình | Nguồn | n | Lớp | Top-1 | Top-5 | Top-10 | Macro-F1 | Top-1 cả từ điển |", "|---|---|---|---|---|---|---|---|---|"]
        for name, res in results.items():
            for src, r in res.items():
                if src == "_all":
                    continue
                lines.append(f"| {name} | {src} | {r['n']} | {r['classes']} | {r['own_top1']:.1%} | {r['own_top5']:.1%} | {r['own_top10']:.1%} | {r['own_f1']:.3f} | {r['full_top1']:.1%} ({r['vocab']}) |")
            a = res["_all"]
            lines.append(f"| {name} | **tất cả** | {a['n']} | | {a['own_top1']:.1%} | | | | {a['full_top1']:.1%} |")
        Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
