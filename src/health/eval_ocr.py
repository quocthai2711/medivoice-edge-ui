"""Evaluate the BP-monitor photo reader.

    .venv\\Scripts\\python.exe -m src.health.eval_ocr --n 300            # held-out synthetic set
    .venv\\Scripts\\python.exe -m src.health.fetch_real --out <dir>      # real photos (Wikimedia Commons)
    .venv\\Scripts\\python.exe -m src.health.eval_ocr --real <dir>       # labelled real photos

Real photos: a folder of images plus labels.jsonl lines
{"file": "x.jpg", "systolic": 120, "diastolic": 80, "pulse": 70}.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np


def _score(items, reader, dump_dir: Path | None = None):
    rows = []
    for img_bytes, lab in items:
        res = reader(img_bytes)
        got = (res["systolic"], res["diastolic"], res["pulse"])
        exp = (lab["systolic"], lab["diastolic"], lab.get("pulse"))
        rows.append({"label": lab, "res": res, "exact": got == exp,
                     "fields": [g == e for g, e in zip(got, exp)]})
        if dump_dir is not None and got != exp:
            dump_dir.mkdir(parents=True, exist_ok=True)
            name = lab.get("file") or f"{lab.get('index', len(rows)):04d}.jpg"
            (dump_dir / Path(name).name).write_bytes(img_bytes)
    n = len(rows)
    ms = [r["res"]["ms"] for r in rows]
    acc = lambda sel: (sum(r["exact"] for r in sel) / len(sel)) if sel else float("nan")  # noqa: E731
    accepted = [r for r in rows if not r["res"]["needs_retake"]]
    by_conf = {}
    for c in ("high", "medium", "low"):
        sel = [r for r in rows if r["res"]["confidence"] == c]
        by_conf[c] = {"n": len(sel), "exact": round(acc(sel), 4) if sel else None}
    wrong_high = sum(1 for r in rows if r["res"]["confidence"] == "high" and not r["exact"])
    summary = {
        "n": n,
        "exact_match_all3": round(acc(rows), 4),
        "field_acc": {f: round(sum(r["fields"][i] for r in rows) / n, 4)
                      for i, f in enumerate(("systolic", "diastolic", "pulse"))},
        "sys_dia_exact": round(sum(r["fields"][0] and r["fields"][1] for r in rows) / n, 4),
        "coverage_not_retake": round(len(accepted) / n, 4),
        "exact_among_accepted": round(acc(accepted), 4) if accepted else None,
        "by_confidence": by_conf,
        "wrong_but_high_confidence": wrong_high,
        "latency_ms": {"p50": round(statistics.median(ms), 1), "p95": round(float(np.percentile(ms, 95)), 1),
                       "max": round(max(ms), 1)},
        # CPU time of the reading thread: what the wall time would be on an idle machine
        # (minus a few ms of OpenCV worker threads)
        "cpu_ms": ({"p50": round(statistics.median(cpu), 1), "p95": round(float(np.percentile(cpu, 95)), 1)}
                   if (cpu := [r["res"].get("cpu_ms") for r in rows if r["res"].get("cpu_ms") is not None]) else None),
    }
    def group(r):
        return r["label"].get("difficulty") or r["label"].get("source", "real")

    by_diff = {}
    for dname in sorted({group(r) for r in rows}):
        sel = [r for r in rows if group(r) == dname]
        by_diff[dname] = {"n": len(sel), "exact": round(acc(sel), 4),
                          "sys_dia": round(sum(r["fields"][0] and r["fields"][1] for r in sel) / len(sel), 4),
                          "high": sum(r["res"]["confidence"] == "high" for r in sel),
                          "wrong_high": sum(r["res"]["confidence"] == "high" and not r["exact"] for r in sel),
                          "retake_rate": round(sum(r["res"]["needs_retake"] for r in sel) / len(sel), 4)}
    summary["by_group"] = by_diff
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--real", type=str, default=None)

    ap.add_argument("--dump", type=str, default=None, help="write failures here")
    ap.add_argument("--out", type=str, default=None, help="write summary JSON here")
    ap.add_argument("--cache", type=str, default=None, help="cache the generated synthetic set here")
    args = ap.parse_args(argv)

    from .bp_ocr import read_bp_monitor

    def reader(b):
        return read_bp_monitor(b)

    if args.real:
        root = Path(args.real)
        items = []
        for line in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                lab = json.loads(line)
                items.append(((root / lab["file"]).read_bytes(), lab))
    else:
        cache = Path(args.cache) / f"synth_{args.seed}_{args.n}" if args.cache else None
        if cache is not None and (cache / "labels.jsonl").exists():
            items = []
            for line in (cache / "labels.jsonl").read_text(encoding="utf-8").splitlines():
                lab = json.loads(line)
                items.append(((cache / lab["file"]).read_bytes(), lab))
        else:
            from .synth_lcd import make_eval_set
            t = time.perf_counter()
            items = make_eval_set(args.n, seed=args.seed)
            print(f"generated {len(items)} synthetic photos in {time.perf_counter() - t:.1f}s")
            if cache is not None:
                cache.mkdir(parents=True, exist_ok=True)
                with open(cache / "labels.jsonl", "w", encoding="utf-8") as fh:
                    for b, lab in items:
                        lab["file"] = f"{lab['index']:04d}.jpg"
                        (cache / lab["file"]).write_bytes(b)
                        fh.write(json.dumps(lab, ensure_ascii=False) + "\n")
    reader(items[0][0])  # warm-up
    summary, _ = _score(items, reader, Path(args.dump) if args.dump else None)
    summary["set"] = args.real or f"synthetic n={args.n} seed={args.seed}"
    summary["method"] = "cv-seven-segment"
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
