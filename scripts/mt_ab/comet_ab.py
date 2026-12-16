"""COMET-22 (Unbabel/wmt22-comet-da; local checkpoint, offline, CPU) for before/after sets.

    comet_ab.py <jobs.json> <scores.json> [--batch 8]

jobs.json comes from comet_jobs.py. Identical (source, hypothesis, reference) triples are scored
once. Prints the system score (mean segment score x 100) of every job for ALL / DEV (even
index) / TEST (odd index). Loads a 2.3 GB model: run it through the shared model lock.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

LIB = r"D:\QBao projects\_tmp\cometlib"
CKPT = r"D:\QBao projects\_tmp\comet22\checkpoints\model.ckpt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    if Path(a.out).is_file():
        print(f"{a.out} exists: nothing to do")
        return 0
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # the tokenizer of xlm-roberta-large is in the project's own cache (scripts/score_eval_output.py)
    os.environ["HF_HOME"] = r"D:\QBao projects\_hf_cache"
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        os.environ.pop(name, None)
    sys.path.insert(0, LIB)
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    uniq: dict[tuple, int] = {}
    for j in jobs:
        for r in j["rows"]:
            uniq.setdefault((r["src"], r["mt"] or "", r["ref"]), len(uniq))
    data = [{"src": s, "mt": m, "ref": r} for (s, m, r) in uniq]
    order = sorted(range(len(data)), key=lambda i: len(data[i]["src"]) + len(data[i]["mt"]) + len(data[i]["ref"]))
    print(f"{len(jobs)} jobs, {len(data)} unique segments", flush=True)
    from comet import load_from_checkpoint

    t0 = time.perf_counter()
    model = load_from_checkpoint(CKPT)
    print(f"model loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()
    pred = model.predict([data[i] for i in order], batch_size=a.batch, gpus=0, progress_bar=False, length_batching=False)
    scores = [0.0] * len(data)
    for i, s in zip(order, pred.scores):
        scores[i] = float(s)
    print(f"scored in {time.perf_counter() - t0:.0f} s", flush=True)
    result = {}
    for j in jobs:
        seg = [(r["idx"], scores[uniq[(r["src"], r["mt"] or "", r["ref"])]]) for r in j["rows"]]
        row = {}
        for split, sel in (("ALL", seg), ("DEV", [x for x in seg if x[0] % 2 == 0]), ("TEST", [x for x in seg if x[0] % 2 == 1])):
            row[split] = round(100 * sum(s for _, s in sel) / len(sel), 2) if sel else None
            row[f"n_{split}"] = len(sel)
        result[j["name"]] = row
        print(f"{j['name']:42s} ALL {row['ALL']} (n={row['n_ALL']})  DEV {row['DEV']}  TEST {row['TEST']}", flush=True)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
