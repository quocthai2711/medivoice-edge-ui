"""Prompt-evaluation threads of HY-MT measured on the PRODUCTION path (PairEngines.translate:
real prompts with examples, guard, and llama.cpp's own prefix reuse between sentences).

    llm_threads_prod.py --direction vi-zh --split test --n 40 --grid 4:4,4:12

Every sentence is translated under every setting, never twice in a row: in pass k sentence i
runs under setting (i + k) % len(grid), so each setting sees every sentence once and always
follows a different sentence (the same prefix reuse as in a conversation). Leave-one-out by
id. Reports mean / median per setting and whether the outputs are identical.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402,F401  (repository root on sys.path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", default="vi-zh")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--grid", default="4:4,4:12")
    a = ap.parse_args()
    from src.pipeline.pairs import PairEngines, load_config
    from src.pipeline.pairs.samples import load_samples

    src, tgt = a.direction.split("-")
    cfg = load_config()
    cfg["mt"].pop("repeat_cache", None)
    eng = PairEngines(cfg)
    name, tr = eng._mt(src, tgt)
    tr.load()
    llm = tr._llm
    pair = "vi_zh" if "zh" in (src, tgt) else "vi_ko"
    rows = [r for i, r in enumerate(load_samples(pair)) if i % 2 == (1 if a.split == "test" else 0)][: a.n]
    grid = [tuple(int(v) for v in g.split(":")) for g in a.grid.split(",")]
    eng.translate(rows[-1][src], src, tgt, exclude_ids={rows[-1]["id"]})  # warm
    times = {g: [] for g in grid}
    texts = {g: {} for g in grid}
    for k in range(len(grid)):
        for i, r in enumerate(rows):
            g = grid[(i + k) % len(grid)]
            llm._ctx.set_n_threads(g[0], g[1])
            t = time.perf_counter()
            out = eng.translate(r[src], src, tgt, exclude_ids={r["id"]})
            times[g].append((time.perf_counter() - t) * 1000)
            texts[g][r["id"]] = out["text"]
    base = statistics.fmean(times[grid[0]])
    print(f"# {name} {a.direction} {a.split} n={len(rows)} guard={eng._guard_mode(src, tgt)}")
    for g in grid:
        m = statistics.fmean(times[g])
        print(f"threads gen={g[0]} batch={g[1]}: mean {m:7.0f} ms  median {statistics.median(times[g]):7.0f} ms  "
              f"p90 {mtscore.pct(times[g], .9)}  rel {m / base:.2f}  (n={len(times[g])})", flush=True)
    same = sum(1 for r in rows if len({texts[g][r["id"]] for g in grid}) == 1)
    print(f"outputs identical across settings: {same}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
