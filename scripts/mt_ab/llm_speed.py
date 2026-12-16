"""Runtime settings of the GGUF translators, measured back to back in one process.

    llm_speed.py first  --backend hy-mt --warmup 0|1      first-decode cost after load
    llm_speed.py threads --backend hy-mt --n 12            (n_threads, n_threads_batch) grid
    llm_speed.py prefix --backend hy-mt --n 12             cost split: prompt eval vs generation

Prompts are the shipped example-guided prompts of the first DEV sentences (vi->zh for HY-MT,
ko->vi / vi->ko for Rosetta). The KV cache is cleared before every timed decode, so no prompt
prefix is reused unless the mode says so.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("first", "threads", "prefix"))
    ap.add_argument("--backend", default="hy-mt")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--grid", default="4:4,6:6,4:6,5:5,6:12")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    a = ap.parse_args()

    from src.pipeline.pairs import PairEngines, load_config
    from src.pipeline.pairs.mt import gemma_mt_prompt, hy_prompt
    from src.pipeline.pairs.samples import load_samples

    cfg = load_config()
    cfg["mt"]["backends"][a.backend]["warmup"] = bool(a.warmup)
    eng = PairEngines(cfg)
    tr = eng._backend(a.backend)
    gemma = getattr(tr, "family", "") == "gemma-mt"
    pair = "vi_ko" if gemma else "vi_zh"
    src, tgt = ("ko", "vi") if gemma else ("vi", "zh")
    rows = [r for i, r in enumerate(load_samples(pair)) if i % 2 == (1 if a.split == "test" else 0)][: a.n]
    prompts = []
    for r in rows:
        if gemma:
            prompts.append(gemma_mt_prompt(r[src], src, tgt, tr.style))
        else:
            ex = [(s, t) for _, s, t in eng.memory.lookup(r[src], src, tgt, k=2, min_sim=0.3, exclude_ids={r["id"]},
                                                           skip_identical=True)]
            prompts.append(hy_prompt(r[src], src, tgt, None, ex or None))

    t0 = time.perf_counter()
    tr.load()
    load_s = time.perf_counter() - t0
    llm = tr._llm

    def decode(prompt, clear=True):
        if clear:
            llm.reset()
            llm._ctx.kv_cache_clear()
        t = time.perf_counter()
        if gemma:
            toks = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
            out = llm.create_completion(toks, temperature=0.0, top_k=1, top_p=1.0, repeat_penalty=1.0, max_tokens=256,
                                        stop=["<end_of_turn>", "<eos>"])
        else:
            out = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}], temperature=0.0, top_k=1,
                                             top_p=1.0, repeat_penalty=1.05, max_tokens=256)
        ms = (time.perf_counter() - t) * 1000
        u = out.get("usage") or {}
        choice = (out.get("choices") or [{}])[0]
        decode.last_text = (choice.get("message") or {}).get("content") if "message" in choice else choice.get("text")
        return ms, u.get("prompt_tokens"), u.get("completion_tokens")

    if a.mode == "first":
        res = [decode(p) for p in prompts[:6]]
        print(json.dumps({"backend": a.backend, "warmup": a.warmup, "load_s": round(load_s, 2),
                          "decode_ms": [round(x[0]) for x in res], "pt": [x[1] for x in res], "ct": [x[2] for x in res]}))
        return 0
    if a.mode == "threads":
        grid = [tuple(int(v) for v in g.split(":")) for g in a.grid.split(",")]
        decode(prompts[0])
        times = {g: [] for g in grid}
        toks = {g: [0, 0] for g in grid}
        texts = {g: {} for g in grid}
        for rep in range(a.reps):
            for p in prompts:
                order = grid if rep % 2 == 0 else grid[::-1]
                for g in order:
                    llm._ctx.set_n_threads(g[0], g[1])
                    ms, pt, ct = decode(p)
                    times[g].append(ms)
                    texts[g][p] = decode.last_text
                    toks[g][0] += pt or 0
                    toks[g][1] += ct or 0
        base = statistics.fmean(times[grid[0]])
        for g in grid:
            m = statistics.fmean(times[g])
            print(f"threads gen={g[0]} batch={g[1]}: mean {m:7.0f} ms  median {statistics.median(times[g]):7.0f} ms  "
                  f"rel {m / base:.2f}  (n={len(times[g])}, prompt tok {toks[g][0]}, out tok {toks[g][1]})", flush=True)
        same = sum(1 for p in prompts if len({texts[g].get(p) for g in grid}) == 1)
        print(f"outputs identical across thread settings: {same}/{len(prompts)} prompts ({a.split})", flush=True)
        return 0
    # prefix: full decode vs decode with the whole prompt already evaluated (= generation only)
    decode(prompts[0])
    full, gen, pts, cts = [], [], [], []
    for p in prompts:
        ms, pt, ct = decode(p)
        ms2, _, _ = decode(p, clear=False)  # same prompt again: prefix fully cached
        full.append(ms)
        gen.append(ms2)
        pts.append(pt or 0)
        cts.append(ct or 0)
    print(f"full decode mean {statistics.fmean(full):.0f} ms; generation only {statistics.fmean(gen):.0f} ms; "
          f"prompt tokens mean {statistics.fmean(pts):.0f}, output tokens mean {statistics.fmean(cts):.0f}; "
          f"=> prompt eval {(statistics.fmean(full) - statistics.fmean(gen)) / statistics.fmean(pts):.1f} ms/token, "
          f"generation {statistics.fmean(gen) / statistics.fmean(cts):.1f} ms/token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
