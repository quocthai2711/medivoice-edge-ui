"""A/B runner for the worker's VinAI VI<->EN path (in-process, VinAI only).

    vinai_exp.py --sets trace text drugs --variants base,<name>... --tag run1 [--directions vi_to_en en_to_vi]

Sets:  trace = saved ASR transcripts of the 200 organiser clips (final eval run of 28/11),
       text  = the organiser source text of the same 200 sentences,
       drugs = data/challenge/drugs (reference text, 160 + 80).
Variants are interleaved per sentence, so latency is compared back to back in one process.
Writes <out>/vinai_<tag>_<set>.jsonl and prints BLEU / chrF / critical info / gate / latency
for ALL, DEV (even index) and TEST (odd index).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402
from vinai_path import ROOT, VinaiPath  # noqa: E402

OUT = ROOT / "data" / "reports" / "mt_2026_11" / "out"
OUT.mkdir(parents=True, exist_ok=True)
TRACE_DIR = Path(r"D:\QBao projects\_tmp\ovac_selftest\final_vi_en")


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_set(name: str, directions) -> list[dict]:
    rows = []
    if name in ("trace", "text"):
        refs = {r["id"]: r for r in read_jsonl(TRACE_DIR / "refs.jsonl")}
        trace = read_jsonl(TRACE_DIR / "trace_run1.jsonl")
        per_dir: dict[str, int] = {}
        for t in trace:
            d = t["direction"].replace("2", "_to_")
            i = per_dir.get(d, 0)
            per_dir[d] = i + 1
            if d not in directions:
                continue
            r = refs[t["id"]]
            rows.append({"id": t["id"], "direction": d, "idx": i, "source": r["source"], "ref": r["ref"],
                         "input": (t.get("asr_text") or "") if name == "trace" else r["source"],
                         "shipped": t.get("output_text"), "shipped_ms": t.get("mt_ms"), "shipped_safety": t.get("safety")})
    elif name == "drugs":
        for d, (fn, sk, rk) in {"vi_to_en": ("vi_to_en_drugs.jsonl", "vi", "en_ref"),
                                "en_to_vi": ("en_to_vi_drugs.jsonl", "en", "vi_ref")}.items():
            if d not in directions:
                continue
            for i, r in enumerate(read_jsonl(ROOT / "data/challenge/drugs" / fn)):
                rows.append({"id": r["id"], "direction": d, "idx": i, "source": r[sk], "ref": r[rk], "input": r[sk]})
    else:
        raise SystemExit(f"unknown set {name}")
    return rows


def get_variants(names):
    import variants as V  # variants.py: name -> kwargs for VinaiPath.translate

    return {n: V.VARIANTS[n] for n in names}


def report(rows, variants, set_name, log):
    import eval_drug_terms as edt

    lex = edt.load_lexicon() if set_name == "drugs" else None
    for d in sorted({r["direction"] for r in rows}):
        src, tgt = d.split("_to_")
        sub = [r for r in rows if r["direction"] == d]
        log(f"\n## {set_name} {d} n={len(sub)}")
        for v in variants:
            for split, sel in (("ALL", sub), ("DEV", [r for r in sub if r["idx"] % 2 == 0]),
                               ("TEST", [r for r in sub if r["idx"] % 2 == 1])):
                hyps = [r["res"][v]["out"] for r in sel]
                sc = mtscore.mt_scores(hyps, [r["ref"] for r in sel], tgt)
                crit = mtscore.critical([{"id": r["id"], "source": r["source"], "ref": r["ref"], "hyp": h}
                                         for r, h in zip(sel, hyps)], src, tgt)
                ms = [r["res"][v]["mt_ms"] for r in sel if not r["res"][v].get("flash")]
                flagged = sum(1 for r in sel if r["res"][v]["codes"])
                empty = sum(1 for h in hyps if not h)
                line = (f"{v:14s} {split:4s} {mtscore.fmt(sc)} | crit {crit['correct']}/{crit['items']} {crit['cats']} "
                        f"| gate {flagged} empty {empty} | ms p50 {mtscore.pct(ms, .5)} p90 {mtscore.pct(ms, .9)} mean {statistics.fmean(ms):.0f}")
                if lex is not None and split == "ALL":
                    recs = []
                    for r, h in zip(sel, hyps):
                        drugs, phrases = edt.expected_terms(lex, r["source"], src)
                        recs.append({"drugs": drugs, "phrases": phrases, "hyp": h})
                    tl = ["en"] if tgt == "en" else ["vi", "en"]
                    line += (f" | drugs {edt.pct(*edt.term_score(lex, recs, 'hyp', tl))}"
                             f" phrases {edt.pct(*edt.term_score(lex, recs, 'hyp', [tgt], phrase=True, prefix=tgt == 'en'))}")
                log(line)
        base = variants[0]
        for v in variants[1:]:
            diff = [r for r in sub if r["res"][v]["out"] != r["res"][base]["out"]]
            log(f"-- {v} vs {base}: {len(diff)} outputs differ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["trace"])
    ap.add_argument("--variants", default="base")
    ap.add_argument("--directions", nargs="+", default=["vi_to_en", "en_to_vi"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1, help="timing repeats per sentence (median kept)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    names = a.variants.split(",")
    variants = get_variants(names)
    path = VinaiPath(threads=a.threads)
    log_fh = open(OUT / f"vinai_{a.tag}.txt", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        log_fh.write(s + "\n")
        log_fh.flush()

    log(f"# tag={a.tag} variants={names} threads={path.threads} {time.strftime('%Y-%m-%d %H:%M:%S')}")
    for set_name in a.sets:
        rows = load_set(set_name, a.directions)
        if a.limit:
            rows = [r for r in rows if r["idx"] < a.limit]
        for r in rows:
            r["res"] = {}
            for v, spec in variants.items():
                kw = {k: val for k, val in spec.items() if k not in ("only", "only_flash")}
                base = r["res"].get("base")
                # A variant that cannot change this sentence reuses the base result (no decode):
                # "only" = the one direction it touches, "only_flash" = base flash-cache hits.
                if base is not None and ((spec.get("only") and r["direction"] != spec["only"])
                                         or (spec.get("only_flash") and not base.get("flash"))):
                    r["res"][v] = dict(base, reused=True)
                    continue
                best = None
                for _ in range(a.repeat):
                    res = path.translate(r["input"], r["direction"], **kw)
                    if best is None or res["mt_ms"] < best["mt_ms"]:
                        best = res
                r["res"][v] = {k: best.get(k) for k in ("out", "raw", "codes", "mt_ms", "flash", "src", "clauses", "pick", "nbest", "src_tokens")}
        with open(OUT / f"vinai_{a.tag}_{set_name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if set_name == "trace" and "base" in variants:
            same = sum(1 for r in rows if (r["res"]["base"]["out"] or "") == (r["shipped"] or ""))
            log(f"\n# trace: base output identical to the shipped eval run on {same}/{len(rows)} sentences")
            for r in rows:
                if (r["res"]["base"]["out"] or "") != (r["shipped"] or ""):
                    log(f"   DIFF {r['id']}: shipped={r['shipped']!r} now={r['res']['base']['out']!r}")
        report(rows, names, set_name, log)
    log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
