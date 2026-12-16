"""Score hy_exp.py outputs offline: every decoded variant plus guard policies built from them.

    hy_score.py <file.jsonl> --direction vi-zh [--show k2_rp1.0_none:k2_rp1.05_none] [--policies]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402

from src.pipeline.pairs.ko_style import to_haeyo  # noqa: E402
from src.pipeline.pairs.memory import _chrf, _sentences, example_hijacked  # noqa: E402


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def text_of(o):
    if not o or o.get("finish") == "length":
        return ""
    return o["text"]


def cheap_hijack(src, guided, examples, hi=75.0, src_lo=60.0):
    """No second decode: the output copies an example target while the source is not that
    example's source, or it has more sentences than the source."""
    if not guided.strip():
        return "empty"
    if _sentences(guided) > max(1, _sentences(src)):
        return "extra_sentence"
    for s, t in examples:
        if _chrf(guided, t) >= hi and _chrf(src, s) < src_lo:
            return "copied_example"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--direction", required=True)
    ap.add_argument("--show", default="")
    ap.add_argument("--show-limit", type=int, default=400)
    ap.add_argument("--split", default="all")
    ap.add_argument("--norm", default="none")
    ap.add_argument("--policies", action="store_true")
    ap.add_argument("--only-rp", default="")
    ap.add_argument("--tmpl", default="")
    ap.add_argument("--lazy-min", type=float, default=20.0)
    ap.add_argument("--copy-min", type=float, default=60.0)
    ap.add_argument("--copy-agree", type=float, default=50.0)
    a = ap.parse_args()
    src, tgt = a.direction.split("-")
    rows = []
    for f in a.files:
        rows += load(f)
    if a.split != "all":
        rows = [r for r in rows if r["idx"] % 2 == (0 if a.split == "dev" else 1)]
    post = to_haeyo if tgt == "ko" else (lambda x: x)
    variants = sorted({k for r in rows for k in r["outs"]})
    refs = [r["ref"] for r in rows]
    print(f"# {a.direction} n={len(rows)} files={[Path(f).name for f in a.files]}")

    def line(name, hyps, ms=None, extra=""):
        sc = mtscore.mt_scores(hyps, refs, tgt)
        crit = mtscore.critical([{"id": r["id"], "source": r["src_ref"], "ref": r["ref"], "hyp": h}
                                 for r, h in zip(rows, hyps)], src, tgt)
        empty = sum(1 for h in hyps if not h)
        mss = f" ms p50 {mtscore.pct(ms, .5)} p90 {mtscore.pct(ms, .9)} mean {sum(ms)/len(ms):.0f}" if ms else ""
        print(f"{name:28s} BLEU {sc['bleu']:5.2f} chrF2 {sc['chrf2']:5.2f} BP {sc['bp']:.3f} | btc {sc['bleu_btc']:5.2f} "
              f"| crit {crit['correct']}/{crit['items']} {crit['cats']} | empty {empty}{mss} {extra}")

    for v in variants:
        if not all(v in r["outs"] or not r["src"] for r in rows):
            continue
        hyps = [post(text_of(r["outs"].get(v))) for r in rows]
        ms = [r["outs"][v]["ms"] for r in rows if v in r["outs"]]
        pt = [r["outs"][v]["pt"] for r in rows if v in r["outs"]]
        ct = [r["outs"][v]["ct"] for r in rows if v in r["outs"]]
        line(v, hyps, ms, f"pt {sum(pt)/len(pt):.0f} ct {sum(ct)/len(ct):.0f}")
    # guard policies
    rps = sorted({v.split("_")[1] for v in variants})
    ks = sorted({v.split("_")[0] for v in variants if not v.startswith("k0_")})
    for rp in rps:
        if a.only_rp and rp != a.only_rp:
            continue
        for kk in ks:
            g, p = f"{kk}_{rp}_{a.norm}" + (f"_{a.tmpl}" if a.tmpl else ""), f"k0_{rp}_{a.norm}"
            if g not in variants or p not in variants:
                continue
            hyps, ms, swaps = [], [], 0
            hyps_c, ms_c, swaps_c, agree = [], [], 0, 0
            hyps_l, ms_l, swaps_l, second_l = [], [], 0, 0
            for r in rows:
                if not r["src"]:
                    hyps.append(""); hyps_c.append(""); hyps_l.append(""); continue
                go, po = r["outs"][g], r["outs"][p]
                gt, ptx = text_of(go), text_of(po)
                ex = r["ex"].get(f"{kk}_{a.norm}") or []
                if not ex:
                    hyps.append(post(gt)); ms.append(go["ms"]); hyps_c.append(post(gt)); ms_c.append(go["ms"])
                    hyps_l.append(post(gt)); ms_l.append(go["ms"])
                    continue
                # LAZY: second decode only when the output borrows from an example target
                copy = max(_chrf(gt, t) for _, t in ex) if gt else 100.0
                if copy >= a.lazy_min:
                    second_l += 1
                    hl = example_hijacked(r["src"], gt, ptx, a.copy_agree if copy >= a.copy_min else 20.0) if ptx else {"hijacked": False}
                    if hl["hijacked"]:
                        swaps_l += 1
                        if a.policies:
                            print(f"  LAZY swap [{r['idx']} {r['id']}] copy={copy:.0f} {hl}\n      SRC {r['src']}\n      REF {r['ref']}\n      GUIDED {gt}\n      PLAIN  {ptx}")
                    hyps_l.append(post(ptx if hl["hijacked"] else gt))
                    ms_l.append(go["ms"] + po["ms"])
                else:
                    hyps_l.append(post(gt)); ms_l.append(go["ms"])
                h = example_hijacked(r["src"], gt, ptx, 20.0) if ptx else {"hijacked": False}
                if h["hijacked"]:
                    swaps += 1
                hyps.append(post(ptx if h["hijacked"] else gt))
                ms.append(go["ms"] + po["ms"])
                c = cheap_hijack(r["src"], gt, ex)
                if c:
                    swaps_c += 1
                if a.policies and (c or h["hijacked"]):
                    print(f"  [{r['idx']} {r['id']}] guard={h.get('reason')}({h.get('chrf')}) cheap={c}\n"
                          f"      SRC {r['src']}\n      REF {r['ref']}\n      GUIDED {gt}\n      PLAIN  {ptx}\n"
                          f"      EX {ex}")
                agree += int(bool(c) == bool(h["hijacked"]))
                hyps_c.append(post(ptx if c else gt))
                ms_c.append(go["ms"] + (po["ms"] if c else 0))
            line(f"GUARD {kk} {rp} (shipped rule)", hyps, ms, f"swapped {swaps}")
            line(f"CHEAP {kk} {rp} (1 decode)", hyps_c, ms_c, f"swapped {swaps_c}")
            line(f"LAZY {kk} {rp} ({a.lazy_min:.0f}/{a.copy_min:.0f}/{a.copy_agree:.0f})", hyps_l, ms_l,
                 f"swapped {swaps_l} second-decodes {second_l}")
    if a.show:
        va, vb = a.show.split(":")
        n = 0
        for r in rows:
            if va not in r["outs"] or vb not in r["outs"]:
                continue
            ta, tb = text_of(r["outs"][va]), text_of(r["outs"][vb])
            if ta != tb and n < a.show_limit:
                n += 1
                print(f"[{r['idx']} {r['id']}] SRC {r['src']}\n    REF {r['ref']}\n    {va}: {ta}\n    {vb}: {tb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
