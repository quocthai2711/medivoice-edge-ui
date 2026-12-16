"""Replay saved HY-MT decodes through the real PairEngines._translate (no model): the
translator is a stub that answers from hy_exp.py's jsonl, so the production guard code
(always | lazy) is scored exactly as it will run.

    replay_guard.py <hy_exp.jsonl> --direction vi-zh [--key-g k2_rp1.05_none --key-p k0_rp1.05_none]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402

from src.pipeline.pairs import PairEngines, load_config  # noqa: E402


class Stub:
    family = "hy-mt"

    def __init__(self, table):
        self.table = table
        self.decodes = 0
        self.ms = 0.0

    def load(self):
        pass

    def translate(self, text, src, tgt, glossary=None, num_hypotheses=1, examples=None):
        rec = self.table[text]["g" if examples else "p"]
        self.decodes += 1
        self.ms += rec["ms"]
        if rec.get("finish") == "length":
            return []
        return [rec["text"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--direction", required=True)
    ap.add_argument("--key-g", default="k2_rp1.05_none")
    ap.add_argument("--key-p", default="k0_rp1.05_none")
    ap.add_argument("--split", default="all")
    ap.add_argument("--shipped", default="", help="eval-mode trace jsonl to compare the replay with")
    ap.add_argument("--show-diff", action="store_true")
    ap.add_argument("--dump", default="", help="write <dump>.<mode>.jsonl with the replayed outputs")
    a = ap.parse_args()
    src, tgt = a.direction.split("-")
    rows = []
    for f in a.files:
        rows += [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["src"] and a.key_g in r["outs"]]
    if a.split != "all":
        rows = [r for r in rows if r["idx"] % 2 == (0 if a.split == "dev" else 1)]
    table = {r["src"]: {"g": r["outs"][a.key_g], "p": r["outs"][a.key_p]} for r in rows}
    print(f"# {a.direction} n={len(rows)} ({[Path(f).name for f in a.files]})")
    for mode in ("always", "lazy"):
        cfg = load_config()
        cfg["memory"]["guard_mode"] = mode
        cfg["mt"]["directions"] = {}
        cfg["mt"].pop("repeat_cache", None)
        eng = PairEngines(cfg)
        stub = Stub(table)
        eng._mt = lambda s, t, m=None, _stub=stub: ("hy-mt", _stub)
        hyps, per_ms, swaps, checked = [], [], 0, 0
        for r in rows:
            before = stub.ms
            out = eng.translate(r["src"], src, tgt, exclude_ids={r["id"]})
            hyps.append(out["text"])
            per_ms.append(stub.ms - before)
            g = out.get("example_guard") or {}
            swaps += int(bool(g.get("hijacked")))
            checked += int(g.get("checked", mode == "always") is not False and bool(g))
        if a.shipped:
            # fidelity: the "always" replay should reproduce the shipped eval-mode outputs
            shipped = {}
            suffix = "_V" if src == "vi" else ("_ZH" if src == "zh" else "_KO")
            for line in Path(a.shipped).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    t = json.loads(line)
                    if t["id"].endswith(suffix):
                        shipped[t["id"][: -len(suffix)].replace("_", "-")] = " ".join((t.get("output_text") or "").split())
            same = sum(1 for r, h in zip(rows, hyps) if shipped.get(r["id"]) == " ".join(h.split()))
            print(f"   guard_mode={mode}: identical to the shipped eval output on {same}/{len(rows)} sentences")
            if mode == "always" and a.show_diff:
                for r, h in zip(rows, hyps):
                    if shipped.get(r["id"]) != " ".join(h.split()):
                        print(f"      [{r['idx']} {r['id']}] SRC {r['src']}\n         shipped {shipped.get(r['id'])}\n         replay  {h}")
        if a.dump:
            with open(f"{a.dump}.{mode}.jsonl", "w", encoding="utf-8") as fh:
                for r, h in zip(rows, hyps):
                    fh.write(json.dumps({"id": r["id"], "idx": r["idx"], "src": r["src"], "src_ref": r["src_ref"], "ref": r["ref"], "hyp": h}, ensure_ascii=False) + "\n")
        sc = mtscore.mt_scores(hyps, [r["ref"] for r in rows], tgt)
        crit = mtscore.critical([{"id": r["id"], "source": r["src_ref"], "ref": r["ref"], "hyp": h} for r, h in zip(rows, hyps)], src, tgt)
        print(f"guard_mode={mode:6s} {mtscore.fmt(sc)} | crit {crit['correct']}/{crit['items']} | decodes {stub.decodes} "
              f"({stub.decodes / len(rows):.2f}/sentence) swapped {swaps} | decode ms mean {sum(per_ms) / len(per_ms):.0f} "
              f"p50 {mtscore.pct(per_ms, .5)} p90 {mtscore.pct(per_ms, .9)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
