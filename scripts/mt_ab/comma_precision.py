"""Precision of a comma-restoring rule: strip commas from punctuated Vietnamese text, apply the
rule, and check each inserted comma against the original punctuation."""
from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OLD =Path(r"D:\QBao projects\Onevoice\data\eval")


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sets():
    out = {}
    out["VE dev (even)"] = [r["vi"] for i, r in enumerate(jl(ROOT / "data/phase3_sample/vi_to_en_samples_100.jsonl")) if i % 2 == 0]
    out["VE test (odd)"] = [r["vi"] for i, r in enumerate(jl(ROOT / "data/phase3_sample/vi_to_en_samples_100.jsonl")) if i % 2 == 1]
    out["vi_zh vi"] = [r["vi"] for r in jl(ROOT / "data/phase3_sample/vi_zh/samples.jsonl") if r.get("vi")]
    out["vi_ko vi"] = [r["vi"] for r in jl(ROOT / "data/phase3_sample/vi_ko/samples.jsonl") if r.get("vi")]
    out["drugs vi"] = [r["vi"] for r in jl(ROOT / "data/challenge/drugs/vi_to_en_drugs.jsonl")]
    for name in ("general_validation_locked.jsonl", "mt_selection_dev.jsonl", "instyle_dev_scenarios.jsonl"):
        p = OLD / name
        if p.is_file():
            rows = jl(p)
            vi = []
            for r in rows:
                for sk, lk in (("source_text", "source_lang"), ("target_text", "target_lang")):
                    if r.get(lk) == "vi" and isinstance(r.get(sk), str):
                        vi.append(r[sk])
                for turn in r.get("turns", []) if isinstance(r.get("turns"), list) else []:
                    if isinstance(turn, dict) and turn.get("lang") == "vi" and isinstance(turn.get("text"), str):
                        vi.append(turn["text"])
            if vi:
                out[f"old:{name}"] = vi
    return out


def main():
    mod, fn = sys.argv[1].split(":")
    rule = getattr(importlib.import_module(mod), fn)
    show = "--show" in sys.argv
    tot_ins = tot_ok = 0
    for name, sents in sets().items():
        ins = ok = changed = 0
        bad = []
        for s in sents:
            for sent in re.split(r"(?<=[.!?])\s+", s.strip()):
                if not sent:
                    continue
                stripped = re.sub(r"\s*,\s*", " ", sent)
                stripped = re.sub(r"\s+", " ", stripped)
                out = rule(stripped)
                if out == stripped:
                    continue
                changed += 1
                # positions (word index) of inserted commas
                ow = out.split(" ")
                gold = sent.split()
                gw = [re.sub(r"[^\w]", "", w.casefold()) for w in gold]
                for i, w in enumerate(ow):
                    if w.endswith(",") and not stripped.split(" ")[i].endswith(","):
                        ins += 1
                        good = i < len(gold) and gw[i] == re.sub(r"[^\w]", "", w.casefold()) and re.search(r"[,;:.!?…-]$", gold[i])
                        if good:
                            ok += 1
                        else:
                            bad.append((sent, out))
        tot_ins += ins
        tot_ok += ok
        print(f"{name:40s} sentences {len(sents):5d} changed {changed:4d} commas inserted {ins:4d} matching gold {ok:4d}")
        if show:
            for s, o in bad[:25]:
                print(f"     GOLD {s}\n     RULE {o}")
    print(f"TOTAL inserted {tot_ins} matching gold {tot_ok}")


if __name__ == "__main__":
    main()
