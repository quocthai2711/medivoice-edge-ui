"""Collect before/after hypothesis sets for COMET-22 into one jobs file (no model here).

    comet_jobs.py <jobs.json>

Sources (whatever exists is used):
  out/worker_before_*.jsonl, out/worker_after_*.jsonl   real worker, switches off / defaults
  out/replay_<dir>_<split>.<always|lazy>.jsonl          replay_guard.py --dump
  eval trace of VI->KO                                    old / new to_haeyo (as ko_offer_eval.py)
COMET reads the reference source sentence (as scripts/score_eval_output.py does), the hypothesis
and the reference.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402,F401  (repository root on sys.path)

OUT = mtscore.ROOT / "data" / "reports" / "mt_2026_11" / "out"


def rows_of(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    jobs = []
    for tag in ("before", "after"):
        for name in ("trace", "drugs"):
            p = OUT / f"worker_{tag}_{name}.jsonl"
            if not p.is_file():
                continue
            rows = rows_of(p)
            for d in ("vi_to_en", "en_to_vi"):
                sub = [r for r in rows if r["direction"] == d]
                if not sub:
                    continue
                jobs.append({"name": f"{name} {d} {tag}",
                             "rows": [{"src": r["source"], "mt": r["out"], "ref": r["ref"], "idx": r["idx"]} for r in sub]})
    for p in sorted(OUT.glob("replay_*.jsonl")):
        rows = rows_of(p)
        jobs.append({"name": p.name[:-len(".jsonl")],
                     "rows": [{"src": r["src_ref"], "mt": r["hyp"], "ref": r["ref"], "idx": r["idx"]} for r in rows]})
    d = Path(r"D:/QBao projects/_tmp/ovac_selftest/final_vi_ko")
    if d.is_dir():
        from src.pipeline.pairs.ko_style import to_haeyo

        refs = {r["id"]: r for r in rows_of(d / "refs.jsonl")}
        old, new = [], []
        for i, t in enumerate(t for t in rows_of(d / "trace_run1.jsonl") if t["direction"] == "vi2ko"):
            out = t.get("output_text") or ""
            raw = re.sub("겠어요(?=\\s*(?:[.!,~]|$))", "겠습니다", out)
            ref = refs[t["id"]]
            old.append({"src": ref["source"], "mt": out, "ref": ref["ref"], "idx": i})
            new.append({"src": ref["source"], "mt": to_haeyo(raw), "ref": ref["ref"], "idx": i})
        jobs += [{"name": "trace vi_to_ko accurate before", "rows": old}, {"name": "trace vi_to_ko accurate after", "rows": new}]
    Path(sys.argv[1]).write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
    uniq = {(r["src"], r["mt"], r["ref"]) for j in jobs for r in j["rows"]}
    print(f"{len(jobs)} jobs, {sum(len(j['rows']) for j in jobs)} segments, {len(uniq)} unique")
    for j in jobs:
        print("  ", j["name"], len(j["rows"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
