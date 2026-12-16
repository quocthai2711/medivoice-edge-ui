"""Score eval_pairs.py --stage mt outputs saved WITHOUT Korean post-processing
(postprocess.ko_style=none): old to_haeyo vs new (first-person offers -> -ㄹ게요), ALL/DEV/TEST.

    nllb_score.py <out_dir> [<out_dir_variant> ...]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402

from src.pipeline.pairs import ko_style  # noqa: E402
from src.pipeline.pairs.samples import load_samples  # noqa: E402


def old_haeyo(text):
    keep = ko_style._first_person_offer
    ko_style._first_person_offer = lambda word, before: None
    try:
        return ko_style.to_haeyo(text)
    finally:
        ko_style._first_person_offer = keep


order = {r["id"]: i for i, r in enumerate(load_samples("vi_ko"))}
src_text = {r["id"]: r for r in load_samples("vi_ko")}
for d in sys.argv[1:]:
    d = Path(d)
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").is_file() else {}
    for f in sorted(d.glob("items_*.jsonl")):
        direction = f.stem.split("_", 1)[1]
        src, tgt = direction.split("-")
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            r["idx"] = order[r["id"]]
        variants = {"raw": lambda t: t}
        if tgt == "ko":
            variants = {"raw (no haeyo)": lambda t: t, "haeyo before": old_haeyo, "haeyo + offers": ko_style.to_haeyo}
        print(f"## {d.name} {direction} n={len(rows)}  mt ms {summ.get('directions', {}).get(direction, {}).get('mt', {}).get('ms')}")
        for name, fn in variants.items():
            for split, sel in (("ALL", rows), ("DEV", [r for r in rows if r["idx"] % 2 == 0]), ("TEST", [r for r in rows if r["idx"] % 2 == 1])):
                hyps = [fn(r["mt_text"]) for r in sel]
                sc = mtscore.mt_scores(hyps, [r["tgt_ref"] for r in sel], tgt)
                crit = mtscore.critical([{"id": r["id"], "source": r["src_ref"], "ref": r["tgt_ref"], "hyp": h} for r, h in zip(sel, hyps)], src, tgt)
                ms = [r["mt_ms"] for r in sel]
                print(f"   {name:16s} {split:4s} {mtscore.fmt(sc)} | crit {crit['correct']}/{crit['items']} | ms p50 {mtscore.pct(ms, .5)} p90 {mtscore.pct(ms, .9)}")
        if tgt == "ko":
            for r in rows:
                a, b = old_haeyo(r["mt_text"]), ko_style.to_haeyo(r["mt_text"])
                if a != b:
                    print(f"   [{r['idx']} {'DEV' if r['idx'] % 2 == 0 else 'TEST'}] {a}  =>  {b}   | REF {r['tgt_ref']}")
