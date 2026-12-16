"""Training index of the basic VSL pack: the clips of vocab.json's signs, relabelled.

  python scripts/sign/basic/build_vsl_index.py --all <vsl_all.jsonl> --out <vsl_basic.jsonl>

vsl_all.jsonl is the combined VieSign + VSL102 + VSL ISLR-100 index of the full pack
(scripts/sign/combine_index.py). Every clip whose dataset label is listed in an entry's "from"
(default: the entry's own label) gets that entry's label; everything else is left out. Prints the
clips per sign, split and source so thin signs are visible before training.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


def relabel_map(entries: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for e in entries:
        for src in e.get("from") or [e["label"]]:
            key = nfc(src)
            if key in out and out[key] != e["label"]:
                raise SystemExit(f"{src!r} maps to both {out[key]!r} and {e['label']!r}")
            out[key] = e["label"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=str(HERE / "vocab.json"))
    ap.add_argument("--cap-train", nargs="*", default=["vsl102=200"], help="source=N: at most N training clips per sign")
    args = ap.parse_args()
    vocab = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
    # entries marked "skip" (too few clips to learn) stay in the guide but not in the model
    entries = [e for e in vocab["vsl"] if not e.get("skip")]
    m = relabel_map(entries)
    rows = []
    for line in Path(args.all).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        lab = m.get(nfc(r["label"]))
        if lab is None:
            continue
        r["orig_label"] = r["label"]
        r["label"] = lab
        rows.append(r)
    # VSL102 has ~400 training clips per sign from few signers: a capped, evenly spread subset
    # trains as well and halves the RAM of the clip cache (the laptop has ~2 GB free)
    for spec in args.cap_train:
        src, k = spec.split("=")
        groups = collections.defaultdict(list)
        for i, r in enumerate(rows):
            if r.get("source") == src and r["split"] == "train":
                groups[r["label"]].append(i)
        drop = set()
        for idx in groups.values():
            if len(idx) > int(k):
                keep = {idx[round(j * len(idx) / int(k))] for j in range(int(k))}
                drop.update(i for i in idx if i not in keep)
        rows = [r for i, r in enumerate(rows) if i not in drop]
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    per = collections.defaultdict(collections.Counter)
    for r in rows:
        per[r["label"]][f"{r.get('source', '')}:{r['split']}"] += 1
    missing = [e["label"] for e in entries if e["label"] not in per]
    print(f"{len(rows)} clips, {len(per)}/{len(entries)} signs" + (f"; NO DATA: {missing}" if missing else ""))
    for e in entries:
        c = per.get(e["label"], {})
        train = sum(v for k, v in c.items() if k.endswith(":train"))
        flag = "  <-- thin" if train < 15 else ""
        print(f"  {e['cat']:<10} {e['label']:<12} train={train:<5} " + " ".join(f"{k}={v}" for k, v in sorted(c.items())) + flag)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
