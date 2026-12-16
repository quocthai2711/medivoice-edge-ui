"""Merge training indexes into one (labels normalised so the same word from two datasets is
one class), tagging each clip with its source for per-source test metrics.

  python scripts/sign/combine_index.py --out vsl.jsonl viesign=viesign.jsonl vsl102=vsl102.jsonl
"""
import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def norm(label: str) -> str:
    s = unicodedata.normalize("NFC", label).replace("_", " ").strip()
    s = " ".join(s.split())
    return s[:1].upper() + s[1:] if len(s) > 1 else s.upper()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("parts", nargs="+", help="source=index.jsonl")
    args = ap.parse_args()
    rows = []
    for part in args.parts:
        src, path = part.split("=", 1)
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["label"] = norm(r["label"])
                r["source"] = src
                rows.append(r)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    labels = Counter(r["label"] for r in rows if r["split"] == "train")
    shared = {l for l in labels if len({r["source"] for r in rows if r["label"] == l}) > 1}
    print(f"{len(rows)} clips, {len(labels)} train labels ({len(shared)} shared by several sources), "
          f"{dict(Counter((r['source'], r['split']) for r in rows))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
