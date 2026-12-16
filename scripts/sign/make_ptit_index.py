"""Index for the 100-word VSL ISLR set (PTIT AI Challenge clips, HF Ytyx1994/vsl-islr-data):
its own group-aware train / val / test split files (duplicates kept within train).

  python scripts/sign/make_ptit_index.py --root <dataset dir> --lm <landmark dir> --out ptit.jsonl
"""
import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, miss = [], 0
    for split in ("train", "val", "test"):
        with open(Path(a.root) / "splits" / f"{split}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = (Path(a.lm) / r["path"]).with_suffix(".npz")
                if not p.exists():
                    miss += 1
                    continue
                rows.append({"path": str(p), "label": r["label"], "split": split, "signer": "", "start": 0, "end": -1, "group": r["group_id"]})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "clips,", miss, "missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
