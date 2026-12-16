"""Build the training index (jsonl) for scripts/sign/train.py.

  python scripts/sign/make_index.py wlasl   --meta WLASL_v0.3.json --lm <landmarks dir> --out index.jsonl [--top 300]
  python scripts/sign/make_index.py viesign --root <VieSign10K dir> --lm <landmarks dir> --out index.jsonl [--set si447]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def wlasl(args: argparse.Namespace) -> list[dict]:
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    have = {p.stem: p for p in Path(args.lm).rglob("*.npz")}
    out = []
    for rank, entry in enumerate(meta):  # the file lists glosses from most to least examples
        if args.top and rank >= args.top:
            break
        for inst in entry["instances"]:
            p = have.get(inst["video_id"])
            if p is None:
                continue
            # source = frequency band, so test metrics come out per WLASL100 / 300 / 1000 / 2000 band
            band = "wlasl100" if rank < 100 else "wlasl300" if rank < 300 else "wlasl1000" if rank < 1000 else "wlasl2000"
            out.append({"path": str(p), "label": entry["gloss"], "split": inst["split"], "signer": str(inst.get("signer_id", "")),
                        "start": inst.get("frame_start", 1), "end": inst.get("frame_end", -1), "source": band})
    return out


def viesign(args: argparse.Namespace) -> list[dict]:
    """VieSign-10K, signer-independent SI447 protocol (split_signer_independent).

    --set si447: only the benchmark rows (447 classes).
    --set extended: the benchmark rows plus every other row whose signer is in the SI447
    TRAIN signers (more classes and examples for the app's vocabulary); val/test stay the
    benchmark's, so the reported numbers are still on signers never seen in training.
    """
    root = Path(args.root)
    have = {p.stem: p for p in Path(args.lm).rglob("*.npz")}
    rows = list(csv.DictReader((root / "ISLR_447_all_rows.csv").open(encoding="utf-8-sig")))
    train_signers = {r["Signer"] for r in rows if r["split_signer_independent"] == "train"}
    out = []
    for r in rows:
        p = have.get(r["ID_video"])
        if p is None:
            continue
        split = r["split_signer_independent"]
        if split not in ("train", "val", "test"):
            if args.set != "extended" or r["Signer"] not in train_signers:
                continue
            split = "train"
        out.append({"path": str(p), "label": r["Meaning"].replace("_", " ").strip(), "split": split, "signer": r["Signer"], "start": 0, "end": -1})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["wlasl", "viesign"])
    ap.add_argument("--meta")
    ap.add_argument("--root")
    ap.add_argument("--lm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--set", default="si447")
    args = ap.parse_args()
    rows = wlasl(args) if args.kind == "wlasl" else viesign(args)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    c = Counter(r["split"] for r in rows)
    print(f"{len(rows)} clips, {len({r['label'] for r in rows})} labels, {dict(c)} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
