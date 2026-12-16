"""ASL Citizen (Desai et al. 2023; 83k isolated-sign videos, 52 Deaf/hard-of-hearing signers,
official train / val / test splits with disjoint signers) -> landmark clips + training index.

Sources (Hugging Face): MediaPipe Holistic .pose files `SorensenAI/asl-citizen-poses`; the official
split of every sample from `mage0001/ASLCitizen-3D` samples.csv. Writes packed shards
(<out>/aslc_<batch>.npz, keys "<id>_hands|_pose|_t|_wh" like convert_vsl102.py) and index.jsonl.
Labels: lower case, "seed" prefix and sign-variant number dropped ("CANDY 1" -> "candy").

  python scripts/sign/convert_aslcitizen.py --out /content/aslc [--folder poses_batches] [--core core.json]
Needs: pip install pose-format huggingface_hub
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

POSE_KEEP = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]
REPO = "SorensenAI/asl-citizen-poses"


def gloss(sample_id: str) -> str:
    g = sample_id.split("-", 1)[1] if "-" in sample_id else sample_id
    if g.startswith("seed"):
        g = g[4:]
    return re.sub(r"[\s_]*\d+$", "", g).replace("_", " ").lower().strip()


def variant(sample_id: str) -> str:
    """Sign variant number in ASL Citizen's gloss ("DOCTOR 2" -> "2"; none -> "1")."""
    m = re.search(r"[\s_]*(\d+)$", sample_id.split("-", 1)[-1])
    return m.group(1) if m else "1"


def convert(path: str) -> tuple[str, dict | None]:
    from pose_format import Pose  # noqa: PLC0415

    sid = Path(path).stem
    try:
        p = Pose.read(Path(path).read_bytes())
        w, h = float(p.header.dimensions.width), float(p.header.dimensions.height)
        names = [c.name for c in p.header.components]
        off, o = {}, 0
        for c in p.header.components:
            off[c.name] = o
            o += len(c.points)
        d = np.ma.getdata(p.body.data[:, 0]).astype(np.float32)
        m = np.ma.getmaskarray(p.body.data[:, 0])[..., 0] | (np.asarray(p.body.confidence[:, 0]) <= 0)
        T = d.shape[0]
        hands = np.full((T, 2, 21, 3), np.nan, np.float32)
        for s, nm in enumerate(("LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS")):
            if nm not in names:
                continue
            a = off[nm]
            pts = d[:, a:a + 21].copy()
            seen = ~m[:, a:a + 21].any(axis=1)
            pts[:, :, 0] /= w
            pts[:, :, 1] /= h
            # only z differences to the wrist matter; they are either normalised (~0.05) or pixels (~25)
            dz = pts[:, :, 2] - pts[:, :1, 2]
            big = seen.any() and float(np.median(np.abs(dz[seen]))) > 1.0
            pts[:, :, 2] = dz / w if big else dz
            pts[~seen] = np.nan
            hands[:, s] = pts
        a = off["POSE_LANDMARKS"]
        pose = d[:, a:a + 33][:, POSE_KEEP, :2].copy()
        pm = m[:, a:a + 33][:, POSE_KEEP]
        pose[..., 0] /= w
        pose[..., 1] /= h
        pose[pm] = np.nan
        fps = float(p.body.fps) or 30.0
        t = (np.arange(T) * 1000.0 / fps).astype(np.int32)
        return sid, {"hands": hands.astype(np.float16), "pose": pose.astype(np.float16), "t": t, "wh": np.array([w, h], np.int32)}
    except Exception as e:  # noqa: BLE001
        print("skip", sid, type(e).__name__, e, flush=True)
        return sid, None


def main() -> int:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--folder", default="")
    ap.add_argument("--raw", default="/content/raw")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--core", help="JSON list of labels: fetch and convert only those signs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = {}
    with open(hf_hub_download("mage0001/ASLCitizen-3D", "samples.csv", repo_type="dataset"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split[r["sample_id"]] = r["split"]
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".pose")]
    by_folder: dict[str, list[str]] = {}
    for f in files:
        by_folder.setdefault(f.split("/")[0], []).append(f)
    print({k: len(v) for k, v in by_folder.items()}, flush=True)
    folder = args.folder or max(by_folder, key=lambda k: len(by_folder[k]))
    wanted = by_folder[folder]
    if args.core:
        core = set(json.loads(Path(args.core).read_text(encoding="utf-8")))
        wanted = [f for f in wanted if gloss(Path(f).stem) in core]
        print(f"core: {len(wanted)} files", flush=True)
    batches = sorted({f.split("/")[1] for f in wanted})
    index = out / "index.jsonl"
    done = {json.loads(l)["path"].split("#")[1] for l in index.read_text(encoding="utf-8").splitlines()} if index.exists() else set()
    for b in batches:
        shard = out / f"aslc_{'core_' if args.core else ''}{b}.npz"
        if shard.exists():
            continue
        t0 = time.time()
        raw = Path(args.raw)
        for k in range(10):
            try:
                pats = [f for f in wanted if f.split("/")[1] == b] if args.core else [f"{folder}/{b}/*"]
                snapshot_download(REPO, repo_type="dataset", local_dir=str(raw), allow_patterns=pats, max_workers=48)
                break
            except Exception as e:  # noqa: BLE001
                print("retry", b, k, type(e).__name__, flush=True)
                time.sleep(30)
        paths = sorted(str(p) for p in (raw / folder / b).glob("*.pose"))
        arrays, rows = {}, []
        with Pool(args.workers) as pool:
            for sid, c in pool.imap_unordered(convert, paths, chunksize=16):
                if c is None or sid not in split or sid in done:
                    continue
                key = re.sub(r"[^0-9A-Za-z]+", "_", sid)
                for k2, v in c.items():
                    arrays[f"{key}_{k2}"] = v
                rows.append({"path": f"{shard}#{key}", "label": gloss(sid), "split": split[sid], "signer": "", "start": 0, "end": -1, "source": "aslcitizen",
                             "variant": variant(sid)})
                done.add(key)
        np.savez(shard, **arrays)
        with index.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        shutil.rmtree(raw / folder / b, ignore_errors=True)
        print(f"{b}: {len(paths)} files -> {len(rows)} clips  {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
