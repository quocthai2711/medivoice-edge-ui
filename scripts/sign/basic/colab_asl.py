"""Colab job for the basic ASL pack (GPU): ASL Citizen signs of vocab.json + ASLNow letters +
WLASL numbers -> one small model, its guide clips, and a results bundle printed as base64.

Runs from /content/mv (scripts/sign/... laid out as in the repo; data/wlasl_numbers.* shipped with
the job). Each step is skipped when its output exists, so a re-run after a disconnect resumes.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/content/mv")
S = ROOT / "scripts" / "sign"
B = S / "basic"
DATA = Path("/content/data")
RUN = Path("/content/runs/asl_basic")
PY = sys.executable
CPU = os.cpu_count() or 2


def sh(args: list[str], log: Path | None = None) -> None:
    print("$", " ".join(str(a) for a in args), flush=True)
    t0 = time.time()
    with subprocess.Popen([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        f = log.open("a", encoding="utf-8") if log else None
        for line in p.stdout:
            print(line, end="", flush=True)
            if f:
                f.write(line)
        if f:
            f.close()
        if p.wait():
            raise SystemExit(f"failed: {args[1] if len(args) > 1 else args[0]}")
    print(f"  ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((B / "vocab.json").read_text(encoding="utf-8"))
    asl = vocab["asl"]
    relabel, core = {}, set()
    for e in asl:
        for src in e.get("from") or [e["label"]]:
            if src.startswith(("aslnow:", "wlasl:")):
                relabel[src] = e["label"]
            else:
                relabel["aslc:" + src] = e["label"]
                core.add(src)
    (DATA / "core.json").write_text(json.dumps(sorted(core)), encoding="utf-8")
    print(f"ASL Citizen glosses to fetch: {len(core)}", flush=True)

    # 1. ASL Citizen (MediaPipe Holistic poses) for the basic glosses only
    aslc = DATA / "aslc"
    if not (aslc / "done").exists():
        sh(["pip", "-q", "install", "pose-format"])
        sh([PY, S / "convert_aslcitizen.py", "--out", aslc, "--core", DATA / "core.json", "--raw", "/content/raw", "--workers", str(CPU)])
        (aslc / "done").write_text("ok")
    # 2. ASLNow letters on ASL Citizen bodies
    letters = DATA / "aslnow"
    if not (letters / "aslnow_index.jsonl").exists():
        sh([PY, B / "aslnow_letters.py", "--aslc-index", aslc / "index.jsonl", "--out", letters])
    # 3. one index, relabelled to the pack's labels
    rows = []
    for line in (aslc / "index.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lab = relabel.get("aslc:" + r["label"])
        if lab:
            r["orig_label"], r["label"] = r["label"], lab
            rows.append(r)
    for line in (letters / "aslnow_index.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lab = relabel.get("aslnow:" + r["label"])
        if lab:
            rows.append({**r, "label": lab})
    for line in (ROOT / "data" / "wlasl_numbers.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lab = relabel.get("wlasl:" + r["label"])
        if lab:
            r["path"] = str(ROOT / "data" / "wlasl_numbers.npz") + "#" + r["path"].split("#", 1)[1]
            r["orig_label"], r["label"] = r["label"], lab
            rows.append(r)
    index = DATA / "asl_basic.jsonl"
    index.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    import collections  # noqa: PLC0415

    per = collections.defaultdict(collections.Counter)
    for r in rows:
        per[r["label"]][f"{r['source']}:{r['split']}"] += 1
    missing = [e["label"] for e in asl if e["label"] not in per]
    print(f"index: {len(rows)} clips, {len(per)} signs; missing: {missing}", flush=True)
    (RUN / "counts.json").write_text(json.dumps({k: dict(v) for k, v in per.items()}, ensure_ascii=False), encoding="utf-8")
    # 4. train one small model on the GPU
    if not (ROOT / "models" / "sign" / "asl_basic.onnx").exists():
        sh([PY, S / "train.py", "--index", index, "--out", RUN, "--epochs", "120", "--d", "128", "--blocks", "3", "--layers", "2",
            "--repeat", "aslcitizen=2", "wlasl=6", "--workers", str(CPU), "--seed", "0", "--export-pack", "asl_basic", "--si-source", "aslcitizen",
            "--dataset", "Bộ cơ bản ASL (8 nhóm): ASL Citizen (người kí kiểm tra chưa gặp) + chữ cái ASLNow đặt lên người thật + số 5, 10 từ WLASL; 1 model nhỏ",
            "--license", "ASL Citizen: Microsoft Research, phi thương mại; ASLNow: MIT; WLASL: C-UDA"], log=RUN / "train.log")
    # 5. guide clips
    if not (RUN / "guide_asl.json").exists():
        sh([PY, B / "guide_clips.py", "--index", index, "--pack", "asl", "--out", RUN / "guide_asl.json"])
    # 6. bundle
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in [ROOT / "models" / "sign" / "asl_basic.onnx", ROOT / "models" / "sign" / "asl_basic.json", RUN / "report.json", RUN / "labels.json",
                  RUN / "train.log", RUN / "guide_asl.json", RUN / "counts.json", letters / "aslnow_index.jsonl"]:
            if p.exists():
                tar.add(p, arcname=p.name)
    b64 = base64.b64encode(buf.getvalue()).decode()
    (Path("/content") / "bundle.b64").write_text(b64)
    print(f"BUNDLE {len(buf.getvalue())} bytes, {len(b64)} base64 chars", flush=True)


if __name__ == "__main__":
    main()
