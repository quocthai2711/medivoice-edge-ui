"""Accuracy of an installed basic-pack model per sign and per group, on the test split, read
the way the app reads (web/src/sign/neural.ts: the clip plus two copies with 8 % cut at the
start / end, logits averaged).

  python eval_basic.py --index <basic index.jsonl> --model models/sign/vsl_basic.onnx --pack vsl --out eval_vsl.json

Writes per sign: test clips, right first guess, in the first 5; per group; per data source; and the
most frequent confusions. Sources whose test signers were never seen in training are marked.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from features import clip_features  # noqa: E402
from train import load_clip  # noqa: E402

UNSEEN = {"viesign": "người kí chưa gặp", "aslcitizen": "người kí chưa gặp", "ptit": "video khác, cùng nhóm người kí",
          "vsl102": "video khác, chưa rõ người kí", "aslnow": "ảnh khác, có thể cùng người", "wlasl": "video khác"}


def views(c: dict) -> list[np.ndarray]:
    T = len(c["t"])
    cut = max(1, round(T * 0.08))
    parts = [(0, T), (cut, T), (0, T - cut)] if T >= 12 else [(0, T)]
    out = []
    for a, b in parts:
        f = clip_features(c["hands"][a:b], c["pose"][a:b], c["t"][a:b], c["wh"])
        if f is not None:
            out.append(f)
    return out


def main() -> int:
    import onnxruntime as ort  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=str(HERE / "vocab.json"))
    ap.add_argument("--full", help="also read the same clips with the full-vocabulary model (e.g. models/sign/vsl.onnx)")
    ap.add_argument("--marks", help="basic/marks.json: test clips of the listed signs get their added motion (as signed in the demo); "
                                    "the same clips without it are read too ('without_mark')")
    args = ap.parse_args()
    meta = json.loads(Path(args.model).with_suffix(".json").read_text(encoding="utf-8"))
    labels = meta["labels"]
    li = {l: i for i, l in enumerate(labels)}
    vocab = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
    cat = {e["label"]: e["cat"] for e in vocab[args.pack]}
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    rows = [json.loads(l) for l in Path(args.index).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["split"] == "test" and r["label"] in li]
    per = collections.defaultdict(lambda: [0, 0, 0])
    src = collections.defaultdict(lambda: [0, 0, 0])
    grp = collections.defaultdict(lambda: [0, 0, 0])
    conf = collections.Counter()
    batch, owners = [], []
    marker = None
    plain = collections.defaultdict(collections.Counter)  # marked sign -> what its clips read as without the mark
    if args.marks:
        from marks import Marker, load_marks  # noqa: PLC0415

        bank_labels = set(load_marks(args.marks, args.pack)["bank"])
        all_rows = [json.loads(l) for l in Path(args.index).read_text(encoding="utf-8").splitlines() if l.strip()]
        bank = [c for c in (load_clip(r) for r in all_rows if r["split"] == "train" and r["label"] in bank_labels) if c is not None]
        marker = Marker.for_pack(args.marks, args.pack, labels, bank)

    def flush() -> None:
        if not batch:
            return
        x = np.stack([f for fs in batch for f in fs]).astype(np.float32)
        lg = sess.run(None, {"x": x})[0]
        k = 0
        for fs, r in zip(batch, owners):
            m = lg[k:k + len(fs)].mean(0)
            k += len(fs)
            order = np.argsort(-m)
            y = li[r["label"]]
            ok1, ok5 = int(order[0] == y), int(y in order[:5])
            for d, key in ((per, r["label"]), (src, r.get("source", "")), (grp, cat.get(r["label"], "?"))):
                d[key][0] += 1
                d[key][1] += ok1
                d[key][2] += ok5
            if not ok1:
                conf[(r["label"], labels[order[0]])] += 1
        batch.clear()
        owners.clear()

    for k, r in enumerate(rows):
        c = load_clip(r)
        if c is None:
            continue
        if marker is not None and marker.mark_of(li[r["label"]]):
            fs0 = views(c)
            if fs0:
                m0 = sess.run(None, {"x": np.stack(fs0).astype(np.float32)})[0].mean(0)
                plain[r["label"]][labels[int(np.argmax(m0))]] += 1
            c = marker.fixed(c, li[r["label"]], k)
        fs = views(c)
        if not fs:
            continue
        batch.append(fs)
        owners.append(r)
        if len(batch) >= 64:
            flush()
    flush()
    pct = lambda a: round(a[1] / a[0], 4) if a[0] else None  # noqa: E731
    out = {
        "model": Path(args.model).name, "sha": meta.get("sha"), "trained": meta.get("trained"),
        "overall": {"n": sum(v[0] for v in per.values()), "top1": round(sum(v[1] for v in per.values()) / max(1, sum(v[0] for v in per.values())), 4),
                    "top5": round(sum(v[2] for v in per.values()) / max(1, sum(v[0] for v in per.values())), 4)},
        "by_source": {k: {"n": v[0], "top1": pct(v), "top5": round(v[2] / v[0], 4), "note": UNSEEN.get(k, "")} for k, v in sorted(src.items())},
        "by_group": {k: {"n": v[0], "top1": pct(v), "top5": round(v[2] / v[0], 4)} for k, v in grp.items()},
        "by_sign": {k: {"n": v[0], "top1": pct(v), "top5": round(v[2] / v[0], 4)} for k, v in per.items()},
        "confusions": [{"sign": a, "read_as": b, "n": n} for (a, b), n in conf.most_common(40)],
    }
    if marker is not None:
        out["marks"] = marker.info()
        out["without_mark"] = {l: {"n": sum(cn.values()), "read_as_itself": round(cn[l] / max(1, sum(cn.values())), 4),
                                   "read_as": [{"sign": a, "n": n} for a, n in cn.most_common(3)]} for l, cn in plain.items()}
        out["note_marks"] = ("Kí hiệu có động tác thêm được đo trên clip thử đã thêm động tác bằng máy (cùng cách như khi học), "
                             "không phải người thật làm trước camera.")
    if args.full:
        out["full_model"] = compare_full(args, vocab, rows)
    out["speed"] = speed(args.model, args.full)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if "full_model" in out:
        print("full model on the same clips:", json.dumps(out["full_model"], ensure_ascii=False))
    print("speed:", out["speed"])
    print(json.dumps({k: out[k] for k in ("overall", "by_source", "by_group")}, ensure_ascii=False, indent=1))
    print("confusions:", ", ".join(f"{c['sign']}→{c['read_as']}×{c['n']}" for c in out["confusions"][:15]))
    return 0


def compare_full(args: argparse.Namespace, vocab: dict, rows: list[dict]) -> dict:
    """The full-vocabulary model on the same test clips: its answer counts when its label is one
    the basic sign was built from. 'all' = choosing among all its labels (what the Đầy đủ setting
    shows); 'basic_only' = among the labels that belong to the basic set."""
    import onnxruntime as ort  # noqa: PLC0415
    import unicodedata  # noqa: PLC0415

    nfc = lambda s: unicodedata.normalize("NFC", s).strip()  # noqa: E731
    to_basic = {}
    for e in vocab[args.pack]:
        for s in e.get("from") or [e["label"]]:
            to_basic[nfc(s.split(":", 1)[-1])] = e["label"]
    meta = json.loads(Path(args.full).with_suffix(".json").read_text(encoding="utf-8"))
    flabels = [nfc(l) for l in meta["labels"]]
    mapped = np.array([to_basic.get(l, "") for l in flabels])
    in_basic = mapped != ""
    sess = ort.InferenceSession(args.full, providers=["CPUExecutionProvider"])
    n = ok_all = ok_basic = 0
    by_src = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        c = load_clip(r)
        if c is None:
            continue
        fs = views(c)
        if not fs:
            continue
        m = sess.run(None, {"x": np.stack(fs).astype(np.float32)})[0].mean(0)
        a = mapped[int(np.argmax(m))] == r["label"]
        b = mapped[int(np.argmax(np.where(in_basic, m, -np.inf)))] == r["label"]
        n += 1
        ok_all += a
        ok_basic += b
        s = by_src[r.get("source", "")]
        s[0] += 1
        s[1] += a
        s[2] += b
    return {"model": Path(args.full).name, "labels": len(flabels), "n": n, "top1_all": round(ok_all / max(1, n), 4), "top1_basic_only": round(ok_basic / max(1, n), 4),
            "by_source": {k: {"n": v[0], "top1_all": round(v[1] / v[0], 4), "top1_basic_only": round(v[2] / v[0], 4)} for k, v in sorted(by_src.items())}}


def speed(model: str, full: str | None) -> dict:
    """Milliseconds per sign (3 views, one CPU thread) and file size, like the app's wasm build."""
    import time  # noqa: PLC0415

    import onnxruntime as ort  # noqa: PLC0415

    out = {}
    for p in [model] + ([full] if full else []):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        x = np.random.default_rng(0).normal(size=(3, 32, 160)).astype(np.float32)
        for _ in range(3):
            s.run(None, {"x": x})
        t0 = time.perf_counter()
        for _ in range(30):
            s.run(None, {"x": x})
        out[Path(p).name] = {"ms_per_sign": round((time.perf_counter() - t0) / 30 * 1000, 2), "mb": round(Path(p).stat().st_size / 1e6, 1)}
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
