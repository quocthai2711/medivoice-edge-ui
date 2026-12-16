"""Train the sign recogniser on landmark clips (scripts/sign/extract_landmarks.py output).

  python scripts/sign/train.py --index <index.jsonl> --out <dir> [--init pretrained.pt] [--epochs 80]

index.jsonl: one clip per line {"path": ".npz", "label": "gloss", "split": "train|val|test",
"signer": "...", "start": frame, "end": frame (-1 = to the end)}.

Model: per-frame linear embedding of the 160-number model input (scripts/sign/features.py) plus
its time difference, 4 residual depthwise temporal-conv blocks, 2 transformer layers, mean+max
pooling, classifier. Augmentation on the raw landmarks: rotation, scale, shift, aspect,
time warp / crop / speed, frame drops, hand drops, landmark noise. Writes model.pt, model.onnx
(input "x": [N, 32, 160] -> "logits"), labels.json and report.json (val/test top-1/top-5).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import DIM, T_OUT, clip_features  # noqa: E402


# ---------------------------------------------------------------- data
def load_index(path: str, min_train: int = 1) -> tuple[list[dict], list[str]]:
    recs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = [r for r in recs if os.path.exists(r["path"].split("#", 1)[0])]
    labels = sorted({r["label"] for r in recs if r["split"] == "train"})
    counts = {l: 0 for l in labels}
    for r in recs:
        if r["split"] == "train":
            counts[r["label"]] += 1
    labels = [l for l in labels if counts[l] >= min_train]
    keep = set(labels)
    return [r for r in recs if r["label"] in keep], labels


_PACKS: dict[str, "np.lib.npyio.NpzFile"] = {}


class _Packed:
    """One clip inside a packed .npz ("file.npz#key" in the index)."""

    def __init__(self, path: str):
        file, self.key = path.split("#", 1)
        if file not in _PACKS:
            _PACKS[file] = np.load(file, allow_pickle=False)
        self.z = _PACKS[file]

    def __getitem__(self, name: str) -> np.ndarray:
        return self.z[f"{self.key}_{name}"]


def load_clip(r: dict) -> dict | None:
    d = _Packed(r["path"]) if "#" in r["path"] else np.load(r["path"])
    # float16 in memory (half the RAM); upcast per sample in augment / clip_features
    hands, pose, t = d["hands"], d["pose"], d["t"]
    s, e = int(r.get("start", 0) or 0), int(r.get("end", -1) or -1)
    if s > 0 or e > 0:
        s = max(0, s - 1)
        e = len(t) if e <= 0 else min(len(t), e)
        if e - s >= 4:
            hands, pose, t = hands[s:e], pose[s:e], t[s:e]
    if len(t) < 4:
        return None
    return {"hands": hands, "pose": pose, "t": t.astype(np.float32), "wh": d["wh"]}


def augment(c: dict, rng: np.random.Generator) -> dict:
    hands, pose, t = c["hands"].astype(np.float32), c["pose"].astype(np.float32), c["t"].astype(np.float32)
    w, h = float(c["wh"][0]), float(c["wh"][1])
    T = len(t)
    # time: random crop of the ends + speed change + uneven warp
    if T > 8 and rng.random() < 0.8:
        a = int(rng.integers(0, max(1, int(0.12 * T))))
        b = T - int(rng.integers(0, max(1, int(0.12 * T))))
        hands, pose, t = hands[a:b], pose[a:b], t[a:b]
    t = t - t[0]
    if len(t) > 2:
        g = rng.uniform(0.75, 1.35)
        t = (t / max(t[-1], 1)) ** g * t[-1] * rng.uniform(0.8, 1.25)
    # frame drops
    if len(t) > 10 and rng.random() < 0.5:
        keep = rng.random(len(t)) > rng.uniform(0.0, 0.25)
        keep[0] = keep[-1] = True
        hands, pose, t = hands[keep], pose[keep], t[keep]
    # spatial: about the frame centre, in pixels
    ang = rng.normal(0, 0.12)
    sc = rng.uniform(0.85, 1.15)
    asp = rng.uniform(0.92, 1.08)
    dx, dy = rng.normal(0, 0.05, 2)
    ca, sa = math.cos(ang), math.sin(ang)

    def tf(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = (x - 0.5) * w
        Y = (y - 0.5) * h
        X2 = (ca * X - sa * Y) * sc * asp
        Y2 = (sa * X + ca * Y) * sc / asp
        return X2 / w + 0.5 + dx, Y2 / h + 0.5 + dy

    hands[..., 0], hands[..., 1] = tf(hands[..., 0], hands[..., 1])
    hands[..., 2] *= sc
    pose[..., 0], pose[..., 1] = tf(pose[..., 0], pose[..., 1])
    # landmark noise (relative to the hand size) and finger-level jitter
    hands[..., :2] += rng.normal(0, 0.0025, hands[..., :2].shape)
    # occasionally lose a hand for a stretch, or the pose entirely
    if rng.random() < 0.25:
        s = int(rng.integers(0, 2))
        a = int(rng.integers(0, len(t)))
        b = min(len(t), a + int(rng.integers(1, 6)))
        hands[a:b, s] = np.nan
    if rng.random() < 0.1:
        pose[:] = np.nan
    return {"hands": hands, "pose": pose, "t": t, "wh": c["wh"]}


# ---------------------------------------------------------------- model
class ConvBlock(nn.Module):
    def __init__(self, d: int, k: int = 5, drop: float = 0.1):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw = nn.Linear(d, 2 * d)
        self.out = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (N, T, d)
        y = self.bn(self.dw(x.transpose(1, 2))).transpose(1, 2)
        y = self.out(self.drop(F.gelu(self.pw(y))))
        return self.norm(x + self.drop(y))


class SignNet(nn.Module):
    def __init__(self, n_classes: int, d: int = 192, blocks: int = 4, layers: int = 2, drop: float = 0.3):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(2 * DIM, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, T_OUT, d))
        self.convs = nn.Sequential(*[ConvBlock(d, 5, 0.1) for _ in range(blocks)])
        enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.attn = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(2 * d, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        h = self.embed(torch.cat([x, dx * 4.0], dim=-1)) + self.pos
        h = self.attn(self.convs(h))
        return torch.cat([h.mean(1), h.amax(1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.features(x)))


# ---------------------------------------------------------------- loop
class AugSet(torch.utils.data.Dataset):
    """Augmented model inputs computed in DataLoader worker processes (--workers)."""

    def __init__(self, items: list, seed: int, marker=None):
        self.items, self.seed, self.marker = items, seed, marker

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, i, info.id if info else 0, int(torch.initial_seed() % (2**31))])
        c, y, _src = self.items[i]
        if self.marker is not None:
            c = self.marker.random(c, y, rng)
        f = clip_features(**augment(c, rng))
        if f is None:
            f = clip_features(c["hands"], c["pose"], c["t"], c["wh"])
        if f is None:
            f = np.zeros((T_OUT, DIM), np.float32)
            y = -1
        return torch.from_numpy(f), y


def batches(items: list, bs: int, shuffle: bool, rng: random.Random):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [items[j] for j in idx[i:i + bs]]


def evaluate(model: nn.Module, X: torch.Tensor, Y: torch.Tensor) -> dict:
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(X[i:i + 256]) for i in range(0, len(X), 256)])
    top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
    return {
        "n": int(len(Y)),
        "top1": float((top5[:, 0] == Y).float().mean()),
        "top5": float((top5 == Y[:, None]).any(1).float().mean()),
        "loss": float(F.cross_entropy(logits, Y)),
    }


def by_source(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, S: list[str]) -> dict:
    """Test metrics per data source; also restricted to the labels of that source's test set
    (the number comparable with the source benchmark's own class count)."""
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(X[i:i + 256]) for i in range(0, len(X), 256)])
    out = {}
    for src in sorted(set(S)):
        idx = torch.tensor([i for i, s in enumerate(S) if s == src], device=logits.device)
        lg, y = logits[idx], Y[idx]
        own = torch.unique(y)
        mask = torch.full((logits.shape[1],), float("-inf"), device=logits.device)
        mask[own] = 0.0
        k = min(5, lg.shape[1])
        t5 = lg.topk(k, 1).indices
        t5o = (lg + mask).topk(min(k, len(own)), 1).indices
        out[src] = {"n": int(len(y)), "classes": int(len(own)),
                    "top1": float((t5[:, 0] == y).float().mean()), "top5": float((t5 == y[:, None]).any(1).float().mean()),
                    "top1_own": float((t5o[:, 0] == y).float().mean()), "top5_own": float((t5o == y[:, None]).any(1).float().mean())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--drop", type=float, default=0.35)
    ap.add_argument("--smooth", type=float, default=0.2)
    ap.add_argument("--init", help="checkpoint whose backbone initialises this model (head is new)")
    ap.add_argument("--min-train", type=int, default=1)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", nargs="*", help="source=k: show that source's training clips k times per epoch")
    ap.add_argument("--epoch-samples", type=int, default=0, help="random training clips per epoch (0 = all)")
    ap.add_argument("--export-pack", help="also install as models/sign/<pack>.onnx + <pack>.json for the app")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--si-source", default="", help="source whose test signers are unseen (shown in the app)")
    ap.add_argument("--license", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader processes for augmentation (0 = in this process)")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--teacher", help="ONNX model whose answers on the (unaugmented) training clips are also learned (distillation)")
    ap.add_argument("--teacher-map", help="JSON {teacher label: this model's label}; teacher labels not listed are ignored")
    ap.add_argument("--kd", type=float, default=0.5, help="weight of the teacher's answers in the loss")
    ap.add_argument("--kd-t", type=float, default=2.0, help="softmax temperature of the distillation")
    ap.add_argument("--marks", help="basic/marks.json: the listed signs are learned with an added motion (marks.py; demo only)")
    ap.add_argument("--marks-pack", default="", help="pack key in --marks (default: --export-pack up to the first '_')")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs, labels = load_index(args.index, args.min_train)
    lab = {l: i for i, l in enumerate(labels)}
    t0 = time.time()
    data = {"train": [], "val": [], "test": []}
    # loading tens of thousands of small .npz files is slow: keep one cache next to the index
    import hashlib  # noqa: PLC0415
    import pickle  # noqa: PLC0415

    key = hashlib.sha1(json.dumps(["v2"] + [[r["path"], r["label"], r["split"], r.get("start"), r.get("end")] for r in recs]).encode()).hexdigest()[:12]
    cache = Path(args.index).with_suffix(f".{key}.cache.pkl")
    if cache.exists():
        with cache.open("rb") as f:  # written by this script from our own landmark files
            data = pickle.load(f)
    else:
        for r in recs:
            c = load_clip(r)
            if c is not None and r["split"] in data:
                data[r["split"]].append((c, lab[r["label"]], r.get("source", "")))
        with cache.open("wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    # oversample small sources (same objects repeated: no extra memory), e.g. --repeat viesign=4
    for spec in args.repeat or []:
        src, k = spec.split("=")
        extra = [x for x in data["train"] if x[2] == src]
        data["train"].extend(extra * (int(k) - 1))
    print(f"classes {len(labels)}  train {len(data['train'])}  val {len(data['val'])}  test {len(data['test'])}  load {time.time() - t0:.0f}s", flush=True)

    marker = None
    if args.marks:
        from marks import Marker  # noqa: PLC0415

        mpack = args.marks_pack or (args.export_pack or "").split("_")[0]
        cfg_bank = json.loads(Path(args.marks).read_text(encoding="utf-8")).get(mpack, {}).get("bank") or []
        bank = [c for c, y, _s in data["train"] if labels[y] in cfg_bank]
        marker = Marker.for_pack(args.marks, mpack, labels, bank)
        for split in ("val", "test"):
            data[split] = [(marker.fixed(c, y, k), y, s) for k, (c, y, s) in enumerate(data[split])]
        print(f"marks ({mpack}): {len(marker.signs)} signs " + ", ".join(f"{l}={m}" for l, m in marker.signs.items()), flush=True)
    args.marker_info = marker.info() if marker else None

    def fixed(split: str) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        xs, ys, ss = [], [], []
        for c, y, src in data[split]:
            f = clip_features(c["hands"], c["pose"], c["t"], c["wh"])
            if f is not None:
                xs.append(f)
                ys.append(y)
                ss.append(src)
        return torch.tensor(np.stack(xs)), torch.tensor(ys), ss

    Xv, Yv, Sv = fixed("val")
    Xt, Yt, St = fixed("test") if data["test"] else (Xv, Yv, Sv)
    soft = teacher_targets(args, data["train"], labels) if args.teacher else None
    if soft is not None and marker is not None:
        # the teacher read the clips without marks: drop what it gives to signs a mark now sets apart
        for c, y, _s in data["train"]:
            q = soft[id(c)]
            q[marker.conflicts(y)] = 0.0
            q /= q.sum() if q.sum() > 0 else 1.0
            if q.sum() == 0:
                q[y] = 1.0
    if soft is not None and args.workers > 0:
        raise SystemExit("--teacher works with --workers 0")

    model = SignNet(len(labels), d=args.d, blocks=args.blocks, layers=args.layers, drop=args.drop)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["model"]
        own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith("head.")}
        model.load_state_dict(sd, strict=False)
        print(f"initialised {len(sd)} tensors from {args.init}", flush=True)
    model.to(dev)
    Xv, Yv, Xt, Yt = Xv.to(dev), Yv.to(dev), Xt.to(dev), Yt.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    per_epoch = min(len(data["train"]), args.epoch_samples or len(data["train"]))
    steps = args.epochs * math.ceil(per_epoch / args.bs)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    best = (-1.0, None)
    hist = []
    for ep in range(args.epochs):
        model.train()
        tl, tn = 0.0, 0
        te = time.time()
        pool = data["train"]
        if args.epoch_samples and len(pool) > args.epoch_samples:
            pool = rng.sample(pool, args.epoch_samples)
        if args.workers > 0:
            loader = torch.utils.data.DataLoader(AugSet(pool, args.seed * 1000 + ep, marker), batch_size=args.bs, shuffle=True, num_workers=args.workers,
                                                 drop_last=True, persistent_workers=False, prefetch_factor=4)
        else:
            loader = None
        for batch in (loader if loader is not None else batches(pool, args.bs, True, rng)):
            if loader is not None:
                x, y = batch
                keep = y >= 0
                x, y = x[keep], y[keep]
            else:
                xs, ys, qs = [], [], []
                for c, yy, _src in batch:
                    c0 = c
                    if marker is not None:
                        c = marker.random(c, yy, nrng)
                    f = clip_features(**augment(c, nrng))
                    if f is None:
                        f = clip_features(c["hands"], c["pose"], c["t"], c["wh"])
                    if f is not None:
                        xs.append(f)
                        ys.append(yy)
                        if soft is not None:
                            qs.append(soft[id(c0)])
                if len(xs) < 2:
                    continue
                x = torch.tensor(np.stack(xs))
                y = torch.tensor(ys)
            if len(x) < 2:
                continue
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            q = torch.tensor(np.stack(qs), device=dev) if soft is not None and loader is None else None
            # mixup of whole sequences on half of the batches
            if rng.random() < 0.5:
                lam = float(nrng.beta(0.4, 0.4))
                perm = torch.randperm(len(x), device=dev)
                x = lam * x + (1 - lam) * x[perm]
                logits = model(x)
                loss = lam * F.cross_entropy(logits, y, label_smoothing=args.smooth) + (1 - lam) * F.cross_entropy(logits, y[perm], label_smoothing=args.smooth)
                if q is not None:
                    q = lam * q + (1 - lam) * q[perm]
            else:
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=args.smooth)
            if q is not None:
                # distillation: also match the teacher's (temperature-softened) answer
                kd = F.kl_div(F.log_softmax(logits / args.kd_t, dim=1), q, reduction="batchmean") * args.kd_t**2
                loss = (1 - args.kd) * loss + args.kd * kd
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item() * len(x)
            tn += len(x)
        v = evaluate(model, Xv, Yv)
        hist.append({"epoch": ep + 1, "train_loss": tl / max(1, tn), **{f"val_{k}": x for k, x in v.items()}})
        print(f"ep {ep + 1:3d}  loss {tl / max(1, tn):.3f}  val top1 {v['top1']:.3f} top5 {v['top5']:.3f}  {time.time() - te:.0f}s", flush=True)
        if v["top1"] > best[0]:
            best = (v["top1"], {k: x.detach().cpu().clone() for k, x in model.state_dict().items()})
            torch.save({"model": best[1], "labels": labels, "d": args.d, "blocks": args.blocks, "layers": args.layers}, out / "model.pt")
    model.load_state_dict(best[1])
    rep = {"labels": len(labels), "val": evaluate(model, Xv, Yv), "test": evaluate(model, Xt, Yt), "history": hist, "args": {k: v for k, v in vars(args).items() if k != "marker_info"},
           "test_by_source": by_source(model, Xt, Yt, St)}
    for src, m in rep["test_by_source"].items():
        print(f"  test[{src or '-'}] n={m['n']} top1 {m['top1']:.3f} top5 {m['top5']:.3f} | within its own {m['classes']} classes: top1 {m['top1_own']:.3f} top5 {m['top5_own']:.3f}", flush=True)
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    model.eval()
    model.cpu()
    Xv, Yv = Xv.cpu(), Yv.cpu()
    torch.onnx.export(model, torch.zeros(1, T_OUT, DIM), str(out / "model.onnx"), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
    print(f"BEST val top1 {rep['val']['top1']:.3f} top5 {rep['val']['top5']:.3f} | test top1 {rep['test']['top1']:.3f} top5 {rep['test']['top5']:.3f}", flush=True)
    if args.export_pack:
        export_pack(model, Xv, Yv, labels, rep, args, data)
    return 0


def teacher_targets(args: argparse.Namespace, items: list, labels: list[str]) -> dict[int, np.ndarray]:
    """Softened answers of a bigger model on every training clip (unaugmented), restricted to the
    teacher labels that map to this model's labels (several may map to one: summed)."""
    import onnxruntime as ort  # noqa: PLC0415
    import unicodedata  # noqa: PLC0415

    nfc = lambda s: unicodedata.normalize("NFC", s).strip()  # noqa: E731
    meta = json.loads(Path(args.teacher).with_suffix(".json").read_text(encoding="utf-8"))
    tmap = {nfc(k): v for k, v in json.loads(Path(args.teacher_map).read_text(encoding="utf-8")).items()}
    li = {l: i for i, l in enumerate(labels)}
    cols = [(j, li[tmap[nfc(t)]]) for j, t in enumerate(meta["labels"]) if nfc(t) in tmap and tmap[nfc(t)] in li]
    tj = np.array([j for j, _ in cols])
    si = np.array([i for _, i in cols])
    sess = ort.InferenceSession(args.teacher, providers=["CPUExecutionProvider"])
    out: dict[int, np.ndarray] = {}
    uniq = {id(c): c for c, _y, _s in items}
    keys = list(uniq)
    t0 = time.time()
    for b in range(0, len(keys), 128):
        feats, ks = [], []
        for k in keys[b:b + 128]:
            c = uniq[k]
            f = clip_features(c["hands"], c["pose"], c["t"], c["wh"])
            if f is not None:
                feats.append(f)
                ks.append(k)
        if not feats:
            continue
        lg = sess.run(None, {"x": np.stack(feats).astype(np.float32)})[0][:, tj] / args.kd_t
        lg = lg - lg.max(1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(1, keepdims=True)
        for k, row in zip(ks, p):
            v = np.zeros(len(labels), np.float32)
            np.add.at(v, si, row)
            out[k] = v
    for k in keys:  # clips the teacher could not read: their own label
        if k not in out:
            y = next(y for c, y, _ in items if id(c) == k)
            out[k] = np.eye(len(labels), dtype=np.float32)[y]
    agree = np.mean([out[id(c)].argmax() == y for c, y, _ in items])
    print(f"teacher {Path(args.teacher).name}: {len(cols)} of its labels used, answers for {len(out)} clips in {time.time() - t0:.0f}s, "
          f"agrees with the training label on {agree:.1%}", flush=True)
    return out


def export_pack(model: nn.Module, Xv: torch.Tensor, Yv: torch.Tensor, labels: list[str], rep: dict, args: argparse.Namespace, data: dict) -> None:
    """Calibrate on the validation split and install the model for the app."""
    import hashlib  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    with torch.no_grad():
        lv = torch.cat([model(Xv[i:i + 256]) for i in range(0, len(Xv), 256)])
    # temperature: minimise validation NLL
    best_t, best_nll = 1.0, float("inf")
    for t in np.arange(0.5, 3.01, 0.05):
        nll = float(F.cross_entropy(lv / float(t), Yv))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    p = F.softmax(lv / best_t, dim=1)
    conf, pred = p.max(1)
    ok = (pred == Yv).float()
    # "unclear" threshold: the lowest confidence above which validation answers are >= 85% right
    reject = 0.05
    for thr in np.arange(0.02, 0.9, 0.01):
        sel = conf >= float(thr)
        if sel.sum() < 0.3 * len(conf):
            break
        if float(ok[sel].mean()) >= 0.85:
            reject = float(thr)
            break
    root = Path(__file__).resolve().parents[2] / "models" / "sign"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    shutil.copyfile(out / "model.onnx", root / f"{args.export_pack}.onnx")
    sha = hashlib.sha256((root / f"{args.export_pack}.onnx").read_bytes()).hexdigest()[:16]
    meta = {
        "pack": args.export_pack, "input": "v1", "labels": labels, "temperature": round(best_t, 3), "reject": round(reject, 3),
        "dataset": args.dataset, "license": args.license,
        "test": {"top1": round(rep["test"]["top1"], 4), "top5": round(rep["test"]["top5"], 4), "n": rep["test"]["n"]},
        # per source; si = the signer-independent benchmark (test signers never seen in training)
        "test_by_source": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in (rep.get("test_by_source") or {}).items()},
        "si_source": getattr(args, "si_source", "") or "",
        # with the app's test-time augmentation (scripts/sign/ensemble.py --tta), when measured
        **({"test_tta": {"top1": round(rep["test_tta"]["top1"], 4), "top5": round(rep["test_tta"]["top5"], 4), "n": rep["test_tta"]["n"]},
            "test_by_source_tta": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in rep["test_by_source_tta"].items()}}
           if "test_tta" in rep else {}),
        "val": {"top1": round(rep["val"]["top1"], 4), "top5": round(rep["val"]["top5"], 4), "n": rep["val"]["n"]},
        "accepted_val_accuracy": round(float(ok[conf >= reject].mean()), 4), "accepted_val_share": round(float((conf >= reject).float().mean()), 4),
        "trained": time.strftime("%Y-%m-%d"),
        # the app fetches the model as <pack>.onnx?v=<sha>: a new model is never mixed with a cached old one
        "sha": sha,
        **({"marks": args.marker_info} if getattr(args, "marker_info", None) else {}),
    }
    (root / f"{args.export_pack}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"installed models/sign/{args.export_pack}.onnx  T={best_t:.2f}  reject<{reject:.2f}  (accepted {meta['accepted_val_share']:.0%} at {meta['accepted_val_accuracy']:.0%} right)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
