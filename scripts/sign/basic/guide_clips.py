"""Data for the illustrated guide of the basic packs: for every sign, its most typical real clip
(skeleton) and a description of how it is formed, both taken from the training data.

  python guide_clips.py --index <basic index.jsonl> --pack vsl|asl --out guide_<pack>.json

* Typical clip ("medoid"): among a sign's training clips whose signing hand is seen in most frames,
  the one whose model input (features.clip_features) is closest to the sign's mean. A sign with
  several forms in the data (ASL Citizen variants) gets one clip per form with >= 25 % of the clips.
* The clip is stored in the signer's body frame (origin = shoulder midpoint, unit = shoulder
  width), as a viewer facing the signer sees it, dominant hand always the signer's right, at most 40
  frames, int8 (base64): per frame 13 pose points x,y (x40), then the right and the left hand:
  wrist x,y (x40) and 20 points relative to the wrist (x120); -128 = not seen.
* Description (Vietnamese): hands used, handshape at the hold (which fingers are stretched),
  where the hand is (forehead ... belly) and how it moves (still, up/down/out/in, repeated,
  circle, handshape change). It is measured, not written by hand: the guide says so and shows the
  moving skeleton next to it.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from features import clip_features, dominant_side  # noqa: E402
from train import load_clip  # noqa: E402

P_NOSE, P_LEYE, P_REYE, P_ML, P_MR, P_LSH, P_RSH = 0, 1, 2, 3, 4, 5, 6
MAX_F = 40


# ------------------------------------------------------------------ normalisation
def normalise(c: dict) -> dict | None:
    """Pixels -> body frame (viewer's view, y down), dominant hand = signer's right (slot 1)."""
    hands = c["hands"].astype(np.float64).copy()
    pose = c["pose"].astype(np.float64).copy()
    t = c["t"].astype(np.float64)
    w, h = float(c["wh"][0]), float(c["wh"][1])
    seen = ~np.isnan(hands[:, :, 0, 0]).all(axis=1)
    idx = np.nonzero(seen)[0]
    if len(idx) < 3:
        return None
    a, b = idx[0], idx[-1] + 1
    hands, pose, t = hands[a:b], pose[a:b], t[a:b] - t[a]
    hands[..., 0] *= w
    hands[..., 1] *= h
    hands[..., 2] *= w
    pose[..., 0] *= w
    pose[..., 1] *= h
    ls, rs = pose[:, P_LSH], pose[:, P_RSH]
    ok = ~np.isnan(ls[:, 0]) & ~np.isnan(rs[:, 0])
    if not ok.any():
        return None
    mid = np.median((ls[ok] + rs[ok]) / 2, axis=0)
    unit = float(np.median(np.linalg.norm(ls[ok] - rs[ok], axis=1)))
    if unit < 8:
        return None
    hands[..., :2] = (hands[..., :2] - mid) / unit
    hands[..., 2] /= unit
    pose = (pose - mid) / unit
    if dominant_side(c["hands"][a:b].astype(np.float64)) == 0:
        # left-handed: mirror so the dominant hand is the signer's right (image left)
        hands[..., 0] *= -1
        pose[..., 0] *= -1
        hands = hands[:, ::-1].copy()
        pose = pose[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]]
    # a real right shoulder is on the image left of a camera facing the signer; some videos are
    # mirrored: flip them so every guide clip faces the viewer the same way
    if np.nanmedian(pose[:, P_RSH, 0]) > np.nanmedian(pose[:, P_LSH, 0]):
        hands[..., 0] *= -1
        pose[..., 0] *= -1
    # a hand far from its own arm's pose wrist is a detection error of the source data (VSL102 has
    # many in the left-hand slot): leave it out of the drawing and the description
    for s, pw in ((0, 9), (1, 10)):
        w = pose[:, pw]
        d = np.linalg.norm(hands[:, s, 0, :2] - w, axis=1)
        bad = ~np.isnan(w[:, 0]) & ~np.isnan(d) & (d > 0.75)
        hands[bad, s] = np.nan
    return {"hands": hands, "pose": pose, "t": t}


def encode(n: dict) -> tuple[str, int, int]:
    T = len(n["t"])
    dur = float(n["t"][-1]) if T > 1 else 0.0
    k = np.linspace(0, T - 1, min(MAX_F, T)).round().astype(int)
    out = []
    for i in k:
        row = []
        for p in n["pose"][i]:
            row += [-128, -128] if np.isnan(p[0]) else [int(np.clip(round(v * 40), -127, 127)) for v in p]
        for s in (1, 0):
            hp = n["hands"][i, s]
            if np.isnan(hp[0, 0]):
                row += [-128] * 42
                continue
            row += [int(np.clip(round(v * 40), -127, 127)) for v in hp[0, :2]]
            for q in hp[1:]:
                row += [int(np.clip(round(v * 120), -127, 127)) for v in (q[:2] - hp[0, :2])]
        out += row
    return base64.b64encode(np.array(out, np.int8).tobytes()).decode(), len(k), int(round(dur))


# ------------------------------------------------------------------ description
FINGER = {"T": "cái", "I": "trỏ", "M": "giữa", "R": "áp út", "P": "út"}


def fingers(hp: np.ndarray) -> dict:
    """Stretched fingers of one hand (21, 3) in any unit."""
    palm = np.linalg.norm(hp[9] - hp[0]) + 1e-9
    ext, bent = {}, {}

    def ang(u: np.ndarray, v: np.ndarray) -> float:
        return math.degrees(math.acos(float(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))

    for f, (m, p, d, tip) in zip("IMRP", [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]):
        # total bend along the finger: knuckle + middle joint + end joint (degrees)
        total = ang(hp[m] - hp[0], hp[p] - hp[m]) + ang(hp[p] - hp[m], hp[d] - hp[p]) + ang(hp[d] - hp[p], hp[tip] - hp[d])
        ext[f] = total < 75
        bent[f] = 75 <= total < 170
    ext["T"] = np.linalg.norm(hp[4] - hp[5]) / palm > 0.75 and np.linalg.norm(hp[4] - hp[9]) / palm > 0.8
    touch = np.linalg.norm(hp[4] - hp[8]) / palm < 0.35
    v1, v2 = hp[8] - hp[5], hp[12] - hp[9]
    spread = math.degrees(math.acos(float(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1)))) > 16
    gap4 = np.linalg.norm(hp[8] - hp[20]) / palm
    return {"ext": ext, "bent": bent, "touch": touch, "spread": spread, "gap4": gap4}


def shape_name(fg: dict) -> str:
    e, b = fg["ext"], fg["bent"]
    four = [e[f] for f in "IMRP"]
    on = [f for f in "TIMRP" if e[f]]
    if all(four):
        if e["T"] and fg["gap4"] > 1.25:
            return "xòe cả năm ngón"
        return "các ngón duỗi thẳng, khép lại (như chữ B)"
    if fg["touch"] and all(e[f] for f in "MRP"):
        return "ngón cái chạm ngón trỏ, ba ngón kia duỗi (như chữ F)"
    if fg["touch"] and sum(b.values()) >= 2:
        return "các ngón chụm tròn (như chữ O)"
    if sum(b.values()) >= 3 and not any(four):
        return "bàn tay khum (như chữ C)"
    if not any(four):
        return "nắm tay, ngón cái giơ lên" if e["T"] else "nắm tay"
    named = {
        ("I",): "duỗi ngón trỏ",
        ("T", "I"): "ngón cái và ngón trỏ duỗi (như chữ L)",
        ("I", "M"): "ngón trỏ và ngón giữa tách ra (như chữ V)" if fg["spread"] else "ngón trỏ và ngón giữa khép (như chữ U)",
        ("T", "I", "M"): "ngón cái, trỏ, giữa duỗi",
        ("I", "M", "R"): "ba ngón trỏ, giữa, áp út duỗi (như chữ W)",
        ("P",): "duỗi ngón út (như chữ I)",
        ("T", "P"): "ngón cái và ngón út duỗi (như chữ Y)",
        ("I", "P"): "ngón trỏ và ngón út duỗi",
        ("T", "I", "P"): "ngón cái, trỏ, út duỗi",
    }
    return named.get(tuple(on), "duỗi ngón " + ", ".join(FINGER[f] for f in on))


def palm_center(hp: np.ndarray) -> np.ndarray:
    return hp[[0, 5, 9, 13, 17], :2].mean(axis=0)


def where(pc: np.ndarray, pose: np.ndarray) -> str:
    x, y = pc
    nose = pose[P_NOSE]
    if np.isnan(nose[0]):
        nose = np.array([0.0, -0.9])
    eyes = np.nanmean(pose[[P_LEYE, P_REYE]], axis=0)
    mouth = np.nanmean(pose[[P_ML, P_MR]], axis=0)
    if np.isnan(eyes[1]):
        eyes = nose + [0, -0.12]
    if np.isnan(mouth[1]):
        mouth = nose + [0, 0.12]
    if abs(x - nose[0]) < 0.42:
        if y < eyes[1] - 0.12:
            return "trước trán"
        if y < nose[1] + 0.06:
            return "ngang mắt, mũi"
        if y < mouth[1] + 0.16:
            return "ngang miệng, cằm"
        if y < -0.05:
            return "dưới cằm, trước cổ"
    if y < -0.25:
        return "ngang đầu, bên cạnh mặt" if x < nose[0] else "ngang đầu, phía bên kia"
    if y < 0.75:
        return "trước ngực"
    if y < 1.4:
        return "trước bụng"
    return "thấp, ngang hông"


def turn_total(v: np.ndarray) -> float:
    ang = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    return float(abs(ang[-1] - ang[0])) if len(ang) > 1 else 0.0


def direction(d: np.ndarray) -> str:
    # signer's view: +sx = toward the signer's right (image -x), +sy = up (image -y)
    sx, sy = -d[0], -d[1]
    parts = []
    if abs(sy) >= 0.45 * max(abs(sx), 1e-9) and abs(sy) > 0.12:
        parts.append("lên" if sy > 0 else "xuống")
    if abs(sx) >= 0.45 * max(abs(sy), 1e-9) and abs(sx) > 0.12:
        parts.append("sang phải (ra phía tay thuận)" if sx > 0 else "sang trái (vào giữa người)")
    return " và ".join(parts)


def describe(n: dict) -> dict:
    hands, pose, t = n["hands"], n["pose"], n["t"]
    dom, non = hands[:, 1], hands[:, 0]
    sd = ~np.isnan(dom[:, 0, 0])
    sn = ~np.isnan(non[:, 0, 0])
    if sd.sum() < 2:
        return {"text": "Không đủ khung hình để mô tả."}
    raised = sd & (np.where(sd, dom[:, 0, 1], 9) < 1.1)
    act = np.nonzero(raised)[0] if raised.sum() >= 2 else np.nonzero(sd)[0]
    a, b = act[0], act[-1] + 1
    wr = dom[a:b, 0, :2]
    okw = ~np.isnan(wr[:, 0])
    wr = wr[okw]
    # smooth the path (5-frame average): hand tremor while holding must not read as movement
    if len(wr) >= 5:
        pad = np.concatenate([wr[:1].repeat(2, 0), wr, wr[-1:].repeat(2, 0)])
        wr = np.stack([pad[i:i + 5].mean(0) for i in range(len(wr))])
    # hold frame: slowest frame in the middle of the active span
    sp = np.r_[np.inf, np.linalg.norm(np.diff(wr, axis=0), axis=1)]
    lo, hi = int(0.15 * len(wr)), max(int(0.15 * len(wr)) + 1, int(0.85 * len(wr)))
    k = lo + int(np.argmin(sp[lo:hi]))
    frames = np.arange(a, b)[okw]
    kf = int(frames[min(k, len(frames) - 1)])
    fg = fingers(dom[kf])
    shape = shape_name(fg)
    loc = where(palm_center(dom[kf]), np.nanmedian(pose, axis=0))
    # two hands?
    # the other hand takes part when it is up in front of the body or moves (resting at the belly
    # or the hip does not count)
    nw = non[a:b, 0, :2]
    nw = nw[~np.isnan(nw[:, 0])]
    npath = float(np.linalg.norm(np.diff(nw, axis=0), axis=1).sum()) if len(nw) > 1 else 0.0
    both = bool(sn[a:b].mean() >= 0.5 and len(nw) and (float(np.median(nw[:, 1])) < 0.7 or npath > 0.45))
    two = ""
    if both:
        dpath = float(np.linalg.norm(np.diff(wr, axis=0), axis=1).sum()) if len(wr) > 1 else 0.0
        contact = np.linalg.norm(palm_center(dom[kf]) - palm_center(non[kf])) < 0.45 if sn[kf] else False
        oshape = shape_name(fingers(non[kf])) if sn[kf] else ""
        if npath > 0.5 * dpath and npath > 0.25:
            two = "Hai tay cùng làm" + (f" (tay kia: {oshape})" if oshape and oshape != shape else "") + "."
        else:
            two = "Tay kia giữ yên làm nền" + (f" ({oshape})" if oshape else "") + (", tay thuận chạm hoặc sát tay kia" if contact else "") + "."
    # movement
    path = float(np.linalg.norm(np.diff(wr, axis=0), axis=1).sum()) if len(wr) > 1 else 0.0
    disp = wr[-1] - wr[0]
    moves = []
    if path < 0.3:
        moves.append("giữ yên tay")
    else:
        v = np.diff(wr, axis=0)
        v = v[np.linalg.norm(v, axis=1) > 0.02]
        c = wr - wr.mean(axis=0)
        axis = np.linalg.svd(c, full_matrices=False)[2][0] if len(c) > 2 else np.array([0.0, 1.0])
        proj = v @ axis if len(v) else np.zeros(0)
        sig = proj[np.abs(proj) > 0.02]
        rev = int((np.diff(np.sign(sig)) != 0).sum()) if len(sig) > 1 else 0
        if len(v) > 4 and turn_total(v) > 1.6 * math.pi and path > 0.6:
            moves.append("đưa tay theo vòng tròn")
        elif rev >= 2:
            dname = direction(axis * (1 if axis[1] >= 0 else -1)) or "qua lại"
            moves.append(f"lặp lại động tác ({dname}) khoảng {min(4, rev // 2 + 1)} lần" if path < 1.2 else f"đưa tay qua lại ({dname})")
        else:
            dname = direction(disp) or direction(axis * (np.sign(axis @ disp) or 1))
            moves.append(f"đưa tay {dname}" if dname else "chuyển động nhỏ")
    s0, s1 = shape_name(fingers(dom[int(frames[min(1, len(frames) - 1)])])), shape_name(fingers(dom[int(frames[-2 if len(frames) > 2 else -1])]))
    if s0 != s1 and s0 != shape and path >= 0.15:
        moves.append(f"bàn tay đổi từ «{s0}» sang «{s1}»")
    text = f"Tay thuận: {shape}, {loc}; {', '.join(moves)}." + (f" {two}" if two else "")
    return {"hands": 2 if both else 1, "shape": shape, "loc": loc, "move": moves, "text": text[0].upper() + text[1:]}


# ------------------------------------------------------------------ step by step
def keyframes(n: dict) -> tuple[int, int, np.ndarray, int, int]:
    """Start and end of the sign on the guide's frame grid (the frames the page draws): the slowest
    frame of the signing hand in the first and in the last third of the span the hand is up. The guide
    page and the app's Tập kí panel (web/src/sign/guideDraw.js, decodeForm()) use the same rule when a
    clip has no stored 'kf'."""
    T = len(n["t"])
    grid = np.linspace(0, T - 1, min(MAX_F, T)).round().astype(int)
    w = n["hands"][grid, 1, 0, :2].astype(np.float64)
    seen = ~np.isnan(w[:, 0])
    up = seen & (np.where(seen, w[:, 1], 9.0) < 1.1)
    act = np.nonzero(up)[0] if up.sum() >= 2 else np.nonzero(seen)[0]
    if len(act) == 0:
        return 0, len(grid) - 1, grid, 0, len(grid) - 1
    a, b = int(act[0]), int(act[-1])
    sp = np.full(len(grid), np.inf)
    for k in range(a, b + 1):
        if not seen[k]:
            continue
        ds = [np.linalg.norm(w[j] - w[k]) for j in (k - 1, k + 1) if 0 <= j < len(grid) and seen[j]]
        sp[k] = float(np.mean(ds)) if ds else np.inf
    third = max(1, int(round((b - a + 1) * 0.35)))
    s0 = a + int(np.argmin(sp[a:a + third]))
    e0 = b - third + 1 + int(np.argmin(sp[b - third + 1:b + 1]))
    if e0 <= s0:
        e0 = b
    return s0, e0, grid, a, b


def _shape_at(hand: np.ndarray, ks: list[int]) -> str:
    names = [shape_name(fingers(hand[k])) for k in ks if 0 <= k < len(hand) and not np.isnan(hand[k, 0, 0])]
    return collections.Counter(names).most_common(1)[0][0] if names else ""


def steps(n: dict) -> tuple[list[str], list[int]]:
    """Plain numbered steps: where the hand starts and in what shape, how it moves, where it ends;
    then the other hand."""
    s0, e0, grid, ga, gb = keyframes(n)
    hands, pose = n["hands"], n["pose"]
    dom, non = hands[:, 1], hands[:, 0]
    pm = np.nanmedian(pose, axis=0)
    fs, ks = int(grid[s0]), [int(grid[max(0, s0 - 1)]), int(grid[s0]), int(grid[min(len(grid) - 1, s0 + 1)])]
    fe, ke = int(grid[e0]), [int(grid[max(0, e0 - 1)]), int(grid[e0]), int(grid[min(len(grid) - 1, e0 + 1)])]
    if np.isnan(dom[fs, 0, 0]) or np.isnan(dom[fe, 0, 0]):
        return [], [int(s0), int(e0)]
    sh0, sh1 = _shape_at(dom, ks), _shape_at(dom, ke)
    l0, l1 = where(palm_center(dom[fs]), pm), where(palm_center(dom[fe]), pm)
    # movement over the whole span the hand is up (it may move before the start picture or after the end one)
    wr = dom[int(grid[ga]):int(grid[gb]) + 1, 0, :2]
    wr = wr[~np.isnan(wr[:, 0])]
    if len(wr) >= 5:
        pad = np.concatenate([wr[:1].repeat(2, 0), wr, wr[-1:].repeat(2, 0)])
        wr = np.stack([pad[i:i + 5].mean(0) for i in range(len(wr))])
    path = float(np.linalg.norm(np.diff(wr, axis=0), axis=1).sum()) if len(wr) > 1 else 0.0
    disp = wr[-1] - wr[0] if len(wr) else np.zeros(2)
    out = [f"Tay phải (tay thuận): {sh0}, đặt {l0}."]
    change = f", bàn tay đổi thành «{sh1}»" if sh1 != sh0 else ""
    if path < 0.3:
        out.append(("Giữ yên một nhịp" if not change else "Giữ tay tại chỗ" + change) + ".")
    else:
        v = np.diff(wr, axis=0)
        v = v[np.linalg.norm(v, axis=1) > 0.02]
        c = wr - wr.mean(axis=0)
        axis = np.linalg.svd(c, full_matrices=False)[2][0] if len(c) > 2 else np.array([0.0, 1.0])
        proj = v @ axis if len(v) else np.zeros(0)
        sig = proj[np.abs(proj) > 0.02]
        rev = int((np.diff(np.sign(sig)) != 0).sum()) if len(sig) > 1 else 0
        far = "một đoạn ngắn " if np.linalg.norm(disp) < 0.45 else ""
        if len(v) > 4 and turn_total(v) > 1.6 * math.pi and path > 0.6:
            out.append("Đưa tay vẽ một vòng tròn" + change + ".")
        elif rev >= 2:
            ax, ay = abs(axis[0]), abs(axis[1])
            way = "lên xuống" if ay > 2 * ax else ("sang hai bên" if ax > 2 * ay else "chéo qua lại")
            out.append(f"Đưa tay {way} {min(4, rev // 2 + 1)} lần" + change + ".")
        else:
            dname = direction(disp) or direction(axis * (np.sign(axis @ disp) or 1))
            out.append((f"Đưa tay {far}{dname}" if dname else "Đưa tay một đoạn ngắn") + change + ".")
        if l1 != l0:
            out.append(f"Dừng ở {l1}.")
    # the other hand (same rule as describe())
    sn = ~np.isnan(non[:, 0, 0])
    a, b = fs, fe + 1
    nw = non[a:b, 0, :2]
    nw = nw[~np.isnan(nw[:, 0])]
    npath = float(np.linalg.norm(np.diff(nw, axis=0), axis=1).sum()) if len(nw) > 1 else 0.0
    both = bool(sn[a:b].mean() >= 0.5 and len(nw) and (float(np.median(nw[:, 1])) < 0.7 or npath > 0.45)) if b > a else False
    if both:
        km = (fs + fe) // 2
        osh = _shape_at(non, [fs, km, fe])
        contact = sn[km] and not np.isnan(dom[km, 0, 0]) and np.linalg.norm(palm_center(dom[km]) - palm_center(non[km])) < 0.45
        if npath > 0.5 * max(path, 1e-6) and npath > 0.25:
            out.append("Tay trái làm cùng lúc" + (f", hình tay: {osh}" if osh else "") + ".")
        else:
            out.append("Tay trái giữ yên làm nền" + (f", hình tay: {osh}" if osh else "") + ("; tay phải chạm hoặc sát tay trái" if contact else "") + ".")
    else:
        out.append("Tay trái thả lỏng, không dùng.")
    return out, [int(s0), int(e0)]


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=str(HERE / "vocab.json"))
    ap.add_argument("--per-sign", type=int, default=80, help="training clips compared per sign")
    ap.add_argument("--labels-model", help="take the signs from a model's labels (models/sign/<pack>.json: the full sets) instead of vocab.json")
    ap.add_argument("--marks", help="basic/marks.json: the listed signs are drawn with their added motion (the description stays the sign's own)")
    args = ap.parse_args()
    vocab = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
    if args.labels_model:
        labels = json.loads(Path(args.labels_model).read_text(encoding="utf-8"))["labels"]
        known: dict[str, dict] = {}
        for e in vocab.get(args.pack, []):
            for s in [e["label"], *(e.get("from") or [])]:
                known.setdefault(s.split(":", 1)[-1], e)
        entries = []
        for l in labels:
            e = known.get(l)
            entries.append({"label": l, "cat": e["cat"] if e else "",
                            "vi": e["vi"] if e else (l if args.pack == "vsl" else ""),
                            "en": e["en"] if e else (l if args.pack == "asl" else "")})
    else:
        entries = vocab[args.pack]
    recs = [json.loads(l) for l in Path(args.index).read_text(encoding="utf-8").splitlines() if l.strip()]
    by = collections.defaultdict(list)
    counts = collections.defaultdict(collections.Counter)
    for r in recs:
        counts[r["label"]][f"{r.get('source', '')}:{r['split']}"] += 1
        if r["split"] == "train":
            by[r["label"]].append(r)
    marker = None
    if args.marks:
        from marks import Marker, load_marks  # noqa: PLC0415

        bank_labels = set(load_marks(args.marks, args.pack)["bank"])
        bank = [c for c in (load_clip(r) for r in recs if r["split"] == "train" and r["label"] in bank_labels) if c is not None]
        names = [e["label"] for e in entries]
        marker = Marker.for_pack(args.marks, args.pack, names, bank)
    out = []
    for e in entries:
        item = {k: e[k] for k in ("label", "cat", "vi", "en")}
        mark = marker.signs.get(e["label"]) if marker else None
        if mark:
            item["mark"] = mark
        item["counts"] = dict(counts.get(e["label"], {}))
        if e.get("skip"):
            item["skip"] = e["skip"]
        rs = by.get(e["label"], [])
        # spread the compared clips over sources and variants
        rs = sorted(rs, key=lambda r: (r.get("source", ""), r["path"]))
        if len(rs) > args.per_sign:
            step = len(rs) / args.per_sign
            rs = [rs[int(i * step)] for i in range(args.per_sign)]
        groups = collections.defaultdict(list)
        for r in rs:
            groups[r.get("variant", "1")].append(r)
        total = sum(len(g) for g in groups.values())
        forms = []
        for var, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            if forms and len(g) < 0.25 * total:
                continue
            cand = []
            for r in g:
                c = load_clip(r)
                if c is None:
                    continue
                f = clip_features(c["hands"], c["pose"], c["t"], c["wh"])
                if f is None:
                    continue
                dom_seen = f[:, 66].mean()
                cand.append((f, c, r, dom_seen))
            good = [x for x in cand if x[3] >= 0.7] or cand
            if not good:
                continue
            mean = np.mean([x[0] for x in good], axis=0)
            best = min(good, key=lambda x: float(((x[0] - mean) ** 2).sum()))
            n = normalise(best[1])
            if n is None:
                continue
            shown = n
            if mark:
                shown = normalise(marker.fixed(best[1], names.index(e["label"]), 0)) or n
            b64, nf, ms = encode(shown)
            desc = describe(n)
            # steps describe the sign itself; a marked sign's added motion is a separate step on the page,
            # and its start / end pictures are picked by the page from the drawn (marked) clip
            st, kf = steps(n)
            if mark == "tay_kia":
                st = [x for x in st if not x.startswith("Tay trái thả lỏng")]
            if st:
                desc["steps"] = st
            if not mark:
                desc["kf"] = kf
            forms.append({"variant": var, "source": best[2].get("source", ""), "n_form": len(g), "frames": nf, "ms": ms, "data": b64,
                          "desc": desc})
            if len(forms) >= 2:
                break
        item["forms"] = forms
        out.append(item)
        print(f"{e['label']:<14} forms={len(forms)}  " + (forms[0]["desc"]["text"] if forms else "-") + (f"  + {mark}" if mark else ""), flush=True)
    meta = {"pack": args.pack, "layout": "per frame int8: pose 13x(x,y)*40; right hand, left hand: wrist (x,y)*40 + 20x(dx,dy)*120; -128 = not seen",
            "pose_points": ["nose", "left eye", "right eye", "mouth left", "mouth right", "left shoulder", "right shoulder", "left elbow",
                            "right elbow", "left wrist", "right wrist", "left hip", "right hip"],
            "signs": out}
    Path(args.out).write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out}: {sum(1 for s in out if s['forms'])}/{len(out)} signs with a clip", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
