"""Added motions ("dấu phân biệt") for the simple sign sets: a demo-only change to a few signs that
the model mixes up with another sign, so that the two come apart. They are NOT part of real VSL or
ASL; the guide says so and shows the changed motion.

A mark changes the raw landmark clip (the layout of train.load_clip: hands (T, 2, 21, 3) in
normalised image coordinates [signer's left, right], NaN = not seen; pose (T, 13, 2); t in ms; wh),
so every later step (features.clip_features, the training augmentation, the guide's skeleton) sees
the changed sign exactly as the camera would:

* lac        shake: the held hand rocks side to side 2-3 times (letters and numbers that stand still)
* cham_nguc  end on the chest: after the sign the flat hand is laid on the middle of the chest for a
             moment (any sign)
* tay_kia    raise the other hand: open palm at shoulder height beside the body, held still while
             signing (one-handed signs only)
* hai_lan    do it twice: the whole movement twice in a row without lowering the hand (signs that
             move, one- or two-handed)

Signs that share a mark must not look alike (the model then tells them apart by the sign alone):
basic/marks.json spreads the weak signs (few training clips) over different marks.

Flat hands and open palms are real hands taken from the training clips (the pack's "bank" signs,
e.g. B and 5), turned and mirrored as needed, so they look like what MediaPipe reports.

Used by train.py --marks (a training clip gets a fresh random mark every time it is drawn, val/test
clips a fixed one), basic/eval_basic.py --marks and basic/guide_clips.py --marks. The marks of each
pack are listed in basic/marks.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from features import dominant_side

MARKS = {
    "lac": {"vi": "Lắc tay", "en": "Shake",
            "how": "Giữ nguyên hình tay rồi lắc nhẹ bàn tay qua lại 2–3 lần.",
            "how_en": "Hold the handshape and rock the hand gently side to side 2–3 times."},
    "cham_nguc": {"vi": "Chạm ngực", "en": "Touch chest",
                  "how": "Kí xong thì áp lòng bàn tay lên giữa ngực một nhịp rồi mới hạ tay.",
                  "how_en": "After the sign, lay the flat hand on the middle of the chest for a moment, then lower it."},
    "tay_kia": {"vi": "Giơ tay kia", "en": "Raise other hand",
                "how": "Trong lúc kí, giơ bàn tay kia lên ngang vai, xòe năm ngón, giữ yên.",
                "how_en": "While signing, hold the other hand up at shoulder height, fingers spread, still."},
    "hai_lan": {"vi": "Làm 2 lần", "en": "Do it twice",
                "how": "Làm cả động tác hai lần liền, không hạ tay giữa hai lần.",
                "how_en": "Do the whole movement twice in a row without lowering the hand in between."},
}

P_LSH, P_RSH, P_LEL, P_REL, P_LWR, P_RWR = 5, 6, 7, 8, 9, 10
FINGER_TIPS = (8, 12, 16, 20)


def load_marks(path: str | Path, pack: str) -> dict:
    """{"signs": {label: mark}, "bank": [labels whose hands are reused]} for one pack."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8")).get(pack) or {}
    signs = {k: v for k, v in (cfg.get("signs") or {}).items()}
    bad = [m for m in signs.values() if m not in MARKS]
    if bad:
        raise SystemExit(f"unknown marks: {bad}")
    return {"signs": signs, "bank": cfg.get("bank") or []}


def _rot(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _smooth(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class HandBank:
    """Open hands with straight fingers from real clips, stored wrist at 0, palm length 1, fingers
    pointing up (image y < 0), as a palm-facing hand of the signer's right side."""

    def __init__(self, shapes: list[np.ndarray]):
        self.shapes = shapes

    @classmethod
    def from_clips(cls, clips: list[dict], per_clip: int = 3, limit: int = 600) -> "HandBank":
        out = []
        for c in clips:
            hands = np.asarray(c["hands"], np.float64)
            w, h = float(c["wh"][0]), float(c["wh"][1])
            d = dominant_side(hands)
            T = len(hands)
            idx = [k for k in range(int(0.3 * T), int(0.7 * T) + 1) if k < T and not np.isnan(hands[k, d, 0, 0])]
            for k in idx[:: max(1, len(idx) // per_clip)][:per_clip]:
                px = hands[k, d] * [w, h, w]
                local = px - px[0]
                palm = float(np.linalg.norm(local[9, :2]))
                if palm < 1e-6:
                    continue
                local /= palm
                if min(np.linalg.norm(local[t, :2]) for t in FINGER_TIPS) < 1.45:  # fingers straight
                    continue
                ang = math.atan2(local[9, 0], -local[9, 1])  # angle of wrist->middle knuckle from "up"
                local[:, :2] = local[:, :2] @ _rot(-ang).T
                if d == 0:  # store as a right hand
                    local[:, 0] *= -1
                out.append(local)
                if len(out) >= limit:
                    return cls(out)
        if not out:
            raise SystemExit("hand bank: no open hand found in the bank signs")
        return cls(out)

    def sample(self, rng: np.random.Generator, slot: int, back: bool = False) -> np.ndarray:
        """A (21, 3) hand for that slot (0 = signer's left), palm or back toward the camera."""
        s = self.shapes[int(rng.integers(len(self.shapes)))].copy()
        if slot == 0:
            s[:, 0] *= -1
        if back:  # turned 180 degrees about the vertical axis
            s[:, 0] *= -1
            s[:, 2] *= -1
        return s


class Body:
    """Where the signer is in the frame (pixels): shoulder midpoint, shoulder width, dominant slot,
    image-x direction from the midline toward the dominant shoulder."""

    def __init__(self, hands: np.ndarray, pose: np.ndarray, w: float, h: float):
        self.w, self.h = w, h
        self.dom = dominant_side(hands)
        P = pose * [w, h]
        ls, rs = P[:, P_LSH], P[:, P_RSH]
        ok = ~np.isnan(ls[:, 0]) & ~np.isnan(rs[:, 0])
        wr = hands[:, self.dom, 0, :2] * [w, h]
        wr = wr[~np.isnan(wr[:, 0])]
        if ok.any():
            self.mid = np.median((ls[ok] + rs[ok]) / 2, axis=0)
            self.unit = float(np.median(np.linalg.norm(ls[ok] - rs[ok], axis=1)))
            dsh = np.median((ls if self.dom == 0 else rs)[ok], axis=0)
            self.side = 1.0 if dsh[0] >= self.mid[0] else -1.0
        else:
            self.unit = 0.0
        if not ok.any() or self.unit < 8:
            palms = np.linalg.norm((hands[:, :, 0, :2] - hands[:, :, 9, :2]) * [w, h], axis=-1)
            palms = palms[~np.isnan(palms)]
            self.unit = float(np.median(palms)) / 0.27 if len(palms) else 0.4 * h
            self.mid = np.array([w / 2, 0.62 * h])
            mx = float(np.median(wr[:, 0])) if len(wr) else w / 2
            self.side = 1.0 if mx >= self.mid[0] else -1.0
        self.dsh = self.mid + np.array([self.side * 0.5 * self.unit, 0.0])
        self.osh = self.mid - np.array([self.side * 0.5 * self.unit, 0.0])
        palms = np.linalg.norm((hands[:, self.dom, 9, :2] - hands[:, self.dom, 0, :2]) * [w, h], axis=-1)
        palms = palms[~np.isnan(palms)]
        self.palm = float(np.median(palms)) if len(palms) else 0.27 * self.unit
        self.palm = float(np.clip(self.palm, 0.18 * self.unit, 0.4 * self.unit))


class Marker:
    def __init__(self, signs: dict[str, str], labels: list[str], bank: HandBank | None):
        self.signs = signs
        self.by_index = {labels.index(l): m for l, m in signs.items() if l in labels}
        self.bank = bank
        self.n = len(labels)

    @classmethod
    def for_pack(cls, path: str | Path, pack: str, labels: list[str], bank_clips: list[dict]) -> "Marker":
        cfg = load_marks(path, pack)
        missing = [l for l in cfg["signs"] if l not in labels]
        if missing:
            raise SystemExit(f"marked signs not in the model's labels: {missing}")
        need_bank = any(m in ("cham_nguc", "tay_kia") for m in cfg["signs"].values())
        bank = HandBank.from_clips(bank_clips) if need_bank else None
        return cls(cfg["signs"], labels, bank)

    def mark_of(self, y: int) -> str | None:
        return self.by_index.get(int(y))

    def random(self, c: dict, y: int, rng: np.random.Generator) -> dict:
        m = self.by_index.get(int(y))
        return apply_mark(c, m, rng, self.bank) if m else c

    def fixed(self, c: dict, y: int, key: int) -> dict:
        m = self.by_index.get(int(y))
        return apply_mark(c, m, np.random.default_rng([12345, int(key)]), self.bank) if m else c

    def conflicts(self, y: int) -> np.ndarray:
        """Classes a clip of class y must not be taught to resemble (distillation targets): for a
        marked sign every other class (the teacher never saw the mark, and what it says about the
        signs sharing the mark would only pull them together), for an unmarked sign every marked class."""
        m = self.by_index.get(int(y))
        mask = np.zeros(self.n, bool)
        for j in range(self.n):
            mask[j] = True if m else (self.by_index.get(j) is not None)
        mask[int(y)] = False
        return mask

    def info(self) -> dict:
        return {"signs": self.signs, "marks": {k: MARKS[k] for k in sorted(set(self.signs.values()))}}


# ------------------------------------------------------------------ the marks
def apply_mark(c: dict, mark: str, rng: np.random.Generator, bank: HandBank | None = None) -> dict:
    hands = np.array(c["hands"], np.float64)
    pose = np.array(c["pose"], np.float64)
    t = np.array(c["t"], np.float64)
    w, h = float(c["wh"][0]), float(c["wh"][1])
    if len(t) < 2 or np.isnan(hands[:, :, 0, 0]).all():
        return c
    body = Body(hands, pose, w, h)
    if mark == "lac":
        hands, pose, t = _shake(hands, pose, t, body, rng)
    elif mark == "cham_nguc":
        hands, pose, t = _chest(hands, pose, t, body, rng, bank)
    elif mark == "tay_kia":
        hands, pose, t = _other_hand(hands, pose, t, body, rng, bank)
    elif mark == "hai_lan":
        hands, pose, t = _twice(hands, pose, t, body, rng)
    else:
        raise ValueError(mark)
    return {"hands": hands.astype(np.float32), "pose": pose.astype(np.float32), "t": t.astype(np.float32), "wh": c["wh"]}


def _place(shape: np.ndarray, wrist_px: np.ndarray, angle: float, palm_px: float, w: float, h: float) -> np.ndarray:
    """(21, 3) bank hand (fingers up) turned by angle, scaled to palm_px, wrist at wrist_px ->
    normalised image coordinates."""
    xy = shape[:, :2] @ _rot(angle).T * palm_px + wrist_px
    out = np.empty((21, 3))
    out[:, 0] = xy[:, 0] / w
    out[:, 1] = xy[:, 1] / h
    out[:, 2] = shape[:, 2] * palm_px / w
    return out


def _shake(hands, pose, t, body: Body, rng):
    d = body.dom
    w, h = body.w, body.h
    seen = ~np.isnan(hands[:, d, 0, 0])
    idx = np.nonzero(seen)[0]
    if len(idx) < 3:
        return hands, pose, t
    a, b = idx[0], idx[-1]
    dur = max(1e-3, (t[b] - t[a]) / 1000.0)
    f = rng.uniform(2.0, 3.0)
    if dur * f < 2.0:
        f = min(4.0, 2.0 / dur)
    amp = rng.uniform(0.07, 0.15) * body.unit
    rot = rng.uniform(0.18, 0.4)
    wt, wr = rng.uniform(0.4, 1.0), rng.uniform(0.3, 1.0)
    ph = rng.uniform(0, 2 * math.pi)
    u = (t - t[a]) / max(1.0, t[b] - t[a])
    env = _smooth(u / 0.15) * _smooth((1 - u) / 0.15)
    s = np.sin(2 * math.pi * f * (t - t[a]) / 1000.0 + ph) * env
    for k in idx:
        px = hands[k, d, :, :2] * [w, h]
        wrist = px[0].copy()
        xy = (px - wrist) @ _rot(rot * wr * s[k]).T + wrist
        dx = amp * wt * s[k]
        xy[:, 0] += dx
        hands[k, d, :, 0] = xy[:, 0] / w
        hands[k, d, :, 1] = xy[:, 1] / h
        wi, ei = (P_LWR, P_LEL) if d == 0 else (P_RWR, P_REL)
        if not np.isnan(pose[k, wi, 0]):
            pose[k, wi, 0] += dx / w
        if not np.isnan(pose[k, ei, 0]):
            pose[k, ei, 0] += 0.3 * dx / w
    return hands, pose, t


def _chest(hands, pose, t, body: Body, rng, bank: HandBank | None):
    d, o = body.dom, 1 - body.dom
    w, h, U = body.w, body.h, body.unit
    seen = ~np.isnan(hands[:, d, 0, 0])
    idx = np.nonzero(seen)[0]
    if len(idx) < 2 or bank is None:
        return hands, pose, t
    # end of the sign proper: the last frame the hand is still up (drop the lowering tail)
    wy = (hands[:, d, 0, 1] * h - body.mid[1]) / U
    up = [k for k in idx if wy[k] < 1.0]
    e = int(up[-1] if up else idx[-1])
    hands, pose, t = hands[:e + 1], pose[:e + 1], t[:e + 1]
    dt = float(np.median(np.diff(t))) if len(t) > 2 else 33.3
    dt = float(np.clip(dt, 15.0, 70.0))
    k1, k2 = int(rng.integers(5, 10)), int(rng.integers(7, 15))
    k3 = int(rng.integers(3, 7)) if rng.random() < 0.5 else 0
    K = k1 + k2 + k3
    # target: flat hand across the middle of the chest, back of the hand to the camera, fingers
    # toward the other side, middle knuckle on the chest
    shape = bank.sample(rng, d, back=True)
    tip_dir = np.array([-body.side, 0.0]) @ _rot(body.side * rng.uniform(-0.45, -0.05)).T  # a little downward
    ang = math.atan2(tip_dir[0], -tip_dir[1])
    palm = body.palm * rng.uniform(0.92, 1.08)
    center = body.mid + np.array([body.side * rng.uniform(-0.12, 0.15) * U, rng.uniform(0.42, 0.72) * U])
    knuckle = (shape[9, :2] @ _rot(ang).T) * palm
    wrist_t = center - knuckle
    target = _place(shape, wrist_t, ang, palm, w, h)
    last = hands[-1, d].copy()
    start_ok = not np.isnan(last[0, 0])
    new_h = np.full((K, 2, 21, 3), np.nan)
    new_p = np.repeat(pose[-1:], K, axis=0)
    o_last = hands[-1, o].copy()
    o_drop = rng.random() < 0.5
    walk = np.cumsum(rng.normal(0, 0.004, (K, 2)), axis=0) * U
    for k in range(K):
        if k < k1:
            u = float(_smooth((k + 1) / k1))
            if start_ok:
                frame = last + (target - last) * u
                bump = np.array([body.side * 0.08 * U * math.sin(math.pi * u), -0.05 * U * math.sin(math.pi * u)])
                frame[:, 0] += bump[0] / w
                frame[:, 1] += bump[1] / h
            else:
                frame = target.copy()
                frame[:, 1] += (1 - u) * 0.8 * U / h
        elif k < k1 + k2:
            frame = target.copy()
            frame[:, 0] += walk[k, 0] / w
            frame[:, 1] += walk[k, 1] / h
        else:
            u = (k - k1 - k2 + 1) / max(1, k3)
            frame = target.copy()
            frame[:, 1] += u * 0.9 * U / h
            frame[:, 0] += body.side * u * 0.2 * U / w
        new_h[k, d] = frame
        if not np.isnan(o_last[0, 0]):
            if o_drop:
                if k < 3:
                    q = o_last.copy()
                    q[:, 1] += (k + 1) * 0.25 * U / h
                    new_h[k, o] = q
            else:
                new_h[k, o] = o_last
        wi, ei = (P_LWR, P_LEL) if d == 0 else (P_RWR, P_REL)
        wpx = frame[0, :2] * [w, h]
        new_p[k, wi] = wpx / [w, h]
        el = body.dsh + np.array([body.side * 0.15 * U, 0.72 * U])
        new_p[k, ei] = el / [w, h]
    t_new = t[-1] + dt * np.arange(1, K + 1)
    return np.concatenate([hands, new_h]), np.concatenate([pose, new_p]), np.concatenate([t, t_new])


def _other_hand(hands, pose, t, body: Body, rng, bank: HandBank | None):
    d, o = body.dom, 1 - body.dom
    w, h, U = body.w, body.h, body.unit
    if bank is None:
        return hands, pose, t
    T = len(t)
    shape = bank.sample(rng, o, back=False)
    ang = -body.side * rng.uniform(-0.12, 0.3)  # fingers up, a little outward
    palm = body.palm * rng.uniform(0.92, 1.08)
    wrist = body.osh + np.array([-body.side * rng.uniform(0.15, 0.5) * U, rng.uniform(0.0, 0.35) * U])
    rise = int(rng.integers(3, 8)) if rng.random() < 0.5 else 0
    walk = np.cumsum(rng.normal(0, 0.003, (T, 2)), axis=0) * U
    walk -= walk.mean(0)
    for k in range(T):
        wpos = wrist + walk[k] + rng.normal(0, 0.004, 2) * U
        if k < rise:
            wpos = wpos + np.array([0.0, (1 - float(_smooth((k + 1) / rise))) * 1.0 * U])
        hands[k, o] = _place(shape, wpos, ang + rng.normal(0, 0.02), palm, w, h)
        wi, ei = (P_LWR, P_LEL) if o == 0 else (P_RWR, P_REL)
        pose[k, wi] = wpos / [w, h]
        pose[k, ei] = (body.osh + np.array([-body.side * 0.35 * U, 0.65 * U])) / [w, h]
    return hands, pose, t


def _twice(hands, pose, t, body: Body, rng):
    """The span the signing hand is up, done twice: after its end the hands go back (3-6 frames) to
    where the movement started and do it again; the lowering tail follows the second time."""
    d = body.dom
    h, U = body.h, body.unit
    seen = ~np.isnan(hands[:, d, 0, 0])
    wy = (hands[:, d, 0, 1] * h - body.mid[1]) / U
    up = np.nonzero(seen & (np.where(seen, wy, 9.0) < 1.0))[0]
    if len(up) < 4:
        up = np.nonzero(seen)[0]
    if len(up) < 4:
        return hands, pose, t
    a, b = int(up[0]), int(up[-1])
    a2 = a + int((b - a) * rng.uniform(0.0, 0.2))
    k = int(rng.integers(3, 7))
    dt = float(np.clip(np.median(np.diff(t)) if len(t) > 2 else 33.3, 15.0, 70.0))

    def mix(x0, x1, u):
        out = x0 + (x1 - x0) * u
        return np.where(np.isnan(out), np.where(np.isnan(x0), x1, x0), out)

    th = np.stack([mix(hands[b], hands[a2], float(_smooth((j + 1) / (k + 1)))) for j in range(k)])
    tp = np.stack([mix(pose[b], pose[a2], float(_smooth((j + 1) / (k + 1)))) for j in range(k)])
    H = np.concatenate([hands[:b + 1], th, hands[a2:b + 1], hands[b + 1:]])
    P = np.concatenate([pose[:b + 1], tp, pose[a2:b + 1], pose[b + 1:]])
    steps = np.concatenate([np.diff(t[:b + 1]), np.full(k + 1, dt), np.diff(t[a2:b + 1]), np.diff(t[b:])])
    T = np.concatenate([[t[0]], t[0] + np.cumsum(steps)])
    return H, P, T[:len(H)]
