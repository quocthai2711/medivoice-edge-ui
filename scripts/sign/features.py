"""Model input v1 for the trained sign recogniser. web/src/sign/modelInput.ts is the exact port
(the parity test web/tests/sign_parity.test.ts compares both on the same clips).

clip = hands (T, 2, 21, 3) [signer's left, right] normalised image coords, NaN when not seen;
       pose (T, 13, 2) POSE_KEEP points, NaN when not seen; t (T,) ms; wh (2,)

Output (T_OUT, 160) float32:
  [0:60)    dominant hand: 20 points minus the wrist, divided by palm size (shape + orientation)
  [60:63)   zeros (reserved)
  [63:66)   dominant wrist x, y (shoulder units from the shoulder midpoint), palm size / shoulder - 1
  [66]      dominant hand seen (1/0)
  [67:134)  the other hand, same layout
  [134:160) 13 pose points x, y (shoulder units)
Space: mirrored (as the signer sees a mirror), then flipped so the dominant hand is always on +x.
The dominant hand is the more active one in the clip (no user setting needed).
"""

from __future__ import annotations

import numpy as np

T_OUT = 32
HAND = 67           # 63 shape + 3 global + 1 seen
DIM = 2 * HAND + 26  # 160
P_LSH, P_RSH = 5, 6
PALM_PER_SHOULDER = 0.27
MAX_GAP = 8


def _interp_gaps(x: np.ndarray, seen: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear fill of runs of unseen frames no longer than max_gap between seen frames."""
    x = x.copy()
    seen = seen.copy()
    n = len(seen)
    i = 0
    while i < n:
        if seen[i]:
            i += 1
            continue
        j = i
        while j < n and not seen[j]:
            j += 1
        if i > 0 and j < n and j - i <= max_gap:
            for k in range(i, j):
                a = (k - i + 1) / (j - i + 1)
                x[k] = x[i - 1] + (x[j] - x[i - 1]) * a
            seen[i:j] = True
        i = j
    return x, seen


def dominant_side(hands: np.ndarray) -> int:
    """0 = signer's left, 1 = right: presence share plus how far the wrist travels."""
    score = []
    for s in (0, 1):
        wr = hands[:, s, 0, :2]
        ok = ~np.isnan(wr[:, 0])
        pres = ok.mean() if len(ok) else 0.0
        w = wr[ok]
        motion = float(np.abs(np.diff(w, axis=0)).sum()) if len(w) > 1 else 0.0
        score.append(pres + 4.0 * motion)
    return 1 if score[1] >= score[0] else 0


def clip_features(hands: np.ndarray, pose: np.ndarray, t: np.ndarray, wh: np.ndarray, t_out: int = T_OUT) -> np.ndarray | None:
    hands = np.asarray(hands, np.float64)
    pose = np.asarray(pose, np.float64)
    t = np.asarray(t, np.float64)
    w, h = float(wh[0]), float(wh[1])
    seen_any = ~np.isnan(hands[:, :, 0, 0]).all(axis=1)
    idx = np.nonzero(seen_any)[0]
    if len(idx) < 2:
        return None
    a, b = idx[0], idx[-1] + 1
    hands, pose, t = hands[a:b], pose[a:b], t[a:b]
    dom = dominant_side(hands)
    flip = -1.0 if dom == 0 else 1.0
    # to (mirrored, dominance-flipped) pixels
    P = np.empty_like(hands)
    P[..., 0] = flip * (1.0 - hands[..., 0]) * w
    P[..., 1] = hands[..., 1] * h
    P[..., 2] = hands[..., 2] * w
    Q = np.empty_like(pose)
    Q[..., 0] = flip * (1.0 - pose[..., 0]) * w
    Q[..., 1] = pose[..., 1] * h
    order = [dom, 1 - dom]
    P = P[:, order]
    # body frame: median shoulders; fallback from palm size
    ls, rs = Q[:, P_LSH], Q[:, P_RSH]
    okp = ~np.isnan(ls[:, 0]) & ~np.isnan(rs[:, 0])
    if okp.any():
        mid = (ls[okp] + rs[okp]) / 2
        ox, oy = np.median(mid[:, 0]), np.median(mid[:, 1])
        unit = float(np.median(np.hypot(*(ls[okp] - rs[okp]).T)))
    else:
        unit = 0.0
    if not okp.any() or unit < 8:
        palms = np.linalg.norm(P[:, :, 0] - P[:, :, 9], axis=-1)
        palms = palms[~np.isnan(palms)]
        unit = float(np.median(palms)) / PALM_PER_SHOULDER if len(palms) else 0.4 * h
        ox, oy = flip * w / 2, 0.62 * h
    T = len(t)
    feat = np.zeros((T, DIM), np.float64)
    seen = np.zeros((T, 2), bool)
    for r in range(2):
        pts = P[:, r]
        ok = ~np.isnan(pts[:, 0, 0])
        palm = np.linalg.norm(pts[:, 0] - pts[:, 9], axis=-1)
        palm = np.where(ok & (palm > 1e-6), palm, 1.0)
        local = (pts[:, 1:] - pts[:, :1]) / palm[:, None, None]
        o = r * HAND
        feat[:, o:o + 60] = local.reshape(T, 60)
        # (63 slots for shape: 20 points x 3 = 60, padded to keep the layout round)
        feat[:, o + 63] = (pts[:, 0, 0] - ox) / unit
        feat[:, o + 64] = (pts[:, 0, 1] - oy) / unit
        feat[:, o + 65] = palm / unit / PALM_PER_SHOULDER - 1.0
        feat[:, o + 66] = 1.0
        feat[~ok, o:o + HAND] = 0.0
        seen[:, r] = ok
    feat[:, 2 * HAND:] = np.nan_to_num(((Q - [ox, oy]) / unit).reshape(T, 26), nan=0.0)
    # fill short gaps per hand (the 'seen' flag becomes 1 there too)
    for r in range(2):
        o = r * HAND
        if seen[:, r].sum() < max(2, 0.2 * T):
            feat[:, o:o + HAND] = 0.0
            continue
        block, s2 = _interp_gaps(feat[:, o:o + HAND], seen[:, r], MAX_GAP)
        block[s2, HAND - 1] = 1.0
        block[~s2] = 0.0
        feat[:, o:o + HAND] = block
    # resample to t_out steps uniformly in time (linear)
    tt = np.linspace(t[0], t[-1], t_out) if t[-1] > t[0] else np.full(t_out, t[0])
    out = np.zeros((t_out, DIM), np.float32)
    j = 0
    for s, x in enumerate(tt):
        while j < T - 2 and t[j + 1] < x:
            j += 1
        k = min(j + 1, T - 1)
        f = 0.0 if t[k] <= t[j] else min(1.0, max(0.0, (x - t[j]) / (t[k] - t[j])))
        out[s] = feat[j] + (feat[k] - feat[j]) * f
    # a hand seen at only one of the two frames: keep the nearest frame's values for it
    for r in range(2):
        o = r * HAND
        for s, x in enumerate(tt):
            m = out[s, o + HAND - 1]
            if 0.0 < m < 1.0:
                n = int(np.argmin(np.abs(t - x)))
                out[s, o:o + HAND] = feat[n, o:o + HAND]
    return out
