"""Offline reader for photos of a home blood-pressure monitor screen.

Classic computer vision, no network, no model download:

1. Candidate screen regions: quadrilaterals from edge contours (the LCD,
   its frame, the device body) plus the whole photo. Each is
   perspective-corrected to a normalised size.
2. Segment mask: morphological black-hat (dark segments on a light LCD)
   or top-hat (lit segments on a dark backlit LCD) + Otsu, with a floor so
   faint "ghost" segments stay off.
3. Connected components are merged into digit blobs when they nearly
   touch (gap below 0.6x the stroke width, measured with a distance
   transform); blobs too wide for one digit are split at projection valleys.
4. Italic slant: per-blob shear search (max column-projection energy),
   median over the large blobs = font slant; removed before decoding.
5. Each blob is decoded twice - sampling windows at the 7 segment positions
   and scan-line crossings of the 7 segment zones - and the two must agree
   for full confidence; "1" is the narrow-bar special case. Lit segments
   (backlit LCD, red LED) are read from the brightest colour channel.
6. Digits are chained into numbers (same height, same line, small gaps),
   and the (SYS, DIA, PULSE) assignment with the best layout + plausibility
   score is chosen across all candidate regions.
7. Plausibility and quality gates ported from VieGrand meter-scan.ts decide
   confidence and needs_retake with a Vietnamese reason.

The UI always shows the numbers for the person to confirm or edit, so the
goal is honest confidence, not "never fail".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .synth_lcd import DIGIT_SEGMENTS, DIGIT_SEGMENTS_ALT

cv2.setNumThreads(2)

SEG_ORDER = "abcdefg"
_PATTERNS: dict[str, str] = {}
for _d, _s in list(DIGIT_SEGMENTS.items()) + list(DIGIT_SEGMENTS_ALT.items()):
    _PATTERNS["".join("1" if c in _s else "0" for c in SEG_ORDER)] = _d

# Plausibility limits (contract + VieGrand meter-scan.ts)
SYS_RANGE = (60, 260)
DIA_RANGE = (30, 160)
PULSE_RANGE = (30, 220)
MIN_PULSE_PRESSURE = 10

MAX_IMAGE_BYTES = 12 * 1024 * 1024
WORK_MAX_SIDE = 1000
TIME_BUDGET_S = 0.8  # CPU seconds of this thread (wall time depends on machine load)
_VIZ: list | None = None
# Ablation switches for the evaluation scripts (defaults = shipped behaviour).
_OPT = {"counter": True, "vch": False, "vpol": True, "hbar": True, "h075": True}

REASONS_VI = {
    "decode": "Không mở được ảnh. Hãy chụp lại (ảnh JPG hoặc PNG).",
    "no_screen": "Không tìm thấy các con số trên màn hình máy đo. Đưa trọn màn hình vào khung, chụp thẳng và đủ sáng.",
    "too_small": "Màn hình máy đo quá nhỏ trong ảnh. Đưa máy lại gần camera để màn hình chiếm khoảng nửa khung hình, rồi chụp lại.",
    "incomplete": "Chưa đọc đủ số tâm thu và tâm trương. Đưa trọn màn hình vào khung và chụp lại.",
    "implausible": "Các số đọc được chưa hợp lý (tâm thu phải lớn hơn tâm trương ít nhất 10). Chụp lại thẳng màn hình.",
    "glare": "Ảnh bị lóa trên màn hình. Nghiêng máy đo một chút để tránh đèn rồi chụp lại thẳng màn hình.",
    "blur": "Ảnh mờ / bị lóa. Giữ máy yên, chạm để lấy nét rồi chụp lại thẳng màn hình.",
    "ambiguous": "Một vài chữ số chưa rõ. Hãy kiểm tra lại từng số trước khi lưu.",
    "no_pulse": "Chưa đọc được nhịp tim; có thể nhập tay nếu cần.",
    "too_big": "Ảnh quá lớn (tối đa 12 MB).",
}


@dataclass
class Digit:
    ch: str
    conf: float
    box: tuple[float, float, float, float]  # x, y, w, h in deskewed warp coords


@dataclass
class Number:
    digits: list[Digit]
    value: int = 0
    box: tuple[float, float, float, float] = (0, 0, 0, 0)
    conf: float = 0.0

    def __post_init__(self):
        self.digits.sort(key=lambda d: d.box[0])
        self.value = int("".join(d.ch for d in self.digits))
        xs0 = min(d.box[0] for d in self.digits)
        ys0 = min(d.box[1] for d in self.digits)
        xs1 = max(d.box[0] + d.box[2] for d in self.digits)
        ys1 = max(d.box[1] + d.box[3] for d in self.digits)
        self.box = (xs0, ys0, xs1 - xs0, ys1 - ys0)
        self.conf = min(d.conf for d in self.digits)

    @property
    def h(self):
        return max(d.box[3] for d in self.digits)

    @property
    def cy(self):
        return self.box[1] + self.box[3] / 2


@dataclass
class Candidate:
    score: float
    sys: Number | None
    dia: Number | None
    pulse: Number | None
    to_src: object  # callable mapping Nx2 deskewed-warp points to source pixels
    glare: float = 0.0
    sharp: float = 0.0
    n_numbers: int = 0
    runner_up_gap: float = 9.0
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- utils

def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _find_quads(gray: np.ndarray, max_quads: int = 4) -> list[np.ndarray]:
    h, w = gray.shape
    area_img = float(h * w)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 90)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads: list[tuple[float, np.ndarray]] = []
    for c in contours:
        a = cv2.contourArea(c)
        if a < 0.02 * area_img or a > 0.97 * area_img:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.025 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            q = _order_quad(approx)
        else:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            if a / max(rect[1][0] * rect[1][1], 1.0) < 0.85:
                continue
            q = _order_quad(box)
        qa = cv2.contourArea(q)
        wq = np.linalg.norm(q[1] - q[0])
        hq = np.linalg.norm(q[3] - q[0])
        if min(wq, hq) < 40 or not (0.35 < wq / max(hq, 1) < 3.0):
            continue
        quads.append((qa, q))
    # de-duplicate (same region found by inner/outer edge of a dilated contour);
    # keep the largest few (LCD, LCD frame, device body), then try small -> large
    quads.sort(key=lambda t: -t[0])
    kept: list[tuple[float, np.ndarray]] = []
    for a, q in quads:
        if any(abs(a - ka) / ka < 0.12 and np.abs(q - kq).max() < 0.06 * max(h, w) for ka, kq in kept):
            continue
        kept.append((a, q))
        if len(kept) >= max_quads:
            break
    kept.sort(key=lambda t: t[0])
    return [q for _, q in kept]


def _warp(img: np.ndarray, quad: np.ndarray | None, target_h: int):
    """Perspective-correct a quad (or resize the whole image). Returns (warp, H_src_to_warp)."""
    if quad is None:
        h, w = img.shape[:2]
        s = target_h / h
        if w * s > 1.6 * target_h:
            s = 1.6 * target_h / w
        M = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], np.float64)
        out = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return out, M
    wq = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    hq = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    th = target_h
    tw = int(np.clip(th * wq / max(hq, 1), th * 0.4, th * 2.0))
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    out = cv2.warpPerspective(img, M, (tw, th), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return out, M.astype(np.float64)


def _segment_mask(gray: np.ndarray, polarity: str) -> np.ndarray:
    h = gray.shape[0]
    k = int(h * 0.13) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))  # separable -> fast
    op = cv2.MORPH_BLACKHAT if polarity == "dark" else cv2.MORPH_TOPHAT
    resp = cv2.morphologyEx(gray, op, ker)
    resp = cv2.GaussianBlur(resp, (3, 3), 0)
    otsu, _ = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi = float(np.percentile(resp, 99.5))
    thr = max(float(otsu), 0.33 * hi, 14.0)
    mask = (resp > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return _drop_frame(mask)


def _drop_frame(mask: np.ndarray) -> np.ndarray:
    """Remove long strokes along the crop border (the LCD bezel after perspective
    correction); digits that touch the bezel would otherwise fuse with it."""
    H, W = mask.shape
    m = max(2, int(0.025 * min(H, W)))
    edge = np.zeros_like(mask)
    edge[:m, :] = 1
    edge[-m:, :] = 1
    edge[:, :m] = 1
    edge[:, -m:] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask & edge, connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if w > 0.5 * W or h > 0.5 * H:  # longer than any digit stroke
            out[labels == i] = 0  # only the part inside the border band
    return out


def _estimate_slant(mask: np.ndarray) -> float:
    """Italic slant (dx/dy) that makes vertical strokes upright.

    Searches shears that maximise the energy of the column projection
    (upright vertical segments stack into sharp peaks)."""
    H, W = mask.shape
    small = mask
    if H > 300:
        f = 300 / H
        small = cv2.resize(mask, (max(1, int(W * f)), 300), interpolation=cv2.INTER_NEAREST)
    h, w = small.shape
    pad = int(0.4 * h / 2) + 2

    def energy(mm: float) -> float:
        A = np.array([[1, -mm, mm * h / 2 + pad], [0, 1, 0]], np.float32)
        sh = cv2.warpAffine(small, A, (w + 2 * pad, h), flags=cv2.INTER_NEAREST)
        proj = sh.sum(axis=0).astype(np.float64)
        return float((proj ** 2).sum())

    grid = np.arange(-0.35, 0.151, 0.05)
    scores = [energy(float(m)) for m in grid]
    m0 = float(grid[int(np.argmax(scores))])
    fine = np.arange(m0 - 0.0375, m0 + 0.0376, 0.0125)
    scores = [energy(float(m)) for m in fine]
    return float(fine[int(np.argmax(scores))])


def _decode_blob(mask: np.ndarray, box, t: float) -> tuple[str | None, float]:
    x, y, w, h = box
    sub = mask[y:y + h, x:x + w]
    if h < 10:
        return None, 0.0
    ar = w / h
    if ar < 0.34:
        fill = float(sub.mean())
        if fill > 0.55 and h > 3 * w:
            return "1", 0.9 if fill > 0.7 else 0.6
        return None, 0.0
    if ar > 1.0:
        return None, 0.0
    t = float(np.clip(t, 2.0, 0.3 * h))
    r = max(1.0, 0.3 * t)

    def frac(x0, x1, y0, y1):
        x0, x1 = int(max(0, x0)), int(min(w, max(x0 + 1, x1)))
        y0, y1 = int(max(0, y0)), int(min(h, max(y0 + 1, y1)))
        win = sub[y0:y1, x0:x1]
        return float(win.mean()) if win.size else 0.0

    xl, xr = t / 2, w - t / 2
    vals = [
        frac(0.3 * w, 0.7 * w, t / 2 - r, t / 2 + r),            # a
        frac(xr - r, xr + r, 0.18 * h, 0.36 * h),                # b
        frac(xr - r, xr + r, 0.64 * h, 0.82 * h),                # c
        frac(0.3 * w, 0.7 * w, h - t / 2 - r, h - t / 2 + r),    # d
        frac(xl - r, xl + r, 0.64 * h, 0.82 * h),                # e
        frac(xl - r, xl + r, 0.18 * h, 0.36 * h),                # f
        frac(0.3 * w, 0.7 * w, h / 2 - r, h / 2 + r),            # g
    ]
    # Every digit except "1" has two counters (the holes / open areas inside the upper and
    # lower halves). A solid blob - one fat segment, a battery icon, glare - has none and
    # would otherwise sample as a perfect "8".
    yu, yl = h / 4 + t / 4, 3 * h / 4 - t / 4   # counter centres
    upper = frac(0.42 * w, 0.58 * w, yu - 0.05 * h, yu + 0.05 * h)
    lower = frac(0.42 * w, 0.58 * w, yl - 0.05 * h, yl + 0.05 * h)
    if _OPT["counter"] and min(upper, lower) > 0.6:
        return None, 0.0

    win = _match(vals, 0.45)

    # Line-crossing estimate: share of scan lines through each segment's zone
    # that hit ink. Insensitive to stroke width and to segments that touch.
    def rows_hit(x0, x1, y0, y1):
        z = sub[int(y0 * h):max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 1, int(x1 * w))]
        return float(z.any(axis=1).mean()) if z.size else 0.0

    def cols_hit(x0, x1, y0, y1):
        z = sub[int(y0 * h):max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 1, int(x1 * w))]
        return float(z.any(axis=0).mean()) if z.size else 0.0

    cross = [
        cols_hit(0.32, 0.68, 0.0, 0.2),     # a
        rows_hit(0.68, 1.0, 0.15, 0.38),    # b
        rows_hit(0.68, 1.0, 0.62, 0.85),    # c
        cols_hit(0.32, 0.68, 0.8, 1.0),     # d
        rows_hit(0.0, 0.32, 0.62, 0.85),    # e
        rows_hit(0.0, 0.32, 0.15, 0.38),    # f
        cols_hit(0.32, 0.68, 0.4, 0.6),     # g
    ]
    crs = _match(cross, 0.5)
    if win[0] is not None and win[0] == crs[0]:
        return win[0], max(win[1], crs[1])
    if win[0] is None and crs[0] is not None:
        return crs[0], crs[1] * 0.8
    if crs[0] is None and win[0] is not None:
        return win[0], win[1] * 0.8
    if win[0] is None:
        return None, 0.0
    return (win if win[1] >= crs[1] else crs)[0], 0.5 * max(win[1], crs[1])


def _match(vals: list[float], thr: float) -> tuple[str | None, float]:
    bits = "".join("1" if v > thr else "0" for v in vals)
    margins = [min(1.0, abs(v - thr) / 0.3) for v in vals]
    if bits in _PATTERNS:
        return _PATTERNS[bits], float(min(margins))
    # nearest pattern at Hamming distance 1, flipping the least certain segment
    order = np.argsort(margins)
    for idx in order[:2]:
        flipped = bits[:idx] + ("0" if bits[idx] == "1" else "1") + bits[idx + 1:]
        if flipped in _PATTERNS:
            return _PATTERNS[flipped], 0.25 * (1 - margins[idx])
    return None, 0.0


def _best_split(sub: np.ndarray, t: float):
    """Split a blob that is too wide for one digit (touching neighbours, e.g. "1"+"8").

    Tries cuts at the deepest column-projection minima and keeps the split whose
    weakest piece decodes most confidently. Returns [(box, ch, conf)] or None."""
    h, w = sub.shape
    step = max(1, h // 40)
    cache: dict[tuple[int, int], tuple] = {}
    proj = sub.sum(axis=0).astype(np.float64)
    # A cut must pass through a projection valley: cutting an "8" at its left
    # bars would otherwise yield a perfect "1" + "3".
    pmax = max(1.0, float(proj.max()))
    valley = proj <= 0.3 * pmax

    def piece(a: int, b: int):
        key = (a, b)
        if key not in cache:
            p = sub[:, a:b]
            cols = np.nonzero(p.any(axis=0))[0]
            rows = np.nonzero(p.any(axis=1))[0]
            res = None
            if len(cols) and len(rows):
                x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
                if (y1 - y0) >= 0.75 * h:
                    crop = p[y0:y1, x0:x1]
                    ch, conf = _decode_blob(crop, (0, 0, crop.shape[1], crop.shape[0]), t)
                    if ch is not None:
                        res = ((int(a + x0), int(y0), int(x1 - x0), int(y1 - y0)), ch, conf)
            cache[key] = res
        return cache[key]

    def split(a: int, k: int):
        """Best split of columns [a, w) into k digits: (score, pieces)."""
        if k == 1:
            p = piece(a, w)
            return (p[2], [p]) if p else (-1.0, None)
        firsts = []
        for c in range(a + max(2, int(0.1 * h)), min(w - int(0.1 * h), a + int(0.8 * h)) + 1, step):
            if not valley[min(c, w - 1)]:
                continue
            p = piece(a, c)
            if p is not None:
                # prefer the deepest valley: a cut through a stroke edge leaves junk
                firsts.append((p[2] - 0.6 * proj[min(c, w - 1)] / pmax, c, p))
        firsts.sort(key=lambda f: -f[0])
        best = (-1.0, None)
        for conf, c, p in firsts[:4]:
            s, rest = split(c, k - 1)
            if rest is not None and min(conf, s) > best[0]:
                best = (min(conf, s), [p] + rest)
        return best

    best = (-1.0, None)
    for k in (2, 3) if w > 1.15 * h else (2,):
        cand = split(0, k)
        if cand[1] is not None and cand[0] > best[0] + 0.05:
            best = cand
    return best[1]


def _digits_from_mask(mask: np.ndarray, merge_k: float = 0.6, info: dict | None = None) -> list[Digit]:
    """Blob-based digits. If `info` is given it receives the font slant and every blob
    (decoded or not) for the row reader."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return []
    H = mask.shape[0]
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    keep = [i for i in range(1, n) if stats[i, 4] >= 12 and max(stats[i, 2], stats[i, 3]) >= 6
            and stats[i, 3] < 0.7 * H]
    if not keep:
        return []
    if len(keep) > 400:
        keep = sorted(keep, key=lambda i: -stats[i, 4])[:400]
    st = stats[keep].astype(np.float64)
    thick = np.empty(len(keep))
    for j, i in enumerate(keep):
        x, y, w, h, _ = stats[i]
        d = dist[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i]
        thick[j] = max(1.0, 2.0 * float(np.percentile(d, 95)))
    x0, y0 = st[:, 0], st[:, 1]
    x1, y1 = x0 + st[:, 2], y0 + st[:, 3]
    gx = np.maximum(0, np.maximum(x0[:, None], x0[None]) - np.minimum(x1[:, None], x1[None]))
    gy = np.maximum(0, np.maximum(y0[:, None], y0[None]) - np.minimum(y1[:, None], y1[None]))
    tmin = np.minimum(thick[:, None], thick[None])
    tmax = np.maximum(thick[:, None], thick[None])
    adj = (gx <= merge_k * tmin + 1) & (gy <= merge_k * tmin + 1) & (tmax <= 1.7 * tmin)
    # Two horizontal bars one above the other never touch inside a digit (a, g, d are
    # separated by the vertical segments); when they are close it is the "d" of one row
    # sitting on the "a" of the next row.
    hbar = st[:, 2] >= 1.8 * st[:, 3]
    if _OPT["hbar"]:
        adj &= ~(hbar[:, None] & hbar[None] & (gy > 0) & (gx == 0))
    np.fill_diagonal(adj, True)
    # union-find over adjacency
    parent = list(range(len(keep)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = np.nonzero(np.triu(adj, 1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for j in range(len(keep)):
        groups.setdefault(find(j), []).append(j)

    blobs = []
    for members in groups.values():
        bx0 = int(x0[members].min())
        by0 = int(y0[members].min())
        bx1 = int(x1[members].max())
        by1 = int(y1[members].max())
        w, h = bx1 - bx0, by1 - by0
        if h < 12 or h > 0.7 * H or w > 2.6 * h:
            continue
        t = float(np.average(thick[members], weights=st[members, 4]))
        if t > 0.35 * h:
            continue
        sub = np.zeros((h, w), np.uint8)
        for j in members:
            i = keep[j]
            x, y, ww, hh, _ = stats[i]
            sub[y - by0:y - by0 + hh, x - bx0:x - bx0 + ww] |= (labels[y:y + hh, x:x + ww] == i).astype(np.uint8)
        blobs.append(((bx0, by0, w, h), sub, t))
    if not blobs:
        return []
    blobs = _split_fused_rows(blobs)

    # Italic slant: per-blob estimate on the larger blobs, median = font slant.
    hmax = max(b[0][3] for b in blobs)
    big = sorted((b for b in blobs if b[0][3] >= 0.45 * hmax and 0.12 <= b[0][2] / b[0][3] <= 1.6),
                 key=lambda b: -b[0][3])[:6]  # the six tallest are enough (and bound the cost)
    slants = [_estimate_slant(sub) for (bx, sub, t) in big]
    font_slant = float(np.median(slants)) if slants else 0.0
    if info is not None:
        info["slant"] = font_slant
        info["blobs"] = [(bx, t) for (bx, sub, t) in blobs]

    digits: list[Digit] = []
    for (bx0, by0, w, h), sub, t in blobs:
        ch, conf = _decode_sheared(sub, t, font_slant)
        dsub, (ox, oy) = _deshear(sub, font_slant, with_offset=True)
        if dsub.shape[1] > 0.72 * dsub.shape[0]:
            decoded = _best_split(dsub, t)
            # a real digit is rarely wider than 0.7 h; prefer a confident split
            if decoded and min(p[2] for p in decoded) >= max(0.35, (conf if ch else 0.0) - 0.1):
                for (px, py, pw, ph), pch, pconf in decoded:
                    digits.append(Digit(pch, pconf * 0.9,
                                        (float(bx0 + px + ox), float(by0 + py + oy), float(pw), float(ph))))
                continue
        if ch is None:
            continue
        digits.append(Digit(ch, conf, (float(bx0), float(by0), float(w), float(h))))
    return digits


def _split_fused_rows(blobs: list) -> list:
    """Cut blobs that are two rows stacked (DIA touching PULSE on tightly packed LCDs)
    at the emptiest row near their middle."""
    hs = sorted((b[0][3] for b in blobs), reverse=True)
    if len(hs) < 2:
        return blobs
    ref_pool = [h for h in hs[:6] if h <= 1.6 * hs[min(1, len(hs) - 1)]] or hs[:1]
    ref = float(np.median(ref_pool))
    out = []
    for (bx0, by0, w, h), sub, t in blobs:
        if h <= 1.6 * ref or h < 30:
            out.append(((bx0, by0, w, h), sub, t))
            continue
        proj = sub.sum(axis=1).astype(np.float64)
        lo, hi = int(0.3 * h), int(0.7 * h)
        cut = lo + int(np.argmin(proj[lo:hi]))
        for part, oy in ((sub[:cut], 0), (sub[cut:], cut)):
            rows = np.nonzero(part.any(axis=1))[0]
            cols = np.nonzero(part.any(axis=0))[0]
            if len(rows) == 0:
                continue
            crop = part[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            out.append(((bx0 + int(cols[0]), by0 + oy + int(rows[0]), crop.shape[1], crop.shape[0]), crop, t))
    return out


def _deshear(sub: np.ndarray, m: float, with_offset: bool = False):
    """Remove slant m (dx/dy) and crop to the tight box.

    with_offset: also return (dx, dy) so that original ~= cropped + offset at mid-height."""
    if abs(m) < 1e-3:
        return (sub, (0, 0)) if with_offset else sub
    h, w = sub.shape
    pad = int(abs(m) * h / 2) + 2
    A = np.array([[1, -m, m * h / 2 + pad], [0, 1, 0]], np.float32)
    out = cv2.warpAffine(sub, A, (w + 2 * pad, h), flags=cv2.INTER_NEAREST)
    cols = np.nonzero(out.any(axis=0))[0]
    rows = np.nonzero(out.any(axis=1))[0]
    if len(cols) == 0:
        return (out, (-pad, 0)) if with_offset else out
    crop = out[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return (crop, (int(cols[0]) - pad, int(rows[0]))) if with_offset else crop


def _decode_sheared(sub: np.ndarray, t: float, font_slant: float):
    """Decode with the font slant; fall back to the blob's own slant."""
    d = _deshear(sub, font_slant)
    ch, conf = _decode_blob(d, (0, 0, d.shape[1], d.shape[0]), t)
    if ch is not None and conf >= 0.5:
        return ch, conf
    own = _estimate_slant(sub)
    if abs(own - font_slant) > 0.04:
        d2 = _deshear(sub, own)
        ch2, conf2 = _decode_blob(d2, (0, 0, d2.shape[1], d2.shape[0]), t)
        if ch2 is not None and conf2 > conf + 0.15:
            return ch2, conf2 * 0.9
    return ch, conf


def _numbers_from_digits(digits: list[Digit]) -> list[Number]:
    if not digits:
        return []
    ds = sorted(digits, key=lambda d: d.box[0])
    n = len(ds)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        xi, yi, wi, hi = ds[i].box
        best_j, best_gap = -1, 1e9
        for j in range(i + 1, n):
            xj, yj, wj, hj = ds[j].box
            ratio = max(hi, hj) / max(1.0, min(hi, hj))
            if ratio > 1.5:  # "4"/"7"/"1" boxes lack the a/d bars, so they are shorter
                continue
            ov = min(yi + hi, yj + hj) - max(yi, yj)
            if ov < 0.6 * min(hi, hj):
                continue
            gap = xj - (xi + wi)
            href = max(hi, hj)
            if -0.15 * href <= gap <= 1.1 * href and gap < best_gap:
                best_j, best_gap = j, gap
        if best_j >= 0:
            ra, rb = find(i), find(best_j)
            if ra != rb:
                parent[ra] = rb
    groups: dict[int, list[Digit]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(ds[i])
    out = []
    for g in groups.values():
        if not (2 <= len(g) <= 3):
            continue
        num = Number(list(g))
        if len(g) == 3 and num.digits[0].ch not in "12":
            continue
        # every seven-segment digit (incl. "1", "4", "7") spans nearly the full digit height;
        # a much shorter member is a fragment, not a digit of this number
        hmax = max(dd.box[3] for dd in num.digits)
        if _OPT["h075"] and any(dd.box[3] < 0.75 * hmax for dd in num.digits):
            continue
        out.append(num)
    return out


def _rows_from_blobs(blobs: list) -> list[tuple[float, float, float, float, float]]:
    """Group blobs (decoded or not) into text rows: (x0, y0, x1, y1, thickness).

    Half-height fragments (a "0" broken at its waist) still join their row, so the row
    band covers the whole digit height even where the blob reader failed."""
    items = [(b[0], b[1], b[0] + b[2], b[1] + b[3], t) for b, t in blobs if b[3] >= 12]
    if not items:
        return []
    # a blob much taller than the digits around it is two rows fused together: no seed
    items = sorted(items, key=lambda r: -(r[3] - r[1]))
    while len(items) > 1 and (items[0][3] - items[0][1]) > 1.6 * (items[1][3] - items[1][1]):
        items = items[1:]
    rows: list[dict] = []
    for it in items:
        h = it[3] - it[1]
        cy = (it[1] + it[3]) / 2
        home = None
        for r in rows:
            rh = r["y1"] - r["y0"]
            if abs(cy - (r["y0"] + r["y1"]) / 2) > 0.3 * rh or not (rh / 2.4 <= h <= 1.3 * rh):
                continue
            gap = max(r["x0"] - it[2], it[0] - r["x1"], 0)
            if gap <= 1.3 * rh:
                home = r
                break
        if home is None:
            if h >= 15:
                rows.append({"x0": it[0], "y0": it[1], "x1": it[2], "y1": it[3], "t": [it[4]]})
            continue
        home["x0"], home["x1"] = min(home["x0"], it[0]), max(home["x1"], it[2])
        home["t"].append(it[4])
        if h >= 0.8 * (home["y1"] - home["y0"]):  # full-height member refines the band
            home["y0"], home["y1"] = min(home["y0"], it[1]), max(home["y1"], it[3])
    return [(r["x0"], r["y0"], r["x1"], r["y1"], float(np.median(r["t"]))) for r in rows]


def _read_row(mask: np.ndarray, row, slant: float, digits: list[Digit] | None = None) -> Number | None:
    """Read a number by digit cells: right-aligned cells of equal pitch, all ink inside a
    cell is one digit whether or not its segments touch (gapped fonts, LEDs) and whether
    or not neighbours touch each other."""
    x0, y0, x1, y1, t = row
    H, W = mask.shape
    h = y1 - y0
    if h < 12:
        return None
    pad_y = int(0.08 * h)
    ya, yb = int(max(0, y0 - pad_y)), int(min(H, y1 + pad_y))
    # the blob row may miss digits that were fused into other blobs: grow the band over
    # ink that continues the row (gaps up to 0.45 h, the normal digit spacing)
    rowink = mask[int(y0 + 0.2 * h):int(y1 - 0.2 * h) + 1].any(axis=0)
    xr = int(x1)
    gap = 0
    while xr < W and gap <= 0.45 * h:
        gap = 0 if rowink[xr] else gap + 1
        xr += 1
    xa, xb = int(max(0, x0 - 0.5 * h)), int(min(W, xr - gap + 2))
    band = mask[ya:yb, xa:xb]
    if band.size == 0 or band.sum() == 0:
        return None
    band, (ox, oy) = _deshear(band, slant, with_offset=True)
    bh, bw = band.shape
    colink = band.sum(axis=0)
    ink_cols = np.nonzero(colink >= 2)[0]
    if len(ink_cols) == 0:
        return None
    R = int(ink_cols[-1]) + 1

    # cell pitch from digits the blob reader already decoded in this row, plus a coarse
    # grid: blob geometry can be wrong exactly when this reader is needed (fused digits)
    inrow = [d for d in (digits or []) if min(d.box[1] + d.box[3], y1) - max(d.box[1], y0) >= 0.5 * d.box[3]
             and d.box[3] >= 0.75 * h]
    rights = sorted(d.box[0] + d.box[2] for d in inrow)
    steps = [q - p_ for p_, q in zip(rights, rights[1:]) if q - p_ >= 0.25 * h]
    p_cands = list(np.arange(0.3, 1.01, 0.05) * h)
    if steps:
        p_cands += list(np.array([0.97, 1.0, 1.03]) * min(steps))

    cmax = max(1.0, float(colink.max()))
    snap = max(2, int(0.08 * h))
    cache: dict[tuple[int, int], tuple | None] = {}

    def boundary(target: float) -> int | None:
        """Snap a cell edge to the emptiest column nearby; it must not slice a stroke
        (else the right bars of a "3" read as a "1")."""
        a_, b_ = int(round(target)) - snap, int(round(target)) + snap + 1
        if b_ <= 0:
            return 0
        a_, b_ = max(0, a_), min(bw, b_)
        if a_ >= b_:
            return None
        x = a_ + int(np.argmin(colink[a_:b_]))
        return x if colink[x] <= 0.3 * cmax else None

    def cell(lft: int, r: int):
        key = (max(0, lft), max(1, r))
        if key not in cache:
            c = band[:, key[0]:key[1]]
            cols = np.nonzero(c.any(axis=0))[0]
            rows_ = np.nonzero(c.any(axis=1))[0]
            res = None
            if len(cols) and (rows_[-1] - rows_[0] + 1) >= 0.72 * h:
                crop = c[rows_[0]:rows_[-1] + 1, cols[0]:cols[-1] + 1]
                ch, conf = _decode_blob(crop, (0, 0, crop.shape[1], crop.shape[0]), t)
                if ch is not None:
                    res = (ch, conf, (float(key[0] + cols[0] + ox + xa), float(rows_[0] + oy + ya),
                                      float(crop.shape[1]), float(crop.shape[0])))
            cache[key] = res
        return cache[key]

    best = None
    for P in p_cands:
        for n in (3, 2):
            edges = [R]
            for _ in range(n):
                e = boundary(edges[-1] - P)
                if e is None or (edges[-1] - e < 0.2 * h and e > 0) or edges[-1] <= 0:
                    break
                edges.append(e)
            if len(edges) != n + 1:
                continue
            cells = [cell(edges[i + 1], edges[i]) for i in range(n)][::-1]
            if any(c is None for c in cells):
                continue
            if n == 3 and cells[0][0] not in "12":
                continue
            # ink left of the first cell (inside this row) means a digit was missed
            stray = band[:, max(0, edges[-1] - int(0.6 * h)):max(0, edges[-1] - int(0.05 * h))]
            penalty = 0.5 if stray.size and stray.any(axis=1).sum() >= 0.5 * h else 0.0
            # prefer cuts in wide empty gaps: inside a gapped (LED-like) digit the empty
            # columns between its bars are narrower than the spacing between digits
            def gap_width(x: int) -> int:
                if x <= 0 or x >= bw or colink[x] > 0:
                    return 0
                a_, b_ = x, x
                while a_ > 0 and colink[a_ - 1] == 0:
                    a_ -= 1
                while b_ < bw - 1 and colink[b_ + 1] == 0:
                    b_ += 1
                return b_ - a_ + 1
            inner = [gap_width(e) for e in edges[1:-1] if e > 0]
            gap_bonus = 0.15 * min(1.0, (min(inner) / (0.15 * h)) if inner else 1.0)
            score = min(c[1] for c in cells) - penalty + (0.02 if n == 3 else 0.0) + gap_bonus
            if best is None or score > best[0]:
                best = (score, cells, penalty)
    if best is None or best[0] < 0.2:
        return None
    num = Number([Digit(ch, max(0.0, conf - best[2]), box) for ch, conf, box in best[1]])
    return num


def _numbers_in_mask(mask: np.ndarray, merge_k: float = 0.6, rows_out: list | None = None) -> tuple[list[Digit], list[Number], list[Number]]:
    """Blob reader + cell reader. Both readings of a row are kept when they disagree, so
    the choice step sees the ambiguity (and lowers confidence) instead of hiding it."""
    info: dict = {}
    digits = _digits_from_mask(mask, merge_k, info)
    blob_numbers = _numbers_from_digits(digits)
    numbers = list(blob_numbers)
    rows = _rows_from_blobs(info.get("blobs", []))
    hmax = max((r[3] - r[1] for r in rows), default=0)
    if rows_out is not None:
        rows_out.extend(r for r in rows if r[3] - r[1] >= 0.3 * hmax)
    for row in rows:
        if row[3] - row[1] < 0.3 * hmax:  # clock / labels, far smaller than any reading
            continue
        rn = _read_row(mask, row, info.get("slant", 0.0), digits)
        if rn is None:
            continue
        dup = False
        for nb in numbers:
            ix = min(nb.box[0] + nb.box[2], rn.box[0] + rn.box[2]) - max(nb.box[0], rn.box[0])
            iy = min(nb.box[1] + nb.box[3], rn.box[1] + rn.box[3]) - max(nb.box[1], rn.box[1])
            if nb.value == rn.value and ix > 0 and iy > 0:
                dup = True
                if rn.conf > nb.conf:
                    nb.conf = rn.conf
                break
        if not dup:
            numbers.append(rn)
    return digits, blob_numbers, numbers


def _find_pulse(vch: np.ndarray, polarity: str, s: Number, d: Number) -> Number | None:
    """Second look for the pulse with a threshold computed only around where it should be.

    On many LCDs the pulse is smaller and much fainter than SYS / DIA (the HF test set),
    so a threshold that suits the big rows erases it. Search below DIA, then to its right."""
    H, W = vch.shape
    dx0, dy0, dw, dh = d.box
    regions = [
        (dx0 - 0.7 * dw, dy0 + 0.75 * dh, dx0 + dw + 0.35 * dw, dy0 + dh + 1.3 * dh),   # below DIA
        (dx0 + dw + 0.05 * dh, s.box[1], W, dy0 + 1.5 * dh),                           # right of DIA
    ]
    best = None
    for rx0, ry0, rx1, ry1 in regions:
        rx0, ry0 = int(max(0, rx0)), int(max(0, ry0))
        rx1, ry1 = int(min(W, rx1)), int(min(H, ry1))
        if rx1 - rx0 < 0.6 * dh or ry1 - ry0 < 0.35 * dh:
            continue
        sub = vch[ry0:ry1, rx0:rx1]
        k = max(9, int(0.7 * dh)) | 1
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        op = cv2.MORPH_BLACKHAT if polarity == "dark" else cv2.MORPH_TOPHAT
        resp = cv2.GaussianBlur(cv2.morphologyEx(sub, op, ker), (3, 3), 0)
        otsu, _ = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(float(otsu), 0.3 * float(np.percentile(resp, 99.5)), 8.0)
        mask = (resp > thr).astype(np.uint8)
        for num in _numbers_in_mask(mask)[2]:
            if not (PULSE_RANGE[0] <= num.value <= PULSE_RANGE[1]):
                continue
            if not (0.3 * dh <= num.h <= 1.1 * max(dh, s.h)):
                continue
            # move to warp coordinates
            for dg in num.digits:
                x, y, w, h = dg.box
                dg.box = (x + rx0, y + ry0, w, h)
            num.__post_init__()
            key = (num.conf, num.h)
            # a pulse that needed a second, local threshold is faint: never "high" on its own
            for dg in num.digits:
                dg.conf = min(dg.conf, 0.59)
            num.conf = min(num.conf, 0.59)
            if best is None or key > best[0]:
                best = (key, num)
        if best is not None and best[1].conf >= 0.6:
            break
    return best[1] if best else None


def _choose(numbers: list[Number], H: float):
    """Best (sys, dia, pulse) assignment. Returns (score, sys, dia, pulse, runner_up_gap)."""
    results = []
    for s in numbers:
        if not (SYS_RANGE[0] <= s.value <= SYS_RANGE[1]):
            continue
        for d in numbers:
            if d is s or not (DIA_RANGE[0] <= d.value <= DIA_RANGE[1]):
                continue
            if s.value <= d.value or d.cy <= s.cy:
                continue
            hs, hd = s.h, d.h
            if max(hs, hd) / min(hs, hd) > 1.45:
                continue
            # SYS sits above DIA with overlapping columns
            sx0, sx1 = s.box[0], s.box[0] + s.box[2]
            dx0, dx1 = d.box[0], d.box[0] + d.box[2]
            col_ov = (min(sx1, dx1) - max(sx0, dx0)) / max(1.0, min(sx1 - sx0, dx1 - dx0))
            if col_ov < 0.2:
                continue
            vgap = d.box[1] - (s.box[1] + s.box[3])
            if vgap > 1.2 * max(hs, hd) or vgap < -0.2 * max(hs, hd):
                continue
            base = 3.0 * (hs + hd) / H - 1.5 * abs(hs - hd) / max(hs, hd) + 0.5 * min(1.0, col_ov)
            base += 0.6 * (s.conf + d.conf) / 2
            if s.value - d.value >= MIN_PULSE_PRESSURE:
                base += 0.5
            best_p, best_ps = None, 0.0
            for p in numbers:
                if p is s or p is d or not (PULSE_RANGE[0] <= p.value <= PULSE_RANGE[1]):
                    continue
                if p.h > 1.1 * max(hs, hd) or p.h < 0.18 * min(hs, hd):
                    continue
                # below DIA the pulse is right-aligned with it; a memory number / clock in the
                # bottom-left corner is not
                px1 = p.box[0] + p.box[2]
                below = (p.cy > d.cy and p.box[1] > d.box[1] + 0.5 * hd and p.box[1] - (d.box[1] + hd) < 1.5 * hd
                         and abs(px1 - dx1) < 0.6 * hd and px1 > dx0 + 0.3 * (dx1 - dx0))
                right = p.box[0] > dx1 - 0.1 * hd and p.cy > s.box[1] and p.cy < d.box[1] + 1.6 * hd
                if not (below or right):
                    continue
                ps = 0.6 + 0.3 * p.conf + (0.2 if below else 0.0) + 0.3 * p.h / H
                if ps > best_ps:
                    best_p, best_ps = p, ps
            results.append((base + best_ps, s, d, best_p))
    if not results:
        return None
    results.sort(key=lambda r: -r[0])
    top = results[0]
    gap = 9.0
    for r in results[1:]:
        if (r[1].value, r[2].value) != (top[1].value, top[2].value):
            gap = top[0] - r[0]
            break
    return top[0], top[1], top[2], top[3], gap


def _analyse(img_bgr: np.ndarray, quad: np.ndarray | None, polarity: str | None,
             merge_k: float = 0.6):
    target_h = 420 if quad is not None else 560
    warp, M = _warp(img_bgr, quad, target_h)
    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    # Brightest channel (HSV "value"): a red/orange/green backlight or a red LED stays
    # bright, where luminance would make it dim and flip the apparent polarity.
    vmax = warp.max(axis=2)
    if polarity is None:
        # decide polarity on the brightest channel: a red / orange backlight is dim in
        # luminance but bright in its own channel
        polarity = "light" if float(np.median(vmax if _OPT["vpol"] else gray)) < 80 else "dark"
    # lit segments (LED, backlit LCD) are read on the brightest channel, dark segments on
    # luminance (measured: luminance reads dark LCD digits better on the real dev photos)
    vch = vmax if (_OPT["vch"] or polarity == "light") else gray
    mask = _segment_mask(vch, polarity)
    H, W = mask.shape
    pad = 0
    rows: list = []
    digits, blob_numbers, numbers = _numbers_in_mask(mask, merge_k, rows)
    # The blob reader is the primary one (it is what the synthetic evaluation tuned);
    # the cell reader steps in when the blob reading is incomplete or unsure.
    chosen = _choose(blob_numbers, H)
    if chosen is None or chosen[3] is None or min(chosen[1].conf, chosen[2].conf, chosen[3].conf) < 0.6:
        alt = _choose(numbers, H)
        if alt is not None and (chosen is None or alt[0] > chosen[0]):
            chosen = alt
    if _VIZ is not None:  # development aid (scripts set it to a list)
        _VIZ.append({"warp": warp, "mask": mask, "digits": digits, "numbers": numbers, "chosen": chosen,
                     "quad": quad, "polarity": polarity})

    Minv = np.linalg.inv(M)

    def to_src(pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        ph = np.c_[p, np.ones(len(p))] @ Minv.T
        return ph[:, :2] / ph[:, 2:3]

    sat = float((gray >= 250).mean())
    if chosen is None:
        return Candidate(score=-1.0, sys=None, dia=None, pulse=None, to_src=to_src, glare=sat,
                         n_numbers=len(numbers), meta={"polarity": polarity, "digits": len(digits), "full": quad is None, "warp": warp, "rows": rows,
                               "dig_frac": max((dg.box[3] for dg in digits), default=0.0) / H})
    score, s, d, p, gap = chosen
    if p is None or p.conf < 0.6:
        p2 = _find_pulse(vch, polarity, s, d)
        if p2 is not None and (p is None or p2.conf > p.conf):
            score += (0.6 + 0.3 * p2.conf) - (0.0 if p is None else 0.6 + 0.3 * p.conf)
            p = p2
    # sharpness around the chosen digits (Laplacian variance normalised by contrast)
    x0 = int(max(0, min(s.box[0], d.box[0]) - pad))
    x1 = int(min(W, max(s.box[0] + s.box[2], d.box[0] + d.box[2]) - pad + 5))
    y0, y1 = int(max(0, s.box[1])), int(min(H, d.box[1] + d.box[3]))
    roi = gray[y0:y1, max(0, x0):max(x0 + 1, x1)]
    sharp = 0.0
    if roi.size > 100:
        lap = cv2.Laplacian(roi, cv2.CV_32F)
        sharp = float(lap.std() / max(8.0, float(roi.std())))
        sat = max(sat * 0.5, float((roi >= 250).mean()))

    def stray_left(num: Number | None) -> bool:
        """Undecoded ink right before a 2-digit number = a possibly missed leading '1'."""
        if num is None or len(num.digits) != 2:
            return False
        x, y, w, h = num.box
        xa, xb = int(max(0, x - 0.7 * h)), int(max(0, x - 1))
        ya, yb = int(max(0, y + 0.1 * h)), int(min(H, y + 0.9 * h))
        if xb - xa < 2 or yb <= ya:
            return False
        region = mask[ya:yb, xa:xb]
        rows = np.nonzero(region.any(axis=1))[0]
        return len(rows) > 0 and (rows[-1] - rows[0] + 1) >= 0.3 * h

    stray = [f for f, num in (("systolic", s), ("diastolic", d), ("pulse", p)) if stray_left(num)]
    return Candidate(score=score, sys=s, dia=d, pulse=p, to_src=to_src, glare=sat, sharp=sharp,
                     n_numbers=len(numbers), runner_up_gap=gap,
                     meta={"polarity": polarity, "digits": len(digits), "stray_left": stray, "full": quad is None,
                           "warp": warp, "rows": rows})


def _empty(reason_key: str, t0: float, **extra) -> dict:
    out = {"ok": False, "systolic": None, "diastolic": None, "pulse": None, "confidence": "low",
           "needs_retake": True, "reason_vi": REASONS_VI[reason_key], "boxes": [],
           "ms": round((time.perf_counter() - t0) * 1000, 1)}
    out.update(extra)
    return out


def read_bp_monitor(image_bytes: bytes, *, debug: bool = False) -> dict:
    """Read SYS / DIA / PULSE from a photo of a BP monitor screen (offline).

    Returns the contract dict; extra keys: "method", "reason_code", "digit_conf".
    """
    t0 = time.perf_counter()
    c0 = time.thread_time()
    if not image_bytes:
        return _empty("decode", t0, reason_code="decode")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return _empty("too_big", t0, reason_code="too_big")
    arr = np.frombuffer(image_bytes, np.uint8)
    # Phone photos are 8-12 MP; JPEG can decode at 1/2 or 1/4 scale directly.
    flag = cv2.IMREAD_COLOR
    if len(image_bytes) > 3_000_000:
        flag = cv2.IMREAD_REDUCED_COLOR_4
    elif len(image_bytes) > 1_200_000:
        flag = cv2.IMREAD_REDUCED_COLOR_2
    img = cv2.imdecode(arr, flag)
    if img is None and flag != cv2.IMREAD_COLOR:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    decode_scale = 1.0
    if img is not None and flag != cv2.IMREAD_COLOR:
        decode_scale = {cv2.IMREAD_REDUCED_COLOR_2: 2.0, cv2.IMREAD_REDUCED_COLOR_4: 4.0}[flag]
    if img is None or img.size == 0:
        return _empty("decode", t0, reason_code="decode")
    h0, w0 = img.shape[:2]
    sf = min(1.0, WORK_MAX_SIDE / max(h0, w0))
    work = cv2.resize(img, (int(w0 * sf), int(h0 * sf)), interpolation=cv2.INTER_AREA) if sf < 1 else img
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    regions: list[np.ndarray | None] = list(_find_quads(gray)) + [None]
    best: Candidate | None = None
    tried = []
    for quad in regions:
        for pol in (None, "flip"):
            if pol == "flip":
                # retry this region with the other polarity unless it already gave a full reading
                if tried[-1].score > 0 and tried[-1].pulse is not None:
                    break
                prev = tried[-1].meta.get("polarity") if tried else "dark"
                pol_use = "light" if prev == "dark" else "dark"
            else:
                pol_use = None
            cand = _analyse(work, quad, pol_use)
            tried.append(cand)
            if best is None or cand.score > best.score:
                best = cand
        if best is not None and best.sys is not None and best.score > 3.2 and best.pulse is not None \
                and min(best.sys.conf, best.dia.conf, best.pulse.conf) >= 0.5:
            break  # confident early exit
        if time.thread_time() - c0 > TIME_BUDGET_S and best is not None and best.sys is not None:
            break  # bounded worst case; a partial reading is still shown for editing

    rec = _recognizer()
    ms_extra = {"method": "cv-seven-segment" + ("+ppocr-verify" if rec is not None else "")}
    rescued = set()
    if (best is None or best.sys is None or best.dia is None) and rec is not None:
        # hybrid rescue: the CV rows were found but not decoded -> let the recogniser read them
        alt = _ocr_rescue(tried, rec)
        if alt is not None:
            best = alt
            rescued = {"systolic", "diastolic", "pulse"}
    if best is None or best.sys is None or best.dia is None:
        any_digits = any(c.meta.get("digits", 0) >= 3 for c in tried)
        # glare = saturated pixels inside a detected screen region (a white table is not glare)
        glare = max((c.glare for c in tried if not c.meta.get("full")), default=0.0)
        key = "glare" if glare > 0.03 else ("incomplete" if any_digits else "no_screen")
        full = [c for c in tried if c.meta.get("full")]
        if key != "glare" and full and 0 < full[0].meta.get("dig_frac", 0) < 0.07:
            key = "too_small"  # the biggest digit-like shape is under 7% of the photo height
        return _empty(key, t0, reason_code=key, cpu_ms=round((time.thread_time() - c0) * 1000, 1), **ms_extra)

    s, d, p = best.sys, best.dia, best.pulse
    ocr_read: dict[str, str] = {}
    disagree = False
    if rec is not None and "warp" in best.meta:
        warp = best.meta["warp"]
        fields = [("systolic", s), ("diastolic", d)] + ([("pulse", p)] if p is not None else [])
        reads = rec.read([_crop_box(warp, num.box) for _, num in fields])
        lim = {"systolic": SYS_RANGE, "diastolic": DIA_RANGE, "pulse": PULSE_RANGE}
        for (f, num), (txt, sc) in zip(fields, reads):
            ocr_read[f] = txt
            if txt == str(num.value) or f in rescued:
                continue
            disagree = True
            # the CV value was itself unsure (faint pulse, weak segments) and the
            # recogniser is sure: show the recogniser's value (still "medium")
            alt = _ocr_number(txt, sc, num.box, *lim[f]) if (num.conf < 0.6 and sc >= 0.9) else None
            if alt is not None:
                if f == "systolic":
                    s = alt
                elif f == "diastolic":
                    d = alt
                else:
                    p = alt
        if s.value <= d.value:  # a swap made the pair implausible: back to the CV pair
            s, d = best.sys, best.dia
        if p is None:
            p = _ocr_pulse(warp, s, d, rec)
            if p is not None:
                rescued.add("pulse")
                ocr_read["pulse"] = str(p.value)
    digit_conf = min(s.conf, d.conf, p.conf if p else 1.0)
    reasons = []
    level = 2  # 2 high, 1 medium, 0 low
    if disagree:
        # the two readers differ: show the seven-segment reading, ask the user to check it
        level = 1
        reasons.append("ambiguous")
    if rescued & {"systolic", "diastolic"} or "pulse" in rescued:
        level = min(level, 1)
        reasons.append("ambiguous")
    if s.value - d.value < MIN_PULSE_PRESSURE:
        level = 0
        reasons.append("implausible")
    if digit_conf < 0.2:
        level = min(level, 0)
        reasons.append("blur")
    elif digit_conf < 0.6:  # set on the dev set: 0.45 let 2/134 wrong readings through as "high"
        level = min(level, 1)
        reasons.append("ambiguous")
    if best.runner_up_gap < 0.4:
        level = min(level, 1)
        reasons.append("ambiguous")
    if best.glare > 0.04:
        level = min(level, 1)
        reasons.append("glare")
    if best.meta.get("stray_left"):
        level = min(level, 1)
        reasons.append("ambiguous")
    if p is None:
        level = min(level, 1)
        reasons.append("no_pulse")
    confidence = {2: "high", 1: "medium", 0: "low"}[level]
    needs_retake = level == 0
    reason_key = None
    for k in ("implausible", "blur", "glare", "ambiguous", "no_pulse"):
        if k in reasons:
            reason_key = k
            break

    def src_box(num: Number, fld: str) -> dict:
        x, y, w, h = num.box
        pts = best.to_src(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))
        pts = pts / sf * decode_scale
        lim = [w0 * decode_scale, h0 * decode_scale]
        bx0, by0 = np.clip(pts.min(axis=0), 0, lim)
        bx1, by1 = np.clip(pts.max(axis=0), 0, lim)
        return {"field": fld, "x": round(float(bx0), 1), "y": round(float(by0), 1),
                "w": round(float(bx1 - bx0), 1), "h": round(float(by1 - by0), 1)}

    boxes = [src_box(s, "systolic"), src_box(d, "diastolic")]
    if p is not None:
        boxes.append(src_box(p, "pulse"))
    out = {
        "ok": not needs_retake,
        "systolic": s.value,
        "diastolic": d.value,
        "pulse": p.value if p else None,
        "confidence": confidence,
        "needs_retake": needs_retake,
        "reason_vi": REASONS_VI[reason_key] if reason_key else None,
        "boxes": boxes,
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "cpu_ms": round((time.thread_time() - c0) * 1000, 1),
        "reason_code": reason_key,
        "digit_conf": round(float(digit_conf), 3),
        "second_reader": ocr_read or None,
        **ms_extra,
    }
    if debug:
        out["debug"] = {"score": best.score, "glare": best.glare, "sharp": best.sharp,
                        "runner_up_gap": best.runner_up_gap, "candidates": len(tried),
                        **{k: v for k, v in best.meta.items() if k not in ("warp", "rows")}}
    return out


def _recognizer():
    try:
        from .digit_ocr import get_recognizer
        return get_recognizer()
    except Exception:
        return None


def _crop_box(img: np.ndarray, box, pad_x: float = 0.18, pad_y: float = 0.14) -> np.ndarray:
    x, y, w, h = box
    H, W = img.shape[:2]
    x0, x1 = int(max(0, x - pad_x * h)), int(min(W, x + w + pad_x * h))
    y0, y1 = int(max(0, y - pad_y * h)), int(min(H, y + h + pad_y * h))
    return img[y0:y1, max(0, x0):max(x0 + 1, x1)]


def _ocr_number(text: str, score: float, box, lo: int, hi: int) -> Number | None:
    """A Number built from a recogniser reading (digit boxes split the row evenly)."""
    if not (2 <= len(text) <= 3) or not (lo <= int(text) <= hi) or (len(text) == 3 and text[0] not in "12"):
        return None
    x, y, w, h = box
    k = len(text)
    conf = min(0.59, score)  # recogniser-only readings are never "high"
    return Number([Digit(ch, conf, (x + i * w / k, y, w / k, h)) for i, ch in enumerate(text)])


def _ocr_pulse(warp: np.ndarray, s: Number, d: Number, rec) -> Number | None:
    H, W = warp.shape[:2]
    dx0, dy0, dw, dh = d.box
    regions = [(dx0 - 0.45 * dw, dy0 + dh + 0.02 * dh, 1.65 * dw, 0.95 * dh),       # below DIA
               (dx0 + dw + 0.05 * dh, dy0 + 0.1 * dh, min(W - dx0 - dw, 1.4 * dw), 0.9 * dh)]  # right
    regions = [(max(0.0, x), y, w, min(h, H - y)) for x, y, w, h in regions if w > 0.3 * dh and H - y > 0.3 * dh]
    if not regions:
        return None
    reads = rec.read([_crop_box(warp, r, 0.0, 0.0) for r in regions])
    for r, (txt, sc) in zip(regions, reads):
        if sc >= 0.85:
            num = _ocr_number(txt, sc, r, PULSE_RANGE[0], PULSE_RANGE[1])
            if num is not None:
                return num
    return None


def _ocr_rescue(tried: list[Candidate], rec) -> Candidate | None:
    """Hybrid fallback: CV row bands -> recogniser -> SYS / DIA / PULSE choice."""
    best = None
    for cand in sorted(tried, key=lambda c: -c.meta.get("digits", 0))[:3]:
        rows = cand.meta.get("rows") or []
        warp = cand.meta.get("warp")
        if warp is None or len(rows) < 2:
            continue
        rows = sorted(rows, key=lambda r: -(r[3] - r[1]))[:5]
        boxes = [(r[0] - 0.15 * (r[3] - r[1]), r[1], r[2] - r[0] + 0.3 * (r[3] - r[1]), r[3] - r[1]) for r in rows]
        reads = rec.read([_crop_box(warp, b, 0.05, 0.1) for b in boxes])
        numbers = []
        for b, (txt, sc) in zip(boxes, reads):
            if sc < 0.85:
                continue
            num = _ocr_number(txt, sc, b, 30, 260)
            if num is not None:
                numbers.append(num)
        chosen = _choose(numbers, warp.shape[0])
        if chosen is None:
            continue
        score, s, d, p, gap = chosen
        if best is None or score > best.score:
            best = Candidate(score=score, sys=s, dia=d, pulse=p, to_src=cand.to_src, glare=cand.glare,
                             n_numbers=len(numbers), runner_up_gap=gap, meta=dict(cand.meta, rescue="ppocr"))
    return best
