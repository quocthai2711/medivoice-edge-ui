"""Synthetic blood-pressure-monitor photos with exact labels.

Used for two things only: the offline OCR evaluation set and (optionally)
producing the test fixtures in data/health/samples. Nothing here runs at serving time.

The renderer draws a seven-segment LCD the way home BP monitors lay it out
(SYS large on top, DIA below, PULSE smaller at the bottom or on the right,
plus distractors such as a date/time strip, unit labels, a heart icon and a
WHO bar graph), places it in a plastic body on a random background, then
photographs it with a random homography, defocus/motion blur, glare,
uneven light, sensor noise and JPEG compression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Segment order: a b c d e f g
DIGIT_SEGMENTS = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
}
# Some LCD fonts draw 6 without the top bar, 7 with f, 9 without d.
DIGIT_SEGMENTS_ALT = {"6": "cdefg", "7": "abcf", "9": "abcfg"}


def _segment_polys(w: float, h: float, t: float, g: float, style: str) -> dict[str, np.ndarray]:
    """Polygons for the 7 segments of one digit in a w x h box (no slant)."""
    half = t / 2.0
    polys: dict[str, np.ndarray] = {}

    def hseg(y: float) -> np.ndarray:
        x0, x1 = half + g, w - half - g
        if style == "rect":
            return np.array([[x0, y - half], [x1, y - half], [x1, y + half], [x0, y + half]])
        return np.array([[x0, y], [x0 + half, y - half], [x1 - half, y - half], [x1, y],
                         [x1 - half, y + half], [x0 + half, y + half]])

    def vseg(x: float, y0: float, y1: float) -> np.ndarray:
        y0, y1 = y0 + g, y1 - g
        if style == "rect":
            return np.array([[x - half, y0], [x + half, y0], [x + half, y1], [x - half, y1]])
        return np.array([[x, y0], [x + half, y0 + half], [x + half, y1 - half], [x, y1],
                         [x - half, y1 - half], [x - half, y0 + half]])

    polys["a"] = hseg(half)
    polys["g"] = hseg(h / 2.0)
    polys["d"] = hseg(h - half)
    polys["f"] = vseg(half, half, h / 2.0)
    polys["b"] = vseg(w - half, half, h / 2.0)
    polys["e"] = vseg(half, h / 2.0, h - half)
    polys["c"] = vseg(w - half, h / 2.0, h - half)
    return polys


@dataclass
class DigitStyle:
    width_ratio: float = 0.55   # digit width / height
    thick: float = 0.13         # segment thickness / height
    gap: float = 0.02           # gap between segments / height
    slant: float = 0.10         # tan(italic angle)
    shape: str = "hex"
    spacing: float = 0.28       # gap between digit cells / height
    alt: bool = False


def draw_digit(img: np.ndarray, ch: str, x: float, y: float, h: float, st: DigitStyle,
               color, ghost_color=None) -> tuple[float, float, float, float]:
    """Draw one digit with top-left (x, y). Returns its tight box (x, y, w, h)."""
    w = h * st.width_ratio
    t = max(1.5, h * st.thick)
    polys = _segment_polys(w, h, t, h * st.gap, st.shape)
    segs = DIGIT_SEGMENTS[ch]
    if st.alt and ch in DIGIT_SEGMENTS_ALT:
        segs = DIGIT_SEGMENTS_ALT[ch]
    shift = 4
    xs_all = []
    for name, p in polys.items():
        q = p.copy()
        q[:, 0] += (h - q[:, 1]) * st.slant + x
        q[:, 1] += y
        on = name in segs
        if on:
            xs_all.append(q)
        col = color if on else ghost_color
        if col is None:
            continue
        cv2.fillPoly(img, [np.round(q * (1 << shift)).astype(np.int32)], col, lineType=cv2.LINE_AA, shift=shift)
    if not xs_all:
        return (x, y, w, h)
    pts = np.concatenate(xs_all)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def draw_number(img, value: int | None, n_cells: int, right_x: float, y: float, h: float,
                st: DigitStyle, color, ghost_color=None, text: str | None = None):
    """Right-aligned number in n_cells digit cells. Returns list of digit boxes."""
    w = h * st.width_ratio
    pitch = w + h * st.spacing
    s = text if text is not None else ("" if value is None else str(value))
    s = s.rjust(n_cells)
    boxes = []
    for i, ch in enumerate(s):
        cx = right_x - (n_cells - i) * pitch + h * st.spacing
        if ch == " ":
            if ghost_color is not None:
                draw_digit(img, "8", cx, y, h, st, ghost_color, ghost_color)
            continue
        boxes.append(draw_digit(img, ch, cx, y, h, st, color, ghost_color))
    return boxes


def _union(boxes):
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return (x0, y0, x1 - x0, y1 - y0)


def sample_reading(rng: np.random.Generator) -> tuple[int, int, int]:
    while True:
        sys_ = int(rng.integers(85, 215))
        dia = int(rng.integers(45, 125))
        if sys_ - dia >= 20 and sys_ - dia <= 100:
            break
    pulse = int(rng.integers(45, 135))
    return sys_, dia, pulse


def render_lcd(rng: np.random.Generator, sys_: int, dia: int, pulse: int):
    """Render the LCD face. Returns (bgr image, boxes per field in LCD coords)."""
    H = int(rng.integers(380, 480))
    W = int(H * rng.uniform(0.85, 1.45))
    inverted = rng.random() < 0.12
    if inverted:
        bg = np.array([rng.uniform(10, 50)] * 3) + rng.uniform(-10, 10, 3)
        fg = np.array([rng.uniform(190, 255), rng.uniform(200, 255), rng.uniform(170, 255)])
        ghost = bg + rng.uniform(4, 18)
    else:
        base = rng.uniform(150, 215)
        tint = rng.choice([np.array([0, 8, 4]), np.array([6, 6, 0]), np.array([12, 4, -6]), np.array([0, 0, 0])])
        bg = np.array([base] * 3) + tint + rng.uniform(-8, 8, 3)
        fg = np.array([rng.uniform(15, 70)] * 3) + rng.uniform(-8, 8, 3)
        ghost = bg - rng.uniform(4, 22)
    use_ghost = rng.random() < 0.5
    img = np.empty((H, W, 3), np.uint8)
    img[:] = np.clip(bg, 0, 255)
    fgc = tuple(float(v) for v in np.clip(fg, 0, 255))
    gc = tuple(float(v) for v in np.clip(ghost, 0, 255)) if use_ghost else None

    st = DigitStyle(
        width_ratio=rng.uniform(0.45, 0.62), thick=rng.uniform(0.09, 0.17), gap=rng.uniform(0.008, 0.035),
        slant=rng.uniform(0.0, 0.2) if rng.random() < 0.7 else 0.0,
        shape="rect" if rng.random() < 0.3 else "hex", spacing=rng.uniform(0.18, 0.4), alt=rng.random() < 0.3)
    layout = rng.choice(["stack", "stack", "stack", "pulse_right"])
    margin = W * 0.06
    top_strip = rng.random() < 0.55
    y = H * (0.13 if top_strip else 0.05)
    boxes: dict[str, tuple] = {}
    label_font = cv2.FONT_HERSHEY_SIMPLEX

    if top_strip:  # date / time distractor
        sh = H * rng.uniform(0.06, 0.09)
        sst = DigitStyle(width_ratio=0.55, thick=0.14, gap=0.02, slant=st.slant, shape=st.shape, spacing=0.3)
        hh, mm = int(rng.integers(1, 13)), int(rng.integers(0, 60))
        draw_number(img, None, 2, W * 0.35, H * 0.03, sh, sst, fgc, gc, text=f"{hh:2d}")
        draw_number(img, None, 2, W * 0.35 + sh * 1.9, H * 0.03, sh, sst, fgc, gc, text=f"{mm:02d}")
        if rng.random() < 0.6:
            md = f"{int(rng.integers(1, 13))}/{int(rng.integers(1, 29))}"
            cv2.putText(img, md, (int(W * 0.62), int(H * 0.03 + sh)), label_font, sh / 30, fgc, max(1, int(sh / 12)), cv2.LINE_AA)

    if layout == "stack":
        big = H * rng.uniform(0.24, 0.29) * (0.88 if top_strip else 1.0)
        dia_h = big * rng.uniform(0.85, 1.0)
        pul_h = big * rng.uniform(0.45, 0.65)
        right = W - margin
        boxes["systolic"] = _union(draw_number(img, sys_, 3, right, y, big, st, fgc, gc))
        y2 = y + big + H * rng.uniform(0.04, 0.08)
        boxes["diastolic"] = _union(draw_number(img, dia, 3, right, y2, dia_h, st, fgc, gc))
        y3 = y2 + dia_h + H * rng.uniform(0.04, 0.07)
        y3 = min(y3, H - pul_h - H * 0.03)
        boxes["pulse"] = _union(draw_number(img, pulse, 3, right, y3, pul_h, st, fgc, gc))
        lab_x = int(margin * 0.6)
        if rng.random() < 0.8:
            fs = big / 90
            cv2.putText(img, "SYS", (lab_x, int(y + big * 0.35)), label_font, fs, fgc, max(1, int(fs * 2)), cv2.LINE_AA)
            cv2.putText(img, "mmHg", (lab_x, int(y + big * 0.75)), label_font, fs * 0.7, fgc, max(1, int(fs * 1.5)), cv2.LINE_AA)
            cv2.putText(img, "DIA", (lab_x, int(y2 + dia_h * 0.35)), label_font, fs, fgc, max(1, int(fs * 2)), cv2.LINE_AA)
            cv2.putText(img, "PUL/min", (lab_x, int(y3 + pul_h * 0.6)), label_font, fs * 0.7, fgc, max(1, int(fs * 1.5)), cv2.LINE_AA)
        if rng.random() < 0.6:  # heart icon left of pulse
            px = int(right - 3 * pul_h * (st.width_ratio + st.spacing) - pul_h * 0.7)
            py = int(y3 + pul_h * 0.45)
            r = max(3, int(pul_h * 0.16))
            cv2.circle(img, (px - r, py), r, fgc, -1, cv2.LINE_AA)
            cv2.circle(img, (px + r, py), r, fgc, -1, cv2.LINE_AA)
            tri = np.array([[px - 2 * r, py + r // 3], [px + 2 * r, py + r // 3], [px, py + 2 * r + r // 2]], np.int32)
            cv2.fillPoly(img, [tri], fgc, cv2.LINE_AA)
        if rng.random() < 0.4:  # WHO bar graph on the left
            bx = int(margin * 0.3)
            n = int(rng.integers(3, 7))
            for i in range(n):
                by = int(y2 + dia_h - i * dia_h * 0.16)
                cv2.rectangle(img, (bx, by), (bx + int(W * 0.04), by + int(dia_h * 0.09)), fgc, -1)
    else:  # SYS / DIA in a left column, pulse in a right column
        big = H * rng.uniform(0.27, 0.33) * (0.9 if top_strip else 1.0)
        dia_h = big * rng.uniform(0.9, 1.0)
        pul_h = big * rng.uniform(0.45, 0.6)
        right = W * rng.uniform(0.66, 0.72)
        boxes["systolic"] = _union(draw_number(img, sys_, 3, right, y + H * 0.04, big, st, fgc, gc))
        y2 = y + H * 0.04 + big + H * rng.uniform(0.05, 0.09)
        y2 = min(y2, H - dia_h - H * 0.04)
        boxes["diastolic"] = _union(draw_number(img, dia, 3, right, y2, dia_h, st, fgc, gc))
        py = rng.uniform(y2, y2 + dia_h - pul_h)
        # Pulse column must start right of the DIA number; shrink it to fit.
        room = (W - margin * 0.3) - (right + W * 0.04 + big * 0.2)
        pul_h = min(pul_h, room / (3 * (st.width_ratio + st.spacing)))
        boxes["pulse"] = _union(draw_number(img, pulse, 3, W - margin * 0.3, py, pul_h, st, fgc, gc))
        if rng.random() < 0.7:
            fs = pul_h / 70
            cv2.putText(img, "PULSE/min", (int(right + W * 0.02), int(py - pul_h * 0.2)), label_font, fs, fgc, max(1, int(fs * 1.6)), cv2.LINE_AA)
            cv2.putText(img, "mmHg", (int(right + W * 0.02), int(y + big * 0.5)), label_font, fs, fgc, max(1, int(fs * 1.6)), cv2.LINE_AA)
    return img, boxes


def _background(rng, h, w):
    c0 = rng.uniform(40, 230, 3)
    c1 = rng.uniform(40, 230, 3)
    t = np.linspace(0, 1, w)[None, :, None] if rng.random() < 0.5 else np.linspace(0, 1, h)[:, None, None]
    bg = c0 * (1 - t) + c1 * t
    bg = np.broadcast_to(bg, (h, w, 3)).astype(np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, rng.uniform(4, 20), (h, w)).astype(np.float32), (0, 0), rng.uniform(1, 6))
    return np.clip(bg + tex[..., None], 0, 255).astype(np.uint8)


def render_photo(rng: np.random.Generator, sys_: int, dia: int, pulse: int, difficulty: str = "normal"):
    """Full synthetic photo. Returns (bgr uint8, label dict)."""
    lcd, boxes = render_lcd(rng, sys_, dia, pulse)
    lh, lw = lcd.shape[:2]
    # Device body around the LCD
    pad_x = int(lw * rng.uniform(0.12, 0.35))
    pad_top = int(lh * rng.uniform(0.15, 0.4))
    pad_bot = int(lh * rng.uniform(0.4, 0.9))
    bw, bh = lw + 2 * pad_x, lh + pad_top + pad_bot
    body_col = rng.choice([np.array([235, 235, 235]), np.array([200, 200, 205]), np.array([60, 60, 65]),
                           np.array([210, 180, 140]), np.array([240, 240, 245])]) + rng.uniform(-15, 15, 3)
    body = np.empty((bh, bw, 3), np.uint8)
    body[:] = np.clip(body_col, 0, 255)
    frame = int(rng.uniform(3, 14))
    frame_col = tuple(float(v) for v in np.clip(body_col * rng.uniform(0.4, 0.9), 0, 255))
    cv2.rectangle(body, (pad_x - frame, pad_top - frame), (pad_x + lw + frame, pad_top + lh + frame), frame_col, -1)
    body[pad_top:pad_top + lh, pad_x:pad_x + lw] = lcd
    for i in range(int(rng.integers(1, 4))):  # buttons
        cx = int(bw * (i + 1) / 4 + rng.uniform(-10, 10))
        cy = int(pad_top + lh + pad_bot * rng.uniform(0.4, 0.7))
        cv2.circle(body, (cx, cy), int(pad_bot * rng.uniform(0.12, 0.25)),
                   tuple(float(v) for v in rng.uniform(30, 230, 3)), -1, cv2.LINE_AA)
    if rng.random() < 0.6:
        cv2.putText(body, rng.choice(["AUTO BP", "BP-201", "DIGITAL", "Blood Pressure Monitor", "MEMORY 60", "Upper arm"]),
                    (pad_x, int(pad_top * 0.65)), cv2.FONT_HERSHEY_SIMPLEX, pad_top / 70, (40, 40, 40), 2, cv2.LINE_AA)

    # Scene canvas
    scale_bg = rng.uniform(1.15, 1.9)
    if rng.random() < 0.25:  # user framed the screen tightly
        scale_bg = rng.uniform(1.0, 1.15)
    cw, ch = int(bw * scale_bg), int(bh * scale_bg)
    canvas = _background(rng, ch, cw)
    ox, oy = (cw - bw) // 2 + int(rng.integers(-(cw - bw) // 4 - 1, (cw - bw) // 4 + 1)), (ch - bh) // 2
    ox = int(np.clip(ox, 0, cw - bw))
    canvas[oy:oy + bh, ox:ox + bw] = body
    lcd_origin = np.array([ox + pad_x, oy + pad_top], np.float64)

    # Camera: rotation + perspective
    hard = difficulty == "hard"
    out_w = int(rng.uniform(720, 1400))
    s = out_w / cw
    out_h = int(ch * s)
    ang = math.radians(rng.uniform(-12, 12) * (1.6 if hard else 1.0))
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float64)
    c = np.array([cw / 2, ch / 2])
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    dst = (src - c) @ rot.T + c
    jitter = (0.12 if hard else 0.07) * min(cw, ch)
    dst = dst + rng.uniform(-jitter, jitter, dst.shape)
    # Fit into output frame
    dst -= dst.min(axis=0)
    dst *= min(out_w / dst[:, 0].max(), out_h / dst[:, 1].max())
    Hm = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    border = tuple(float(v) for v in canvas[0, 0])
    photo = cv2.warpPerspective(canvas, Hm, (out_w, out_h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)

    def tf_box(b):
        x, y, w, h = b
        pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float64) + lcd_origin
        p = cv2.perspectiveTransform(pts[None].astype(np.float32), Hm)[0]
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        return {"x": round(float(x0), 1), "y": round(float(y0), 1), "w": round(float(x1 - x0), 1), "h": round(float(y1 - y0), 1)}

    photo = photo.astype(np.float32)
    # Uneven illumination
    gy, gx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    a, b = rng.uniform(-1, 1, 2)
    light = 1.0 + rng.uniform(0.05, 0.35) * (a * (gx / out_w - 0.5) + b * (gy / out_h - 0.5))
    photo *= light[..., None] * rng.uniform(0.75, 1.15)
    # Glare
    n_glare = int(rng.random() < (0.6 if hard else 0.35)) + int(hard and rng.random() < 0.3)
    for _ in range(n_glare):
        lcd_c = cv2.perspectiveTransform((lcd_origin + [lw / 2, lh / 2])[None, None].astype(np.float32), Hm)[0, 0]
        gc = lcd_c + rng.normal(0, 0.25, 2) * [out_w * 0.4, out_h * 0.4]
        r = rng.uniform(0.04, 0.16 if hard else 0.1) * out_w
        d2 = ((gx - gc[0]) ** 2 + ((gy - gc[1]) * rng.uniform(0.6, 1.6)) ** 2) / (r * r)
        photo += rng.uniform(80, 220 if hard else 160) * np.exp(-d2)[..., None]
    photo = np.clip(photo, 0, 255)
    # Blur
    sigma = rng.uniform(0, 1.2) * out_w / 1000
    if hard:
        sigma += rng.uniform(0.5, 2.5) * out_w / 1000
    if sigma > 0.3:
        photo = cv2.GaussianBlur(photo, (0, 0), sigma)
    if rng.random() < (0.3 if hard else 0.1):
        k = int(rng.integers(3, 9 if hard else 6))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        rot_m = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, rot_m, (k, k))
        ker /= max(ker.sum(), 1e-6)
        photo = cv2.filter2D(photo, -1, ker)
    photo += rng.normal(0, rng.uniform(1, 9 if hard else 5), photo.shape)
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    q = int(rng.uniform(35 if hard else 55, 95))
    ok, enc = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, q])
    photo = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    del border
    label = {"systolic": sys_, "diastolic": dia, "pulse": pulse,
             "boxes": {k: tf_box(v) for k, v in boxes.items() if v is not None},
             "difficulty": difficulty}
    return photo, label


def make_eval_set(n: int, seed: int = 20261112, hard_fraction: float = 0.25):
    """Deterministic list of (jpeg_bytes, label)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        sys_, dia, pulse = sample_reading(rng)
        diff = "hard" if (i % max(1, int(round(1 / hard_fraction))) == 0 and hard_fraction > 0) else "normal"
        img, lab = render_photo(rng, sys_, dia, pulse, diff)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lab["index"] = i
        out.append((enc.tobytes(), lab))
    return out
