"""Python mirror of the browser camera-pulse estimator (web/src/health/rppg.ts).

Used only offline, to validate the in-app estimate against a reference pulse reading
(scripts/rppg_validate.py). It must stay numerically identical to the TypeScript version:
tests/test_rppg.py runs both on the same samples through Node.js when Node is available.

Method: POS (Wang, den Brinker, Stuijk & de Haan, IEEE TBME 2017). Input: mean skin RGB per
video frame with a millisecond timestamp. Output: heart rate and a 0-1 signal-quality score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

MIN_HZ = 0.7  # 42 bpm
MAX_HZ = 3.0  # 180 bpm

# Region the app averages (web/src/screens/Health.tsx, PulseCam): x, y, width, height as
# fractions of the frame. Forehead and cheeks inside the oval face guide.
APP_ROI = (0.38, 0.22, 0.24, 0.36)
APP_SECONDS = 20.0
APP_FS = 30.0
# Thresholds the app shows ("Tín hiệu tốt" >= 0.6, "tạm được" >= 0.35, save only from 0.35).
QUALITY_SAVE = 0.35
QUALITY_GOOD = 0.6


@dataclass(frozen=True)
class RgbSample:
    t: float  # milliseconds
    r: float
    g: float
    b: float


@dataclass(frozen=True)
class RppgEstimate:
    bpm: float  # NaN when there is not enough signal
    quality: float
    fs: float
    seconds: float


def resample(samples: Sequence[RgbSample], fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear resampling onto a uniform grid (same float stepping as the TS loop)."""
    if len(samples) < 2:
        empty = np.zeros(0)
        return empty, empty, empty
    t0 = samples[0].t
    t1 = samples[-1].t
    step = 1000 / fs
    r: list[float] = []
    g: list[float] = []
    b: list[float] = []
    j = 0
    t = t0
    while t <= t1:
        while j < len(samples) - 2 and samples[j + 1].t < t:
            j += 1
        a = samples[j]
        c = samples[j + 1]
        w = 0.0 if c.t == a.t else (t - a.t) / (c.t - a.t)
        r.append(a.r + (c.r - a.r) * w)
        g.append(a.g + (c.g - a.g) * w)
        b.append(a.b + (c.b - a.b) * w)
        t += step
    return np.asarray(r), np.asarray(g), np.asarray(b)


def pos(r: np.ndarray, g: np.ndarray, b: np.ndarray, fs: float) -> np.ndarray:
    """POS pulse signal with overlap-add over 1.6-second windows."""
    n = len(r)
    l = max(2, round_half_up(1.6 * fs))
    h = np.zeros(n)
    for start in range(0, n - l + 1):
        sl = slice(start, start + l)
        cr = r[sl] / r[sl].mean()
        cg = g[sl] / g[sl].mean()
        cb = b[sl] / b[sl].mean()
        s1 = cg - cb
        s2 = -2 * cr + cg + cb
        sd2 = s2.std()
        alpha = s1.std() / (sd2 if sd2 else 1.0)
        win = s1 + alpha * s2
        h[sl] += win - win.mean()
    return h


def band_spectrum(signal: np.ndarray, fs: float, step_hz: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed DFT power on a fine grid inside the heart-rate band."""
    n = len(signal)
    i = np.arange(n)
    x = (signal - signal.mean()) * (0.5 - 0.5 * np.cos(2 * math.pi * i / (n - 1)))
    freqs = []
    f = MIN_HZ
    while f <= MAX_HZ + 1e-9:
        freqs.append(f)
        f += step_hz
    fr = np.asarray(freqs)
    w = 2 * math.pi * fr[:, None] / fs
    re = (x[None, :] * np.cos(w * i[None, :])).sum(axis=1)
    im = -(x[None, :] * np.sin(w * i[None, :])).sum(axis=1)
    return fr, re * re + im * im


def estimate_heart_rate(samples: Sequence[RgbSample], fs: float = APP_FS) -> RppgEstimate:
    seconds = (samples[-1].t - samples[0].t) / 1000 if len(samples) > 1 else 0.0
    r, g, b = resample(samples, fs)
    if len(r) < fs * 5:
        return RppgEstimate(math.nan, 0.0, fs, seconds)
    fr, p = band_spectrum(pos(r, g, b, fs), fs)
    k = int(np.argmax(p))  # first maximum, like the TS strict ">" scan
    total = float(p.sum())
    near = float(p[np.abs(fr - fr[k]) <= 0.1].sum())
    ratio = near / total if total > 0 else 0.0
    quality = min(1.0, max(0.0, (ratio - 0.1) / 0.4))
    return RppgEstimate(float(round_half_up(fr[k] * 60)), quality, fs, seconds)


def round_half_up(x: float) -> int:
    """JavaScript Math.round (halves go up), unlike Python's banker's rounding."""
    return math.floor(x + 0.5)


def roi_mean(frame_bgr: np.ndarray, roi: tuple[float, float, float, float] = APP_ROI) -> tuple[float, float, float]:
    """Mean R, G, B of a fractional region, as the app's 48x48 canvas average does."""
    h, w = frame_bgr.shape[:2]
    x0 = int(w * roi[0])
    y0 = int(h * roi[1])
    x1 = int(w * (roi[0] + roi[2]))
    y1 = int(h * (roi[1] + roi[3]))
    patch = frame_bgr[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
    return float(patch[2]), float(patch[1]), float(patch[0])
