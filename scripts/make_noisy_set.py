"""Noisy copies of an eval-mode input folder (robustness test, row "Noise / accent robustness").

    python scripts/make_noisy_set.py <pair_dir> <snr_db> [--kind babble|pink] [--seed 7]

Writes <pair_dir>_<kind><snr>/input (same manifest and ids) and copies refs.jsonl.
babble: the sum of 4 other utterances of the same set (different speakers), looped, as
background talk; pink: 1/f noise. The noise is scaled so that speech RMS (over frames above
-45 dBFS) / noise RMS = snr_db. The result is clipped to [-1, 1] and written as PCM 16 kHz.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf


def active_rms(x: np.ndarray) -> float:
    f = 320
    n = x.size // f
    if n == 0:
        return float(np.sqrt(np.mean(x**2)) + 1e-12)
    fr = x[: n * f].reshape(n, f)
    e = np.sqrt(np.mean(fr**2, axis=1))
    act = e[e > 10 ** (-45 / 20)]
    return float(np.sqrt(np.mean(act**2))) if act.size else float(np.sqrt(np.mean(x**2)) + 1e-12)


def pink(n: int, rng) -> np.ndarray:
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    freqs = np.arange(spec.size)
    spec[1:] /= np.sqrt(freqs[1:])
    spec[0] = 0
    y = np.fft.irfft(spec, n)
    return y / (np.std(y) + 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pair_dir")
    ap.add_argument("snr", type=float)
    ap.add_argument("--kind", default="babble")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    src = Path(a.pair_dir)
    dst = Path(f"{src}_{a.kind}{int(a.snr)}")
    (dst / "input" / "audio").mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "input" / "manifest.csv", dst / "input" / "manifest.csv")
    shutil.copy(src / "refs.jsonl", dst / "refs.jsonl")
    rng = np.random.default_rng(a.seed)
    files = sorted((src / "input" / "audio").glob("*.wav"))
    clips = [sf.read(str(p), dtype="float32")[0] for p in files]
    for i, (p, x) in enumerate(zip(files, clips)):
        if a.kind == "babble":
            others = [clips[j] for j in rng.choice([k for k in range(len(clips)) if k != i], 4, replace=False)]
            noise = np.zeros(x.size, dtype=np.float64)
            for o in others:
                o = o / (active_rms(o) + 1e-12)
                reps = int(np.ceil(x.size / max(1, o.size)))
                start = int(rng.integers(0, max(1, o.size)))
                noise += np.tile(o, reps + 1)[start : start + x.size]
        else:
            noise = pink(x.size, rng)
        noise = noise / (np.sqrt(np.mean(noise**2)) + 1e-12)
        gain = active_rms(x) / (10 ** (a.snr / 20))
        y = np.clip(x + gain * noise, -1.0, 1.0).astype(np.float32)
        sf.write(str(dst / "input" / "audio" / p.name), y, 16000, subtype="PCM_16")
    print(dst, len(files))


if __name__ == "__main__":
    main()
