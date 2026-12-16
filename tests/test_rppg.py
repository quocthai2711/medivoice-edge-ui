"""The offline rPPG mirror (src/health/rppg.py) must match the in-app estimator (rppg.ts)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.health.rppg import RgbSample, estimate_heart_rate

ROOT = Path(__file__).resolve().parents[1]
TS_FILE = ROOT / "web" / "src" / "health" / "rppg.ts"


def synth(bpm: float, seconds: float = 20.0, fps: float = 29.0, seed: int = 0, amp: float = 0.4) -> list[RgbSample]:
    """Skin RGB with a pulse at `bpm`, irregular frame times, drift and noise."""
    rng = np.random.default_rng(seed)
    t = 0.0
    out = []
    while t <= seconds * 1000:
        s = math.sin(2 * math.pi * bpm / 60 * t / 1000)
        drift = 3 * t / (seconds * 1000)
        out.append(
            RgbSample(
                t=t,
                r=150 + drift + 0.3 * amp * s + rng.normal(0, 0.15),
                g=110 + drift + amp * s + rng.normal(0, 0.15),
                b=90 + drift + 0.1 * amp * s + rng.normal(0, 0.15),
            )
        )
        t += 1000 / fps + rng.uniform(-6, 6)
    return out


@pytest.mark.parametrize("bpm", [55, 72, 96, 130])
def test_recovers_synthetic_pulse(bpm):
    est = estimate_heart_rate(synth(bpm, seed=bpm))
    assert abs(est.bpm - bpm) <= 2
    assert est.quality >= 0.6


def test_too_short_gives_nan():
    est = estimate_heart_rate(synth(72, seconds=3))
    assert math.isnan(est.bpm) and est.quality == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_matches_typescript():
    cases = [synth(b, seed=i, amp=a) for i, (b, a) in enumerate([(64, 0.4), (88, 0.15), (120, 0.05), (75, 0.0)])]
    payload = json.dumps([[s.__dict__ for s in c] for c in cases])
    runner = (
        f"import {{ estimateHeartRate }} from {json.dumps(TS_FILE.as_uri())};"
        "let d='';process.stdin.on('data',c=>d+=c).on('end',()=>{"
        "console.log(JSON.stringify(JSON.parse(d).map(s=>estimateHeartRate(s))));});"
    )
    proc = subprocess.run(
        ["node", "--no-warnings", "--input-type=module", "-e", runner],
        input=payload, capture_output=True, text=True, timeout=120, check=True,
    )
    ts = json.loads(proc.stdout)
    for c, t in zip(cases, ts):
        py = estimate_heart_rate(c)
        if t["bpm"] is None:  # NaN serialises as null
            assert math.isnan(py.bpm)
        else:
            assert py.bpm == t["bpm"]
        assert py.quality == pytest.approx(t["quality"], abs=1e-6)
        assert py.seconds == pytest.approx(t["seconds"])
