/**
 * Camera pulse estimate (remote photoplethysmography), POS method:
 * Wang, den Brinker, Stuijk & de Haan, "Algorithmic Principles of Remote PPG", IEEE TBME 2017.
 *
 * Ported from AstroVitals (NASA Space Apps 2026, src/sensors/rppg.ts, same authors as this app)
 * with no algorithmic change. Input: mean skin RGB per video frame. Output: heart rate and a
 * signal-quality score. A research estimate, not a medical measurement.
 */

export interface RgbSample {
  /** Timestamp in milliseconds. */
  t: number;
  r: number;
  g: number;
  b: number;
}

export interface RppgEstimate {
  bpm: number;
  /** 0–1. Share of in-band spectral power concentrated around the peak, rescaled. */
  quality: number;
  fs: number;
  seconds: number;
}

const MIN_HZ = 0.7; // 42 bpm
const MAX_HZ = 3.0; // 180 bpm

/** Linear resampling onto a uniform grid, since browser frame times are irregular. */
export function resample(samples: readonly RgbSample[], fs: number): { r: number[]; g: number[]; b: number[] } {
  const out = { r: [] as number[], g: [] as number[], b: [] as number[] };
  if (samples.length < 2) return out;
  const t0 = samples[0]!.t;
  const t1 = samples[samples.length - 1]!.t;
  const step = 1000 / fs;
  let j = 0;
  for (let t = t0; t <= t1; t += step) {
    while (j < samples.length - 2 && samples[j + 1]!.t < t) j++;
    const a = samples[j]!;
    const b = samples[j + 1]!;
    const w = b.t === a.t ? 0 : (t - a.t) / (b.t - a.t);
    out.r.push(a.r + (b.r - a.r) * w);
    out.g.push(a.g + (b.g - a.g) * w);
    out.b.push(a.b + (b.b - a.b) * w);
  }
  return out;
}

function meanOf(xs: readonly number[], from: number, to: number): number {
  let s = 0;
  for (let i = from; i < to; i++) s += xs[i]!;
  return s / (to - from);
}

function sdOf(xs: readonly number[]): number {
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length);
}

/** POS pulse signal with overlap-add over 1.6-second windows. */
export function pos(r: readonly number[], g: readonly number[], b: readonly number[], fs: number): number[] {
  const n = r.length;
  const l = Math.max(2, Math.round(1.6 * fs));
  const h = new Array<number>(n).fill(0);
  for (let start = 0; start + l <= n; start++) {
    const mr = meanOf(r, start, start + l);
    const mg = meanOf(g, start, start + l);
    const mb = meanOf(b, start, start + l);
    const s1: number[] = [];
    const s2: number[] = [];
    for (let i = start; i < start + l; i++) {
      const cr = r[i]! / mr;
      const cg = g[i]! / mg;
      const cb = b[i]! / mb;
      s1.push(cg - cb);
      s2.push(-2 * cr + cg + cb);
    }
    const alpha = sdOf(s1) / (sdOf(s2) || 1);
    const win = s1.map((v, i) => v + alpha * s2[i]!);
    const m = win.reduce((a, c) => a + c, 0) / l;
    for (let i = 0; i < l; i++) h[start + i]! += win[i]! - m;
  }
  return h;
}

/** Power spectrum on a fine frequency grid inside the heart-rate band (Hann-windowed DFT). */
export function bandSpectrum(signal: readonly number[], fs: number, stepHz = 0.005): Array<{ f: number; p: number }> {
  const n = signal.length;
  const mean = signal.reduce((a, b) => a + b, 0) / n;
  const x = signal.map((v, i) => (v - mean) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1))));
  const out: Array<{ f: number; p: number }> = [];
  for (let f = MIN_HZ; f <= MAX_HZ + 1e-9; f += stepHz) {
    let re = 0;
    let im = 0;
    const w = (2 * Math.PI * f) / fs;
    for (let i = 0; i < n; i++) {
      re += x[i]! * Math.cos(w * i);
      im -= x[i]! * Math.sin(w * i);
    }
    out.push({ f, p: re * re + im * im });
  }
  return out;
}

export function estimateHeartRate(samples: readonly RgbSample[], fs = 30): RppgEstimate {
  const seconds = samples.length > 1 ? (samples[samples.length - 1]!.t - samples[0]!.t) / 1000 : 0;
  const { r, g, b } = resample(samples, fs);
  if (r.length < fs * 5) return { bpm: NaN, quality: 0, fs, seconds };
  const spectrum = bandSpectrum(pos(r, g, b, fs), fs);
  let peak = spectrum[0]!;
  let total = 0;
  for (const s of spectrum) {
    total += s.p;
    if (s.p > peak.p) peak = s;
  }
  // Power within ±0.1 Hz of the peak and its harmonic-free neighbourhood, relative to the band.
  const near = spectrum.filter((s) => Math.abs(s.f - peak.f) <= 0.1).reduce((a, s) => a + s.p, 0);
  const ratio = total > 0 ? near / total : 0;
  const quality = Math.min(1, Math.max(0, (ratio - 0.1) / 0.4));
  return { bpm: Math.round(peak.f * 60), quality, fs, seconds };
}

/** The POS signal itself, for drawing the live pulse trace. */
export function pulseTrace(samples: readonly RgbSample[], fs = 30): number[] {
  const { r, g, b } = resample(samples, fs);
  if (r.length < fs * 2) return [];
  return pos(r, g, b, fs);
}
