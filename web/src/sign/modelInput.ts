// Model input v1: the exact port of scripts/sign/features.py (clip_features). The trained
// network sees a (32, 160) array per sign; web/tests/sign_parity.test.ts checks this port
// against the Python output on real clips.

import type { FrameObs } from "./types.ts";

export const T_OUT = 32;
export const HAND = 67;
export const DIM = 2 * HAND + 26; // 160
const P_LSH = 5;
const P_RSH = 6;
const PALM_PER_SHOULDER = 0.27;
const MAX_GAP = 8;

type Pt = [number, number, number];
/** Raw per-frame arrays: hands[side 0=left,1=right] (21 points or null), pose (13 or null). */
export interface RawClip {
  hands: (Pt[] | null)[][];
  pose: ([number, number][] | null)[];
  t: number[];
  w: number;
  h: number;
}

export function rawFromFrames(frames: FrameObs[]): RawClip {
  const hands: (Pt[] | null)[][] = [];
  const pose: ([number, number][] | null)[] = [];
  const t: number[] = [];
  let w = 640;
  let h = 480;
  for (const f of frames) {
    const pair: (Pt[] | null)[] = [null, null];
    const sc = [0, 0];
    for (const hd of f.hands) {
      const s = hd.side === "L" ? 0 : 1;
      if (sc[s] >= hd.score && pair[s]) continue;
      pair[s] = hd.lm.map((p) => [p[0], p[1], p[2] ?? 0] as Pt);
      sc[s] = hd.score;
    }
    hands.push(pair);
    t.push(f.t);
    w = f.w;
    h = f.h;
    pose.push(f.pose ? f.pose.map((p) => [p[0], p[1]] as [number, number]) : null);
  }
  return { hands, pose, t, w, h };
}

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** 0 = signer's left, 1 = right: presence share + 4 × wrist travel (normalised units). */
export function dominantSide(c: RawClip): number {
  const score: number[] = [];
  const T = c.t.length;
  for (const s of [0, 1]) {
    let pres = 0;
    let motion = 0;
    let prev: Pt | null = null;
    for (let i = 0; i < T; i++) {
      const hp = c.hands[i][s];
      if (!hp) continue;
      pres++;
      if (prev) motion += Math.abs(hp[0][0] - prev[0]) + Math.abs(hp[0][1] - prev[1]);
      prev = hp[0];
    }
    score.push((T ? pres / T : 0) + 4 * motion);
  }
  return score[1] >= score[0] ? 1 : 0;
}

export function clipFeatures(clip: RawClip, tOut = T_OUT): Float32Array | null {
  // trim frames without any hand at both ends
  let a = 0;
  let b = clip.t.length;
  const any = (i: number) => !!(clip.hands[i][0] || clip.hands[i][1]);
  while (a < b && !any(a)) a++;
  while (b > a && !any(b - 1)) b--;
  if (b - a < 2) return null;
  const c: RawClip = { hands: clip.hands.slice(a, b), pose: clip.pose.slice(a, b), t: clip.t.slice(a, b), w: clip.w, h: clip.h };
  const T = c.t.length;
  const { w, h } = c;
  const dom = dominantSide(c);
  const flip = dom === 0 ? -1 : 1;
  const order = [dom, 1 - dom];
  const X = (x: number) => flip * (1 - x) * w;
  // body frame
  const mids: [number, number][] = [];
  const widths: number[] = [];
  for (let i = 0; i < T; i++) {
    const p = c.pose[i];
    if (!p) continue;
    const l = p[P_LSH];
    const r = p[P_RSH];
    if (!l || !r || Number.isNaN(l[0]) || Number.isNaN(r[0])) continue;
    const lx = X(l[0]);
    const ly = l[1] * h;
    const rx = X(r[0]);
    const ry = r[1] * h;
    mids.push([(lx + rx) / 2, (ly + ry) / 2]);
    widths.push(Math.hypot(lx - rx, ly - ry));
  }
  let ox: number;
  let oy: number;
  let unit = mids.length ? median(widths) : 0;
  if (mids.length) {
    ox = median(mids.map((m) => m[0]));
    oy = median(mids.map((m) => m[1]));
  } else {
    ox = 0;
    oy = 0;
  }
  if (!mids.length || unit < 8) {
    const palms: number[] = [];
    for (let i = 0; i < T; i++)
      for (const s of order) {
        const hp = c.hands[i][s];
        if (!hp) continue;
        palms.push(Math.hypot(X(hp[0][0]) - X(hp[9][0]), (hp[0][1] - hp[9][1]) * h, (hp[0][2] - hp[9][2]) * w));
      }
    unit = palms.length ? median(palms) / PALM_PER_SHOULDER : 0.4 * h;
    ox = (flip * w) / 2;
    oy = 0.62 * h;
  }
  const feat: Float64Array[] = Array.from({ length: T }, () => new Float64Array(DIM));
  const seen: boolean[][] = [[], []];
  for (let r = 0; r < 2; r++) {
    const o = r * HAND;
    for (let i = 0; i < T; i++) {
      const hp = c.hands[i][order[r]];
      seen[r][i] = !!hp;
      if (!hp) continue;
      const P = hp.map((p) => [X(p[0]), p[1] * h, p[2] * w]);
      let palm = Math.hypot(P[0][0] - P[9][0], P[0][1] - P[9][1], P[0][2] - P[9][2]);
      if (!(palm > 1e-6)) palm = 1;
      const f = feat[i];
      for (let k = 1; k < 21; k++) for (let d = 0; d < 3; d++) f[o + (k - 1) * 3 + d] = (P[k][d] - P[0][d]) / palm;
      f[o + 63] = (P[0][0] - ox) / unit;
      f[o + 64] = (P[0][1] - oy) / unit;
      f[o + 65] = palm / unit / PALM_PER_SHOULDER - 1;
      f[o + 66] = 1;
    }
  }
  for (let i = 0; i < T; i++) {
    const p = c.pose[i];
    if (!p) continue;
    for (let k = 0; k < 13; k++) {
      const q = p[k];
      const vx = (X(q[0]) - ox) / unit;
      const vy = (q[1] * h - oy) / unit;
      feat[i][2 * HAND + 2 * k] = Number.isNaN(vx) ? 0 : vx;
      feat[i][2 * HAND + 2 * k + 1] = Number.isNaN(vy) ? 0 : vy;
    }
  }
  // gap filling per hand
  for (let r = 0; r < 2; r++) {
    const o = r * HAND;
    const count = seen[r].filter(Boolean).length;
    if (count < Math.max(2, 0.2 * T)) {
      for (let i = 0; i < T; i++) feat[i].fill(0, o, o + HAND);
      continue;
    }
    const s2 = seen[r].slice();
    let i = 0;
    while (i < T) {
      if (s2[i]) {
        i++;
        continue;
      }
      let j = i;
      while (j < T && !seen[r][j]) j++;
      if (i > 0 && j < T && j - i <= MAX_GAP) {
        for (let k = i; k < j; k++) {
          const f = (k - i + 1) / (j - i + 1);
          for (let d = o; d < o + HAND; d++) feat[k][d] = feat[i - 1][d] + (feat[j][d] - feat[i - 1][d]) * f;
          s2[k] = true;
        }
      }
      i = j;
    }
    for (let k = 0; k < T; k++) {
      if (s2[k]) feat[k][o + HAND - 1] = 1;
      else feat[k].fill(0, o, o + HAND);
    }
  }
  // resample
  const t = c.t;
  const out = new Float32Array(tOut * DIM);
  const tt = Array.from({ length: tOut }, (_, s) => (t[T - 1] > t[0] ? t[0] + ((t[T - 1] - t[0]) * s) / (tOut - 1) : t[0]));
  let j = 0;
  for (let s = 0; s < tOut; s++) {
    const x = tt[s];
    while (j < T - 2 && t[j + 1] < x) j++;
    const k = Math.min(j + 1, T - 1);
    const f = t[k] <= t[j] ? 0 : Math.min(1, Math.max(0, (x - t[j]) / (t[k] - t[j])));
    for (let d = 0; d < DIM; d++) out[s * DIM + d] = feat[j][d] + (feat[k][d] - feat[j][d]) * f;
  }
  for (let r = 0; r < 2; r++) {
    const o = r * HAND;
    for (let s = 0; s < tOut; s++) {
      const m = out[s * DIM + o + HAND - 1];
      if (m > 0 && m < 1) {
        let n = 0;
        let best = Infinity;
        for (let q = 0; q < T; q++) {
          const dd = Math.abs(t[q] - tt[s]);
          if (dd < best) {
            best = dd;
            n = q;
          }
        }
        for (let d = 0; d < HAND; d++) out[s * DIM + o + d] = feat[n][o + d];
      }
    }
  }
  return out;
}
