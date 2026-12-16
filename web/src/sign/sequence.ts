// A recorded or live segment → a fixed-length, cleaned feature sequence ready for matching.
//
// trim empty ends → one body frame for the segment → per-frame features → fill short detection
// gaps → light smoothing → resample to L steps by time → velocities → summary ("stats") vector.

import { type BodyFrame, type Dominant, HAND_DIM, bodyFrameOf, frameFeatures } from "./features.ts";
import type { FrameObs } from "./types.ts";

export interface SeqOptions {
  /** Steps after resampling. */
  L: number;
  /** Longest run of missed detections (frames) that is interpolated. */
  maxGap: number;
  /** A hand seen in fewer than this share of frames is treated as absent (spurious). */
  minShare: number;
}

export const DEFAULT_SEQ: SeqOptions = { L: 24, maxGap: 8, minShare: 0.25 };

export interface PreparedSeq {
  L: number;
  /** L × HAND_DIM, row-major; rows where the mask is 0 are zeros. */
  dom: Float32Array;
  domMask: Uint8Array;
  non: Float32Array;
  nonMask: Uint8Array;
  /** L × 4: dominant palm velocity (x, y), other hand velocity (x, y), per whole segment. */
  vel: Float32Array;
  /** L × 2: dominant palm minus other palm (shoulder units); zeros without both hands. */
  rel: Float32Array;
  /** Dominant palm path length over the raw frames (shoulder units). */
  path: number;
  /** Mean handshape change between consecutive raw frames. */
  shapeChange: number;
  durationMs: number;
  /** Held handshape, little movement. */
  isStatic: boolean;
  /** Body frame came from pose landmarks. */
  bodyFromPose: boolean;
  /** Share of steps with the other hand present. */
  twoHanded: number;
  /** The hand set as non-dominant did the signing (only it was seen, or it moved far more):
   *  the dominant-hand setting is probably wrong for this signer. */
  wrongHand: boolean;
  /** Fixed-length summary for the coarse classifier and the prefilter. */
  stats: Float32Array;
}

type Track = (number[] | null)[];

function trimEmpty(frames: FrameObs[]): FrameObs[] {
  let a = 0;
  let b = frames.length;
  while (a < b && frames[a].hands.length === 0) a++;
  while (b > a && frames[b - 1].hands.length === 0) b--;
  return frames.slice(a, b);
}

/** Linear interpolation over runs of nulls no longer than maxGap; drop a sparse track. */
function fillGaps(track: Track, maxGap: number, minShare: number): Track {
  const n = track.length;
  const present = track.filter(Boolean).length;
  if (!present || present < minShare * n) return track.map(() => null);
  const out = track.slice();
  let i = 0;
  while (i < n) {
    if (out[i]) {
      i++;
      continue;
    }
    let j = i;
    while (j < n && !out[j]) j++;
    const before = i - 1 >= 0 ? out[i - 1] : null;
    const after = j < n ? out[j] : null;
    if (before && after && j - i <= maxGap) {
      for (let k = i; k < j; k++) {
        const a = (k - i + 1) / (j - i + 1);
        out[k] = before.map((v, d) => v + (after[d] - v) * a);
      }
    }
    i = j;
  }
  return out;
}

/** 3-tap moving average inside contiguous runs (keeps run edges). */
function smooth(track: Track): Track {
  return track.map((v, i) => {
    const a = track[i - 1];
    const b = track[i + 1];
    if (!v || !a || !b) return v;
    return v.map((x, d) => 0.25 * a[d] + 0.5 * x + 0.25 * b[d]);
  });
}

function resample(track: Track, times: number[], targets: number[], dim: number): { data: Float32Array; mask: Uint8Array } {
  const L = targets.length;
  const data = new Float32Array(L * dim);
  const mask = new Uint8Array(L);
  let j = 0;
  for (let s = 0; s < L; s++) {
    const t = targets[s];
    while (j < times.length - 2 && times[j + 1] < t) j++;
    const a = track[j];
    const b = track[Math.min(j + 1, times.length - 1)];
    const ta = times[j];
    const tb = times[Math.min(j + 1, times.length - 1)];
    let row: number[] | null = null;
    if (a && b) {
      const f = tb > ta ? Math.max(0, Math.min(1, (t - ta) / (tb - ta))) : 0;
      row = a.map((v, d) => v + (b[d] - v) * f);
    } else {
      row = (Math.abs(t - ta) <= Math.abs(tb - t) ? a : b) ?? a ?? b;
    }
    if (row) {
      mask[s] = 1;
      data.set(row, s * dim);
    }
  }
  return { data, mask };
}

const LOC0 = HAND_DIM - 5; // palm centre x
const LOC1 = HAND_DIM - 4; // palm centre y

export const STATS_DIM = 27 * 3 + 6 + 2 * 3 + 1 + 2 + 8 + 2;

export function prepare(
  rawFrames: FrameObs[],
  dominant: Dominant,
  opts: SeqOptions = DEFAULT_SEQ,
  bodyHint?: BodyFrame | null,
): PreparedSeq | null {
  const frames = trimEmpty(rawFrames);
  if (frames.length < 2) return null;
  const body = bodyFrameOf(frames, dominant, bodyHint);
  const feats = frames.map((f) => frameFeatures(f, dominant, body));
  const times = feats.map((f) => f.t);
  // The only hand seen was the "other" one: use it as the dominant hand (and flag it).
  let domTrack: Track = feats.map((f) => f.dom);
  let nonTrack: Track = feats.map((f) => f.non);
  let wrongHand = false;
  if (!domTrack.some(Boolean) && nonTrack.some(Boolean)) {
    domTrack = nonTrack;
    nonTrack = nonTrack.map(() => null);
    wrongHand = true;
  }
  domTrack = smooth(fillGaps(domTrack, opts.maxGap, opts.minShare));
  nonTrack = smooth(fillGaps(nonTrack, opts.maxGap, opts.minShare));

  // Raw-frame motion and shape change of the dominant hand.
  let path = 0;
  let shapeChange = 0;
  let steps = 0;
  let prev: number[] | null = null;
  for (const v of domTrack) {
    if (v && prev) {
      path += Math.hypot(v[LOC0] - prev[LOC0], v[LOC1] - prev[LOC1]);
      let s = 0;
      for (let d = 0; d < 19; d++) s += Math.abs(v[d] - prev[d]);
      shapeChange += s / 19;
      steps++;
    }
    if (v) prev = v;
  }
  shapeChange = steps ? shapeChange / steps : 0;
  let nonPath = 0;
  prev = null;
  for (const v of nonTrack) {
    if (v && prev) nonPath += Math.hypot(v[LOC0] - prev[LOC0], v[LOC1] - prev[LOC1]);
    if (v) prev = v;
  }
  // the other hand did more of the moving: worth trying the other dominance too
  if (nonPath > 1.2 * path + 0.05) wrongHand = true;

  const L = opts.L;
  const t0 = times[0];
  const t1 = times[times.length - 1];
  const targets = Array.from({ length: L }, (_, s) => t0 + ((t1 - t0) * s) / (L - 1));
  const dom = resample(domTrack, times, targets, HAND_DIM);
  const non = resample(nonTrack, times, targets, HAND_DIM);

  const vel = new Float32Array(L * 4);
  const rel = new Float32Array(L * 2);
  const k = (L - 1) / 4;
  for (let s = 0; s < L; s++) {
    const a = Math.max(0, s - 1);
    const b = Math.min(L - 1, s + 1);
    const span = b - a || 1;
    for (const [src, mask, off] of [
      [dom.data, dom.mask, 0],
      [non.data, non.mask, 2],
    ] as const) {
      if (mask[a] && mask[b]) {
        vel[s * 4 + off] = ((src[b * HAND_DIM + LOC0] - src[a * HAND_DIM + LOC0]) / span) * k;
        vel[s * 4 + off + 1] = ((src[b * HAND_DIM + LOC1] - src[a * HAND_DIM + LOC1]) / span) * k;
      }
    }
    if (dom.mask[s] && non.mask[s]) {
      rel[s * 2] = dom.data[s * HAND_DIM + LOC0] - non.data[s * HAND_DIM + LOC0];
      rel[s * 2 + 1] = dom.data[s * HAND_DIM + LOC1] - non.data[s * HAND_DIM + LOC1];
    }
  }

  const twoHanded = non.mask.reduce((a, b) => a + b, 0) / L;
  const seq: PreparedSeq = {
    L,
    dom: dom.data,
    domMask: dom.mask,
    non: non.data,
    nonMask: non.mask,
    vel,
    rel,
    path,
    shapeChange,
    durationMs: t1 - t0,
    isStatic: path < 0.35 && shapeChange < 0.02,
    bodyFromPose: body.fromPose,
    twoHanded,
    wrongHand,
    stats: new Float32Array(STATS_DIM),
  };
  seq.stats = statsVector(seq);
  return seq;
}

/** Coarse summary: handshape at start / middle / end, mean orientation, start / middle / end
 *  location, two-handedness, mean hand-to-hand offset, movement-direction histogram, path. */
export function statsVector(seq: PreparedSeq): Float32Array {
  const { L, dom, domMask } = seq;
  const out = new Float32Array(STATS_DIM);
  let o = 0;
  const rowAt = (frac: number): number => {
    // nearest present step to the requested position
    const target = Math.round(frac * (L - 1));
    for (let r = 0; r < L; r++) {
      for (const s of [target - r, target + r]) if (s >= 0 && s < L && domMask[s]) return s;
    }
    return -1;
  };
  for (const frac of [0.1, 0.5, 0.9]) {
    const s = rowAt(frac);
    for (let d = 0; d < 27; d++) out[o + d] = s >= 0 ? dom[s * HAND_DIM + d] : 0;
    o += 27;
  }
  let cnt = 0;
  const ori = new Float32Array(6);
  for (let s = 0; s < L; s++) {
    if (!domMask[s]) continue;
    cnt++;
    for (let d = 0; d < 6; d++) ori[d] += dom[s * HAND_DIM + 27 + d];
  }
  for (let d = 0; d < 6; d++) out[o + d] = cnt ? ori[d] / cnt : 0;
  o += 6;
  for (const frac of [0.1, 0.5, 0.9]) {
    const s = rowAt(frac);
    out[o] = s >= 0 ? dom[s * HAND_DIM + LOC0] : 0;
    out[o + 1] = s >= 0 ? dom[s * HAND_DIM + LOC1] : 0;
    o += 2;
  }
  out[o++] = seq.twoHanded;
  let rx = 0;
  let ry = 0;
  let rc = 0;
  for (let s = 0; s < L; s++) {
    if (seq.domMask[s] && seq.nonMask[s]) {
      rx += seq.rel[s * 2];
      ry += seq.rel[s * 2 + 1];
      rc++;
    }
  }
  out[o++] = rc ? rx / rc : 0;
  out[o++] = rc ? ry / rc : 0;
  // 8-bin direction histogram of the dominant palm movement, weighted by speed.
  const hist = new Float32Array(8);
  let total = 0;
  for (let s = 0; s < L; s++) {
    const vx = seq.vel[s * 4];
    const vy = seq.vel[s * 4 + 1];
    const sp = Math.hypot(vx, vy);
    if (sp < 1e-6) continue;
    const bin = Math.floor(((Math.atan2(vy, vx) + Math.PI) / (2 * Math.PI)) * 8) % 8;
    hist[bin] += sp;
    total += sp;
  }
  for (let b = 0; b < 8; b++) out[o + b] = total ? hist[b] / total : 0;
  o += 8;
  out[o++] = Math.min(3, seq.path) / 3;
  out[o++] = Math.min(0.2, seq.shapeChange) * 5;
  return out;
}
