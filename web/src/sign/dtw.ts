// Dynamic time warping between two prepared sequences with a weighted, per-feature-group
// frame distance. Each group distance is an RMS of scaled differences, so groups of different
// size and unit can be weighed against each other.

import { HAND_DIM, ORIENT_END, SHAPE_END } from "./features.ts";
import type { PreparedSeq } from "./sequence.ts";

export interface MatchWeights {
  domShape: number;
  domOrient: number;
  domLoc: number;
  nonShape: number;
  nonOrient: number;
  nonLoc: number;
  rel: number;
  vel: number;
  /** One hand present in one sequence, absent in the other. */
  presence: number;
}

export const DEFAULT_WEIGHTS: MatchWeights = {
  domShape: 1.0,
  domOrient: 0.55,
  domLoc: 1.0,
  nonShape: 0.35,
  nonOrient: 0.25,
  nonLoc: 0.5,
  rel: 0.35,
  vel: 0.45,
  presence: 1.2,
};

/** Typical noise / spread per hand feature: differences are divided by these. */
export const HAND_SCALE: Float32Array = (() => {
  const s = new Float32Array(HAND_DIM);
  for (let d = 0; d < 15; d++) s[d] = 0.09; // joint bends (π units)
  for (let d = 15; d < 19; d++) s[d] = 0.14; // spreads
  for (let d = 19; d < SHAPE_END; d++) s[d] = 0.1; // fingertip distances (×0.5 palm)
  for (let d = SHAPE_END; d < ORIENT_END; d++) s[d] = 0.28; // unit vectors
  s[ORIENT_END] = 0.22; // palm x
  s[ORIENT_END + 1] = 0.22; // palm y
  s[ORIENT_END + 2] = 0.3; // index tip x
  s[ORIENT_END + 3] = 0.3; // index tip y
  s[ORIENT_END + 4] = 0.35; // hand size (depth)
  return s;
})();
const INV_SCALE = HAND_SCALE.map((v) => 1 / v);
const VEL_SCALE = 0.6;
const REL_SCALE = 0.3;

function groupRms(a: Float32Array, ia: number, b: Float32Array, ib: number, from: number, to: number): number {
  let s = 0;
  for (let d = from; d < to; d++) {
    const x = (a[ia + d] - b[ib + d]) * INV_SCALE[d];
    s += x * x;
  }
  return Math.sqrt(s / (to - from));
}

export function frameDistance(a: PreparedSeq, i: number, b: PreparedSeq, j: number, w: MatchWeights, locWeight = 1): number {
  let d = 0;
  const ia = i * HAND_DIM;
  const ib = j * HAND_DIM;
  const da = a.domMask[i];
  const db = b.domMask[j];
  if (da && db) {
    d += w.domShape * groupRms(a.dom, ia, b.dom, ib, 0, SHAPE_END);
    d += w.domOrient * groupRms(a.dom, ia, b.dom, ib, SHAPE_END, ORIENT_END);
    d += w.domLoc * locWeight * groupRms(a.dom, ia, b.dom, ib, ORIENT_END, HAND_DIM);
  } else if (da !== db) {
    d += w.presence * 1.5;
  }
  const na = a.nonMask[i];
  const nb = b.nonMask[j];
  if (na && nb) {
    d += w.nonShape * groupRms(a.non, ia, b.non, ib, 0, SHAPE_END);
    d += w.nonOrient * groupRms(a.non, ia, b.non, ib, SHAPE_END, ORIENT_END);
    d += w.nonLoc * locWeight * groupRms(a.non, ia, b.non, ib, ORIENT_END, HAND_DIM);
    const rx = (a.rel[i * 2] - b.rel[j * 2]) / REL_SCALE;
    const ry = (a.rel[i * 2 + 1] - b.rel[j * 2 + 1]) / REL_SCALE;
    d += w.rel * Math.sqrt((rx * rx + ry * ry) / 2);
  } else if (na !== nb) {
    d += w.presence;
  }
  if (w.vel > 0) {
    let s = 0;
    for (let k = 0; k < 4; k++) {
      const x = (a.vel[i * 4 + k] - b.vel[j * 4 + k]) / VEL_SCALE;
      s += x * x;
    }
    d += w.vel * Math.sqrt(s / 4);
  }
  return d;
}

/** Banded DTW, path-length normalised. Returns Infinity once every cell of a row exceeds
 *  `cutoff` (early abandon: it cannot beat a better match already found). */
export function dtw(a: PreparedSeq, b: PreparedSeq, w: MatchWeights, bandFrac = 0.3, cutoff = Infinity): number {
  const n = a.L;
  const m = b.L;
  const band = Math.max(2, Math.ceil(bandFrac * Math.max(n, m)));
  // Location counts for less when either body frame is a guess (no pose landmarks).
  const locWeight = a.bodyFromPose && b.bodyFromPose ? 1 : 0.5;
  const INF = Number.POSITIVE_INFINITY;
  let prev = new Float64Array(m + 1).fill(INF);
  let cur = new Float64Array(m + 1).fill(INF);
  // Steps: cost accumulates as sum; normalised by (n + m) at the end (diagonal counts double).
  prev[0] = 0;
  const limit = cutoff * (n + m);
  for (let i = 1; i <= n; i++) {
    cur.fill(INF);
    const jc = Math.round((i * m) / n);
    const j0 = Math.max(1, jc - band);
    const j1 = Math.min(m, jc + band);
    let rowMin = INF;
    for (let j = j0; j <= j1; j++) {
      const c = frameDistance(a, i - 1, b, j - 1, w, locWeight);
      const diag = prev[j - 1] + 2 * c;
      const up = prev[j] + c;
      const left = cur[j - 1] + c;
      const v = diag < up ? (diag < left ? diag : left) : up < left ? up : left;
      cur[j] = v;
      if (v < rowMin) rowMin = v;
    }
    if (rowMin > limit) return INF;
    const t = prev;
    prev = cur;
    cur = t;
  }
  return prev[m] / (n + m);
}

/** Euclidean distance between summary vectors (coarse; used for the prefilter / ensemble). */
export function statsDistance(a: Float32Array, b: Float32Array, inv: Float32Array): number {
  let s = 0;
  for (let d = 0; d < a.length; d++) {
    const x = (a[d] - b[d]) * inv[d];
    s += x * x;
  }
  return Math.sqrt(s / a.length);
}
