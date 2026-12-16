// Per-frame features of a signer, in a body-centred, mirror-and-handedness-normalised space.
//
// Space: pixels of the frame, mirrored (as the signer would see a mirror), then flipped again for
// left-handed signers, so the dominant hand is always the "right-like" hand on the +X side.
// Unit: shoulder width (from pose; a palm-size estimate when pose is missing).
// Origin: the midpoint between the shoulders.
//
// One hand = 38 numbers:
//   shape  [0..27)  15 joint bends + 4 spreads + 8 thumb/fingertip distances (rotation-free)
//   orient [27..33) palm normal + pointing direction (where the hand faces / points)
//   loc    [33..38) palm centre x,y + index tip x,y (shoulder units) + hand size / shoulder width

import {
  type V3,
  FINGERS,
  THUMB,
  angle,
  chainFlex,
  cross,
  dist,
  palmCenter,
  palmSize,
  sub,
  unit,
} from "./geometry.ts";
import { type FrameObs, type HandObs, P_LSH, P_LWR, P_RSH, P_RWR } from "./types.ts";

export const SHAPE = 27;
export const ORIENT = 6;
export const LOC = 5;
export const HAND_DIM = SHAPE + ORIENT + LOC; // 38
export const SHAPE_END = SHAPE;
export const ORIENT_END = SHAPE + ORIENT;

/** Typical palm (wrist→middle MCP) / shoulder width, for the no-pose fallback. */
export const PALM_PER_SHOULDER = 0.27;

export interface BodyFrame {
  ox: number;
  oy: number;
  /** Shoulder width in pixels (of the transformed space). */
  unit: number;
  /** true when measured from pose landmarks. */
  fromPose: boolean;
}

export type Dominant = "L" | "R";

/** Normalised image point → transformed pixel space (mirror, then dominance flip). */
export function tx(x: number, y: number, z: number, w: number, h: number, dominant: Dominant): V3 {
  const s = dominant === "R" ? 1 : -1;
  return [s * (1 - x) * w, y * h, z * w];
}

export function handPoints(hand: HandObs, frame: FrameObs, dominant: Dominant): V3[] {
  return hand.lm.map((p) => tx(p[0], p[1], p[2] ?? 0, frame.w, frame.h, dominant));
}

/** Body frame from the pose of one frame, or null. */
export function poseBody(frame: FrameObs, dominant: Dominant): BodyFrame | null {
  const pose = frame.pose;
  if (!pose || pose.length <= P_RSH) return null;
  const l = tx(pose[P_LSH][0], pose[P_LSH][1], 0, frame.w, frame.h, dominant);
  const r = tx(pose[P_RSH][0], pose[P_RSH][1], 0, frame.w, frame.h, dominant);
  const unitPx = Math.hypot(l[0] - r[0], l[1] - r[1]);
  if (!(unitPx > 8)) return null;
  return { ox: (l[0] + r[0]) / 2, oy: (l[1] + r[1]) / 2, unit: unitPx, fromPose: true };
}

function median(v: number[]): number {
  if (!v.length) return NaN;
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** One body frame for a whole segment: the median over frames with pose, else a palm-size
 *  estimate anchored at the frame centre (location features then count for less). */
export function bodyFrameOf(frames: FrameObs[], dominant: Dominant, hint?: BodyFrame | null): BodyFrame {
  const bodies = frames.map((f) => poseBody(f, dominant)).filter((b): b is BodyFrame => !!b);
  if (bodies.length) {
    return {
      ox: median(bodies.map((b) => b.ox)),
      oy: median(bodies.map((b) => b.oy)),
      unit: median(bodies.map((b) => b.unit)),
      fromPose: true,
    };
  }
  if (hint) return hint;
  const palms: number[] = [];
  let w = 640;
  let h = 480;
  for (const f of frames) {
    w = f.w;
    h = f.h;
    for (const hand of f.hands) palms.push(palmSize(handPoints(hand, f, dominant)));
  }
  const palm = palms.length ? median(palms) : 0.12 * h;
  const s = dominant === "R" ? 1 : -1;
  return { ox: (s * w) / 2, oy: 0.62 * h, unit: palm / PALM_PER_SHOULDER, fromPose: false };
}

/** Which detected hand is the dominant one ("dom") and which the other ("non").
 *  Pose wrists decide when available (robust to handedness flips); else the side labels;
 *  else the horizontal order (dominant is on the +X side). */
export function assignRoles(frame: FrameObs, dominant: Dominant): { dom: HandObs | null; non: HandObs | null } {
  const hands = frame.hands;
  if (!hands.length) return { dom: null, non: null };
  const other: Dominant = dominant === "R" ? "L" : "R";
  const pose = frame.pose;
  if (pose && pose.length > P_RWR) {
    const wDom = dominant === "R" ? pose[P_RWR] : pose[P_LWR];
    const wNon = dominant === "R" ? pose[P_LWR] : pose[P_RWR];
    const d = (h: HandObs, wpt: number[]) => Math.hypot(h.lm[0][0] - wpt[0], (h.lm[0][1] - wpt[1]) * (frame.h / frame.w));
    if (hands.length === 1) {
      const h = hands[0];
      // A lone hand: trust the label unless the pose wrists clearly disagree.
      const dd = d(h, wDom);
      const dn = d(h, wNon);
      if (dd * 1.6 < dn) return { dom: h, non: null };
      if (dn * 1.6 < dd) return { dom: null, non: h };
      return h.side === other ? { dom: null, non: h } : { dom: h, non: null };
    }
    const [a, b] = hands;
    const straight = d(a, wDom) + d(b, wNon);
    const swapped = d(b, wDom) + d(a, wNon);
    return straight <= swapped ? { dom: a, non: b } : { dom: b, non: a };
  }
  if (hands.length === 1) return hands[0].side === other ? { dom: null, non: hands[0] } : { dom: hands[0], non: null };
  const [a, b] = hands;
  if (a.side !== b.side) return a.side === dominant ? { dom: a, non: b } : { dom: b, non: a };
  const xa = tx(a.lm[0][0], 0, 0, 1, 1, dominant)[0];
  const xb = tx(b.lm[0][0], 0, 0, 1, 1, dominant)[0];
  return xa >= xb ? { dom: a, non: b } : { dom: b, non: a };
}

/** 27 rotation-free handshape numbers from transformed hand points. */
export function shapeFeatures(p: V3[], out: number[] = []): number[] {
  const palm = palmSize(p);
  for (const v of chainFlex(p, p[0], THUMB)) out.push(v);
  for (const f of FINGERS) for (const v of chainFlex(p, p[0], f)) out.push(v);
  const half = Math.PI / 2;
  out.push(angle(sub(p[6], p[5]), sub(p[10], p[9])) / half);
  out.push(angle(sub(p[10], p[9]), sub(p[14], p[13])) / half);
  out.push(angle(sub(p[14], p[13]), sub(p[18], p[17])) / half);
  out.push(angle(sub(p[4], p[2]), sub(p[6], p[5])) / half);
  const d = (i: number, j: number) => Math.min(2.5, dist(p[i], p[j]) / palm) * 0.5;
  out.push(d(4, 8), d(4, 12), d(4, 16), d(4, 20), d(8, 12), d(4, 6), d(4, 10), d(4, 14));
  return out;
}

/** Palm normal and pointing direction (unit vectors). */
export function orientFeatures(p: V3[], out: number[] = []): number[] {
  const n = unit(cross(sub(p[5], p[0]), sub(p[17], p[0])));
  const d = unit(sub(p[9], p[0]));
  out.push(n[0], n[1], n[2], d[0], d[1], d[2]);
  return out;
}

export function handFeatures(p: V3[], body: BodyFrame): number[] {
  const out: number[] = [];
  shapeFeatures(p, out);
  orientFeatures(p, out);
  const c = palmCenter(p);
  out.push(
    (c[0] - body.ox) / body.unit,
    (c[1] - body.oy) / body.unit,
    (p[8][0] - body.ox) / body.unit,
    (p[8][1] - body.oy) / body.unit,
    palmSize(p) / body.unit / PALM_PER_SHOULDER - 1,
  );
  return out;
}

export interface FrameFeat {
  t: number;
  dom: number[] | null;
  non: number[] | null;
}

export function frameFeatures(frame: FrameObs, dominant: Dominant, body: BodyFrame): FrameFeat {
  const { dom, non } = assignRoles(frame, dominant);
  return {
    t: frame.t,
    dom: dom ? handFeatures(handPoints(dom, frame, dominant), body) : null,
    non: non ? handFeatures(handPoints(non, frame, dominant), body) : null,
  };
}

/** Quick per-frame numbers for the live view and the segmenter (no full features). */
export interface QuickFrame {
  t: number;
  present: boolean;
  /** Dominant (or only) hand palm centre in shoulder units, origin between the shoulders. */
  x: number;
  y: number;
  /** Second hand, when seen. */
  x2: number | null;
  y2: number | null;
}

export function quickFrame(frame: FrameObs, dominant: Dominant, body: BodyFrame): QuickFrame {
  const { dom, non } = assignRoles(frame, dominant);
  const main = dom ?? non;
  if (!main) return { t: frame.t, present: false, x: 0, y: 0, x2: null, y2: null };
  const c = palmCenter(handPoints(main, frame, dominant));
  const second = dom && non ? palmCenter(handPoints(non, frame, dominant)) : null;
  return {
    t: frame.t,
    present: true,
    x: (c[0] - body.ox) / body.unit,
    y: (c[1] - body.oy) / body.unit,
    x2: second ? (second[0] - body.ox) / body.unit : null,
    y2: second ? (second[1] - body.oy) / body.unit : null,
  };
}
