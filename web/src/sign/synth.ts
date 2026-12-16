// Synthetic signers for testing and tuning (NOT a source of real signs).
//
// A jointed 3-D hand (bone lengths and joint bends), an upper body, and parametric signs
// (handshape → handshape, orientation, body location, movement, one/two hands) are rendered
// into MediaPipe-like landmark frames for many simulated signers that differ in size, position
// in the frame, speed, amplitude, handedness, camera roll, landmark noise and missed
// detections. It measures whether the recogniser generalises across those factors; only
// examples from real signers can say how well it knows a real sign language.

import type { V3 } from "./geometry.ts";
import type { FrameObs, HandObs } from "./types.ts";

export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number): number => {
  const u = Math.max(1e-9, r());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
};
const pick = <T>(r: () => number, xs: readonly T[]): T => xs[Math.floor(r() * xs.length) % xs.length];
const rad = (deg: number) => (deg * Math.PI) / 180;

// ---------------------------------------------------------------- hand model

/** Joint bends in degrees: fingers [mcp, pip, dip] (index..pinky), thumb. */
export interface HandPose {
  fingers: [number, number, number][];
  /** Sideways spread of each finger from the middle finger axis, degrees (+ = toward pinky). */
  spread: [number, number, number, number];
  thumb: { abduct: number; oppose: number; mcp: number; ip: number };
}

const CURL: [number, number, number] = [82, 100, 68];
const STRAIGHT: [number, number, number] = [0, 0, 0];
const HALF: [number, number, number] = [35, 45, 25];
const HOOK: [number, number, number] = [5, 92, 70];
const ROUND: [number, number, number] = [45, 62, 40];
const BENT: [number, number, number] = [82, 4, 2];

function hp(fingers: [number, number, number][], spread: number, thumb: HandPose["thumb"]): HandPose {
  return { fingers, spread: [-spread, 0, spread, spread * 2], thumb };
}
const T_SIDE = { abduct: -12, oppose: 12, mcp: 5, ip: 5 };
const T_ACROSS = { abduct: 28, oppose: 62, mcp: 35, ip: 40 };
const T_OUT = { abduct: 62, oppose: 0, mcp: 0, ip: 0 };
const T_OPP = { abduct: 40, oppose: 48, mcp: 20, ip: 25 };

/** Base handshapes (named after the ASL-style shapes they resemble). */
export const SHAPES: Record<string, HandPose> = {
  A: hp([CURL, CURL, CURL, CURL], 0, T_SIDE),
  S: hp([CURL, CURL, CURL, CURL], 0, T_ACROSS),
  B: hp([STRAIGHT, STRAIGHT, STRAIGHT, STRAIGHT], 0, T_ACROSS),
  OPEN5: hp([STRAIGHT, STRAIGHT, STRAIGHT, STRAIGHT], 11, T_OUT),
  ONE: hp([STRAIGHT, CURL, CURL, CURL], 0, T_ACROSS),
  V: hp([STRAIGHT, STRAIGHT, CURL, CURL], 12, T_ACROSS),
  U: hp([STRAIGHT, STRAIGHT, CURL, CURL], 0, T_ACROSS),
  W: hp([STRAIGHT, STRAIGHT, STRAIGHT, CURL], 10, T_ACROSS),
  Y: hp([CURL, CURL, CURL, STRAIGHT], 6, T_OUT),
  L: hp([STRAIGHT, CURL, CURL, CURL], 0, T_OUT),
  I: hp([CURL, CURL, CURL, STRAIGHT], 0, T_ACROSS),
  C: hp([HALF, HALF, HALF, HALF], 2, { abduct: 48, oppose: 25, mcp: 12, ip: 12 }),
  O: hp([ROUND, ROUND, ROUND, ROUND], 0, T_OPP),
  F: hp([[50, 72, 40], STRAIGHT, STRAIGHT, STRAIGHT], 9, T_OPP),
  X: hp([HOOK, CURL, CURL, CURL], 0, T_ACROSS),
  BENTB: hp([BENT, BENT, BENT, BENT], 0, T_SIDE),
  CLAW: hp([[18, 70, 50], [18, 70, 50], [18, 70, 50], [18, 70, 50]], 10, T_OUT),
  THUMB: hp([CURL, CURL, CURL, CURL], 0, { abduct: 6, oppose: -10, mcp: 0, ip: 0 }),
};

// Canonical right hand, palm facing the camera, fingers up; signer space (+X signer's right,
// +Y down, +Z away from the camera), palm length (wrist → middle MCP) = 1.
const MCP: V3[] = [
  [-0.3, -0.93, 0.02],
  [-0.06, -1.0, 0],
  [0.16, -0.94, 0.01],
  [0.35, -0.82, 0.03],
];
const BONES = [
  [0.45, 0.27, 0.22],
  [0.5, 0.31, 0.24],
  [0.46, 0.29, 0.23],
  [0.36, 0.22, 0.2],
];
const THUMB_CMC: V3 = [-0.22, -0.22, -0.02];
const THUMB_BONES = [0.42, 0.32, 0.27];
const PALM_N: V3 = [0, 0, -1]; // palm side (toward the camera in the canonical pose)

function addv(a: V3, b: V3, k = 1): V3 {
  return [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
}
function normv(a: V3): V3 {
  const n = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
}
function mixDir(a: V3, b: V3, ang: number): V3 {
  // rotate a toward b by ang (b need not be orthogonal)
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const o = normv([b[0] - a[0] * d, b[1] - a[1] * d, b[2] - a[2] * d]);
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  return normv([a[0] * c + o[0] * s, a[1] * c + o[1] * s, a[2] * c + o[2] * s]);
}

/** 21 points of a right hand in its own frame (wrist at origin). */
export function handLocal(pose: HandPose): V3[] {
  const pts: V3[] = new Array(21);
  pts[0] = [0, 0, 0];
  // thumb: metacarpal leaves the CMC away from the index, then opposes toward the palm side.
  const ab = rad(pose.thumb.abduct + 25);
  let d: V3 = normv([-Math.sin(ab), -Math.cos(ab), 0]);
  d = mixDir(d, PALM_N, rad(pose.thumb.oppose));
  pts[1] = THUMB_CMC;
  pts[2] = addv(pts[1], d, THUMB_BONES[0]);
  const toward = normv(addv(addv(MCP[3], pts[2], -1), PALM_N, 0.6));
  d = mixDir(d, toward, rad(pose.thumb.mcp));
  pts[3] = addv(pts[2], d, THUMB_BONES[1]);
  d = mixDir(d, toward, rad(pose.thumb.ip));
  pts[4] = addv(pts[3], d, THUMB_BONES[2]);
  for (let f = 0; f < 4; f++) {
    const base = MCP[f];
    const sp = rad(pose.spread[f] + [-4, 0, 4, 9][f]);
    const inPlane: V3 = [Math.sin(sp), -Math.cos(sp), 0];
    const idx = 5 + f * 4;
    pts[idx] = base;
    let theta = 0;
    let p = base;
    for (let k = 0; k < 3; k++) {
      theta += rad(pose.fingers[f][k]);
      const dir: V3 = normv([
        inPlane[0] * Math.cos(theta) + PALM_N[0] * Math.sin(theta),
        inPlane[1] * Math.cos(theta) + PALM_N[1] * Math.sin(theta),
        inPlane[2] * Math.cos(theta) + PALM_N[2] * Math.sin(theta),
      ]);
      p = addv(p, dir, BONES[f][k]);
      pts[idx + k + 1] = p;
    }
  }
  return pts;
}

export function lerpPose(a: HandPose, b: HandPose, u: number): HandPose {
  const l = (x: number, y: number) => x + (y - x) * u;
  return {
    fingers: a.fingers.map((f, i) => f.map((v, k) => l(v, b.fingers[i][k])) as [number, number, number]),
    spread: a.spread.map((v, i) => l(v, b.spread[i])) as HandPose["spread"],
    thumb: {
      abduct: l(a.thumb.abduct, b.thumb.abduct),
      oppose: l(a.thumb.oppose, b.thumb.oppose),
      mcp: l(a.thumb.mcp, b.thumb.mcp),
      ip: l(a.thumb.ip, b.thumb.ip),
    },
  };
}

function jitterPose(p: HandPose, r: () => number, deg: number): HandPose {
  const j = (v: number) => v + gauss(r) * deg;
  return {
    fingers: p.fingers.map((f) => f.map((v) => Math.max(-5, j(v))) as [number, number, number]),
    spread: p.spread.map((v) => j(v * 0.8)) as HandPose["spread"],
    thumb: { abduct: j(p.thumb.abduct), oppose: j(p.thumb.oppose), mcp: j(p.thumb.mcp), ip: j(p.thumb.ip) },
  };
}

/** Rotation: roll about Z (in the image plane), pitch about X, yaw about Y (degrees). */
export interface Orient {
  roll: number;
  pitch: number;
  yaw: number;
}
export const ORIENTS: Record<string, Orient> = {
  palmOutUp: { roll: 0, pitch: 0, yaw: 0 },
  palmInUp: { roll: 0, pitch: 0, yaw: 180 },
  palmSideUp: { roll: 0, pitch: 0, yaw: 90 },
  palmDownFwd: { roll: 0, pitch: -80, yaw: 180 },
  palmUpFwd: { roll: 0, pitch: -80, yaw: 0 },
  sideways: { roll: -90, pitch: 0, yaw: 180 },
  down: { roll: 180, pitch: 0, yaw: 180 },
};

function rotate(p: V3, o: Orient): V3 {
  const [cy, sy] = [Math.cos(rad(o.yaw)), Math.sin(rad(o.yaw))];
  const [cp, sp] = [Math.cos(rad(o.pitch)), Math.sin(rad(o.pitch))];
  const [cr, sr] = [Math.cos(rad(o.roll)), Math.sin(rad(o.roll))];
  let [x, y, z] = p;
  [x, z] = [x * cy + z * sy, -x * sy + z * cy];
  [y, z] = [y * cp - z * sp, y * sp + z * cp];
  [x, y] = [x * cr - y * sr, x * sr + y * cr];
  return [x, y, z];
}

// ---------------------------------------------------------------- body and signs

/** Where the palm centre goes, body units (shoulder width = 1, origin between the shoulders). */
export const LOCATIONS: Record<string, V3> = {
  forehead: [0.02, -1.18, -0.18],
  eye: [0.12, -0.98, -0.2],
  nose: [0.0, -0.86, -0.26],
  mouth: [0.0, -0.72, -0.24],
  chin: [0.0, -0.58, -0.22],
  cheek: [0.22, -0.82, -0.16],
  ear: [0.34, -0.9, -0.05],
  neck: [0.0, -0.32, -0.15],
  shoulder: [0.42, -0.02, -0.12],
  chest: [0.05, 0.38, -0.2],
  heart: [-0.18, 0.4, -0.2],
  stomach: [0.05, 0.95, -0.25],
  neutral: [0.28, 0.6, -0.6],
  side: [0.62, 0.55, -0.45],
  high: [0.3, -0.4, -0.6],
};

export type Movement = "hold" | "tap" | "down" | "up" | "out" | "in" | "arc" | "circle" | "twist" | "shake" | "wiggle";
export const MOVEMENTS: Movement[] = ["hold", "tap", "down", "up", "out", "in", "arc", "circle", "twist", "shake", "wiggle"];

export interface SignSpec {
  shape: string;
  endShape: string | null;
  orient: string;
  loc: string;
  move: Movement;
  hands: "one" | "sym" | "base";
}

export function randomSpec(r: () => number): SignSpec {
  const shapes = Object.keys(SHAPES);
  const hands = r() < 0.6 ? "one" : r() < 0.5 ? "sym" : "base";
  return {
    shape: pick(r, shapes),
    endShape: r() < 0.25 ? pick(r, shapes) : null,
    orient: pick(r, Object.keys(ORIENTS)),
    loc: hands === "base" ? pick(r, ["neutral", "chest", "stomach"]) : pick(r, Object.keys(LOCATIONS)),
    move: pick(r, MOVEMENTS),
    hands,
  };
}

/** A vocabulary where ~35% of signs differ from an earlier one in a single attribute. */
export function vocabulary(n: number, seed = 7): SignSpec[] {
  const r = rng(seed);
  const out: SignSpec[] = [];
  const key = (s: SignSpec) => JSON.stringify(s);
  const seen = new Set<string>();
  while (out.length < n) {
    let s: SignSpec;
    if (out.length > 3 && r() < 0.35) {
      const base = { ...pick(r, out) };
      const attr = pick(r, ["shape", "loc", "move", "orient"] as const);
      if (attr === "shape") base.shape = pick(r, Object.keys(SHAPES));
      if (attr === "loc") base.loc = pick(r, Object.keys(LOCATIONS));
      if (attr === "move") base.move = pick(r, MOVEMENTS);
      if (attr === "orient") base.orient = pick(r, Object.keys(ORIENTS));
      s = base;
    } else s = randomSpec(r);
    if (!seen.has(key(s))) {
      seen.add(key(s));
      out.push(s);
    }
  }
  return out;
}

export interface Signer {
  w: number;
  h: number;
  /** Shoulder midpoint, normalised in the raw (unmirrored) frame. */
  cx: number;
  cy: number;
  /** Shoulder width in pixels. */
  unitPx: number;
  palm: number;
  amplitude: number;
  speed: number;
  fps: number;
  noise: number;
  dropout: number;
  dominant: "L" | "R";
  roll: number;
  locJitter: number;
  orientJitter: number;
  shapeJitter: number;
  /** Probability per frame that the pose landmarks are missing. */
  poseDropout: number;
  /** Personal style, the same in every sign of this signer: where they sign (offset in
   *  shoulder widths), how lax their fingers are (degrees added to every bend) and their
   *  tempo profile (u → u^gamma: fast start or slow start). */
  styleLoc: V3;
  styleCurl: number;
  gamma: number;
}

export function randomSigner(r: () => number, opts: { leftShare?: number; hard?: boolean } = {}): Signer {
  const hard = opts.hard ?? false;
  return {
    w: 640,
    h: 480,
    cx: 0.5 + (r() - 0.5) * 0.16,
    cy: 0.68 + (r() - 0.5) * 0.1,
    unitPx: 170 + r() * 90,
    palm: 0.24 + r() * 0.06,
    amplitude: 0.8 + r() * 0.4,
    speed: 0.75 + r() * 0.6,
    fps: r() < 0.5 ? 30 : 24,
    noise: 0.0025 + r() * (hard ? 0.004 : 0.0025),
    dropout: r() * (hard ? 0.1 : 0.05),
    dominant: r() < (opts.leftShare ?? 0.15) ? "L" : "R",
    roll: (r() - 0.5) * (hard ? 14 : 8),
    locJitter: hard ? 0.1 : 0.06,
    orientJitter: hard ? 14 : 9,
    shapeJitter: hard ? 9 : 6,
    poseDropout: hard ? 0.1 : 0.02,
    styleLoc: [(r() - 0.5) * (hard ? 0.16 : 0.08), (r() - 0.5) * (hard ? 0.16 : 0.08), (r() - 0.5) * 0.1],
    styleCurl: (r() - 0.5) * (hard ? 16 : 8),
    gamma: 0.75 + r() * (hard ? 0.6 : 0.4),
  };
}

function laxPose(p: HandPose, deg: number): HandPose {
  if (!deg) return p;
  return { ...p, fingers: p.fingers.map((f) => f.map((v) => (v > 20 ? v + deg : Math.max(0, v + deg * 0.4))) as [number, number, number]) };
}

interface HandState {
  pose: HandPose;
  orient: Orient;
  loc: V3;
}

function movementOffset(move: Movement, u: number, amp: number): { d: V3; twist: number; wiggle: number } {
  const s = Math.sin;
  switch (move) {
    case "tap":
      return { d: [0, 0, -Math.abs(s(u * 2 * Math.PI)) * 0.12 * amp], twist: 0, wiggle: 0 };
    case "down":
      return { d: [0, (u - 0.5) * 0.5 * amp, 0], twist: 0, wiggle: 0 };
    case "up":
      return { d: [0, (0.5 - u) * 0.5 * amp, 0], twist: 0, wiggle: 0 };
    case "out":
      return { d: [u * 0.35 * amp, u * 0.05, -u * 0.3 * amp], twist: 0, wiggle: 0 };
    case "in":
      return { d: [(1 - u) * 0.3 * amp, 0, -(1 - u) * 0.35 * amp], twist: 0, wiggle: 0 };
    case "arc":
      return { d: [Math.cos(Math.PI * (1 - u)) * 0.22 * amp, -s(Math.PI * u) * 0.18 * amp, 0], twist: 0, wiggle: 0 };
    case "circle":
      return { d: [Math.cos(2 * Math.PI * u) * 0.15 * amp, s(2 * Math.PI * u) * 0.15 * amp, 0], twist: 0, wiggle: 0 };
    case "twist":
      return { d: [0, 0, 0], twist: 80 * u, wiggle: 0 };
    case "shake":
      return { d: [s(4 * Math.PI * u) * 0.12 * amp, 0, 0], twist: 0, wiggle: 0 };
    case "wiggle":
      return { d: [0, 0, 0], twist: 0, wiggle: s(6 * Math.PI * u) };
    default:
      return { d: [0.01 * s(3 * u), 0, 0], twist: 0, wiggle: 0 };
  }
}

/** Place a hand in signer space (body units) and project it to raw normalised landmarks. */
function renderHand(st: HandState, sg: Signer, mirrorHand: boolean, r: () => number, roll: number): { lm: number[][]; wrist: V3 } {
  const local = handLocal(st.pose);
  // palm centre in the local frame, used as the placement anchor
  const anchorIdx = [0, 5, 9, 13, 17];
  const anchor: V3 = [0, 0, 0];
  for (const i of anchorIdx) for (let k = 0; k < 3; k++) anchor[k] += local[i][k] / 5;
  const scaleHand = sg.palm; // palm length in body units
  const pts: V3[] = local.map((p) => {
    let q: V3 = [p[0] - anchor[0], p[1] - anchor[1], p[2] - anchor[2]];
    if (mirrorHand) q = [-q[0], q[1], q[2]];
    q = rotate(q, mirrorHand ? { roll: -st.orient.roll, pitch: st.orient.pitch, yaw: -st.orient.yaw } : st.orient);
    return [st.loc[0] + q[0] * scaleHand, st.loc[1] + q[1] * scaleHand, st.loc[2] + q[2] * scaleHand];
  });
  const lm = pts.map((p) => project(p, sg, roll, r, true));
  const z0 = lm[0][2];
  for (const p of lm) p[2] -= z0;
  return { lm, wrist: pts[0] };
}

/** Signer space (body units) → raw normalised image coordinates (unmirrored frame). */
function project(p: V3, sg: Signer, roll: number, r: () => number, noisy: boolean): number[] {
  const c = Math.cos(rad(roll));
  const s = Math.sin(rad(roll));
  const x = p[0] * c - p[1] * s;
  const y = p[0] * s + p[1] * c;
  const mx = (1 - sg.cx) * sg.w + x * sg.unitPx; // mirrored pixel x
  const my = sg.cy * sg.h + y * sg.unitPx;
  const n = noisy ? sg.noise : sg.noise * 0.6;
  return [1 - mx / sg.w + gauss(r) * n, my / sg.h + gauss(r) * n, (p[2] * sg.unitPx) / sg.w + gauss(r) * n];
}

/** Render one performance of a sign by one signer. `meta.preMs` receives the length of the
 *  approach (hand rising into place) at the start. */
export function performSign(spec: SignSpec, sg: Signer, seed: number, meta?: { preMs: number }): FrameObs[] {
  const r = rng(seed);
  const dur = (0.9 + r() * 0.3) / sg.speed; // seconds of the sign itself
  const pre = 0.12 + r() * 0.1;
  const post = 0.12 + r() * 0.1;
  const total = pre + dur + post;
  if (meta) meta.preMs = pre * 1000;
  const n = Math.max(6, Math.round(total * sg.fps));
  const shapeA = laxPose(jitterPose(SHAPES[spec.shape], r, sg.shapeJitter), sg.styleCurl ?? 0);
  const shapeB = spec.endShape ? laxPose(jitterPose(SHAPES[spec.endShape], r, sg.shapeJitter), sg.styleCurl ?? 0) : shapeA;
  const o = ORIENTS[spec.orient];
  const oj = sg.orientJitter;
  const orient: Orient = { roll: o.roll + gauss(r) * oj, pitch: o.pitch + gauss(r) * oj, yaw: o.yaw + gauss(r) * oj };
  const L = LOCATIONS[spec.loc];
  const st = sg.styleLoc ?? [0, 0, 0];
  const loc: V3 = [L[0] + st[0] + gauss(r) * sg.locJitter, L[1] + st[1] + gauss(r) * sg.locJitter, L[2] + st[2] + gauss(r) * 0.05];
  const rest: V3 = [0.45, 1.9, -0.2]; // hand coming up from below the frame
  const roll = sg.roll;
  const frames: FrameObs[] = [];
  for (let i = 0; i < n; i++) {
    const t = i / sg.fps;
    let u = (t - pre) / dur; // 0..1 during the sign
    const approach = u < 0 ? Math.max(0, 1 + u * 4) : 1; // last part of the approach is visible
    u = Math.max(0, Math.min(1, u)) ** (sg.gamma ?? 1);
    const mv = movementOffset(spec.move, u, sg.amplitude);
    let pose = lerpPose(shapeA, shapeB, Math.min(1, Math.max(0, (u - 0.25) / 0.5)));
    if (mv.wiggle) {
      pose = { ...pose, fingers: pose.fingers.map((f, k) => [f[0] + mv.wiggle * 18 * (k % 2 ? 1 : -1), f[1] + mv.wiggle * 10, f[2]] as [number, number, number]) };
    }
    const domLoc: V3 = [
      rest[0] + (loc[0] + mv.d[0] - rest[0]) * approach,
      rest[1] + (loc[1] + mv.d[1] - rest[1]) * approach,
      rest[2] + (loc[2] + mv.d[2] - rest[2]) * approach,
    ];
    const domSt: HandState = { pose, orient: { ...orient, roll: orient.roll + mv.twist }, loc: domLoc };
    const states: { st: HandState; dom: boolean }[] = [{ st: domSt, dom: true }];
    if (spec.hands === "sym") {
      states.push({ st: { pose, orient: { ...orient, roll: orient.roll + mv.twist }, loc: [-domLoc[0] + 0.02, domLoc[1], domLoc[2]] }, dom: false });
    } else if (spec.hands === "base") {
      const baseLoc: V3 = [-0.05 + (loc[0] - 0.28) * 0.3, loc[1] + 0.16, loc[2] + 0.02];
      const ba = approach;
      states.push({
        st: {
          pose: SHAPES.B,
          orient: ORIENTS.palmUpFwd,
          loc: [-rest[0] + (baseLoc[0] + rest[0]) * ba, rest[1] + (baseLoc[1] - rest[1]) * ba, baseLoc[2]],
        },
        dom: false,
      });
    }
    const hands: HandObs[] = [];
    const wrists: Record<"L" | "R", V3 | null> = { L: null, R: null };
    for (const { st, dom } of states) {
      // a hand still below the frame is not detected
      if (st.loc[1] > 1.55) continue;
      if (r() < sg.dropout) continue;
      // Left-handed signer: the whole performance is mirrored and the dominant hand is the left.
      const lefty = sg.dominant === "L";
      const place: HandState = lefty ? { ...st, loc: [-st.loc[0], st.loc[1], st.loc[2]] } : st;
      const isRightHand = dom !== lefty;
      const { lm, wrist } = renderHand(place, sg, !isRightHand, r, roll);
      const side = isRightHand ? "R" : "L";
      wrists[side] = wrist;
      hands.push({ side, score: 0.9 + r() * 0.09, lm });
    }
    const poseOk = r() >= sg.poseDropout;
    const pose_ = poseOk ? bodyPose(sg, wrists, roll, r) : null;
    frames.push({ t: Math.round(t * 1000), w: sg.w, h: sg.h, hands, pose: pose_ });
  }
  return frames;
}

function bodyPose(sg: Signer, wrists: Record<"L" | "R", V3 | null>, roll: number, r: () => number): number[][] {
  const pts: V3[] = [
    [0, -0.86, -0.3], // nose
    [-0.11, -0.97, -0.26], // left eye (signer's left = -X)
    [0.11, -0.97, -0.26],
    [-0.08, -0.7, -0.26], // mouth left
    [0.08, -0.7, -0.26],
    [-0.5, 0, 0], // left shoulder
    [0.5, 0, 0],
    [-0.62, 0.7, -0.1], // elbows (rough)
    [0.62, 0.7, -0.1],
    wrists.L ?? [-0.5, 1.7, 0],
    wrists.R ?? [0.5, 1.7, 0],
    [-0.36, 1.55, 0],
    [0.36, 1.55, 0],
  ];
  return pts.map((p) => {
    const q = project(p, sg, roll, r, false);
    return [q[0], q[1]];
  });
}

function lerpFrame(a: FrameObs, b: FrameObs, u: number, t: number): FrameObs {
  const hands: HandObs[] = [];
  for (const ha of a.hands) {
    const hb = b.hands.find((h) => h.side === ha.side);
    if (!hb) continue;
    hands.push({ side: ha.side, score: ha.score, lm: ha.lm.map((p, i) => p.map((v, k) => v + (hb.lm[i][k] - v) * u)) });
  }
  const pose = a.pose && b.pose ? a.pose.map((p, i) => p.map((v, k) => v + (b.pose![i][k] - v) * u)) : (a.pose ?? b.pose);
  return { t, w: a.w, h: a.h, hands, pose };
}

/** A continuous utterance: signs one after another. gapMs > 0: hands drop between signs for
 *  that long (signing with pauses). gapMs = 0 and `direct`: truly fluent — after the first
 *  sign the hand moves straight from the end of one sign to the start of the next (no
 *  approach from below), through ~150 ms of transition frames. */
export function performSentence(specs: SignSpec[], sg: Signer, seed: number, gapMs = 120, direct = false): { frames: FrameObs[]; bounds: [number, number][] } {
  const out: FrameObs[] = [];
  const bounds: [number, number][] = [];
  let t0 = 0;
  specs.forEach((spec, i) => {
    const meta = { preMs: 0 };
    let part = performSign(spec, sg, seed + i * 101, meta);
    if (direct && i > 0 && out.length) {
      part = part.filter((f) => f.t >= meta.preMs);
      const shift = part[0]?.t ?? 0;
      part = part.map((f) => ({ ...f, t: f.t - shift }));
      const last = out[out.length - 1];
      const nT = Math.max(2, Math.round(0.15 * sg.fps));
      const step = 1000 / sg.fps;
      for (let k = 1; k <= nT; k++) out.push(lerpFrame(last, part[0], k / (nT + 1), last.t + k * step));
      t0 = out[out.length - 1].t + step;
    }
    const start = t0;
    for (const f of part) out.push({ ...f, t: f.t + t0 });
    const end = t0 + part[part.length - 1].t;
    bounds.push([start, end]);
    // hands lowered briefly between signs (empty frames)
    const gapFrames = Math.round((gapMs / 1000) * sg.fps);
    for (let g = 1; g <= gapFrames; g++) out.push({ t: end + (g * 1000) / sg.fps, w: sg.w, h: sg.h, hands: [], pose: out[out.length - 1]?.pose ?? null });
    t0 = end + ((gapFrames + 1) * 1000) / sg.fps;
  });
  return { frames: out, bounds };
}

/** One frame of a static handshape (fingerspelling) for the handshape tests. */
export function staticHand(pose: HandPose, orient: Orient, sg: Signer, seed: number): FrameObs {
  const r = rng(seed);
  const st: HandState = { pose: jitterPose(pose, r, sg.shapeJitter), orient: { roll: orient.roll + gauss(r) * sg.orientJitter * 0.6, pitch: orient.pitch + gauss(r) * sg.orientJitter * 0.6, yaw: orient.yaw + gauss(r) * sg.orientJitter * 0.6 }, loc: [0.3, 0.1, -0.5] };
  const lefty = sg.dominant === "L";
  const place: HandState = lefty ? { ...st, loc: [-st.loc[0], st.loc[1], st.loc[2]] } : st;
  const { lm, wrist } = renderHand(place, sg, lefty, r, sg.roll);
  const side = lefty ? "L" : "R";
  return { t: 0, w: sg.w, h: sg.h, hands: [{ side, score: 0.95, lm }], pose: bodyPose(sg, { L: lefty ? wrist : null, R: lefty ? null : wrist }, sg.roll, r) };
}
