// Small 3-D vector helpers and hand geometry (MediaPipe hand topology).
//
//   0 wrist · thumb 1 CMC 2 MCP 3 IP 4 tip · index 5 MCP 6 PIP 7 DIP 8 tip
//   middle 9-12 · ring 13-16 · pinky 17-20

export type V3 = [number, number, number];

export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scale = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const norm = (a: V3): number => Math.hypot(a[0], a[1], a[2]);
export const dist = (a: V3, b: V3): number => norm(sub(a, b));
export function unit(a: V3): V3 {
  const n = norm(a);
  return n > 1e-9 ? [a[0] / n, a[1] / n, a[2] / n] : [0, 0, 0];
}
/** Angle between two vectors, 0..π (0 when either is degenerate). */
export function angle(a: V3, b: V3): number {
  const na = norm(a);
  const nb = norm(b);
  if (na < 1e-9 || nb < 1e-9) return 0;
  return Math.acos(Math.max(-1, Math.min(1, dot(a, b) / (na * nb))));
}
export function mean(points: V3[]): V3 {
  const out: V3 = [0, 0, 0];
  for (const p of points) {
    out[0] += p[0];
    out[1] += p[1];
    out[2] += p[2];
  }
  const k = points.length ? 1 / points.length : 0;
  return scale(out, k);
}

export const FINGERS = [
  [5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [17, 18, 19, 20],
] as const;
export const THUMB = [1, 2, 3, 4] as const;
export const TIPS = [4, 8, 12, 16, 20] as const;
/** Bones drawn for the skeleton overlay / replay. */
export const HAND_BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

/** Wrist → middle-finger MCP: the hand's size unit (stable under finger movement). */
export function palmSize(p: V3[]): number {
  return Math.max(1e-6, dist(p[0], p[9]));
}

/** Palm centre: mean of wrist and the four MCP joints. */
export function palmCenter(p: V3[]): V3 {
  return mean([p[0], p[5], p[9], p[13], p[17]]);
}

/** Flexion (bend) of each joint of one finger chain, 0 = straight, 1 = folded back (π). */
export function chainFlex(p: V3[], base: V3, chain: readonly number[]): number[] {
  const pts = [base, ...chain.map((i) => p[i])];
  const out: number[] = [];
  for (let k = 1; k < pts.length - 1; k++) {
    out.push(angle(sub(pts[k], pts[k - 1]), sub(pts[k + 1], pts[k])) / Math.PI);
  }
  return out;
}

/** 0 = straight finger, ~1 = fully curled into a fist. Mostly from how close the fingertip
 *  comes back toward the wrist (end-to-end distances barely move with landmark jitter), plus
 *  a share of the summed joint bends. */
export function fingerCurl(p: V3[], f: number): number {
  const chain = FINGERS[f];
  const flex = chainFlex(p, p[0], chain);
  const byAngle = Math.min(1, (flex[0] + flex[1] + flex[2]) / 1.45);
  const reach = dist(p[chain[3]], p[0]);
  const length = dist(p[chain[0]], p[0]) + dist(p[chain[1]], p[chain[0]]) + dist(p[chain[2]], p[chain[1]]) + dist(p[chain[3]], p[chain[2]]);
  const byReach = Math.max(0, Math.min(1, (0.97 - reach / Math.max(1e-6, length)) / 0.5));
  return 0.35 * byAngle + 0.65 * byReach;
}

/** Thumb tip in palm coordinates: lateral position across the knuckle line (0 = index
 *  knuckle, 1 = little-finger knuckle, < 0 = out on the thumb side), height along the hand
 *  (palm lengths from the wrist) and distance in front of the palm plane (palm lengths). */
export function thumbInPalm(p: V3[]): { lateral: number; height: number; front: number } {
  const across = sub(p[17], p[5]);
  const width = Math.max(1e-6, norm(across));
  const a = scale(across, 1 / width);
  const palm = palmSize(p);
  const up = unit(sub(p[9], p[0]));
  const n = unit(cross(sub(p[5], p[0]), sub(p[17], p[0])));
  const t = sub(p[4], p[5]);
  return { lateral: dot(t, a) / width, height: dot(sub(p[4], p[0]), up) / palm, front: Math.abs(dot(sub(p[4], palmCenter(p)), n)) / palm };
}
