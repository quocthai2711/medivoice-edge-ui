// Static handshapes: fingerspelling letters and finger counting (0–10 with two hands).
//
// Two sources, fused:
//  * built-in rules for the one-handed manual alphabet in its ASL-derived form (Vietnamese
//    Sign Language's letters are based on it); they work with no examples but are a seed —
//    letters a signer teaches on this machine take precedence;
//  * k-nearest taught examples (kind "letter") on rotation-free shape + orientation features.
// Counting needs no examples: extended fingers are counted per hand.

import { type V3, FINGERS, THUMB, angle, chainFlex, cross, dist, dot, fingerCurl, palmSize, sub, thumbInPalm, unit } from "./geometry.ts";
import { type Dominant, assignRoles, handPoints, orientFeatures, shapeFeatures } from "./features.ts";
import type { FrameObs, SignTemplate } from "./types.ts";

export interface ShapeInfo {
  curl: [number, number, number, number];
  /** Bend at the middle/end joints minus the knuckle (hooked fingers, "X", "E"). */
  hook: [number, number, number, number];
  /** 0 = thumb beside or across the palm, 1 = stretched out on the thumb side (L, Y, 5). */
  thumbOut: number;
  /** Thumb tip across the knuckle line: < 0 thumb side, 0 index knuckle, 1 little finger. */
  thumbLat: number;
  /** Fingertip gap of index and middle over their knuckle gap (≈1 together, ≥1.7 spread). */
  tipGap: number;
  thumbBend: number;
  /** Thumb tip to fingertips / PIP joints, in palm lengths. */
  tIdx: number;
  tMid: number;
  tIdxPip: number;
  tMidPip: number;
  tRingPip: number;
  /** Index–middle spread, degrees. */
  spreadIM: number;
  /** Index and middle fingertips crossed. */
  crossed: boolean;
  /** Hand pointing direction (wrist → middle knuckle), image plane: up / down / side. */
  dirX: number;
  dirY: number;
  /** Index finger direction. */
  idxX: number;
  idxY: number;
}

export function shapeInfo(p: V3[]): ShapeInfo {
  const palm = palmSize(p);
  const curl = [0, 1, 2, 3].map((f) => fingerCurl(p, f)) as ShapeInfo["curl"];
  const hook = FINGERS.map((chain) => {
    const fl = chainFlex(p, p[0], chain);
    return Math.max(0, (fl[1] + fl[2]) / 0.9 - fl[0] / 0.5);
  }) as ShapeInfo["hook"];
  const thumbFlex = chainFlex(p, p[0], THUMB);
  const lateral = unit(sub(p[17], p[5]));
  const crossed = dot(sub(p[8], p[12]), lateral) > 0.04 * palm && curl[0] < 0.4 && curl[1] < 0.4;
  const d = unit(sub(p[9], p[0]));
  const di = unit(sub(p[8], p[5]));
  const tp = thumbInPalm(p);
  return {
    curl,
    hook,
    thumbOut: Math.max(0, Math.min(1, (-tp.lateral - 0.15) / 0.6)),
    thumbLat: tp.lateral,
    tipGap: dist(p[8], p[12]) / Math.max(1e-6, dist(p[5], p[9])),
    thumbBend: (thumbFlex[1] + thumbFlex[2]) / 0.8,
    tIdx: dist(p[4], p[8]) / palm,
    tMid: dist(p[4], p[12]) / palm,
    tIdxPip: dist(p[4], p[6]) / palm,
    tMidPip: dist(p[4], p[10]) / palm,
    tRingPip: dist(p[4], p[14]) / palm,
    spreadIM: (angle(sub(p[8], p[5]), sub(p[12], p[9])) * 180) / Math.PI,
    crossed,
    dirX: d[0],
    dirY: d[1],
    idxX: di[0],
    idxY: di[1],
  };
}

// ----------------------------------------------------------------- rules

type Range = [number, number];
interface Rule {
  /** curl of index, middle, ring, pinky: [min, max] (null = any). */
  curl?: (Range | null)[];
  thumbOut?: Range;
  thumbLat?: Range;
  tIdx?: Range;
  tMid?: Range;
  tIdxPip?: Range;
  tMidPip?: Range;
  tRingPip?: Range;
  tipGap?: Range;
  hookIdx?: Range;
  /** Middle finger hooked too (E: every finger hooked over the thumb). */
  hookMid?: Range;
  crossed?: boolean;
  dir?: "up" | "down" | "side";
  idxDir?: "up" | "down" | "side";
}

const EXT: Range = [0, 0.3];
const FOLD: Range = [0.55, 1];
const MID: Range = [0.22, 0.72];
const TOGETHER: Range = [0, 1.45];
const APART: Range = [1.7, 6];

/** ASL-derived one-handed alphabet, static letters (J and Z move, so they are taught). */
export const ASL_RULES: Record<string, Rule> = {
  A: { curl: [FOLD, FOLD, FOLD, FOLD], thumbLat: [-0.6, 0.05], thumbOut: [0, 0.5] },
  B: { curl: [EXT, EXT, EXT, EXT], thumbLat: [0.1, 1.2], tipGap: TOGETHER, dir: "up" },
  C: { curl: [MID, MID, MID, MID], thumbOut: [0.2, 1], tIdx: [0.45, 1.4] },
  D: { curl: [EXT, FOLD, FOLD, FOLD], tMid: [0, 0.45], dir: "up" },
  E: { curl: [[0.5, 1], [0.5, 1], [0.5, 1], [0.5, 1]], thumbLat: [0.1, 1.2], tMidPip: [0, 0.55], hookIdx: [0.4, 3], hookMid: [0.4, 3] },
  F: { curl: [[0.3, 0.85], EXT, EXT, EXT], tIdx: [0, 0.35] },
  G: { curl: [EXT, FOLD, FOLD, FOLD], thumbOut: [0.3, 1], idxDir: "side" },
  H: { curl: [EXT, EXT, FOLD, FOLD], tipGap: TOGETHER, idxDir: "side" },
  I: { curl: [FOLD, FOLD, FOLD, EXT], thumbLat: [0, 1.2] },
  K: { curl: [EXT, EXT, FOLD, FOLD], tipGap: APART, tMidPip: [0, 0.45], dir: "up" },
  L: { curl: [EXT, FOLD, FOLD, FOLD], thumbOut: [0.6, 1], idxDir: "up" },
  M: { curl: [FOLD, FOLD, FOLD, FOLD], thumbLat: [0.55, 1.3], tRingPip: [0, 0.45] },
  N: { curl: [FOLD, FOLD, FOLD, FOLD], thumbLat: [0.3, 0.7], tMidPip: [0, 0.4], tRingPip: [0.3, 2] },
  O: { curl: [MID, MID, MID, MID], tIdx: [0, 0.35] },
  P: { curl: [EXT, [0, 0.45], FOLD, FOLD], tipGap: APART, dir: "down" },
  Q: { curl: [EXT, FOLD, FOLD, FOLD], thumbOut: [0.3, 1], idxDir: "down" },
  R: { curl: [EXT, EXT, FOLD, FOLD], crossed: true, dir: "up" },
  S: { curl: [FOLD, FOLD, FOLD, FOLD], thumbLat: [0.15, 0.75], tMidPip: [0, 0.6] },
  T: { curl: [FOLD, FOLD, FOLD, FOLD], thumbLat: [-0.15, 0.3], tIdxPip: [0, 0.35] },
  U: { curl: [EXT, EXT, FOLD, FOLD], tipGap: TOGETHER, crossed: false, dir: "up" },
  V: { curl: [EXT, EXT, FOLD, FOLD], tipGap: APART, crossed: false, dir: "up", tMidPip: [0.4, 3] },
  W: { curl: [EXT, EXT, EXT, FOLD], dir: "up" },
  X: { curl: [[0.3, 0.9], FOLD, FOLD, FOLD], hookIdx: [0.5, 4], hookMid: [0, 0.35], tIdx: [0.45, 3] },
  Y: { curl: [FOLD, FOLD, FOLD, EXT], thumbOut: [0.55, 1] },
};

function rangePenalty(v: number, r: Range, soft: number): number {
  if (v < r[0]) return ((r[0] - v) / soft) ** 2;
  if (v > r[1]) return ((v - r[1]) / soft) ** 2;
  return 0;
}

function dirOf(x: number, y: number): "up" | "down" | "side" {
  if (y < -0.55) return "up";
  if (y > 0.55) return "down";
  return Math.abs(x) >= 0.45 ? "side" : y < 0 ? "up" : "down";
}

/** Lower is better; 0 = every rule satisfied. */
export function ruleCost(s: ShapeInfo, rule: Rule): number {
  let c = 0;
  if (rule.curl) rule.curl.forEach((r, f) => r && (c += rangePenalty(s.curl[f], r, 0.12)));
  if (rule.thumbOut) c += rangePenalty(s.thumbOut, rule.thumbOut, 0.15);
  if (rule.thumbLat) c += rangePenalty(s.thumbLat, rule.thumbLat, 0.15);
  if (rule.tipGap) c += rangePenalty(s.tipGap, rule.tipGap, 0.2);
  if (rule.tIdx) c += rangePenalty(s.tIdx, rule.tIdx, 0.12);
  if (rule.tMid) c += rangePenalty(s.tMid, rule.tMid, 0.12);
  if (rule.tIdxPip) c += rangePenalty(s.tIdxPip, rule.tIdxPip, 0.12);
  if (rule.tMidPip) c += rangePenalty(s.tMidPip, rule.tMidPip, 0.12);
  if (rule.tRingPip) c += rangePenalty(s.tRingPip, rule.tRingPip, 0.12);
  if (rule.hookIdx) c += rangePenalty(s.hook[0], rule.hookIdx, 0.25);
  if (rule.hookMid) c += rangePenalty(s.hook[1], rule.hookMid, 0.25);
  if (rule.crossed !== undefined && rule.crossed !== s.crossed) c += 2;
  if (rule.dir && dirOf(s.dirX, s.dirY) !== rule.dir) c += 2.5;
  if (rule.idxDir && dirOf(s.idxX, s.idxY) !== rule.idxDir) c += 2.5;
  return c;
}

// ----------------------------------------------------------------- counting

/** Extended fingers of one hand (thumb included), 0–5. */
export function countHand(p: V3[]): { n: number; fingers: boolean[] } {
  const s = shapeInfo(p);
  const fingers = s.curl.map((c) => c < 0.36);
  // The thumb counts when it stands out on the thumb side and is not folded.
  const thumb = s.thumbOut > 0.5 && s.thumbBend < 0.7;
  const all = [thumb, ...fingers];
  return { n: all.filter(Boolean).length, fingers: all };
}

export function countFrame(frame: FrameObs, dominant: Dominant): { total: number; perHand: number[] } | null {
  const { dom, non } = assignRoles(frame, dominant);
  const hands = [dom, non].filter((h): h is NonNullable<typeof h> => !!h);
  if (!hands.length) return null;
  const perHand = hands.map((h) => countHand(handPoints(h, frame, dominant)).n);
  return { total: perHand.reduce((a, b) => a + b, 0), perHand };
}

// ----------------------------------------------------------------- classifier

export interface LetterCandidate {
  letter: string;
  p: number;
  /** "rule" = built-in seed, "taught" = examples taught on this machine. */
  from: "rule" | "taught";
}

interface Sample {
  letter: string;
  vec: Float32Array;
}

/** Shape (rotation-free) + orientation (weighted lower) of one hand. */
export function letterVector(p: V3[]): Float32Array {
  const v = [...shapeFeatures(p), ...orientFeatures(p).map((x) => x * 0.35)];
  return Float32Array.from(v);
}

export class LetterClassifier {
  rules: Record<string, Rule>;
  private samples: Sample[] = [];
  private taught = new Set<string>();

  constructor(rules: Record<string, Rule> | null = ASL_RULES) {
    this.rules = rules ?? {};
  }

  get taughtLetters(): string[] {
    return [...this.taught].sort();
  }

  /** Taught letters: every frame of a short hold is one sample. */
  setTemplates(templates: SignTemplate[]): void {
    this.samples = [];
    this.taught.clear();
    for (const t of templates) {
      if (t.kind !== "letter") continue;
      const frames = t.frames;
      // middle 60% of the hold: the shape is settled there
      const a = Math.floor(frames.length * 0.2);
      const b = Math.max(a + 1, Math.ceil(frames.length * 0.8));
      for (const f of frames.slice(a, b)) {
        const { dom, non } = assignRoles(f, t.dominant);
        const h = dom ?? non;
        if (!h) continue;
        this.samples.push({ letter: t.concept, vec: letterVector(handPoints(h, f, t.dominant)) });
      }
      this.taught.add(t.concept);
    }
  }

  classifyPoints(p: V3[]): LetterCandidate[] {
    const info = shapeInfo(p);
    const scores = new Map<string, { s: number; from: "rule" | "taught" }>();
    // Rules (seed).
    for (const [letter, rule] of Object.entries(this.rules)) {
      if (this.taught.has(letter)) continue;
      scores.set(letter, { s: ruleCost(info, rule), from: "rule" });
    }
    // Taught examples: mean of the 3 nearest samples per letter, scaled to rule-cost units.
    if (this.samples.length) {
      const q = letterVector(p);
      const per = new Map<string, number[]>();
      for (const s of this.samples) {
        let d = 0;
        for (let k = 0; k < q.length; k++) {
          const x = (q[k] - s.vec[k]) / 0.1;
          d += x * x;
        }
        d = Math.sqrt(d / q.length);
        const l = per.get(s.letter);
        if (l) l.push(d);
        else per.set(s.letter, [d]);
      }
      let closest = Infinity;
      for (const [letter, list] of per) {
        list.sort((a, b) => a - b);
        const k = Math.min(3, list.length);
        const m = list.slice(0, k).reduce((a, b) => a + b, 0) / k;
        closest = Math.min(closest, m);
        scores.set(letter, { s: Math.max(0, m - 0.6) ** 2 * 1.5, from: "taught" });
      }
      // A close taught example outranks the built-in seed rules (the signer's own form wins).
      if (closest < 1.1) {
        for (const v of scores.values()) if (v.from === "rule") v.s += 1.2 * (1.1 - closest);
      }
    }
    const ranked = [...scores].map(([letter, v]) => ({ letter, ...v })).sort((a, b) => a.s - b.s);
    const ws = ranked.map((r) => Math.exp(-r.s / 0.8));
    const z = ws.reduce((a, b) => a + b, 0) || 1;
    // An absolute floor: a shape far from every letter leaves probability with "none".
    const none = Math.exp(-2.2 / 0.8);
    return ranked.slice(0, 5).map((r, i) => ({ letter: r.letter, p: ws[i] / (z + none), from: r.from }));
  }

  classifyFrame(frame: FrameObs, dominant: Dominant): LetterCandidate[] {
    const { dom, non } = assignRoles(frame, dominant);
    const h = dom ?? non;
    if (!h) return [];
    return this.classifyPoints(handPoints(h, frame, dominant));
  }
}

// ----------------------------------------------------------------- commit a held shape

export interface HoldOptions {
  /** The same answer must hold this long. */
  holdMs: number;
  /** Minimum smoothed probability of the held answer. */
  minP: number;
  /** Palm speed (palm lengths / s) above which the hand is "moving". */
  maxSpeed: number;
}

export const DEFAULT_HOLD: HoldOptions = { holdMs: 550, minP: 0.45, maxSpeed: 2.2 };

/** Turns a stream of per-frame answers into committed letters / numbers. After a commit the
 *  same answer is committed again only after the hand moves, changes shape or leaves (so a
 *  double letter is "show, small bounce, show"). */
export class HoldCommitter {
  opts: HoldOptions;
  private label = "";
  private since = 0;
  private ema = new Map<string, number>();
  private last = "";
  private armed = true;
  private lastPalm: V3 | null = null;
  private lastT = 0;

  constructor(opts: Partial<HoldOptions> = {}) {
    this.opts = { ...DEFAULT_HOLD, ...opts };
  }

  reset(): void {
    this.label = "";
    this.since = 0;
    this.ema.clear();
    this.last = "";
    this.armed = true;
    this.lastPalm = null;
  }

  /** Feed one frame: candidates (label, p), the palm centre (any units) and palm size.
   *  Returns the committed label, or "". `progress` (0..1) says how far the hold is. */
  push(t: number, cands: { label: string; p: number }[], palm: V3 | null, palmLen: number): { commit: string; current: string; p: number; progress: number } {
    if (!palm || !cands.length) {
      this.ema.clear();
      this.label = "";
      this.armed = true;
      this.lastPalm = null;
      return { commit: "", current: "", p: 0, progress: 0 };
    }
    const dt = Math.max(1, t - this.lastT);
    const speed = this.lastPalm ? dist(palm, this.lastPalm) / Math.max(1e-6, palmLen) / (dt / 1000) : 0;
    this.lastPalm = palm;
    this.lastT = t;
    const a = 0.35;
    const seen = new Set<string>();
    for (const c of cands) {
      seen.add(c.label);
      this.ema.set(c.label, (this.ema.get(c.label) ?? 0) * (1 - a) + c.p * a);
    }
    for (const [k, v] of this.ema) if (!seen.has(k)) this.ema.set(k, v * (1 - a));
    let best = "";
    let bp = 0;
    for (const [k, v] of this.ema) if (v > bp) [best, bp] = [k, v];
    const moving = speed > this.opts.maxSpeed;
    if (moving || best !== this.last) this.armed = true;
    if (best !== this.label || moving) {
      this.label = best;
      this.since = t;
    }
    const held = t - this.since;
    const progress = Math.min(1, held / this.opts.holdMs);
    if (this.armed && !moving && bp >= this.opts.minP && held >= this.opts.holdMs) {
      this.last = best;
      this.armed = false;
      this.since = t;
      return { commit: best, current: best, p: bp, progress: 1 };
    }
    return { commit: "", current: best, p: bp, progress: this.armed ? progress : 0 };
  }
}

/** Palm normal of the dominant hand points toward the camera (used by the live hint). */
export function palmFacesCamera(p: V3[]): boolean {
  const n = unit(cross(sub(p[5], p[0]), sub(p[17], p[0])));
  return n[2] < -0.3;
}
