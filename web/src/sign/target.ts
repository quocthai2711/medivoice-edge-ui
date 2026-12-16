// Several people in the camera picture: follow ONE signer and give the recogniser only their
// body and hands.
//
// Without this, MediaPipe's single pose could jump to a bystander and any two hands in the
// picture (a nurse's, a relative's) were taken as the signer's: the model then saw mixed-up hands
// and a body frame that moved from person to person. Here the engine detects up to a few people
// and hands, and every frame:
//
//  1. each hand is given to the person whose pose wrist is nearest (within reach); only when that
//     arm's wrist is out of the picture does an arm's reach from the shoulder count; hands near
//     nobody are dropped;
//  2. people keep an id from frame to frame (matched by shoulder position and size), with a smoothed
//     "looks like the signer" score: large in the picture (near the camera), central, facing the
//     camera, hands raised and moving (people who sign move their hands, LSA-T's rule);
//  3. the target is chosen after a short look (warm-up), then kept: another person takes over only
//     after scoring clearly higher for ~0.9 s while the current one is not signing; a tap on a person
//     (lockAt) pins them until they leave the picture for 2.5 s.
//
// Pure logic on landmark coordinates (no DOM): web/tests/target.test.ts and crowd_bench.ts run it.

import { type FrameObs, type HandObs, P_LEYE, P_LSH, P_LWR, P_NOSE, P_REYE, P_RSH, P_RWR } from "./types.ts";

/** One frame of the engine: every detected person (POSE_KEEP points, [x, y] or [x, y, visibility])
 *  and every detected hand, coordinates normalised to the unmirrored frame. */
export interface Detections {
  t: number;
  w: number;
  h: number;
  hands: HandObs[];
  persons: number[][][];
}

export interface TrackOptions {
  /** A rival must score this many times the target to take over. */
  switchRatio: number;
  /** ... for this long (ms). */
  switchMs: number;
  /** The target is replaced after being missing this long (ms). */
  lostMs: number;
  /** A person pinned by lockAt is released after being missing this long (ms). */
  lockLostMs: number;
  /** A hand belongs to a person when its wrist is within this many shoulder widths of their pose wrist. */
  reach: number;
  /** Same person in the next frame: shoulder midpoint moved less than this (shoulder widths). */
  sameMove: number;
  /** After the first person appears, the target is provisional this long (ms): the best average wins. */
  warmMs: number;
}

export const DEFAULT_TRACK: TrackOptions = { switchRatio: 1.4, switchMs: 900, lostMs: 1200, lockLostMs: 2500, reach: 0.85, sameMove: 0.9, warmMs: 500 };

export interface PersonView {
  /** Shoulder midpoint and width in pixels. */
  mid: [number, number];
  unit: number;
  /** Smoothed score of the person's track. */
  score: number;
  hands: number;
  raised: number;
  /** Hand speed (shoulder widths per second, smoothed). */
  motion: number;
  id: number;
}

export interface TrackResult {
  /** The target's frame (their pose and at most one hand per side); the recogniser's input. */
  frame: FrameObs;
  /** People in the picture. */
  people: number;
  /** Index of the target in Detections.persons (-1: none). */
  target: number;
  locked: boolean;
  switched: boolean;
  /** Everyone else, for drawing them faintly. */
  others: number[][][];
  otherHands: HandObs[];
  view: PersonView[];
}

export interface Geo {
  mid: [number, number];
  unit: number;
  ok: boolean;
}

function geo(p: number[][], w: number, h: number): Geo {
  const ls = p[P_LSH];
  const rs = p[P_RSH];
  if (!ls || !rs || !Number.isFinite(ls[0]) || !Number.isFinite(rs[0])) return { mid: [0, 0], unit: 0, ok: false };
  const ax = ls[0] * w;
  const ay = ls[1] * h;
  const bx = rs[0] * w;
  const by = rs[1] * h;
  const unit = Math.hypot(ax - bx, ay - by);
  return { mid: [(ax + bx) / 2, (ay + by) / 2], unit, ok: unit > 6 };
}

const visible = (p: number[] | undefined) => !!p && Number.isFinite(p[0]) && (p.length < 3 || p[2] >= 0.3) && p[0] > -0.05 && p[0] < 1.05 && p[1] > -0.05 && p[1] < 1.05;

/** Hand -> person index (or -1), at most one hand per side of each person. Exported for tests. */
export function assignHands(d: Detections, geos: Geo[], reach = DEFAULT_TRACK.reach): { owner: number[]; side: ("L" | "R" | null)[] } {
  const { w, h } = d;
  type Pair = { hand: number; person: number; cost: number; side: "L" | "R" | null };
  const pairs: Pair[] = [];
  d.hands.forEach((hand, hi) => {
    const wx = hand.lm[0][0] * w;
    const wy = hand.lm[0][1] * h;
    d.persons.forEach((p, pi) => {
      const g = geos[pi];
      if (!g.ok) return;
      for (const [idx, side, sh] of [[P_LWR, "L", P_LSH], [P_RWR, "R", P_RSH]] as const) {
        const pw = p[idx];
        if (visible(pw)) {
          pairs.push({ hand: hi, person: pi, cost: Math.hypot(wx - pw[0] * w, wy - pw[1] * h) / g.unit, side });
        } else if (visible(p[sh])) {
          // this arm's wrist is not seen (out of the picture, hidden): an arm's reach from its
          // shoulder, ranked after any real wrist match
          const ds = Math.hypot(wx - p[sh][0] * w, wy - p[sh][1] * h) / g.unit;
          if (ds < 1.6) pairs.push({ hand: hi, person: pi, cost: 0.6 * reach + 0.1 * ds, side });
        }
      }
    });
  });
  pairs.sort((a, b) => a.cost - b.cost);
  const owner = d.hands.map(() => -1);
  const side: ("L" | "R" | null)[] = d.hands.map(() => null);
  const taken = new Set<string>();
  for (const pr of pairs) {
    if (pr.cost > reach || owner[pr.hand] >= 0) continue;
    if (pr.side && taken.has(`${pr.person}:${pr.side}`)) continue;
    owner[pr.hand] = pr.person;
    side[pr.hand] = pr.side;
    if (pr.side) taken.add(`${pr.person}:${pr.side}`);
  }
  return { owner, side };
}

interface Track {
  id: number;
  mid: [number, number];
  unit: number;
  seen: number;
  born: number;
  score: number;
  motion: number;
  wrists: Partial<Record<"L" | "R", { x: number; y: number; t: number }>>;
}

export class SignerTracker {
  opts: TrackOptions;
  private tracks: Track[] = [];
  private nextId = 1;
  private target: number | null = null;
  private locked = false;
  private firstSeen: number | null = null;
  private rival: { id: number; since: number } | null = null;

  constructor(opts: Partial<TrackOptions> = {}) {
    this.opts = { ...DEFAULT_TRACK, ...opts };
  }

  reset(): void {
    this.tracks = [];
    this.target = null;
    this.locked = false;
    this.firstSeen = null;
    this.rival = null;
  }

  get isLocked(): boolean {
    return this.locked;
  }

  /** Pin the person nearest to (x, y) (normalised, unmirrored frame) in the given detections. */
  lockAt(x: number, y: number, d: Detections): boolean {
    let best: Geo | null = null;
    let bestD = Infinity;
    for (const p of d.persons) {
      const g = geo(p, d.w, d.h);
      if (!g.ok) continue;
      // distance to the body box (head to hips, widened to the arms' reach)
      const dx = Math.max(0, Math.abs(x * d.w - g.mid[0]) - g.unit);
      const dy = Math.max(0, y * d.h - (g.mid[1] + 2 * g.unit), g.mid[1] - 1.2 * g.unit - y * d.h);
      const dist = Math.hypot(dx, dy) / g.unit;
      if (dist < bestD) [best, bestD] = [g, dist];
    }
    if (!best || bestD > 1.5) return false;
    const tr = this.match(best, d.t) ?? this.newTrack(best, d.t);
    this.target = tr.id;
    this.locked = true;
    this.rival = null;
    return true;
  }

  unlock(): void {
    this.locked = false;
  }

  private match(g: Geo, t: number, used?: Set<number>): Track | null {
    let best: Track | null = null;
    let bestD = Infinity;
    for (const tr of this.tracks) {
      if (used?.has(tr.id) || t - tr.seen > 3 * this.opts.lostMs) continue;
      const dist = Math.hypot(g.mid[0] - tr.mid[0], g.mid[1] - tr.mid[1]) / Math.max(tr.unit, g.unit);
      const ratio = g.unit / tr.unit;
      if (dist < this.opts.sameMove && ratio > 0.6 && ratio < 1.6 && dist < bestD) [best, bestD] = [tr, dist];
    }
    return best;
  }

  private newTrack(g: Geo, t: number): Track {
    const tr: Track = { id: this.nextId++, mid: g.mid, unit: g.unit, seen: t, born: t, score: 0, motion: 0, wrists: {} };
    this.tracks.push(tr);
    return tr;
  }

  update(d: Detections): TrackResult {
    const o = this.opts;
    const geos = d.persons.map((p) => geo(p, d.w, d.h));
    const { owner, side } = assignHands(d, geos, o.reach);

    // people -> tracks (nearest first)
    const order = geos.map((_, i) => i).filter((i) => geos[i].ok);
    const trackOf: (Track | null)[] = geos.map(() => null);
    const used = new Set<number>();
    const cand: { i: number; tr: Track; dist: number }[] = [];
    for (const i of order) {
      for (const tr of this.tracks) {
        if (d.t - tr.seen > 3 * o.lostMs) continue;
        const g = geos[i];
        const dist = Math.hypot(g.mid[0] - tr.mid[0], g.mid[1] - tr.mid[1]) / Math.max(tr.unit, g.unit);
        const ratio = g.unit / tr.unit;
        if (dist < o.sameMove && ratio > 0.6 && ratio < 1.6) cand.push({ i, tr, dist });
      }
    }
    cand.sort((a, b) => a.dist - b.dist);
    for (const c of cand) {
      if (trackOf[c.i] || used.has(c.tr.id)) continue;
      trackOf[c.i] = c.tr;
      used.add(c.tr.id);
    }
    for (const i of order) if (!trackOf[i]) trackOf[i] = this.newTrack(geos[i], d.t);
    this.tracks = this.tracks.filter((tr) => d.t - tr.seen <= 3 * o.lostMs || used.has(tr.id) || trackOf.includes(tr));
    if (this.firstSeen === null && order.length) this.firstSeen = d.t;

    // per person: instant score, smoothed on the track
    const view: PersonView[] = d.persons.map((p, i) => {
      const g = geos[i];
      const tr = trackOf[i];
      const mine = d.hands.map((hd, hi) => ({ hd, hi })).filter((x) => owner[x.hi] === i);
      const raised = mine.filter((x) => x.hd.lm[0][1] * d.h < g.mid[1] + 1.1 * g.unit).length;
      if (!tr) return { mid: g.mid, unit: g.unit, score: 0, hands: mine.length, raised, motion: 0, id: -1 };
      // hand speed in shoulder widths per second
      let speed = 0;
      let nSpeed = 0;
      for (const { hd, hi } of mine) {
        const s = side[hi] ?? hd.side;
        const x = hd.lm[0][0] * d.w;
        const y = hd.lm[0][1] * d.h;
        const last = tr.wrists[s];
        if (last && d.t > last.t && d.t - last.t < 250) {
          speed += Math.hypot(x - last.x, y - last.y) / g.unit / ((d.t - last.t) / 1000);
          nSpeed++;
        }
        tr.wrists[s] = { x, y, t: d.t };
      }
      tr.motion = tr.motion * 0.85 + (nSpeed ? speed / nSpeed : 0) * 0.15;
      let frontal = 1;
      const n = p[P_NOSE];
      const le = p[P_LEYE];
      const re = p[P_REYE];
      if (visible(n) && visible(le) && visible(re)) {
        const off = Math.abs(n[0] - (le[0] + re[0]) / 2) / (Math.abs(le[0] - re[0]) + 1e-6);
        frontal = off < 0.6 ? 1 : 0.75;
      }
      const central = 1 - 0.8 * Math.min(0.5, Math.abs(g.mid[0] / d.w - 0.5));
      const active = 1 + 0.3 * raised + 0.6 * Math.min(1, tr.motion / 1.2);
      const s = g.ok ? (g.unit / d.w) * central * frontal * active : 0;
      tr.score = tr.score ? tr.score * 0.8 + s * 0.2 : s;
      tr.mid = g.mid;
      tr.unit = g.unit;
      tr.seen = d.t;
      return { mid: g.mid, unit: g.unit, score: tr.score, hands: mine.length, raised, motion: tr.motion, id: tr.id };
    });

    // choose / keep the target
    const prev = this.target;
    const idx = (id: number | null) => (id === null ? -1 : view.findIndex((v) => v.id === id));
    let ti = idx(this.target);
    if (ti < 0 && this.target !== null) {
      const tr = this.tracks.find((x) => x.id === this.target);
      if (!tr || d.t - tr.seen > (this.locked ? o.lockLostMs : o.lostMs)) {
        this.target = null;
        this.locked = false;
      }
    }
    const best = view.reduce((b, v, i) => (v.id >= 0 && v.score > (b < 0 ? 0 : view[b].score) ? i : b), -1);
    const warming = this.firstSeen !== null && d.t - this.firstSeen < o.warmMs;
    if (!this.locked && best >= 0) {
      if (this.target === null || (warming && ti >= 0)) {
        this.target = view[best].id;
        this.rival = null;
      } else if (ti >= 0 && best !== ti) {
        const cur = view[ti];
        const signing = cur.raised > 0 || cur.motion > 0.35;
        if (view[best].score > o.switchRatio * cur.score && !signing) {
          if (!this.rival || this.rival.id !== view[best].id) this.rival = { id: view[best].id, since: d.t };
          if (d.t - this.rival.since >= o.switchMs) {
            this.target = view[best].id;
            this.rival = null;
          }
        } else this.rival = null;
      }
    }
    ti = idx(this.target);
    const switched = this.target !== null && this.target !== prev;

    // the frame the recogniser sees
    let hands: HandObs[];
    let pose: number[][] | null = null;
    if (ti >= 0) {
      pose = d.persons[ti].map((p) => [p[0], p[1]]);
      hands = [];
      d.hands.forEach((hd, hi) => {
        if (owner[hi] !== ti) return;
        hands.push(side[hi] && side[hi] !== hd.side ? { ...hd, side: side[hi]! } : hd);
      });
    } else if (d.persons.length === 0) {
      // no body found (pose off or out of the picture): as before, the two most confident hands
      hands = [...d.hands].sort((a, b) => b.score - a.score).slice(0, 2);
    } else {
      hands = [];
    }
    return {
      frame: { t: d.t, w: d.w, h: d.h, hands, pose },
      people: order.length,
      target: ti,
      locked: this.locked,
      switched,
      others: d.persons.filter((_, i) => i !== ti),
      otherHands: ti >= 0 ? d.hands.filter((_, hi) => owner[hi] !== ti) : [],
      view,
    };
  }
}
