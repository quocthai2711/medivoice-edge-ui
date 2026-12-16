// Sentence-level decoding:
//  * a gloss-bigram prior learned from the curated phrases, used in a beam search over the
//    n-best lists of the signs in an utterance (context fixes near-ties: "TÔI ĐAU ĐẦU" beats
//    "TÔI ĐAU TAI" when the hand was between the two places);
//  * segmental dynamic programming that splits a fluent utterance (no pauses between signs)
//    at the slow points of the hand that make the best-scoring sequence of known signs.

import type { SignClassifier } from "./classifier.ts";
import { type BodyFrame, type Dominant, quickFrame } from "./features.ts";
import { PHRASES } from "./lexicon.ts";
import type { Candidate, FrameObs, Recognition } from "./types.ts";

const BOS = "<s>";
const EOS = "</s>";

export class GlossPrior {
  private bi = new Map<string, Map<string, number>>();
  private uni = new Map<string, number>();
  private total = 0;
  vocab: number;
  alpha: number;

  constructor(sentences: string[][], vocab: number, alpha = 2) {
    this.vocab = Math.max(1, vocab);
    this.alpha = alpha;
    for (const s of sentences) {
      const seq = [BOS, ...s, EOS];
      for (let i = 0; i < seq.length; i++) {
        this.uni.set(seq[i], (this.uni.get(seq[i]) ?? 0) + 1);
        this.total++;
        if (i === 0) continue;
        const m = this.bi.get(seq[i - 1]) ?? new Map<string, number>();
        m.set(seq[i], (m.get(seq[i]) ?? 0) + 1);
        this.bi.set(seq[i - 1], m);
      }
    }
  }

  /** log P(b | a), smoothed toward the (add-one) unigram distribution. */
  logp(a: string, b: string): number {
    const pu = ((this.uni.get(b) ?? 0) + 1) / (this.total + this.vocab + 1);
    const m = this.bi.get(a);
    const cab = m?.get(b) ?? 0;
    let ca = 0;
    if (m) for (const v of m.values()) ca += v;
    return Math.log((cab + this.alpha * pu) / (ca + this.alpha));
  }
}

/** Prior from every accepted form of every curated phrase (also with the subject dropped). */
export function phrasePrior(vocab: number): GlossPrior {
  const sents: string[][] = [];
  for (const p of PHRASES) {
    for (const f of p.forms) {
      sents.push(f);
      if (f[0] === "TOI" && f.length > 1) sents.push(f.slice(1));
    }
  }
  return new GlossPrior(sents, vocab);
}

export interface DecodeOptions {
  /** Weight of the prior against the recogniser's log-probabilities. */
  lambda: number;
  beam: number;
  /** Candidates per sign considered. */
  perSign: number;
}

export const DEFAULT_DECODE: DecodeOptions = { lambda: 0.35, beam: 12, perSign: 5 };

/** Best gloss sequence for a list of n-best lists (one list per sign). */
export function decode(nbests: Candidate[][], prior: GlossPrior | null, opts: DecodeOptions = DEFAULT_DECODE): string[] {
  if (!prior || !nbests.length) return nbests.map((n) => n[0]?.concept ?? "");
  type Hyp = { seq: string[]; score: number };
  let beam: Hyp[] = [{ seq: [], score: 0 }];
  for (const list of nbests) {
    const cands = list.slice(0, opts.perSign);
    if (!cands.length) {
      beam = beam.map((h) => ({ seq: [...h.seq, ""], score: h.score }));
      continue;
    }
    const next: Hyp[] = [];
    for (const h of beam) {
      const prev = [...h.seq].reverse().find((x) => x) ?? BOS;
      for (const c of cands) {
        const s = h.score + Math.log(Math.max(1e-6, c.p)) + opts.lambda * prior.logp(prev, c.concept);
        next.push({ seq: [...h.seq, c.concept], score: s });
      }
    }
    next.sort((a, b) => b.score - a.score);
    beam = next.slice(0, opts.beam);
  }
  let best = beam[0];
  let bestScore = -Infinity;
  for (const h of beam) {
    const last = [...h.seq].reverse().find((x) => x) ?? BOS;
    const s = h.score + opts.lambda * prior.logp(last, EOS);
    if (s > bestScore) {
      bestScore = s;
      best = h;
    }
  }
  return best.seq;
}

// ------------------------------------------------------------ fluent-utterance segmentation

export interface SplitOptions {
  minMs: number;
  maxMs: number;
  /** Smoothing of the palm speed (frames). */
  smooth: number;
  /** A slow point must be below this share of the utterance's median moving speed. */
  slowShare: number;
  /** Added per sign: prefers fewer, longer signs unless splitting clearly fits better. */
  segPenalty: number;
  /** Most candidate cut points kept (slowest first). */
  maxCuts: number;
}

export const DEFAULT_SPLIT: SplitOptions = { minMs: 280, maxMs: 2600, smooth: 3, slowShare: 0.9, segPenalty: 0.25, maxCuts: 16 };

export interface SplitResult {
  segments: { from: number; to: number; rec: Recognition }[];
  cuts: number[];
}

/** Indexes of frames where the hands slow down (candidate sign boundaries). */
export function slowPoints(frames: FrameObs[], dominant: Dominant, body: BodyFrame, opts: SplitOptions = DEFAULT_SPLIT): number[] {
  const q = frames.map((f) => quickFrame(f, dominant, body));
  const speed: number[] = q.map((f, i) => {
    const p = q[i - 1];
    if (!i || !f.present || !p.present) return NaN;
    const dt = Math.max(1, f.t - p.t) / 1000;
    let v = Math.hypot(f.x - p.x, f.y - p.y) / dt;
    if (f.x2 !== null && p.x2 !== null && f.y2 !== null && p.y2 !== null) v = Math.max(v, Math.hypot(f.x2 - p.x2, f.y2 - p.y2) / dt);
    return v;
  });
  const k = opts.smooth;
  const sm = speed.map((_, i) => {
    let s = 0;
    let n = 0;
    for (let j = i - k; j <= i + k; j++) {
      const v = speed[j];
      if (v !== undefined && !Number.isNaN(v)) {
        s += v;
        n++;
      }
    }
    return n ? s / n : NaN;
  });
  const valid = sm.filter((v) => !Number.isNaN(v)).sort((a, b) => a - b);
  if (!valid.length) return [];
  const moving = valid[Math.floor(valid.length * 0.6)];
  const limit = moving * opts.slowShare;
  const cuts: { i: number; v: number }[] = [];
  for (let i = 2; i < sm.length - 2; i++) {
    const v = sm[i];
    if (Number.isNaN(v) || v > limit) continue;
    if (v <= (sm[i - 1] ?? Infinity) && v <= (sm[i + 1] ?? Infinity)) cuts.push({ i, v });
  }
  return cuts
    .sort((a, b) => a.v - b.v)
    .slice(0, opts.maxCuts)
    .map((c) => c.i)
    .sort((a, b) => a - b);
}

/** Split an utterance into the sequence of known signs that explains it best.
 *
 *  Segmental Viterbi over the slow points: every candidate segment is matched against the
 *  taught signs; a segment's cost is its match distance relative to the sign's own threshold,
 *  weighted by its length (so one long segment cannot hide a bad fit by averaging), plus a
 *  per-sign penalty; with a prior, the gloss-bigram log-probability joins the same search, so
 *  segmentation and context are decided together. */
export function splitUtterance(
  frames: FrameObs[],
  clf: SignClassifier,
  dominant: Dominant,
  body: BodyFrame,
  opts: SplitOptions = DEFAULT_SPLIT,
  prior: GlossPrior | null = null,
  lambda = DEFAULT_DECODE.lambda,
): SplitResult {
  const it = splitSteps(frames, clf, dominant, body, opts, prior, lambda);
  for (;;) {
    const r = it.next();
    if (r.done) return r.value;
  }
}

/** Same as splitUtterance, but gives the browser a frame every few matches (no frozen UI). */
export async function splitUtteranceAsync(
  frames: FrameObs[],
  clf: SignClassifier,
  dominant: Dominant,
  body: BodyFrame,
  opts: SplitOptions = DEFAULT_SPLIT,
  prior: GlossPrior | null = null,
  lambda = DEFAULT_DECODE.lambda,
): Promise<SplitResult> {
  const it = splitSteps(frames, clf, dominant, body, opts, prior, lambda);
  let t0 = performance.now();
  for (;;) {
    const r = it.next();
    if (r.done) return r.value;
    if (performance.now() - t0 > 12) {
      await new Promise((res) => setTimeout(res, 0));
      t0 = performance.now();
    }
  }
}

function* splitSteps(
  frames: FrameObs[],
  clf: SignClassifier,
  dominant: Dominant,
  body: BodyFrame,
  opts: SplitOptions,
  prior: GlossPrior | null,
  lambda: number,
): Generator<void, SplitResult, void> {
  const cuts = [0, ...slowPoints(frames, dominant, body, opts), frames.length - 1];
  const uniq = [...new Set(cuts)].sort((a, b) => a - b);
  const n = uniq.length;
  const recs = new Map<string, Recognition>();
  const fps = frames.length > 1 ? (frames.length - 1) / Math.max(1, (frames[frames.length - 1].t - frames[0].t) / 1000) : 30;
  // Viterbi state: (cut index, last gloss) -> best cost, back pointer
  type Cell = { cost: number; from: number; prev: string; concept: string };
  const table: Map<string, Cell>[] = Array.from({ length: n }, () => new Map());
  table[0].set(BOS, { cost: 0, from: -1, prev: "", concept: BOS });
  const K = 4;
  for (let j = 1; j < n; j++) {
    for (let i = 0; i < j; i++) {
      if (!table[i].size) continue;
      const a = uniq[i];
      const b = uniq[j];
      const dur = frames[b].t - frames[a].t;
      if (dur < opts.minMs && !(i === 0 && j === n - 1)) continue;
      if (dur > opts.maxMs) continue;
      const rec = clf.classify(frames.slice(a, b + 1), dominant, body);
      recs.set(`${i}:${j}`, rec);
      yield;
      const lenW = Math.max(0.35, (b - a + 1) / fps); // seconds covered
      for (const cand of rec.nbest.slice(0, K)) {
        const tau = clf.threshold(cand.concept);
        const rel = Number.isFinite(tau) && tau > 0 ? cand.d / tau : cand.d;
        const fit = rel * lenW + (rel > 1 ? (rel - 1) * 2 : 0) + opts.segPenalty;
        for (const [prev, cell] of table[i]) {
          const lm = prior ? -lambda * prior.logp(prev, cand.concept) * 0.25 : 0;
          const c = cell.cost + fit + lm;
          const key = cand.concept;
          const cur = table[j].get(key);
          if (!cur || c < cur.cost) table[j].set(key, { cost: c, from: i, prev, concept: key });
        }
      }
    }
  }
  const last = table[n - 1];
  if (!last.size) {
    const rec = clf.classify(frames, dominant, body);
    return { segments: [{ from: 0, to: frames.length - 1, rec }], cuts: uniq };
  }
  let best: Cell | null = null;
  let bestCost = Infinity;
  for (const cell of last.values()) {
    const c = cell.cost + (prior ? -lambda * prior.logp(cell.concept, EOS) * 0.25 : 0);
    if (c < bestCost) {
      bestCost = c;
      best = cell;
    }
  }
  const segments: SplitResult["segments"] = [];
  let j = n - 1;
  let cell = best!;
  while (cell && cell.from >= 0) {
    const i = cell.from;
    const rec = recs.get(`${i}:${j}`)!;
    // the chosen gloss first, the rest of the n-best after it
    const chosen = rec.nbest.find((c) => c.concept === cell.concept);
    const nbest = chosen ? [chosen, ...rec.nbest.filter((c) => c !== chosen)] : rec.nbest;
    segments.unshift({ from: uniq[i], to: uniq[j], rec: { ...rec, nbest } });
    const prevCell = table[i].get(cell.prev);
    j = i;
    if (!prevCell) break;
    cell = prevCell;
  }
  return { segments, cuts: uniq };
}


/** Fluent-utterance split with an async batch recogniser (the trained model): every candidate
 *  segment is recognised in one call, then the same length-weighted segmental Viterbi with the
 *  phrase prior picks the segmentation. Distances are d = 1 - p, thresholds 1 - reject. */
export async function splitUtteranceBatch(
  frames: FrameObs[],
  recognize: (segments: FrameObs[][]) => Promise<Recognition[]>,
  threshold: number,
  dominant: Dominant,
  body: BodyFrame,
  opts: SplitOptions = DEFAULT_SPLIT,
  prior: GlossPrior | null = null,
  lambda = DEFAULT_DECODE.lambda,
): Promise<SplitResult> {
  const cuts = [...new Set([0, ...slowPoints(frames, dominant, body, opts), frames.length - 1])].sort((a, b) => a - b);
  const n = cuts.length;
  const pairs: [number, number][] = [];
  for (let j = 1; j < n; j++)
    for (let i = 0; i < j; i++) {
      const dur = frames[cuts[j]].t - frames[cuts[i]].t;
      if ((dur >= opts.minMs || (i === 0 && j === n - 1)) && dur <= opts.maxMs) pairs.push([i, j]);
    }
  const recs = await recognize(pairs.map(([i, j]) => frames.slice(cuts[i], cuts[j] + 1)));
  const recOf = new Map(pairs.map(([i, j], k) => [`${i}:${j}`, recs[k]]));
  const fps = frames.length > 1 ? (frames.length - 1) / Math.max(1, (frames[frames.length - 1].t - frames[0].t) / 1000) : 30;
  type Cell = { cost: number; from: number; prev: string; concept: string };
  const table: Map<string, Cell>[] = Array.from({ length: n }, () => new Map());
  table[0].set(BOS, { cost: 0, from: -1, prev: "", concept: BOS });
  for (let j = 1; j < n; j++)
    for (let i = 0; i < j; i++) {
      const rec = recOf.get(`${i}:${j}`);
      if (!rec || !table[i].size) continue;
      const lenW = Math.max(0.35, (cuts[j] - cuts[i] + 1) / fps);
      for (const cand of rec.nbest.slice(0, 4)) {
        const rel = cand.d / Math.max(1e-3, threshold);
        const fit = rel * lenW + (rel > 1 ? (rel - 1) * 2 : 0) + opts.segPenalty;
        for (const [prev, cell] of table[i]) {
          const c = cell.cost + fit + (prior ? -lambda * prior.logp(prev, cand.concept) * 0.25 : 0);
          const cur = table[j].get(cand.concept);
          if (!cur || c < cur.cost) table[j].set(cand.concept, { cost: c, from: i, prev, concept: cand.concept });
        }
      }
    }
  let best: Cell | null = null;
  let bestCost = Infinity;
  for (const cell of table[n - 1].values()) {
    const c = cell.cost + (prior ? -lambda * prior.logp(cell.concept, EOS) * 0.25 : 0);
    if (c < bestCost) [best, bestCost] = [cell, c];
  }
  const segments: SplitResult["segments"] = [];
  let j = n - 1;
  let cell = best;
  while (cell && cell.from >= 0) {
    const i = cell.from;
    const rec = recOf.get(`${i}:${j}`)!;
    const chosen = rec.nbest.find((c) => c.concept === cell!.concept);
    segments.unshift({ from: cuts[i], to: cuts[j], rec: { ...rec, nbest: chosen ? [chosen, ...rec.nbest.filter((c) => c !== chosen)] : rec.nbest } });
    const prevCell: Cell | undefined = table[i].get(cell.prev);
    j = i;
    cell = prevCell ?? null;
  }
  return { segments, cuts };
}
