// Few-shot sign classifier: k-nearest examples under DTW, fused with a coarse summary-vector
// match, with per-sign rejection thresholds calibrated by leave-one-out on the taught examples.
//
// Why this design: there is no public Vietnamese Sign Language model, and a clinic needs to add
// its own signs from a handful of examples. Template matching on body-normalised landmark
// features works from 2–5 examples per sign, adapts instantly (every correction becomes an
// example), and its distances give an honest "I do not know this sign" signal.

import type { Dominant } from "./features.ts";
import { DEFAULT_WEIGHTS, type MatchWeights, dtw, statsDistance } from "./dtw.ts";
import { DEFAULT_SEQ, type PreparedSeq, STATS_DIM, type SeqOptions, prepare } from "./sequence.ts";
import type { BodyFrame } from "./features.ts";
import type { Candidate, FrameObs, Recognition, SignTemplate } from "./types.ts";

export interface ClassifierOptions {
  seq: SeqOptions;
  weights: MatchWeights;
  bandFrac: number;
  /** Per sign: mean of this many smallest example distances. */
  kNearest: number;
  /** Weight of the summary-vector distance added to the DTW distance (0 = DTW only). */
  statsWeight: number;
  /** Above this many examples, DTW only runs on the closest ones by summary vector. */
  prefilterAbove: number;
  prefilterKeep: number;
  /** Rejection sensitivity: thresholds are q90 of same-sign distances × this. */
  rejectFactor: number;
  /** Best/second-best distance ratio below which the result is "ambiguous". */
  ambiguousRatio: number;
  /** Probability temperature as a share of the typical same-sign distance. */
  temperature: number;
  /** When the hand set as non-dominant did the signing, also try the other setting and keep
   *  the closer match (a left-handed signer with the default right-hand setting). */
  autoHand: boolean;
}

export const DEFAULT_CLASSIFIER: ClassifierOptions = {
  seq: DEFAULT_SEQ,
  weights: DEFAULT_WEIGHTS,
  bandFrac: 0.3,
  kNearest: 2,
  statsWeight: 0.35,
  prefilterAbove: 450,
  prefilterKeep: 160,
  rejectFactor: 1.45,
  ambiguousRatio: 1.06,
  temperature: 0.12,
  autoHand: true,
};

interface Entry {
  id: string;
  concept: string;
  seq: PreparedSeq;
}

export interface LooResult {
  id: string;
  concept: string;
  predicted: string;
  top3: string[];
  rejected: boolean;
  distance: number;
}

export interface EvalReport {
  examples: number;
  signs: number;
  /** Signs with ≥ 2 examples (the only ones leave-one-out can test). */
  testable: number;
  top1: number;
  top3: number;
  /** Correct answers that the threshold would have rejected. */
  falseReject: number;
  perSign: { concept: string; n: number; correct: number }[];
  confusions: { a: string; b: string; count: number }[];
  results: LooResult[];
  msPerQuery: number;
}

function quantile(v: number[], q: number): number {
  if (!v.length) return NaN;
  const s = [...v].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export class SignClassifier {
  opts: ClassifierOptions;
  private entries: Entry[] = [];
  private cache = new Map<string, PreparedSeq | null>();
  private statsInv = new Float32Array(STATS_DIM).fill(1);
  private thresholds = new Map<string, number>();
  private globalThreshold = Infinity;
  private typical = 1;

  constructor(opts: Partial<ClassifierOptions> = {}) {
    this.opts = { ...DEFAULT_CLASSIFIER, ...opts };
  }

  get size(): number {
    return this.entries.length;
  }

  concepts(): string[] {
    return [...new Set(this.entries.map((e) => e.concept))];
  }

  /** Replace the example set (prepared sequences are cached by id). */
  setTemplates(templates: SignTemplate[]): void {
    const live = new Set<string>();
    const entries: Entry[] = [];
    for (const t of templates) {
      const key = `${t.id}:${t.dominant}`;
      live.add(key);
      let seq = this.cache.get(key);
      if (seq === undefined) {
        seq = prepare(t.frames, t.dominant, this.opts.seq);
        this.cache.set(key, seq);
      }
      if (seq) entries.push({ id: t.id, concept: t.concept, seq });
    }
    for (const k of [...this.cache.keys()]) if (!live.has(k)) this.cache.delete(k);
    this.entries = entries;
    this.fitStatsScale();
    this.calibrate();
  }

  /** Per-dimension spread of the summary vectors (floored), so no dimension dominates. */
  private fitStatsScale(): void {
    const n = this.entries.length;
    const inv = new Float32Array(STATS_DIM).fill(1 / 0.25);
    if (n >= 4) {
      for (let d = 0; d < STATS_DIM; d++) {
        let m = 0;
        for (const e of this.entries) m += e.seq.stats[d];
        m /= n;
        let v = 0;
        for (const e of this.entries) v += (e.seq.stats[d] - m) ** 2;
        const sd = Math.sqrt(v / (n - 1));
        inv[d] = 1 / Math.max(0.08, sd);
      }
    }
    this.statsInv = inv;
  }

  private distance(a: PreparedSeq, b: PreparedSeq, cutoff = Infinity): number {
    const o = this.opts;
    const s = o.statsWeight > 0 ? o.statsWeight * statsDistance(a.stats, b.stats, this.statsInv) : 0;
    if (s >= cutoff) return Infinity;
    return dtw(a, b, o.weights, o.bandFrac, cutoff - s) + s;
  }

  /** Distances from a query to every example (optionally skipping one id). */
  private scores(q: PreparedSeq, skipId?: string): Map<string, number[]> {
    const o = this.opts;
    let pool = skipId ? this.entries.filter((e) => e.id !== skipId) : this.entries;
    if (pool.length > o.prefilterAbove) {
      pool = pool
        .map((e) => ({ e, d: statsDistance(q.stats, e.seq.stats, this.statsInv) }))
        .sort((a, b) => a.d - b.d)
        .slice(0, o.prefilterKeep)
        .map((x) => x.e);
    }
    const per = new Map<string, number[]>();
    for (const e of pool) {
      const d = this.distance(q, e.seq);
      const list = per.get(e.concept);
      if (list) list.push(d);
      else per.set(e.concept, [d]);
    }
    return per;
  }

  private aggregate(per: Map<string, number[]>): { concept: string; d: number }[] {
    const k = this.opts.kNearest;
    const out: { concept: string; d: number }[] = [];
    for (const [concept, list] of per) {
      list.sort((a, b) => a - b);
      const take = list.slice(0, Math.min(k, list.length));
      out.push({ concept, d: take.reduce((a, b) => a + b, 0) / take.length });
    }
    return out.sort((a, b) => a.d - b.d);
  }

  /** Leave-one-out same-sign distances → per-sign rejection thresholds and the temperature. */
  private calibrate(): void {
    const byConcept = new Map<string, Entry[]>();
    for (const e of this.entries) {
      const l = byConcept.get(e.concept);
      if (l) l.push(e);
      else byConcept.set(e.concept, [e]);
    }
    const nearestSame = new Map<string, number[]>();
    const all: number[] = [];
    for (const [concept, list] of byConcept) {
      if (list.length < 2) continue;
      const near: number[] = [];
      for (const a of list) {
        let best = Infinity;
        for (const b of list) if (a !== b) best = Math.min(best, this.distance(a.seq, b.seq));
        near.push(best);
      }
      nearestSame.set(concept, near);
      all.push(...near);
    }
    this.thresholds.clear();
    const f = this.opts.rejectFactor;
    const globalQ = all.length >= 3 ? quantile(all, 0.9) : NaN;
    this.typical = all.length ? quantile(all, 0.5) : 1;
    this.globalThreshold = Number.isFinite(globalQ) ? globalQ * f : Infinity;
    for (const [concept, list] of byConcept) {
      const near = nearestSame.get(concept) ?? [];
      const own = near.length ? quantile(near, 0.9) : NaN;
      // Shrink a sign's own threshold toward the global one when it has few examples.
      const n = near.length;
      const t = Number.isFinite(own) && Number.isFinite(globalQ)
        ? ((n * own + 3 * globalQ) / (n + 3)) * f
        : Number.isFinite(globalQ) ? globalQ * f : Infinity;
      this.thresholds.set(concept, list.length ? t : Infinity);
    }
  }

  /** Change options that need no re-preparation (rejection, temperature, k): recalibrates. */
  tune(o: Partial<Pick<ClassifierOptions, "rejectFactor" | "temperature" | "kNearest" | "ambiguousRatio">>): void {
    this.opts = { ...this.opts, ...o };
    this.calibrate();
  }

  threshold(concept: string): number {
    return this.thresholds.get(concept) ?? this.globalThreshold;
  }

  private toRecognition(ranked: { concept: string; d: number }[], ms: number, isStatic: boolean): Recognition {
    if (!ranked.length) return { nbest: [], rejected: true, ambiguous: false, ms, isStatic };
    const T = Math.max(1e-3, this.opts.temperature * this.typical);
    const best = ranked[0].d;
    const top = ranked.slice(0, 6);
    const ws = top.map((r) => Math.exp(-(r.d - best) / T));
    const z = ws.reduce((a, b) => a + b, 0);
    const nbest: Candidate[] = top.map((r, i) => ({ concept: r.concept, d: r.d, p: ws[i] / z }));
    const rejected = !(best <= this.threshold(ranked[0].concept));
    const ambiguous = ranked.length > 1 && ranked[1].d < best * this.opts.ambiguousRatio;
    return { nbest, rejected, ambiguous, ms, isStatic };
  }

  classifySeq(q: PreparedSeq): Recognition {
    const t0 = performance.now();
    const ranked = this.aggregate(this.scores(q));
    return this.toRecognition(ranked, performance.now() - t0, q.isStatic);
  }

  classify(frames: FrameObs[], dominant: Dominant, bodyHint?: BodyFrame | null): Recognition {
    const q = prepare(frames, dominant, this.opts.seq, bodyHint);
    if (!q) return { nbest: [], rejected: true, ambiguous: false, ms: 0, isStatic: false };
    const rec = this.classifySeq(q);
    if (!this.opts.autoHand || !q.wrongHand || !rec.nbest.length) return rec;
    const other: Dominant = dominant === "R" ? "L" : "R";
    // the body frame hint is in the other dominance's mirrored space: let it be re-measured
    const q2 = prepare(frames, other, this.opts.seq, null);
    if (!q2) return rec;
    const rec2 = this.classifySeq(q2);
    rec2.ms += rec.ms;
    return rec2.nbest.length && rec2.nbest[0].d < rec.nbest[0].d ? { ...rec2, handFlipped: true } : rec;
  }

  /** Leave-one-out over the taught examples: each example is matched against all the others. */
  evaluate(): EvalReport {
    const counts = new Map<string, number>();
    for (const e of this.entries) counts.set(e.concept, (counts.get(e.concept) ?? 0) + 1);
    const results: LooResult[] = [];
    const t0 = performance.now();
    for (const e of this.entries) {
      if ((counts.get(e.concept) ?? 0) < 2) continue;
      const ranked = this.aggregate(this.scores(e.seq, e.id));
      const rec = this.toRecognition(ranked, 0, e.seq.isStatic);
      results.push({
        id: e.id,
        concept: e.concept,
        predicted: ranked[0]?.concept ?? "",
        top3: ranked.slice(0, 3).map((r) => r.concept),
        rejected: rec.rejected,
        distance: ranked[0]?.d ?? Infinity,
      });
    }
    const ms = results.length ? (performance.now() - t0) / results.length : 0;
    const per = new Map<string, { n: number; correct: number }>();
    const conf = new Map<string, number>();
    let top1 = 0;
    let top3 = 0;
    let falseReject = 0;
    for (const r of results) {
      const ok = r.predicted === r.concept;
      if (ok) top1++;
      if (r.top3.includes(r.concept)) top3++;
      if (ok && r.rejected) falseReject++;
      const p = per.get(r.concept) ?? { n: 0, correct: 0 };
      p.n++;
      if (ok) p.correct++;
      per.set(r.concept, p);
      if (!ok) {
        const key = `${r.concept}\u0000${r.predicted}`;
        conf.set(key, (conf.get(key) ?? 0) + 1);
      }
    }
    const n = results.length || 1;
    return {
      examples: this.entries.length,
      signs: counts.size,
      testable: [...counts.values()].filter((c) => c >= 2).length,
      top1: top1 / n,
      top3: top3 / n,
      falseReject: falseReject / n,
      perSign: [...per].map(([concept, v]) => ({ concept, ...v })).sort((a, b) => a.correct / a.n - b.correct / b.n),
      confusions: [...conf]
        .map(([k, count]) => {
          const [a, b] = k.split("\u0000");
          return { a, b, count };
        })
        .sort((x, y) => y.count - x.count)
        .slice(0, 12),
      results,
      msPerQuery: ms,
    };
  }
}
