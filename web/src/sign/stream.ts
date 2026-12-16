// Sentence-level clean-up of continuous signing with the trained model.
//
// While signing, every segment the segmenter closes is shown at once (live feedback). When the
// sentence ends (hands down ~1.5 s), the signs are decided again together:
//   * signs with a rest between them are surely separate;
//   * signs joined by a hold (the hand paused, then moved on) may be one sign with a pause
//     inside (compound signs: RAU + CẢI), so merging them is tried;
//   * a long sign may hide two signs signed without a pause, so it is also tried in pieces cut
//     at the moments the hands slow down;
//   * a piece joined to its neighbours may be the hands moving from one sign to the next, so
//     it may be skipped.
// The model scores every candidate piece (one batched run); a segmental search picks the
// sequence with the lowest cost  Σ (−log p + segPenalty)  + skipped pieces.
//
// Measured on real unseen VieSign signers joined into 3-sign sentences (web/tests/stream_bench.ts):
// see docs/NGON_NGU_KI_HIEU.md.

import { type BodyFrame, type Dominant } from "./features.ts";
import { slowPoints } from "./decoder.ts";
import type { SignInfo } from "./segmenter.ts";
import type { Candidate, FrameObs, Recognition } from "./types.ts";

export interface LiveSign {
  frames: FrameObs[];
  info: SignInfo;
  rec: Recognition;
}

export interface SentenceOptions {
  /** Cost of each sign in the sentence (−log p scale): higher = fewer, longer signs. */
  segPenalty: number;
  /** Cost of skipping a piece joined to a neighbour (no rest between) as "not a sign". */
  skipCost: number;
  /** Cost of skipping a sign made on its own (rest before and after): only when the model
   *  is very unsure (p below e^-(skipLoneCost - segPenalty)). */
  skipLoneCost: number;
  /** Most pieces one sign may be made of. */
  maxJoin: number;
  /** Signs longer than this are also tried in pieces. (Lower values and more cuts help signers
   *  who never pause but cut slow dictionary-style signs — VieSign, 2–3 s — into extra words.) */
  splitMinMs: number;
  /** Shortest piece. */
  pieceMinMs: number;
  /** Most cut points tried inside one long sign. */
  maxCuts: number;
}

export const DEFAULT_SENTENCE: SentenceOptions = { segPenalty: 1.0, skipCost: 1.5, skipLoneCost: 2.2, maxJoin: 3, splitMinMs: 1800, pieceMinMs: 450, maxCuts: 2 };

export interface DecodedSign {
  rec: Recognition;
  /** Indexes of the live signs this sign covers (a piece of one sign covers that one). */
  from: number;
  to: number;
  /** "live" = the sign as shown live, "merged", "piece". */
  kind: "live" | "merged" | "piece";
}

const cost = (p: number) => -Math.log(Math.max(1e-6, p));

/** Decide the signs of one sentence again (see the file comment). `utter` holds every frame of
 *  the sentence; `signs` the live signs in order. Returns the signs to show, in order. */
export async function decodeSentence(
  utter: FrameObs[],
  signs: LiveSign[],
  recognize: (clips: FrameObs[][]) => Promise<Recognition[]>,
  dominant: Dominant,
  body: BodyFrame,
  opts: SentenceOptions = DEFAULT_SENTENCE,
): Promise<DecodedSign[]> {
  if (!signs.length) return [];
  // units: pieces of the live signs (a sign is one unit unless it is long enough to try cuts)
  interface Unit {
    sign: number;
    t0: number;
    t1: number;
  }
  const units: Unit[] = [];
  for (let s = 0; s < signs.length; s++) {
    const fr = signs[s].frames;
    const t0 = fr[0].t;
    const t1 = fr[fr.length - 1].t;
    const cuts = t1 - t0 >= opts.splitMinMs ? pieceCuts(fr, dominant, body, opts) : [];
    const bounds = [t0, ...cuts, t1];
    for (let k = 0; k + 1 < bounds.length; k++) units.push({ sign: s, t0: bounds[k], t1: bounds[k + 1] });
  }
  // a candidate joins units i..j-1 when they belong to one chain (no rest between the signs)
  const joinable = (i: number, j: number) => {
    for (let k = i + 1; k < j; k++) if (units[k].sign !== units[k - 1].sign && !signs[units[k].sign].info.afterHold) return false;
    return true;
  };
  const slice = (t0: number, t1: number) => utter.filter((f) => f.t >= t0 && f.t <= t1);
  const cands: { i: number; j: number; kind: DecodedSign["kind"]; rec?: Recognition }[] = [];
  const need: FrameObs[][] = [];
  const needIdx: number[] = [];
  const n = units.length;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j <= Math.min(n, i + opts.maxJoin); j++) {
      if (!joinable(i, j)) break;
      const first = units[i];
      const last = units[j - 1];
      const oneSign = first.sign === last.sign;
      const whole = oneSign && (i === 0 || units[i - 1].sign !== first.sign) && (j === n || units[j].sign !== last.sign);
      if (whole) {
        cands.push({ i, j, kind: "live", rec: signs[first.sign].rec });
        continue;
      }
      const frames = slice(first.t0, last.t1);
      if (frames.length < 6) continue;
      cands.push({ i, j, kind: oneSign ? "piece" : "merged" });
      need.push(frames);
      needIdx.push(cands.length - 1);
    }
  if (need.length) {
    const recs = await recognize(need);
    needIdx.forEach((c, k) => {
      cands[c].rec = recs[k];
    });
  }
  // segmental search over the units
  const best: { cost: number; back: number; cand: number }[] = Array.from({ length: n + 1 }, () => ({ cost: Infinity, back: -1, cand: -1 }));
  best[0].cost = 0;
  for (let j = 1; j <= n; j++) {
    // skip unit j-1: cheap for a piece joined to a neighbour without a rest, dear for a sign
    // made on its own (hands down before and after: it already passed the segmenter's checks)
    const u = units[j - 1];
    const linked = signs[u.sign].info.afterHold || signs[u.sign + 1]?.info.afterHold || units[j - 2]?.sign === u.sign || units[j]?.sign === u.sign;
    const skip = best[j - 1].cost + (linked ? opts.skipCost : opts.skipLoneCost);
    if (skip < best[j].cost) best[j] = { cost: skip, back: j - 1, cand: -1 };
    cands.forEach((c, ci) => {
      if (c.j !== j || !c.rec?.nbest.length) return;
      const v = best[c.i].cost + cost(c.rec.nbest[0].p) + opts.segPenalty;
      if (v < best[j].cost) best[j] = { cost: v, back: c.i, cand: ci };
    });
  }
  const out: DecodedSign[] = [];
  for (let j = n; j > 0; ) {
    const b = best[j];
    if (b.cand >= 0) {
      const c = cands[b.cand];
      out.unshift({ rec: c.rec!, from: units[c.i].sign, to: units[c.j - 1].sign, kind: c.kind });
    }
    j = b.back;
  }
  return out;
}

/** Up to maxCuts slow points inside a long sign, each piece at least pieceMinMs. */
function pieceCuts(frames: FrameObs[], dominant: Dominant, body: BodyFrame, opts: SentenceOptions): number[] {
  const t0 = frames[0].t;
  const t1 = frames[frames.length - 1].t;
  const idx = slowPoints(frames, dominant, body);
  const out: number[] = [];
  for (const i of idx) {
    const t = frames[i].t;
    if (t - t0 < opts.pieceMinMs || t1 - t < opts.pieceMinMs) continue;
    if (out.some((u) => Math.abs(u - t) < opts.pieceMinMs)) continue;
    out.push(t);
    if (out.length >= opts.maxCuts) break;
  }
  return out.sort((a, b) => a - b);
}

/** True when the decoded sentence differs from what is shown live. */
export function changed(signs: LiveSign[], decoded: DecodedSign[]): boolean {
  const shown = signs.filter((s) => s.rec.nbest.length && !s.rec.rejected);
  if (decoded.length !== shown.length) return true;
  return decoded.some((d, k) => d.kind !== "live" || d.rec.nbest[0]?.concept !== shown[k].rec.nbest[0]?.concept);
}

export type { Candidate };
