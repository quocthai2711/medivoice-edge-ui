// Streaming segmentation of a signer's frames into signs and utterances.
//
// A sign starts when a hand is raised into the signing space and ends when the hands drop
// (or leave the frame) for a moment, or — once the hand has moved — when it holds still. An
// utterance is everything between raising the hands and lowering them for a longer pause;
// the screen re-splits a fluent utterance with decoder.splitUtterance.
//
// Not every stretch of active hands is a sign (measured on real VieSign signers joined into
// sentences, web/tests/stream_bench.ts): many signers rest their hands at the belly, just above
// the rest line, and the hands that go back down after a held sign were taken for a new sign.
// A segment is therefore only reported when the palm rose into the signing space (raiseY) and,
// after a hold, when it is not just the hands going down.

import type { QuickFrame } from "./features.ts";
import type { FrameObs } from "./types.ts";

export interface SegmenterOptions {
  /** Consecutive active frames needed to start a sign. */
  startFrames: number;
  /** Hands down / out of frame this long ends a sign. */
  endGapMs: number;
  /** After moving, holding still this long ends a sign. 0 disables the hold split. */
  holdMs: number;
  minMs: number;
  maxMs: number;
  /** Palm speed (shoulder widths / s) below which the hand counts as still. */
  stillSpeed: number;
  /** Path (shoulder widths) that counts as "has moved". */
  movedPath: number;
  /** Palm lower than this (shoulder widths below the shoulder line) is at rest. */
  restY: number;
  /** Hands down this long closes the utterance. */
  utteranceGapMs: number;
  /** Frames kept before the start (the hand rising into place). */
  preRoll: number;
  /** A sign must bring a palm higher than this (shoulder widths below the shoulder line):
   *  hands hovering at the belly are resting, not signing. Belly signs (BỤNG ~0.9) still pass. */
  raiseY: number;
  /** After a hold, a short segment that mostly goes down (this share of its path) is the
   *  hands returning to rest, not a new sign. */
  lowerShare: number;
  lowerMaxMs: number;
}

export const DEFAULT_SEGMENTER: SegmenterOptions = {
  startFrames: 3,
  endGapMs: 260,
  holdMs: 520,
  minMs: 240,
  maxMs: 4500,
  stillSpeed: 0.28,
  movedPath: 0.3,
  restY: 1.45,
  utteranceGapMs: 1500,
  preRoll: 3,
  raiseY: 1.1,
  lowerShare: 0.6,
  lowerMaxMs: 900,
};

/** What the segmenter saw of a sign (for the sentence decoder). */
export interface SignInfo {
  reason: "gap" | "hold" | "max";
  /** Highest palm (smallest y, shoulder widths below the shoulder line). */
  peakY: number;
  /** Palm path inside the signing space (shoulder widths). */
  path: number;
  /** Started by moving on from a hold (no rest before it). */
  afterHold: boolean;
}

export type SegEvent =
  | { type: "start" }
  | { type: "sign"; frames: FrameObs[]; reason: "gap" | "hold" | "max"; info: SignInfo }
  | { type: "utterance"; frames: FrameObs[]; bounds: [number, number][] }
  /** A segment that was not a sign (resting hands, hands going down after a hold). */
  | { type: "drop"; frames: FrameObs[]; why: "low" | "lowering" | "short" };

type Phase = "idle" | "signing" | "held";

export class Segmenter {
  opts: SegmenterOptions;
  phase: Phase = "idle";
  private buf: FrameObs[] = [];
  private pre: FrameObs[] = [];
  private utter: FrameObs[] = [];
  private utterOpen = false;
  private activeRun = 0;
  private lastActiveT = 0;
  private stillSince = 0;
  private path = 0;
  private last: QuickFrame | null = null;
  private speed = 0;
  private peakY = Infinity;
  private firstY = NaN;
  private lastY = NaN;
  private afterHold = false;
  /** Sign spans inside the open utterance (stream times). */
  private spans: [number, number][] = [];

  constructor(opts: Partial<SegmenterOptions> = {}) {
    this.opts = { ...DEFAULT_SEGMENTER, ...opts };
  }

  reset(): void {
    this.phase = "idle";
    this.buf = [];
    this.pre = [];
    this.utter = [];
    this.utterOpen = false;
    this.activeRun = 0;
    this.path = 0;
    this.last = null;
    this.speed = 0;
    this.spans = [];
  }

  /** Smoothed palm speed (shoulder widths / s) for the live meter. */
  get palmSpeed(): number {
    return this.speed;
  }

  /** 0..1 progress of a hold that will end the current sign. */
  holdProgress(t: number): number {
    if (this.phase !== "signing" || this.path < this.opts.movedPath || !this.opts.holdMs || !this.stillSince) return 0;
    return Math.min(1, (t - this.stillSince) / this.opts.holdMs);
  }

  push(frame: FrameObs, q: QuickFrame): SegEvent[] {
    const o = this.opts;
    const out: SegEvent[] = [];
    const active = q.present && (q.y < o.restY || (q.y2 !== null && q.y2 < o.restY));
    // speed of the (dominant) palm
    if (this.last && this.last.present && q.present) {
      const dt = Math.max(1, q.t - this.last.t) / 1000;
      const v = Math.hypot(q.x - this.last.x, q.y - this.last.y) / dt;
      this.speed = this.speed * 0.6 + v * 0.4;
      if (this.phase === "signing") this.path += Math.hypot(q.x - this.last.x, q.y - this.last.y);
    } else if (!q.present) {
      this.speed = 0;
    }
    this.last = q;

    if (this.utterOpen) this.utter.push(frame);

    if (this.phase === "idle" || this.phase === "held") {
      if (active) {
        this.activeRun++;
        this.lastActiveT = q.t;
      } else this.activeRun = 0;
      const resume = this.phase === "held" ? this.speed > o.stillSpeed * 2.2 : this.activeRun >= o.startFrames;
      if (this.phase === "held" && !active && q.t - this.lastActiveT >= o.endGapMs) this.phase = "idle";
      if (resume && active) {
        this.afterHold = this.phase === "held";
        this.phase = "signing";
        this.buf = [...this.pre, frame];
        this.path = 0;
        this.stillSince = 0;
        this.peakY = Math.min(q.y, q.y2 ?? Infinity);
        this.firstY = q.y;
        this.lastY = q.y;
        if (!this.utterOpen) {
          this.utterOpen = true;
          this.utter = [...this.pre, frame];
          this.spans = [];
        }
        out.push({ type: "start" });
      } else {
        this.pre.push(frame);
        if (this.pre.length > o.preRoll) this.pre.shift();
        if (this.utterOpen && !active && q.t - this.lastActiveT >= o.utteranceGapMs) {
          out.push({ type: "utterance", frames: trimTail(this.utter), bounds: this.spans });
          this.utterOpen = false;
          this.utter = [];
          this.spans = [];
        }
      }
      return out;
    }

    // signing
    this.buf.push(frame);
    if (active) {
      this.lastActiveT = q.t;
      this.peakY = Math.min(this.peakY, q.y, q.y2 ?? Infinity);
      this.lastY = q.y;
    }
    const dur = q.t - this.buf[0].t;
    if (this.speed < o.stillSpeed && active) {
      if (!this.stillSince) this.stillSince = q.t;
    } else this.stillSince = 0;
    let reason: "gap" | "hold" | "max" | null = null;
    if (!active && q.t - this.lastActiveT >= o.endGapMs) reason = "gap";
    else if (o.holdMs && this.path >= o.movedPath && this.stillSince && q.t - this.stillSince >= o.holdMs) reason = "hold";
    else if (dur >= o.maxMs) reason = "max";
    if (reason) {
      const frames = reason === "gap" ? trimTail(this.buf) : this.buf;
      const len = frames.length ? frames[frames.length - 1].t - frames[0].t : 0;
      const info: SignInfo = { reason, peakY: this.peakY, path: this.path, afterHold: this.afterHold };
      const activeMs = this.lastActiveT - frames[0].t;
      const drop = dropWhy(info, this.lastY - this.firstY, activeMs, len, o);
      this.phase = reason === "gap" ? "idle" : "held";
      this.buf = [];
      this.pre = [];
      this.activeRun = 0;
      this.stillSince = 0;
      if (drop) out.push({ type: "drop", frames, why: drop });
      else {
        out.push({ type: "sign", frames, reason, info });
        this.spans.push([frames[0].t, frames[frames.length - 1].t]);
      }
    }
    return out;
  }

  /** Close whatever is open (stop button): returns the pending sign and utterance. */
  flush(): SegEvent[] {
    const out: SegEvent[] = [];
    if (this.phase === "signing" && this.buf.length > 2) {
      const frames = trimTail(this.buf);
      const info: SignInfo = { reason: "gap", peakY: this.peakY, path: this.path, afterHold: this.afterHold };
      const len = frames.length ? frames[frames.length - 1].t - frames[0].t : 0;
      if (frames.length > 2 && !dropWhy(info, this.lastY - this.firstY, this.lastActiveT - frames[0].t, len, this.opts)) {
        out.push({ type: "sign", frames, reason: "gap", info });
        this.spans.push([frames[0].t, frames[frames.length - 1].t]);
      }
    }
    if (this.utterOpen && this.utter.length > 2) out.push({ type: "utterance", frames: trimTail(this.utter), bounds: this.spans });
    this.reset();
    return out;
  }
}

/** Why a closed segment is not a sign, or null when it is one (exported for the tests). */
export function dropWhy(info: SignInfo, dy: number, activeMs: number, len: number, o: SegmenterOptions): "low" | "lowering" | "short" | null {
  if (len < o.minMs) return "short";
  if (info.peakY > o.raiseY) return "low";
  if (info.afterHold && info.reason === "gap" && activeMs <= o.lowerMaxMs && dy > 0 && dy >= o.lowerShare * info.path) return "lowering";
  return null;
}

function trimTail(frames: FrameObs[]): FrameObs[] {
  let b = frames.length;
  while (b > 0 && frames[b - 1].hands.length === 0) b--;
  return frames.slice(0, b);
}
