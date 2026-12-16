// The live loop of the sign screen: camera (or a simulated signer) → landmarks → body frame →
// segmenter / letter / number recognisers → callbacks, plus the overlay drawing and honest
// performance numbers (frames per second and milliseconds actually measured).

import type { SignClassifier } from "./classifier.ts";
import { type BodyFrame, type Dominant, bodyFrameOf, handPoints, assignRoles, poseBody, quickFrame } from "./features.ts";
import { palmCenter, palmSize } from "./geometry.ts";
import { HoldCommitter, type LetterClassifier, countFrame } from "./handshape.ts";
import { drawFrame, fitCanvas } from "./overlay.ts";
import { Segmenter, type SignInfo } from "./segmenter.ts";
import { LandmarkEngine, type EngineInfo } from "./engine.ts";
import { type NeuralRecognizer, fuse } from "./neural.ts";
import { type Detections, SignerTracker } from "./target.ts";
import type { FrameObs, HandObs, Recognition } from "./types.ts";

export type InputMode = "words" | "letters" | "numbers";
export type Framing = "ok" | "no-body" | "too-close" | "too-far" | "no-hands" | "off";

export interface LiveView {
  running: boolean;
  loading: boolean;
  error: string;
  engine: EngineInfo | null;
  fps: number;
  handMs: number;
  poseMs: number;
  hands: number;
  framing: Framing;
  phase: "idle" | "signing" | "held";
  hold: number;
  /** Live letter / number under the hand (letters and numbers modes). */
  current: { label: string; p: number; progress: number } | null;
  capturing: boolean;
  simulated: boolean;
  /** People in the picture and whether the signer was pinned by a tap (target.ts). */
  people: number;
  locked: boolean;
}

export interface LiveCallbacks {
  onStart?: () => void;
  onSign?: (rec: Recognition, frames: FrameObs[], body: BodyFrame, info: SignInfo) => void;
  onUtterance?: (frames: FrameObs[], body: BodyFrame) => void;
  onLetter?: (letter: string) => void;
  onNumber?: (n: number) => void;
}

let shared: Promise<LandmarkEngine> | null = null;
let users = 0;

function acquireEngine(): Promise<LandmarkEngine> {
  users++;
  if (!shared) {
    shared = LandmarkEngine.create(true);
    shared.catch(() => {
      shared = null;
    });
  }
  return shared;
}
function releaseEngine(): void {
  users = Math.max(0, users - 1);
  if (users === 0 && shared) {
    const p = shared;
    shared = null;
    void p.then((e) => e.close()).catch(() => undefined);
  }
}

type Source = () => HTMLVideoElement | HTMLImageElement | null;

export class SignLive {
  view: LiveView = {
    running: false,
    loading: false,
    error: "",
    engine: null,
    fps: 0,
    handMs: 0,
    poseMs: 0,
    hands: 0,
    framing: "off",
    phase: "idle",
    hold: 0,
    current: null,
    capturing: false,
    simulated: false,
    people: 0,
    locked: false,
  };
  mode: InputMode = "words";
  /** Follows one signer when several people are in the picture. */
  readonly tracker = new SignerTracker();
  private lastDet: Detections | null = null;
  private crowd: { others: number[][][]; otherHands: HandObs[] } = { others: [], otherHands: [] };
  dominant: Dominant = "R";
  mirror = true;
  classifier: SignClassifier | null = null;
  /** Trained recogniser of the current sign language (models/sign/<pack>.onnx), if installed. */
  neural: NeuralRecognizer | null = null;
  private queue: Promise<void> = Promise.resolve();
  letters: LetterClassifier | null = null;
  cb: LiveCallbacks = {};
  /** Called when a simulated performance has been played to the end. */
  onSimEnd: (() => void) | null = null;
  canvas: HTMLCanvasElement | null = null;
  lastFrame: FrameObs | null = null;

  private source: Source = () => null;
  private engine: LandmarkEngine | null = null;
  private acquired = false;
  private raf = 0;
  private body: BodyFrame | null = null;
  private seg = new Segmenter();
  private letterHold = new HoldCommitter();
  private numberHold = new HoldCommitter({ holdMs: 750, minP: 0.5 });
  private lastVideoTime = -1;
  private lastTick = 0;
  private sim: { frames: FrameObs[]; i: number; t0: number; base: number } | null = null;
  private capture: { resolve: (f: FrameObs[] | null) => void; kind: "sign" | "letter"; frames: FrameObs[]; until: number; stableSince: number } | null = null;

  setSource(s: Source): void {
    this.source = s;
  }

  /** Start the loop. Without `needEngine` (simulated signer only) MediaPipe is not loaded. */
  async start(needEngine = true): Promise<void> {
    if (this.view.running) {
      if (!needEngine || this.engine) return;
      this.stop();
    }
    this.view = { ...this.view, running: true, loading: needEngine && !this.engine, error: "" };
    if (needEngine && !this.engine) {
      try {
        if (!this.acquired) {
          this.acquired = true;
          this.engine = await acquireEngine();
        }
        this.view = { ...this.view, loading: false, engine: this.engine?.info ?? null };
      } catch (e) {
        this.acquired = false;
        releaseEngine();
        this.view = { ...this.view, running: false, loading: false, error: `Không tải được bộ nhận diện bàn tay (${e instanceof Error ? e.message : String(e)}).` };
        return;
      }
    }
    if (!this.view.running) return;
    this.loop();
  }

  /** The user tapped the picture at (x, y), normalised and unmirrored: follow that person. */
  lockAt(x: number, y: number): boolean {
    if (!this.lastDet) return false;
    const ok = this.tracker.lockAt(x, y, this.lastDet);
    if (ok) {
      this.seg.reset();
      this.view = { ...this.view, locked: true };
    }
    return ok;
  }

  /** A tap on the overlay canvas (CSS pixels inside a cw x ch box, object-fit cover, mirrored
   *  like the camera picture). */
  lockAtCanvas(px: number, py: number, cw: number, ch: number): boolean {
    const d = this.lastDet;
    if (!d) return false;
    const s = Math.max(cw / d.w, ch / d.h);
    const xm = (px - (cw - d.w * s) / 2) / (d.w * s);
    const y = (py - (ch - d.h * s) / 2) / (d.h * s);
    return this.lockAt(this.mirror ? 1 - xm : xm, y);
  }

  unlock(): void {
    this.tracker.unlock();
    this.view = { ...this.view, locked: false };
  }

  stop(): void {
    this.tracker.reset();
    this.lastDet = null;
    this.view = { ...this.view, running: false, framing: "off", phase: "idle", current: null, people: 0, locked: false };
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.seg.reset();
    this.letterHold.reset();
    this.numberHold.reset();
    this.capture?.resolve(null);
    this.capture = null;
    const ctx = this.canvas && fitCanvas(this.canvas);
    ctx?.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  }

  dispose(): void {
    this.stop();
    this.sim = null;
    if (this.acquired) {
      this.acquired = false;
      this.engine = null;
      releaseEngine();
    }
  }

  resetSegmenter(): void {
    this.seg.reset();
    this.letterHold.reset();
    this.numberHold.reset();
  }

  /** Close the open sign / utterance now (e.g. the user pressed "Xong câu"). */
  flush(): void {
    const body = this.body;
    for (const ev of this.seg.flush()) this.handleSeg(ev, body);
  }

  /** Play recorded / simulated frames as if they came from the camera (real time). */
  simulate(frames: FrameObs[]): void {
    if (!frames.length) return;
    this.sim = { frames, i: 0, t0: performance.now(), base: frames[0].t };
    this.view = { ...this.view, simulated: true };
    if (!this.raf && this.view.running) this.loop();
  }

  get simulating(): boolean {
    return !!this.sim;
  }

  /** Record one example: a sign (until the hands drop or hold, max 5 s) or a letter (a
   *  steady hold of ~0.8 s). Resolves null when cancelled or timed out. */
  captureExample(kind: "sign" | "letter", timeoutMs = 6000): Promise<FrameObs[] | null> {
    this.capture?.resolve(null);
    this.seg.reset();
    return new Promise((resolve) => {
      this.capture = { resolve, kind, frames: [], until: performance.now() + timeoutMs, stableSince: 0 };
      this.view = { ...this.view, capturing: true };
    });
  }

  cancelCapture(): void {
    this.capture?.resolve(null);
    this.capture = null;
    this.view = { ...this.view, capturing: false };
  }

  private loop = (): void => {
    if (!this.view.running) return;
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    let frame: FrameObs | null = null;
    let handMs = 0;
    let poseMs = 0;
    if (this.sim) {
      const s = this.sim;
      const target = s.base + (now - s.t0);
      // every frame that is due is processed (a slow tick must not drop frames)
      while (s.i < s.frames.length && s.frames[s.i].t <= target) {
        const f = s.frames[s.i++];
        this.process({ ...f, t: now - (target - f.t) }, 0, 0, now);
      }
      if (s.i >= s.frames.length) {
        this.sim = null;
        this.view = { ...this.view, simulated: false };
        this.onSimEnd?.();
      }
    } else if (this.engine) {
      const src = this.source();
      if (src) {
        let r: ReturnType<LandmarkEngine["detect"]> = null;
        if (src instanceof HTMLVideoElement) {
          if (src.readyState >= 2 && src.currentTime !== this.lastVideoTime) {
            this.lastVideoTime = src.currentTime;
            r = this.engine.detect(src, now);
          }
        } else if (src.complete && src.naturalWidth && now - this.lastTick > 33) {
          r = this.engine.detect(src, now);
        }
        if (r) {
          // only the followed signer's body and hands reach the recogniser
          this.lastDet = r.det;
          const tr = this.tracker.update(r.det);
          if (tr.switched && this.seg.phase !== "idle") this.seg.reset();
          this.crowd = { others: tr.others, otherHands: tr.otherHands };
          this.view.people = tr.people;
          this.view.locked = tr.locked;
          [frame, handMs, poseMs] = [tr.frame, r.timing.handMs, r.timing.poseMs];
        }
      }
    }
    if (frame) this.process(frame, handMs, poseMs, now);
    if (this.capture && now > this.capture.until) {
      const c = this.capture;
      this.capture = null;
      this.view = { ...this.view, capturing: false };
      c.resolve(c.kind === "sign" && c.frames.length > 8 ? c.frames : null);
    }
  };

  private process(frame: FrameObs, handMs: number, poseMs: number, now: number): void {
    const dt = this.lastTick ? now - this.lastTick : 0;
    this.lastTick = now;
    this.lastFrame = frame;
    const v = this.view;
    if (dt > 0) v.fps = v.fps ? v.fps * 0.9 + (1000 / dt) * 0.1 : 1000 / dt;
    if (handMs) v.handMs = v.handMs ? v.handMs * 0.9 + handMs * 0.1 : handMs;
    if (poseMs) v.poseMs = v.poseMs ? v.poseMs * 0.9 + poseMs * 0.1 : poseMs;
    v.hands = frame.hands.length;

    const pb = poseBody(frame, this.dominant);
    if (pb) {
      const b = this.body;
      this.body = b && b.fromPose
        ? { ox: b.ox * 0.8 + pb.ox * 0.2, oy: b.oy * 0.8 + pb.oy * 0.2, unit: b.unit * 0.8 + pb.unit * 0.2, fromPose: true }
        : pb;
    } else if (!this.body || (!this.body.fromPose && frame.hands.length)) {
      this.body = bodyFrameOf([frame], this.dominant);
    }
    const body = this.body!;
    v.framing = !frame.pose
      ? frame.hands.length ? "no-body" : "no-hands"
      : body.unit / frame.w > 0.62 ? "too-close" : body.unit / frame.w < 0.16 ? "too-far" : frame.hands.length ? "ok" : "no-hands";

    const q = quickFrame(frame, this.dominant, body);
    if (this.capture) this.captureStep(frame, q.present, now, body);
    else if (this.mode === "words") {
      for (const ev of this.seg.push(frame, q)) this.handleSeg(ev, body);
      v.phase = this.seg.phase;
      v.hold = this.seg.holdProgress(q.t);
      v.current = null;
    } else {
      const { dom, non } = assignRoles(frame, this.dominant);
      const h = dom ?? non;
      const pts = h ? handPoints(h, frame, this.dominant) : null;
      const palm = pts ? palmCenter(pts) : null;
      const palmLen = pts ? palmSize(pts) : 1;
      if (this.mode === "letters") {
        const cands = this.letters?.classifyFrame(frame, this.dominant) ?? [];
        const r = this.letterHold.push(q.t, cands.map((c) => ({ label: c.letter, p: c.p })), palm, palmLen);
        v.current = r.current ? { label: r.current, p: r.p, progress: r.progress } : null;
        if (r.commit) this.cb.onLetter?.(r.commit);
      } else {
        const cnt = countFrame(frame, this.dominant);
        const r = this.numberHold.push(q.t, cnt ? [{ label: String(cnt.total), p: 0.92 }] : [], palm, palmLen);
        v.current = r.current ? { label: r.current, p: r.p, progress: r.progress } : null;
        if (r.commit) this.cb.onNumber?.(Number(r.commit));
      }
    }
    const canvas = this.canvas;
    if (canvas) {
      const ctx = fitCanvas(canvas);
      if (ctx) {
        const restLine = (body.oy + this.seg.opts.restY * body.unit) / frame.h;
        drawFrame(ctx, frame, {
          mirror: this.mirror,
          dominant: this.dominant,
          fit: "cover",
          restLine: this.mode === "words" ? restLine : null,
          others: this.sim ? undefined : this.crowd.others,
          otherHands: this.sim ? undefined : this.crowd.otherHands,
        });
      }
    }
  }

  /** Events are handled one after another (the trained model is async): a sentence's last
   *  sign always arrives before the sentence closes. */
  private handleSeg(ev: ReturnType<Segmenter["push"]>[number], body: BodyFrame | null): void {
    if (!body) return;
    this.queue = this.queue.then(() => this.handleOne(ev, body)).catch(() => undefined);
  }

  private async handleOne(ev: ReturnType<Segmenter["push"]>[number], body: BodyFrame): Promise<void> {
    if (ev.type === "start") this.cb.onStart?.();
    else if (ev.type === "sign") {
      const taught = this.classifier && this.classifier.size ? this.classifier.classify(ev.frames, this.dominant, body) : null;
      let neural: Recognition | null = null;
      if (this.neural) {
        try {
          neural = await this.neural.classify(ev.frames);
        } catch {
          neural = null;
        }
      }
      this.cb.onSign?.(fuse(taught, neural), ev.frames, body, ev.info);
    } else if (ev.type === "utterance") this.cb.onUtterance?.(ev.frames, body);
  }

  private captureStep(frame: FrameObs, present: boolean, now: number, body: BodyFrame): void {
    const c = this.capture!;
    if (c.kind === "sign") {
      const q = quickFrame(frame, this.dominant, body);
      for (const ev of this.seg.push(frame, q)) {
        if (ev.type === "sign") {
          this.capture = null;
          this.view = { ...this.view, capturing: false };
          c.resolve(ev.frames);
          return;
        }
      }
      this.view.phase = this.seg.phase;
      if (this.seg.phase !== "idle") c.frames.push(frame);
      return;
    }
    // letter: collect a steady hold
    if (!present) {
      c.frames = [];
      c.stableSince = 0;
      return;
    }
    c.frames.push(frame);
    if (!c.stableSince) c.stableSince = now;
    if (c.frames.length > 4) {
      const a = c.frames[c.frames.length - 5];
      const b = frame;
      const ha = assignRoles(a, this.dominant).dom ?? a.hands[0];
      const hb = assignRoles(b, this.dominant).dom ?? b.hands[0];
      if (ha && hb) {
        const pa = palmCenter(handPoints(ha, a, this.dominant));
        const pbb = palmCenter(handPoints(hb, b, this.dominant));
        const moved = Math.hypot(pa[0] - pbb[0], pa[1] - pbb[1]) / palmSize(handPoints(hb, b, this.dominant));
        if (moved > 0.35) {
          c.frames = c.frames.slice(-2);
          c.stableSince = now;
        }
      }
    }
    if (now - c.stableSince > 800 && c.frames.length >= 8) {
      this.capture = null;
      this.view = { ...this.view, capturing: false };
      c.resolve(c.frames.slice(-24));
    }
  }
}
