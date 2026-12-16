// Crowd benchmark on REAL landmark clips (test split, signers / videos never seen in training):
// a second person, signing a different sign at the same time, is added to every clip, and the
// trained model reads the result three ways:
//
//   clean        the signer alone (upper bound)
//   old          what the app did before target.ts: one pose (MediaPipe returns one person; both
//                cases are shown: the signer's or the bystander's) and the two most confident hands
//                in the picture, whoever they belong to
//   tracked      target.ts: every person and hand, the tracker picks the signer
//
// Scenarios: "side" = a smaller person (0.55-0.8x) beside the signer; "close" = a person as large as
// the signer (0.9-1.1x) beside them. People's order and hand confidences are random per frame, as
// MediaPipe gives no order. This tests the selection logic on real movement; it does not re-run
// MediaPipe on a real crowded picture (hands overlapping, people hiding each other).
//
//   python scripts/sign/export_frames.py --index <test index> --out clips.json
//   node web/tests/crowd_bench.ts --clips clips.json --model models/sign/vsl_basic.onnx [--lang vi]

import { readFileSync, writeFileSync } from "node:fs";
import { type ModelMeta, NeuralRecognizer, conceptForLabel } from "../src/sign/neural.ts";
import { type Detections, SignerTracker } from "../src/sign/target.ts";
import type { FrameObs, HandObs } from "../src/sign/types.ts";
import type { Lang } from "../src/sign/lexicon.ts";

const argv = process.argv.slice(2);
const arg = (k: string, d: string) => {
  const i = argv.indexOf(k);
  return i >= 0 ? argv[i + 1] : d;
};
const CLIPS = arg("--clips", "");
const MODEL = arg("--model", "");
const LANG = arg("--lang", "vi") as Lang;
const OUT = arg("--out", "");

interface Clip {
  label: string;
  signer?: string;
  frames: FrameObs[];
}

function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

const LSH = 5;
const RSH = 6;

/** Median shoulder midpoint and width of a clip, in its own pixels. */
function bodyOf(c: Clip): { mx: number; my: number; u: number } | null {
  const xs: number[] = [];
  const ys: number[] = [];
  const us: number[] = [];
  for (const f of c.frames) {
    if (!f.pose) continue;
    const a = f.pose[LSH];
    const b = f.pose[RSH];
    xs.push(((a[0] + b[0]) / 2) * f.w);
    ys.push(((a[1] + b[1]) / 2) * f.h);
    us.push(Math.hypot((a[0] - b[0]) * f.w, (a[1] - b[1]) * f.h));
  }
  if (!us.length) return null;
  const med = (v: number[]) => [...v].sort((p, q) => p - q)[v.length >> 1];
  return { mx: med(xs), my: med(ys), u: med(us) };
}

/** The bystander clip's frame `i` placed in the signer's picture. */
function place(d: Clip, db: { mx: number; my: number; u: number }, i: number, tf: { w: number; h: number; cx: number; cy: number; u: number }): { pose: number[][] | null; hands: HandObs[] } {
  const f = d.frames[i % d.frames.length];
  const k = tf.u / db.u;
  const map = (p: number[]): number[] => {
    const x = (p[0] * f.w - db.mx) * k + tf.cx;
    const y = (p[1] * f.h - db.my) * k + tf.cy;
    return p.length > 2 ? [x / tf.w, y / tf.h, (p[2] * f.w * k) / tf.w] : [x / tf.w, y / tf.h];
  };
  return {
    pose: f.pose ? f.pose.map(map) : null,
    hands: f.hands.map((h) => ({ ...h, lm: h.lm.map(map) })),
  };
}

function shuffle<T>(a: T[], r: () => number): T[] {
  const b = [...a];
  for (let i = b.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [b[i], b[j]] = [b[j], b[i]];
  }
  return b;
}

interface Built {
  clean: FrameObs[];
  oldSigner: FrameObs[];
  oldOther: FrameObs[];
  tracked: FrameObs[];
  trackedRight: number;
  trackedFrames: number;
  /** Frames where a bystander's hand reached the recogniser / a signer's hand was lost. */
  foreign: number;
  lost: number;
}

function build(c: Clip, d: Clip, scenario: "side" | "close", r: () => number): Built | null {
  const cb = bodyOf(c);
  const dbb = bodyOf(d);
  if (!cb || !dbb) return null;
  const w = c.frames[0].w;
  const h = c.frames[0].h;
  const scale = scenario === "side" ? 0.55 + 0.25 * r() : 0.9 + 0.2 * r();
  const u = cb.u * scale;
  // the side with more room; shoulder midpoints ~1.3-1.6 signer shoulder widths apart
  const dir = cb.mx > w / 2 ? -1 : 1;
  const cx = cb.mx + dir * cb.u * (1.3 + 0.3 * r());
  const cy = cb.my + (scenario === "side" ? 0.15 : 0.05) * cb.u;
  const tf = { w, h, cx, cy, u };
  const tr = new SignerTracker();
  const out: Built = { clean: [], oldSigner: [], oldOther: [], tracked: [], trackedRight: 0, trackedFrames: 0, foreign: 0, lost: 0 };
  const start = Math.floor(r() * d.frames.length);
  c.frames.forEach((f, i) => {
    const o = place(d, dbb, start + i, tf);
    const mine = f.hands.map((hd) => ({ ...hd, score: 0.82 + 0.13 * r() }));
    const theirs = o.hands.map((hd) => ({ ...hd, score: 0.82 + 0.17 * r() }));
    const all = [...mine, ...theirs];
    const top2 = [...all].sort((a, b) => b.score - a.score).slice(0, 2);
    out.clean.push(f);
    out.oldSigner.push({ ...f, hands: top2 });
    out.oldOther.push({ ...f, hands: top2, pose: o.pose ? o.pose.map((p) => [p[0], p[1]]) : f.pose });
    // the engine's view: every person (pose with visibility) and hand, in no particular order
    const persons: { pose: number[][]; me: boolean }[] = [];
    if (f.pose) persons.push({ pose: f.pose.map((p) => [p[0], p[1], 0.99]), me: true });
    if (o.pose) persons.push({ pose: o.pose.map((p) => [p[0], p[1], 0.99]), me: false });
    const order = shuffle(persons, r);
    const det: Detections = { t: f.t, w, h, persons: order.map((p) => p.pose), hands: shuffle(all, r) };
    const res = tr.update(det);
    out.tracked.push(res.frame);
    if (f.hands.length || f.pose) {
      out.trackedFrames++;
      if (res.target >= 0 && order[res.target].me) out.trackedRight++;
      const lmOf = (h: HandObs) => h.lm;
      const mineLm = new Set(mine.map(lmOf));
      if (res.frame.hands.some((h) => !mineLm.has(h.lm))) out.foreign++;
      if (res.frame.hands.filter((h) => mineLm.has(h.lm)).length < mine.length) out.lost++;
    }
  });
  return out;
}

async function main(): Promise<void> {
  if (!CLIPS || !MODEL) throw new Error("--clips and --model are required");
  const raw = JSON.parse(readFileSync(CLIPS, "utf8"));
  const clips: Clip[] = (Array.isArray(raw) ? raw : raw.clips).filter((c: Clip) => c.frames.length > 4);
  const meta: ModelMeta = JSON.parse(readFileSync(MODEL.replace(/\.onnx$/, ".json"), "utf8"));
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(MODEL), { executionProviders: ["wasm"] });
  const nn = NeuralRecognizer.fromSession(ort as unknown as typeof import("onnxruntime-web"), session, meta, LANG);
  const r = rng(7);
  const report: Record<string, Record<string, number>> = {};
  for (const scenario of ["side", "close"] as const) {
    const right = { clean: 0, oldSigner: 0, oldOther: 0, tracked: 0 };
    let n = 0;
    let trackRight = 0;
    let trackFrames = 0;
    let foreign = 0;
    let lost = 0;
    for (let i = 0; i < clips.length; i++) {
      const c = clips[i];
      // a bystander signing something else
      let j = Math.floor(r() * clips.length);
      for (let k = 0; k < 20 && (clips[j].label === c.label || j === i); k++) j = Math.floor(r() * clips.length);
      const b = build(c, clips[j], scenario, r);
      if (!b) continue;
      const truth = conceptForLabel(c.label, LANG);
      const recs = await nn.classifyMany([b.clean, b.oldSigner, b.oldOther, b.tracked]);
      const ok = (k: number) => (recs[k].nbest[0]?.concept === truth ? 1 : 0);
      right.clean += ok(0);
      right.oldSigner += ok(1);
      right.oldOther += ok(2);
      right.tracked += ok(3);
      trackRight += b.trackedRight;
      trackFrames += b.trackedFrames;
      foreign += b.foreign;
      lost += b.lost;
      n++;
    }
    const pct = (v: number) => Math.round((1000 * v) / Math.max(1, n)) / 10;
    report[scenario] = {
      clips: n,
      clean: pct(right.clean),
      old_signer_pose: pct(right.oldSigner),
      old_bystander_pose: pct(right.oldOther),
      tracked: pct(right.tracked),
      frames_on_signer: Math.round((1000 * trackRight) / Math.max(1, trackFrames)) / 10,
      frames_with_bystander_hand: Math.round((1000 * foreign) / Math.max(1, trackFrames)) / 10,
      frames_missing_signer_hand: Math.round((1000 * lost) / Math.max(1, trackFrames)) / 10,
    };
    console.log(scenario, JSON.stringify(report[scenario]));
  }
  if (OUT) writeFileSync(OUT, JSON.stringify({ model: meta.pack, clips: CLIPS, report }, null, 1));
}

void main();
