// Continuous-signing benchmark on REAL landmark clips (signers never seen in training):
// clips of one signer are joined into 3-sign sentences and played through the same segmenter,
// trained model and sentence policy as the sign screen; the tokens are scored against the
// truth with an edit distance (substitutions, deletions, insertions).
//
//   python <export script> -> clips.json  (FrameObs clips: {clips: [{label, signer, frames}]})
//   node web/tests/stream_bench.ts --clips clips.json [--model models/sign/vsl_basic.onnx] [--policy old|new]
//
// Scenarios (how the signer moves between signs):
//   rest    the hands go down to rest between signs (the clips as recorded)
//   hold    after each sign the hand holds still ~0.7 s, then goes down (the "hold then lower" habit)
//   fluent  no rest: the end of one sign moves straight into the next (~0.2 s transition)

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { type BodyFrame, bodyFrameOf, poseBody, quickFrame } from "../src/sign/features.ts";
import { decode, phrasePrior, splitUtteranceBatch } from "../src/sign/decoder.ts";
import { CONCEPTS } from "../src/sign/lexicon.ts";
import { type ModelMeta, NeuralRecognizer, conceptForLabel } from "../src/sign/neural.ts";
import { Segmenter } from "../src/sign/segmenter.ts";
// stream.ts is imported lazily so the old policy runs on its own
import type { Candidate, FrameObs, HandObs } from "../src/sign/types.ts";

const argv = process.argv.slice(2);
const arg = (k: string, d: string) => {
  const i = argv.indexOf(k);
  return i >= 0 ? argv[i + 1] : d;
};
const CLIPS = arg("--clips", "");
const MODEL = arg("--model", fileURLToPath(new URL("../../models/sign/vsl_basic.onnx", import.meta.url)));
const POLICY = arg("--policy", "new");
const PER = Number(arg("--per", "3"));
const ONLY = arg("--scenario", "");

interface Clip {
  label: string;
  signer: string;
  frames: FrameObs[];
}

// ------------------------------------------------------------ body tracking (as live.ts)
function tracker() {
  let body: BodyFrame | null = null;
  return (f: FrameObs): BodyFrame => {
    const pb = poseBody(f, "R");
    if (pb) {
      const b = body;
      body = b && b.fromPose ? { ox: b.ox * 0.8 + pb.ox * 0.2, oy: b.oy * 0.8 + pb.oy * 0.2, unit: b.unit * 0.8 + pb.unit * 0.2, fromPose: true } : pb;
    } else if (!body || (!body.fromPose && f.hands.length)) body = bodyFrameOf([f], "R");
    return body;
  };
}

// ------------------------------------------------------------ scenarios
const RESTY = 1.45;
function activeIdx(frames: FrameObs[]): number[] {
  const tr = tracker();
  const out: number[] = [];
  frames.forEach((f, i) => {
    const q = quickFrame(f, "R", tr(f));
    if (q.present && (q.y < RESTY || (q.y2 !== null && q.y2 < RESTY))) out.push(i);
  });
  return out;
}
const step = (fr: FrameObs[]) => (fr.length > 1 ? (fr[fr.length - 1].t - fr[0].t) / (fr.length - 1) : 66);

function jitter(h: HandObs, k: number): HandObs {
  const s = Math.sin(k * 12.9898) * 43758.5453;
  const e = (s - Math.floor(s) - 0.5) * 0.003;
  return { ...h, lm: h.lm.map(([x, y, z]) => [x + e, y - e, z] as [number, number, number]) };
}
function lerpHands(a: FrameObs, b: FrameObs, u: number): HandObs[] {
  return b.hands.map((hb) => {
    const ha = a.hands.find((h) => h.side === hb.side);
    if (!ha) return hb;
    return { ...hb, lm: hb.lm.map((p, j) => [ha.lm[j][0] + (p[0] - ha.lm[j][0]) * u, ha.lm[j][1] + (p[1] - ha.lm[j][1]) * u, ha.lm[j][2] + (p[2] - ha.lm[j][2]) * u] as [number, number, number]) };
  });
}

/** Active span (first .. last frame with a hand in the signing space) of each sign, stream time. */
let TRUTH: [number, number][] = [];
function sentence(clips: Clip[], kind: "rest" | "hold" | "fluent"): FrameObs[] {
  const out: FrameObs[] = [];
  TRUTH = [];
  let t = 0;
  const push = (f: FrameObs, dt: number) => {
    out.push({ ...f, t });
    t += dt;
  };
  clips.forEach((c, ci) => {
    const dt = step(c.frames);
    const act = activeIdx(c.frames);
    let fr = c.frames;
    if (kind === "fluent" && act.length) {
      const a = ci === 0 ? 0 : Math.max(0, act[0] - 1);
      const b = ci === clips.length - 1 ? fr.length - 1 : Math.min(fr.length - 1, act[act.length - 1] + 1);
      fr = fr.slice(a, b + 1);
      const prev = out[out.length - 1];
      if (prev && prev.hands.length && fr[0].hands.length) {
        for (let k = 1; k <= 3; k++) push({ ...fr[0], hands: lerpHands(prev, fr[0], k / 4) }, dt);
      }
    }
    const holdAt = kind === "hold" && ci < clips.length - 1 && act.length ? act[act.length - 1] : -1;
    const actSet = new Set(activeIdx(fr));
    let a0 = -1;
    let a1 = -1;
    fr.forEach((f, i) => {
      if (actSet.has(i)) {
        if (a0 < 0) a0 = t;
        a1 = t;
      }
      push(f, dt);
      if (i === holdAt) for (let k = 0; k < Math.round(700 / dt); k++) push({ ...f, hands: f.hands.map((h) => jitter(h, k)) }, dt);
    });
    if (a0 >= 0) TRUTH.push([a0, a1]);
  });
  // hands down long enough to close the sentence
  const last = out[out.length - 1];
  for (let k = 0; k < 40; k++) push({ ...last, hands: [] }, 66);
  return out;
}

// ------------------------------------------------------------ the app's policy before 14/12
interface Tok {
  concept: string;
  alts: Candidate[];
}
/** --old-seg <file>: the segmenter before 14/12/2026 (kept outside the app) for before/after. */
const OLD_SEG = arg("--old-seg", "");
async function runOld(frames: FrameObs[], nn: NeuralRecognizer): Promise<{ toks: string[]; segs: number }> {
  const prior = phrasePrior(CONCEPTS.length);
  const seg: Segmenter = OLD_SEG ? new (await import(pathToFileURL(OLD_SEG).href)).Segmenter() : new Segmenter();
  const tr = tracker();
  let items: Tok[] = [];
  let uttStart: number | null = null;
  let segs = 0;
  const redecode = (l: Tok[]) => {
    if (l.length < 2) return l;
    const best = decode(l.map((t) => t.alts), prior);
    return l.map((t, k) => ({ ...t, concept: best[k] || t.concept }));
  };
  for (const f of frames) {
    const body = tr(f);
    for (const ev of seg.push(f, quickFrame(f, "R", body))) {
      if (ev.type === "start") {
        if (uttStart === null) uttStart = items.length;
      } else if (ev.type === "sign") {
        segs++;
        const rec = await nn.classify(ev.frames);
        if (DUMP) dump(ev.frames, ev.reason, rec, body);
        if (!rec.nbest.length || rec.rejected) continue;
        if (process.env.MERGE && ev.info.afterHold && items.length > (uttStart ?? 0) && items[items.length - 1].alts[0].concept === rec.nbest[0].concept) continue;
        items = redecode([...items, { concept: rec.nbest[0].concept, alts: rec.nbest }]);
      } else if (ev.type === "utterance") {
        const from = uttStart ?? items.length;
        uttStart = null;
        const dur = ev.frames.length ? ev.frames[ev.frames.length - 1].t - ev.frames[0].t : 0;
        if (process.env.NOSPLIT || items.length - from > 1 || dur < 1700) continue;
        const res = await splitUtteranceBatch(ev.frames, (s) => nn.classifyBatch(s), nn.threshold(), "R", body, undefined, prior);
        const good = res.segments.filter((s) => s.rec.nbest.length && !s.rec.rejected);
        if (good.length >= 2) items = redecode([...items.slice(0, from), ...good.map((s) => ({ concept: s.rec.nbest[0].concept, alts: s.rec.nbest }))]);
      }
    }
  }
  return { toks: items.map((t) => t.concept), segs };
}

async function runNew(frames: FrameObs[], nn: NeuralRecognizer): Promise<{ toks: string[]; segs: number }> {
  const { decodeSentence, DEFAULT_SENTENCE } = await import("../src/sign/stream.ts");
  const opts = { ...DEFAULT_SENTENCE, ...(process.env.SENT ? JSON.parse(process.env.SENT) : {}) };
  const prior = phrasePrior(CONCEPTS.length);
  const seg = new Segmenter();
  const tr = tracker();
  let items: Tok[] = [];
  let uttFrom = 0;
  let live: { frames: FrameObs[]; info: any; rec: any }[] = [];
  let segs = 0;
  const redecode = (l: Tok[]) => {
    if (l.length < 2) return l;
    const best = decode(l.map((t) => t.alts), prior);
    return l.map((t, k) => ({ ...t, concept: best[k] || t.concept }));
  };
  for (const f of frames) {
    const body = tr(f);
    for (const ev of seg.push(f, quickFrame(f, "R", body))) {
      if (ev.type === "start") {
        if (!live.length) uttFrom = items.length;
      } else if (ev.type === "sign") {
        segs++;
        const rec = await nn.classify(ev.frames);
        live.push({ frames: ev.frames, info: ev.info, rec });
        if (rec.nbest.length && !rec.rejected) items = redecode([...items, { concept: rec.nbest[0].concept, alts: rec.nbest }]);
      } else if (ev.type === "utterance") {
        if (live.length && !process.env.LIVEONLY) {
          const dec = await decodeSentence(ev.frames, live, (c) => nn.classifyMany(c), "R", body, opts);
          const good = dec.filter((d) => d.rec.nbest.length && !d.rec.rejected);
          items = redecode([...items.slice(0, uttFrom), ...good.map((d) => ({ concept: d.rec.nbest[0].concept, alts: d.rec.nbest }))]);
        }
        live = [];
      }
    }
  }
  return { toks: items.map((t) => t.concept), segs };
}

// ------------------------------------------------------------ segment diagnostics
const DUMP = argv.includes("--dump");
const ROWS: Record<string, number | string>[] = [];
function dump(frames: FrameObs[], reason: string, rec: { nbest: Candidate[] }, body: BodyFrame) {
  const t0 = frames[0].t;
  const t1 = frames[frames.length - 1].t;
  let ov = 0;
  for (const [a, b] of TRUTH) ov = Math.max(ov, Math.min(b, t1) - Math.max(a, t0));
  const q = frames.map((f) => quickFrame(f, "R", body));
  const act = q.filter((x) => x.present && (x.y < RESTY || (x.y2 !== null && x.y2 < RESTY)));
  let path = 0;
  for (let k = 1; k < act.length; k++) path += Math.hypot(act[k].x - act[k - 1].x, act[k].y - act[k - 1].y);
  const dy = act.length ? act[act.length - 1].y - act[0].y : 0;
  ROWS.push({
    real: ov / Math.max(1, t1 - t0) >= 0.5 ? 1 : 0,
    reason,
    dur: t1 - t0,
    act: act.length ? act[act.length - 1].t - act[0].t : 0,
    path: +path.toFixed(2),
    dy: +dy.toFixed(2),
    minY: +Math.min(...act.map((x) => x.y)).toFixed(2),
    p: +(rec.nbest[0]?.p ?? 0).toFixed(3),
    top: rec.nbest[0]?.concept ?? "",
  });
}

// ------------------------------------------------------------ scoring
function align(ref: string[], hyp: string[]): { s: number; d: number; i: number } {
  const n = ref.length;
  const m = hyp.length;
  const D = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: m + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1));
  let i = n;
  let j = m;
  const r = { s: 0, d: 0, i: 0 };
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) {
      if (ref[i - 1] !== hyp[j - 1]) r.s++;
      i--;
      j--;
    } else if (i > 0 && D[i][j] === D[i - 1][j] + 1) {
      r.d++;
      i--;
    } else {
      r.i++;
      j--;
    }
  }
  return r;
}

async function main() {
  if (!CLIPS) throw new Error("--clips <clips.json> is required");
  const raw = JSON.parse(readFileSync(CLIPS, "utf8"));
  const data: { clips: Clip[] } = Array.isArray(raw) ? { clips: raw } : raw; // export_frames.py writes a list
  const meta: ModelMeta = JSON.parse(readFileSync(MODEL.replace(/\.onnx$/, ".json"), "utf8"));
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(MODEL), { executionProviders: ["wasm"] });
  const nn = NeuralRecognizer.fromSession(ort as unknown as typeof import("onnxruntime-web"), session, meta, "vi");
  const bySigner = new Map<string, Clip[]>();
  for (const c of data.clips) bySigner.set(c.signer, [...(bySigner.get(c.signer) ?? []), c]);
  const groups: Clip[][] = [];
  for (const cl of bySigner.values()) for (let k = 0; k + PER <= cl.length; k += PER) groups.push(cl.slice(k, k + PER));
  // isolated accuracy of the same clips (upper bound for the sentences)
  let iso = 0;
  for (const c of data.clips) {
    const r = await nn.classify(c.frames);
    if (r.nbest[0]?.concept === conceptForLabel(c.label, "vi")) iso++;
  }
  console.log(`model ${MODEL.split(/[\\/]/).pop()} · ${data.clips.length} clips, ${bySigner.size} unseen signers · isolated top-1 ${((iso / data.clips.length) * 100).toFixed(1)}%`);
  console.log(`policy ${POLICY} · ${groups.length} sentences × ${PER} signs\n`);
  console.log("scenario | segments/sign | tokens/sign | correct | sub | del | ins | WER | exact sentences");
  console.log("---|---|---|---|---|---|---|---|---");
  for (const kind of ["rest", "hold", "fluent"] as const) {
    if (ONLY && ONLY !== kind) continue;
    const tot = { n: 0, segs: 0, toks: 0, s: 0, d: 0, i: 0, exact: 0 };
    for (const g of groups) {
      const ref = g.map((c) => conceptForLabel(c.label, "vi"));
      const frames = sentence(g, kind);
      const r = POLICY === "old" ? await runOld(frames, nn) : await runNew(frames, nn);
      const a = align(ref, r.toks);
      tot.n += ref.length;
      tot.segs += r.segs;
      tot.toks += r.toks.length;
      tot.s += a.s;
      tot.d += a.d;
      tot.i += a.i;
      if (!a.s && !a.d && !a.i) tot.exact++;
      if (argv.includes("--show")) console.log(`  ${kind} ref [${ref.join(" ")}] hyp [${r.toks.join(" ")}] segs ${r.segs}`);
    }
    const pc = (x: number) => `${((x / tot.n) * 100).toFixed(1)}%`;
    console.log(
      `${kind} | ${(tot.segs / tot.n).toFixed(2)} | ${(tot.toks / tot.n).toFixed(2)} | ${pc(tot.n - tot.s - tot.d)} | ${pc(tot.s)} | ${pc(tot.d)} | ${pc(tot.i)} | ${pc(tot.s + tot.d + tot.i)} | ${tot.exact}/${groups.length}`,
    );
  }
}

void main().then(() => {
  if (DUMP) writeFileSync(arg("--dump-out", "segments.json"), JSON.stringify(ROWS));
});
