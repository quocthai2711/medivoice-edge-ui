// Multi-dimension benchmark of the sign recogniser on synthetic signers.
//   node web/tests/sign_bench.ts            all scenarios
//   node web/tests/sign_bench.ts --sweep    weight / option sweep on the hard set
//   node web/tests/sign_bench.ts --quick    small run
//
// Signer-independent protocol: examples are taught by 2 signers; testing uses OTHER signers who
// differ in size, place in the frame, speed and tempo profile, amplitude, personal location
// offset, finger laxness, handedness, camera roll, landmark noise, missed hand and pose
// detections. Synthetic only — real-sign accuracy comes from the app's leave-one-out report on
// examples recorded by real signers.

import { SignClassifier, type ClassifierOptions } from "../src/sign/classifier.ts";
import { DEFAULT_SPLIT, decode, phrasePrior, splitUtterance } from "../src/sign/decoder.ts";
import { DEFAULT_WEIGHTS } from "../src/sign/dtw.ts";
import { bodyFrameOf, quickFrame } from "../src/sign/features.ts";
import { Segmenter } from "../src/sign/segmenter.ts";
import { CONCEPTS, PHRASES } from "../src/sign/lexicon.ts";
import { performSentence, performSign, randomSigner, rng, vocabulary, type SignSpec, type Signer } from "../src/sign/synth.ts";
import type { FrameObs, SignTemplate } from "../src/sign/types.ts";

const args = new Set(process.argv.slice(2));
const QUICK = args.has("--quick");
const DIAG = args.has("--diag");
const DIRECT = !args.has("--approach");
const diag: string[] = [];
const splitMs: number[] = [];
const SPLIT = { ...DEFAULT_SPLIT, ...(process.env.SPLIT ? JSON.parse(process.env.SPLIT) : {}) };

interface Test {
  concept: string;
  frames: FrameObs[];
  dominant: "L" | "R";
  known: boolean;
}

function teachSet(specs: SignSpec[], teachers: Signer[], reps: number, seed: number, names?: string[]): SignTemplate[] {
  const out: SignTemplate[] = [];
  specs.forEach((spec, ci) =>
    teachers.forEach((sg, si) => {
      for (let k = 0; k < reps; k++) {
        out.push({ id: `t${ci}_${si}_${k}`, concept: names?.[ci] ?? `S${ci}`, kind: "sign", dominant: sg.dominant, source: "synthetic", signer: `T${si}`, created: 0, frames: performSign(spec, sg, seed * 100000 + ci * 1000 + si * 37 + k) });
      }
    }),
  );
  return out;
}

function buildIsolated(o: { signs: number; unseen: number; testers: number; reps: number; seed: number; hard: boolean; leftShare: number }) {
  const vocab = vocabulary(o.signs + o.unseen, o.seed * 13 + 5);
  const r = rng(o.seed * 977);
  const teachers = [randomSigner(r, { leftShare: 0 }), randomSigner(r, { leftShare: 0 })];
  const testers = Array.from({ length: o.testers }, () => randomSigner(r, { leftShare: o.leftShare, hard: o.hard }));
  const templates = teachSet(vocab.slice(0, o.signs), teachers, 3, o.seed);
  const tests: Test[] = [];
  testers.forEach((sg, si) =>
    vocab.forEach((spec, ci) => {
      const known = ci < o.signs;
      for (let k = 0; k < (known ? o.reps : 1); k++) {
        tests.push({ concept: known ? `S${ci}` : `U${ci}`, frames: performSign(spec, sg, o.seed * 7_000_000 + ci * 977 + si * 53 + k), dominant: sg.dominant, known });
      }
    }),
  );
  return { templates, tests, testers };
}

interface Score {
  /** Expected calibration error of the top-1 probability (10 bins). */
  ece: number;
  top1: number;
  top3: number;
  falseRej: number;
  unseenRej: number;
  ms: number;
}

function evaluate(clf: SignClassifier, tests: Test[], tweak?: (t: Test) => { frames: FrameObs[]; dominant: "L" | "R" }): Score {
  let n = 0;
  let top1 = 0;
  let top3 = 0;
  let fr = 0;
  let un = 0;
  let unRej = 0;
  let ms = 0;
  const bins = Array.from({ length: 10 }, () => ({ n: 0, conf: 0, ok: 0 }));
  for (const t of tests) {
    const x = tweak ? tweak(t) : t;
    const rec = clf.classify(x.frames, x.dominant);
    ms += rec.ms;
    if (!t.known) {
      un++;
      if (rec.rejected) unRej++;
      continue;
    }
    n++;
    const ok = rec.nbest[0]?.concept === t.concept;
    if (ok) top1++;
    if (rec.nbest.slice(0, 3).some((c) => c.concept === t.concept)) top3++;
    if (ok && rec.rejected) fr++;
    const p = rec.nbest[0]?.p ?? 0;
    const bin = bins[Math.min(9, Math.floor(p * 10))];
    bin.n++;
    bin.conf += p;
    if (ok) bin.ok++;
  }
  const ece = bins.reduce((a, b) => a + (b.n ? Math.abs(b.conf / b.n - b.ok / b.n) * (b.n / n) : 0), 0);
  return { ece, top1: top1 / n, top3: top3 / n, falseRej: fr / n, unseenRej: unRej / Math.max(1, un), ms: ms / tests.length };
}

const pct = (x: number) => `${(100 * x).toFixed(1)}%`.padStart(6);
function line(name: string, s: Score) {
  console.log(`${name.padEnd(34)} ECE ${pct(s.ece)}  top1 ${pct(s.top1)}  top3 ${pct(s.top3)}  falseRej ${pct(s.falseRej)}  unseenRej ${pct(s.unseenRej)}  ${s.ms.toFixed(1).padStart(5)} ms/sign`);
}

/** Phrase sentences performed fluently (no pause) or with pauses; gloss-level accuracy. */
function sentences(fluent: boolean, usePrior: boolean, seed = Number(process.env.SEED ?? 5), nSentences = QUICK ? 12 : 30) {
  const v = vocabulary(CONCEPTS.length, 2026 + seed);
  const spec: Record<string, SignSpec> = Object.fromEntries(CONCEPTS.map((c, i) => [c.id, v[i]]));
  const r = rng(seed * 101);
  const teachers = [randomSigner(r, { leftShare: 0 }), randomSigner(r, { leftShare: 0 })];
  const clf = new SignClassifier();
  clf.setTemplates(teachSet(CONCEPTS.map((c) => spec[c.id]), teachers, 3, seed + 1, CONCEPTS.map((c) => c.id)));
  const prior = phrasePrior(CONCEPTS.length);
  const forms = PHRASES.flatMap((p) => p.forms).filter((f) => f.length >= 2);
  let sentOk = 0;
  let glossN = 0;
  let glossErr = 0;
  for (let s = 0; s < nSentences; s++) {
    const form = forms[Math.floor(r() * forms.length)];
    const sg = randomSigner(r, { leftShare: 0, hard: true });
    const { frames } = performSentence(form.map((g) => spec[g]), sg, seed * 1000 + s, fluent ? 0 : 450, fluent && DIRECT);
    let segs: { nbest: { concept: string; p: number; d: number }[] }[];
    if (fluent) {
      const ts = performance.now();
      segs = splitUtterance(frames, clf, sg.dominant, bodyFrameOf(frames, sg.dominant), SPLIT, usePrior ? prior : null).segments.map((x) => x.rec);
      splitMs.push(performance.now() - ts);
    } else {
      // pauses: the app's own streaming segmenter
      const seg = new Segmenter();
      const body = bodyFrameOf(frames, sg.dominant);
      const tail = Array.from({ length: 70 }, (_, i) => ({ t: frames[frames.length - 1].t + (i + 1) * 33, w: sg.w, h: sg.h, hands: [], pose: frames[0].pose }));
      segs = [];
      for (const f of [...frames, ...tail]) {
        for (const ev of seg.push(f, quickFrame(f, sg.dominant, body))) if (ev.type === "sign") segs.push(clf.classify(ev.frames, sg.dominant, body));
      }
    }
    if (DIAG && segs.length !== form.length) diag.push(`${form.join(" ")}: ${segs.length} segments`);
    const got = usePrior ? decode(segs.map((x) => x.nbest), prior) : segs.map((x) => x.nbest[0]?.concept ?? "");
    if (got.join(" ") === form.join(" ")) sentOk++;
    else if (DIAG) diag.push(`want ${form.join(" ")} | got ${got.join(" ")}`);
    glossN += form.length;
    glossErr += editDistance(got, form);
  }
  if (splitMs.length) {
    splitMs.sort((x, y) => x - y);
    console.log(`  split time per utterance: median ${splitMs[splitMs.length >> 1].toFixed(0)} ms, max ${splitMs[splitMs.length - 1].toFixed(0)} ms`);
    splitMs.length = 0;
  }
  return { sentAcc: sentOk / nSentences, ger: glossErr / glossN };
}

function editDistance(a: string[], b: string[]): number {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...new Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++) d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return d[a.length][b.length];
}

const base = { signs: QUICK ? 30 : 60, unseen: QUICK ? 10 : 20, testers: QUICK ? 4 : 6, reps: 2, seed: 1, leftShare: 0.25 };

if (args.has("--hands")) {
  const lefties = buildIsolated({ ...base, hard: false, leftShare: 1, seed: 4 });
  const clfL = new SignClassifier();
  clfL.setTemplates(lefties.templates);
  line("left-handed signers, hand set", evaluate(clfL, lefties.tests));
  line("  … hand setting left at 'right'", evaluate(clfL, lefties.tests, (t) => ({ frames: t.frames, dominant: "R" })));
} else if (args.has("--sentences")) {
  for (const [fluent, prior] of [
    [false, false],
    [false, true],
    [true, false],
    [true, true],
  ] as const) {
    const sc = sentences(fluent, prior);
    console.log(`${`sentences ${fluent ? "fluent (auto-split)" : "with pauses"}${prior ? " + prior" : ""}`.padEnd(34)} sentence ${pct(sc.sentAcc)}  gloss error ${pct(sc.ger)}`);
  }
  if (DIAG) console.log(diag.slice(0, 60).join("\n"));
} else if (args.has("--sweep")) {
  const data = buildIsolated({ ...base, hard: true, seed: 3 });
  console.log(`SWEEP on hard signers · ${data.templates.length} examples · ${data.tests.length} tests`);
  const only = process.env.ONLY ? new RegExp(process.env.ONLY) : null;
  const variants: [string, Partial<ClassifierOptions>][] = [
    ["default", {}],
    ["reject 1.2", { rejectFactor: 1.2 }],
    ["reject 1.3", { rejectFactor: 1.3 }],
    ["reject 1.6", { rejectFactor: 1.6 }],
    ["temperature 0.12", { temperature: 0.12 }],
    ["temperature 0.08", { temperature: 0.08 }],
    ["temperature 0.35", { temperature: 0.35 }],
    ["statsWeight 0", { statsWeight: 0 }],
    ["statsWeight 0.7", { statsWeight: 0.7 }],
    ["k=1", { kNearest: 1 }],
    ["k=3", { kNearest: 3 }],
    ["band 0.2", { bandFrac: 0.2 }],
    ["band 0.45", { bandFrac: 0.45 }],
    ["shape ×1.4", { weights: { ...DEFAULT_WEIGHTS, domShape: 1.4 } }],
    ["orient ×1.6", { weights: { ...DEFAULT_WEIGHTS, domOrient: 0.9 } }],
    ["loc ×0.7", { weights: { ...DEFAULT_WEIGHTS, domLoc: 0.7 } }],
    ["vel ×2", { weights: { ...DEFAULT_WEIGHTS, vel: 0.9 } }],
    ["non-dominant ×2", { weights: { ...DEFAULT_WEIGHTS, nonShape: 0.7, nonOrient: 0.5, nonLoc: 1.0 } }],
    ["L=16", { seq: { L: 16, maxGap: 8, minShare: 0.25 } }],
    ["L=32", { seq: { L: 32, maxGap: 8, minShare: 0.25 } }],
  ];
  for (const [name, o] of variants) {
    if (only && !only.test(name)) continue;
    const clf = new SignClassifier(o);
    clf.setTemplates(data.templates);
    line(name, evaluate(clf, data.tests));
  }
} else {
  const easy = buildIsolated({ ...base, hard: false });
  const hard = buildIsolated({ ...base, hard: true, seed: 2 });
  console.log(`isolated: ${base.signs} signs (+${base.unseen} never taught) · ${easy.templates.length} examples by 2 signers · tests by ${base.testers} other signers`);
  const clf = new SignClassifier();
  clf.setTemplates(easy.templates);
  line("other signers", evaluate(clf, easy.tests));
  line("  … without pose (body from palm)", evaluate(clf, easy.tests, (t) => ({ frames: t.frames.map((f) => ({ ...f, pose: null })), dominant: t.dominant })));
  const lefties = buildIsolated({ ...base, hard: false, leftShare: 1, seed: 4 });
  const clfL = new SignClassifier();
  clfL.setTemplates(lefties.templates);
  line("left-handed signers, hand set", evaluate(clfL, lefties.tests));
  line("  … hand setting left at 'right'", evaluate(clfL, lefties.tests, (t) => ({ frames: t.frames, dominant: "R" })));
  const noAuto = new SignClassifier({ autoHand: false });
  noAuto.setTemplates(lefties.templates);
  line("  … same, auto hand OFF", evaluate(noAuto, lefties.tests, (t) => ({ frames: t.frames, dominant: "R" })));
  const clfH = new SignClassifier();
  clfH.setTemplates(hard.templates);
  line("hard signers (style, noise, drops)", evaluate(clfH, hard.tests));
  for (const [fluent, prior] of [
    [false, false],
    [false, true],
    [true, false],
    [true, true],
  ] as const) {
    const s = sentences(fluent, prior);
    console.log(`${`sentences ${fluent ? "fluent (auto-split)" : "with pauses"}${prior ? " + prior" : ""}`.padEnd(34)} sentence ${pct(s.sentAcc)}  gloss error ${pct(s.ger)}`);
  }
  if (DIAG) console.log(diag.slice(0, 40).join("\n"));
}
