// The trained recogniser (scripts/sign/train.py → models/sign/<pack>.onnx) running in the
// browser with ONNX Runtime Web (CPU wasm, served offline from /api/sign/assets/ort/).
//
// Labels are the dataset's own glosses (Vietnamese words for VSL from VieSign, English for ASL
// from WLASL). A label that names one of the app's concepts is mapped to it, so curated phrases,
// the context prior and urgent-sign alerts keep working; any other label becomes a free gloss
// ("g:<word>") that is spoken / translated as the word itself.

import type { InferenceSession, Tensor } from "onnxruntime-web";
import { CONCEPTS, type Lang } from "./lexicon.ts";
import { DIM, T_OUT, clipFeatures, rawFromFrames } from "./modelInput.ts";
import type { Candidate, FrameObs, Recognition } from "./types.ts";

const BASE = "/api/sign/assets";

export interface ModelMeta {
  pack: string;
  input: "v1";
  labels: string[];
  /** Softmax temperature fitted on the validation set. */
  temperature: number;
  /** Below this top probability the sign is reported as unclear. */
  reject: number;
  dataset: string;
  license: string;
  /** Whole test split (all sources). */
  test: { top1: number; top5: number; n: number };
  /** Per data source; `si_source` names the one whose test signers were never seen. */
  test_by_source?: Record<string, { n: number; classes: number; top1: number; top5: number; top1_own: number; top5_own: number }>;
  si_source?: string;
  sha?: string;
  trained?: string;
  /** Simple sets only: signs learned with an added motion (scripts/sign/marks.py; demo only, not real VSL/ASL). */
  marks?: { signs: Record<string, string>; marks: Record<string, { vi: string; en: string; how: string; how_en: string }> };
}

const norm = (s: string) => s.normalize("NFC").toLocaleLowerCase("vi").replace(/[_\-]+/g, " ").replace(/\s+/g, " ").trim();

/** Dataset label → app concept id when the label is one of the concept's words. */
export function conceptForLabel(label: string, lang: Lang): string {
  const n = norm(label);
  for (const c of CONCEPTS) if (norm(c.m[lang]) === n) return c.id;
  return `g:${label}`;
}

export class NeuralRecognizer {
  meta: ModelMeta;
  lang: Lang;
  private session: InferenceSession;
  private ort: typeof import("onnxruntime-web");
  private ids: string[];

  private constructor(ort: typeof import("onnxruntime-web"), session: InferenceSession, meta: ModelMeta, lang: Lang) {
    this.ort = ort;
    this.session = session;
    this.meta = meta;
    this.lang = lang;
    this.ids = meta.labels.map((l) => conceptForLabel(l, lang));
  }

  static async load(pack: string, lang: Lang): Promise<NeuralRecognizer | null> {
    const res = await fetch(`${BASE}/model/${pack}.json`, { cache: "no-store" });
    if (!res.ok) return null;
    const meta = (await res.json()) as ModelMeta;
    const ort = await import("onnxruntime-web/wasm");
    ort.env.wasm.wasmPaths = `${BASE}/ort/`;
    ort.env.wasm.numThreads = 1; // no cross-origin isolation in the app window
    // ?v=<sha>: an updated model is never mixed with a cached older one (labels would not match)
    const version = encodeURIComponent(meta.sha ?? meta.trained ?? String(meta.labels.length));
    const session = await ort.InferenceSession.create(`${BASE}/model/${pack}.onnx?v=${version}`, { executionProviders: ["wasm"] });
    return new NeuralRecognizer(ort as unknown as typeof import("onnxruntime-web"), session, meta, lang);
  }

  /** An already created session (Node benchmarks read the model file themselves). */
  static fromSession(ort: typeof import("onnxruntime-web"), session: InferenceSession, meta: ModelMeta, lang: Lang): NeuralRecognizer {
    return new NeuralRecognizer(ort, session, meta, lang);
  }

  get size(): number {
    return this.meta.labels.length;
  }

  /** Many segments in one model run (fluent-sentence splitting). */
  async classifyBatch(segments: FrameObs[][]): Promise<Recognition[]> {
    const t0 = performance.now();
    const feats = segments.map((f) => clipFeatures(rawFromFrames(f)));
    const ok = feats.map((f, i) => (f ? i : -1)).filter((i) => i >= 0);
    const out: Recognition[] = segments.map(() => ({ nbest: [], rejected: true, ambiguous: false, ms: 0, isStatic: false }));
    if (!ok.length) return out;
    const x = new Float32Array(ok.length * T_OUT * DIM);
    ok.forEach((i, k) => x.set(feats[i]!, k * T_OUT * DIM));
    const res = await this.session.run({ x: new this.ort.Tensor("float32", x, [ok.length, T_OUT, DIM]) });
    const logits = (res.logits as Tensor).data as Float32Array;
    const C = this.meta.labels.length;
    const ms = (performance.now() - t0) / ok.length;
    ok.forEach((i, k) => {
      out[i] = { ...this.decode(logits.subarray(k * C, (k + 1) * C)), ms };
    });
    return out;
  }

  private decode(logits: Float32Array): Recognition {
    const T = this.meta.temperature || 1;
    let mx = -Infinity;
    for (const v of logits) mx = Math.max(mx, v / T);
    const ps = Array.from(logits, (v) => Math.exp(v / T - mx));
    const z = ps.reduce((a, b) => a + b, 0);
    const order = ps.map((p, i) => [p / z, i] as const).sort((a, b) => b[0] - a[0]).slice(0, 6);
    const nbest: Candidate[] = order.map(([p, i]) => ({ concept: this.ids[i], p, d: 1 - p }));
    return { nbest, rejected: nbest[0].p < this.meta.reject, ambiguous: nbest.length > 1 && nbest[1].p > nbest[0].p * 0.7, ms: 0, isStatic: false };
  }

  /** Same scale as SignClassifier.threshold for decoder.splitUtterance: d = 1 - p. */
  threshold(): number {
    return 1 - this.meta.reject;
  }

  /** One sign. Test-time augmentation: the clip and two versions with 8% trimmed at the start /
   *  end go through the model in one batch and their logits are averaged (VieSign unseen
   *  signers, 13/12/2026: top-1 47.7 -> 48.4%, top-5 70.2 -> 71.3%). */
  async classify(frames: FrameObs[]): Promise<Recognition> {
    return (await this.classifyMany([frames]))[0];
  }

  /** Several clips with the same test-time augmentation as classify, in one model run (the
   *  sentence decoder compares whole signs, merged signs and pieces of signs). */
  async classifyMany(clips: FrameObs[][]): Promise<Recognition[]> {
    const t0 = performance.now();
    const empty = (): Recognition => ({ nbest: [], rejected: true, ambiguous: false, ms: 0, isStatic: false });
    const feats: Float32Array[] = [];
    const owner: number[] = [];
    clips.forEach((frames, i) => {
      const n = frames.length;
      const cut = Math.max(1, Math.round(n * 0.08));
      const views = n >= 12 ? [frames, frames.slice(cut), frames.slice(0, n - cut)] : [frames];
      for (const v of views) {
        const f = clipFeatures(rawFromFrames(v));
        if (f) {
          feats.push(f);
          owner.push(i);
        }
      }
    });
    if (!feats.length) return clips.map(empty);
    const x = new Float32Array(feats.length * T_OUT * DIM);
    feats.forEach((f, k) => x.set(f, k * T_OUT * DIM));
    const out = await this.session.run({ x: new this.ort.Tensor("float32", x, [feats.length, T_OUT, DIM]) });
    const all = (out.logits as Tensor).data as Float32Array;
    const C = this.meta.labels.length;
    const sums = clips.map(() => new Float32Array(C));
    const counts = clips.map(() => 0);
    owner.forEach((i, k) => {
      counts[i]++;
      for (let c = 0; c < C; c++) sums[i][c] += all[k * C + c];
    });
    const ms = (performance.now() - t0) / clips.length;
    return clips.map((_, i) => {
      if (!counts[i]) return empty();
      for (let c = 0; c < C; c++) sums[i][c] /= counts[i];
      return { ...this.decode(sums[i]), ms };
    });
  }
}

/** Taught examples (the signer's own forms) win when they are sure; otherwise the trained model. */
export function fuse(taught: Recognition | null, neural: Recognition | null): Recognition {
  const t = taught && taught.nbest.length ? taught : null;
  const n = neural && neural.nbest.length ? neural : null;
  if (!t && !n) return taught ?? neural ?? { nbest: [], rejected: true, ambiguous: false, ms: 0, isStatic: false };
  const merge = (a: Recognition, b: Recognition | null): Recognition => {
    const seen = new Set(a.nbest.map((c) => c.concept));
    const extra = (b?.nbest ?? []).filter((c) => !seen.has(c.concept)).map((c) => ({ ...c, p: c.p * 0.5 }));
    return { ...a, nbest: [...a.nbest, ...extra].slice(0, 6), ms: a.ms + (b?.ms ?? 0) };
  };
  if (t && !t.rejected && t.nbest[0].p >= 0.5) return merge(t, n);
  if (n && !n.rejected) return merge(n, t);
  if (t && !t.rejected) return merge(t, n);
  return merge(n ?? t!, n ? t : null);
}
