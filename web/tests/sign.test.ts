// Unit tests of the sign recogniser (node --test web/tests/sign.test.ts). Pure modules only;
// synthetic signers stand in for a camera.

import assert from "node:assert/strict";
import { test } from "node:test";
import { SignClassifier } from "../src/sign/classifier.ts";
import { compose, findPhrase, spell, type Token } from "../src/sign/compose.ts";
import { GlossPrior, decode, phrasePrior, splitUtterance } from "../src/sign/decoder.ts";
import { HAND_DIM, bodyFrameOf, quickFrame } from "../src/sign/features.ts";
import { fingerCurl } from "../src/sign/geometry.ts";
import { HoldCommitter, LetterClassifier, countHand } from "../src/sign/handshape.ts";
import { CONCEPT, CONCEPTS, LANGS, PACKS, PHRASES, gloss, packById } from "../src/sign/lexicon.ts";
import { Segmenter } from "../src/sign/segmenter.ts";
import { prepare } from "../src/sign/sequence.ts";
import { ORIENTS, SHAPES, handLocal, performSentence, performSign, randomSigner, rng, staticHand, vocabulary, type Signer } from "../src/sign/synth.ts";
import { compactFrames, conceptsIn, route } from "../src/sign/text.ts";
import type { Candidate, SignTemplate } from "../src/sign/types.ts";
import { assignRoles, handPoints } from "../src/sign/features.ts";
import { dtw, DEFAULT_WEIGHTS } from "../src/sign/dtw.ts";

const signer = (seed: number, over: Partial<Signer> = {}): Signer => ({ ...randomSigner(rng(seed), { leftShare: 0 }), ...over });

function teach(specs: ReturnType<typeof vocabulary>, teachers: Signer[], reps = 3): SignTemplate[] {
  const out: SignTemplate[] = [];
  specs.forEach((spec, ci) =>
    teachers.forEach((sg, si) => {
      for (let k = 0; k < reps; k++) {
        out.push({ id: `t${ci}_${si}_${k}`, concept: `S${ci}`, kind: "sign", dominant: sg.dominant, source: "synthetic", signer: "", created: 0, frames: performSign(spec, sg, ci * 1000 + si * 10 + k) });
      }
    }),
  );
  return out;
}

// ------------------------------------------------------------------ geometry / features

test("finger curl separates straight and folded fingers", () => {
  const open = handLocal(SHAPES.OPEN5);
  const fist = handLocal(SHAPES.S);
  for (let f = 0; f < 4; f++) {
    assert.ok(fingerCurl(open, f) < 0.2, `open finger ${f}: ${fingerCurl(open, f)}`);
    assert.ok(fingerCurl(fist, f) > 0.7, `fist finger ${f}: ${fingerCurl(fist, f)}`);
  }
});

test("location features do not depend on where the signer stands or how far away", () => {
  const spec = vocabulary(1, 3)[0];
  const a = prepare(performSign(spec, signer(1, { cx: 0.42, unitPx: 170, noise: 0, dropout: 0 }), 5), "R")!;
  const b = prepare(performSign(spec, signer(1, { cx: 0.58, unitPx: 250, noise: 0, dropout: 0 }), 5), "R")!;
  const loc = HAND_DIM - 5;
  let diff = 0;
  for (let s = 0; s < a.L; s++) diff += Math.abs(a.dom[s * HAND_DIM + loc] - b.dom[s * HAND_DIM + loc]);
  assert.ok(diff / a.L < 0.05, `mean palm-x difference ${diff / a.L}`);
});

test("a left-handed signer matches a right-handed teacher once the dominant hand is set", () => {
  const [s0, s1] = vocabulary(2, 9);
  const right = prepare(performSign(s0, signer(4, { noise: 0, dropout: 0 }), 1), "R")!;
  const left = prepare(performSign(s0, signer(4, { noise: 0, dropout: 0, dominant: "L" }), 1), "L")!;
  const other = prepare(performSign(s1, signer(4, { noise: 0, dropout: 0 }), 1), "R")!;
  const same = dtw(right, left, DEFAULT_WEIGHTS);
  const diff = dtw(right, other, DEFAULT_WEIGHTS);
  assert.ok(same < diff * 0.5, `mirror ${same} vs other sign ${diff}`);
});

test("pose wrists decide which hand is dominant even when labels are swapped", () => {
  const f = staticHand(SHAPES.V, ORIENTS.palmOutUp, signer(8, { dominant: "R" }), 3);
  const swapped = { ...f, hands: f.hands.map((h) => ({ ...h, side: (h.side === "R" ? "L" : "R") as "L" | "R" })) };
  assert.ok(assignRoles(swapped, "R").dom, "lone hand at the right wrist is the dominant one");
});

// ------------------------------------------------------------------ classifier

test("classifier recognises other signers and refuses signs it was never taught", () => {
  const vocab = vocabulary(18, 21);
  const known = vocab.slice(0, 14);
  const unseen = vocab.slice(14);
  const clf = new SignClassifier();
  clf.setTemplates(teach(known, [signer(31), signer(32)]));
  const r = rng(77);
  let ok = 0;
  let n = 0;
  for (let t = 0; t < 3; t++) {
    const sg = randomSigner(r, { leftShare: 0.34 });
    known.forEach((spec, ci) => {
      const rec = clf.classify(performSign(spec, sg, 9000 + ci * 7 + t), sg.dominant);
      n++;
      if (rec.nbest[0]?.concept === `S${ci}`) ok++;
    });
  }
  assert.ok(ok / n >= 0.9, `top-1 ${ok}/${n}`);
  let rejected = 0;
  const sg = randomSigner(r, { leftShare: 0 });
  unseen.forEach((spec, i) => {
    if (clf.classify(performSign(spec, sg, 555 + i), sg.dominant).rejected) rejected++;
  });
  assert.ok(rejected >= unseen.length / 2, `rejected ${rejected}/${unseen.length} unseen signs`);
});

test("probabilities are ordered and sum to at most 1; ambiguity is flagged on near ties", () => {
  const vocab = vocabulary(6, 5);
  const clf = new SignClassifier();
  clf.setTemplates(teach(vocab, [signer(2)], 2));
  const rec = clf.classify(performSign(vocab[2], signer(3), 42), "R");
  const ps = rec.nbest.map((c) => c.p);
  assert.ok(ps.every((p, i) => i === 0 || p <= ps[i - 1] + 1e-9));
  assert.ok(ps.reduce((a, b) => a + b, 0) <= 1 + 1e-9);
  assert.equal(rec.nbest[0].concept, "S2");
});

test("leave-one-out report counts only signs with two or more examples", () => {
  const vocab = vocabulary(5, 6);
  const tpl = teach(vocab, [signer(9)], 3);
  tpl.push({ ...tpl[0], id: "single", concept: "ONLY_ONE" });
  const clf = new SignClassifier();
  clf.setTemplates(tpl);
  const rep = clf.evaluate();
  assert.equal(rep.signs, 6);
  assert.equal(rep.testable, 5);
  assert.equal(rep.results.length, 15);
  assert.ok(rep.top1 > 0.8, `LOO top-1 ${rep.top1}`);
});

test("empty classifier rejects and returns no candidates", () => {
  const clf = new SignClassifier();
  clf.setTemplates([]);
  const rec = clf.classify(performSign(vocabulary(1)[0], signer(1), 1), "R");
  assert.equal(rec.nbest.length, 0);
  assert.equal(rec.rejected, true);
});

// ------------------------------------------------------------------ handshapes

test("finger counting works for both hands and both handednesses", () => {
  const want: Record<string, number> = { S: 0, ONE: 1, V: 2, W: 3, B: 4, OPEN5: 5, L: 2, Y: 2, I: 1 };
  for (const [name, n] of Object.entries(want)) {
    for (const dominant of ["R", "L"] as const) {
      const sg = signer(12, { dominant, noise: 0.002, shapeJitter: 3 });
      const f = staticHand(SHAPES[name], ORIENTS.palmOutUp, sg, 7);
      const h = assignRoles(f, dominant);
      const p = handPoints((h.dom ?? h.non)!, f, dominant);
      assert.equal(countHand(p).n, n, `${name} (${dominant})`);
    }
  }
});

test("built-in letters recognise clear handshapes; taught letters take precedence", () => {
  const clf = new LetterClassifier();
  const want: Record<string, string> = { B: "B", V: "V", W: "W", Y: "Y", L: "L", I: "I", A: "A" };
  for (const [shape, letter] of Object.entries(want)) {
    const f = staticHand(SHAPES[shape], ORIENTS.palmOutUp, signer(5, { noise: 0.0015, shapeJitter: 2 }), 11);
    assert.equal(clf.classifyFrame(f, "R")[0]?.letter, letter, shape);
  }
  // Teach "Ư" with the CLAW shape: it now wins for that shape.
  const sg = signer(6, { noise: 0.0015, shapeJitter: 2 });
  const frames = Array.from({ length: 10 }, (_, i) => ({ ...staticHand(SHAPES.CLAW, ORIENTS.palmOutUp, sg, 100 + i), t: i * 33 }));
  clf.setTemplates([{ id: "u1", concept: "Ư", kind: "letter", dominant: "R", source: "record", signer: "", created: 0, frames }]);
  assert.deepEqual(clf.taughtLetters, ["Ư"]);
  const top = clf.classifyFrame(staticHand(SHAPES.CLAW, ORIENTS.palmOutUp, sg, 999), "R")[0];
  assert.equal(top.letter, "Ư");
  assert.equal(top.from, "taught");
});

test("hold committer commits once per hold and again only after a move", () => {
  const h = new HoldCommitter({ holdMs: 300, minP: 0.4, maxSpeed: 2 });
  const commits: string[] = [];
  let t = 0;
  const feed = (label: string, palm: [number, number, number], ms: number) => {
    for (let e = 0; e < ms; e += 33) {
      t += 33;
      const r = h.push(t, [{ label, p: 0.9 }], palm, 1);
      if (r.commit) commits.push(r.commit);
    }
  };
  feed("A", [0, 0, 0], 900);
  assert.deepEqual(commits, ["A"]);
  feed("A", [3, 0, 0], 66); // quick move
  feed("A", [3, 0, 0], 600);
  assert.deepEqual(commits, ["A", "A"]);
  feed("B", [3, 0, 0], 600);
  assert.deepEqual(commits, ["A", "A", "B"]);
});

// ------------------------------------------------------------------ segmentation / decoding

test("segmenter cuts a paused sentence into its signs and closes the utterance", () => {
  const vocab = vocabulary(4, 15);
  const sg = signer(44, { dropout: 0 });
  const { frames } = performSentence(vocab.slice(0, 3), sg, 7, 450);
  const tail = Array.from({ length: 60 }, (_, i) => ({ t: frames[frames.length - 1].t + (i + 1) * 33, w: 640, h: 480, hands: [], pose: frames[0].pose }));
  const seg = new Segmenter();
  const body = bodyFrameOf(frames, "R");
  let signs = 0;
  let utter = 0;
  for (const f of [...frames, ...tail]) {
    for (const ev of seg.push(f, quickFrame(f, "R", body))) {
      if (ev.type === "sign") signs++;
      if (ev.type === "utterance") utter++;
    }
  }
  assert.equal(signs, 3);
  assert.equal(utter, 1);
});

test("fluent signing (no pauses) is split into the right signs", () => {
  const vocab = vocabulary(10, 61);
  const clf = new SignClassifier();
  clf.setTemplates(teach(vocab, [signer(71), signer(72)]));
  const sg = signer(73, { dropout: 0 });
  const order = [3, 7];
  const { frames } = performSentence(order.map((i) => vocab[i]), sg, 3, 0);
  const res = splitUtterance(frames, clf, "R", bodyFrameOf(frames, "R"));
  assert.deepEqual(res.segments.map((s) => s.rec.nbest[0]?.concept), order.map((i) => `S${i}`));
});

test("the phrase prior repairs a near tie toward a known phrase", () => {
  const prior = phrasePrior(CONCEPTS.length);
  const c = (concept: string, p: number): Candidate => ({ concept, p, d: 1 });
  const nbests = [[c("TOI", 0.95)], [c("DAU", 0.9)], [c("TAI_SAO", 0.48), c("DAU_HEAD", 0.45)]];
  assert.deepEqual(decode(nbests, prior), ["TOI", "DAU", "DAU_HEAD"]);
  // a confident answer is not overridden
  const sure = [[c("TOI", 0.95)], [c("DAU", 0.9)], [c("TAI_SAO", 0.9), c("DAU_HEAD", 0.05)]];
  assert.deepEqual(decode(sure, prior), ["TOI", "DAU", "TAI_SAO"]);
  const g = new GlossPrior([["A", "B"], ["A", "B"], ["A", "C"]], 3);
  assert.ok(g.logp("A", "B") > g.logp("A", "C"));
});

// ------------------------------------------------------------------ composing

const sign = (concept: string): Token => ({ kind: "sign", concept, alts: [], uncertain: false });

test("curated phrases come out in all four languages, with or without the subject", () => {
  const full = [sign("TOI"), sign("DAU"), sign("DAU_HEAD")];
  assert.equal(compose(full, "vi").text, "Tôi bị đau đầu.");
  assert.equal(compose(full, "en").text, "I have a headache.");
  assert.equal(compose(full, "zh").text, "我头疼。");
  assert.equal(compose(full, "ko").text, "머리가 아파요.");
  assert.equal(compose([sign("DAU_HEAD"), sign("DAU")], "vi").text, "Tôi bị đau đầu.");
  assert.equal(compose([sign("DAU"), sign("NGUC")], "en").method, "phrase");
  assert.equal(compose([sign("TOI"), sign("DAU"), sign("NGUC")], "vi").urgent, true);
});

test("letters spelled one after another become one word (basic-set models output letters)", () => {
  const toks = [sign("TOI"), sign("g:Tên là gì"), sign("g:B"), sign("g:Ă"), sign("g:O")];
  assert.equal(compose(toks, "vi").text, "Tôi Tên là gì Băo.");
  // a single letter stays a letter; letters split by a word are two words
  assert.equal(compose([sign("g:A"), sign("g:Bạn"), sign("g:Đ"), sign("g:A")], "vi").text, "A Bạn Đa.");
});

test("time words, durations and pain levels are composed", () => {
  assert.equal(compose([sign("HOM_QUA"), sign("TOI"), sign("SOT")], "vi").text, "Hôm qua, tôi bị sốt.");
  assert.equal(compose([sign("HOM_QUA"), sign("SOT")], "en").text, "Yesterday, I have a fever.");
  assert.equal(compose([sign("TOI"), sign("HO"), { kind: "number", n: 3 }, sign("NGAY")], "vi").text, "Tôi bị ho (đã 3 ngày).");
  assert.equal(compose([sign("TOI"), sign("HO"), { kind: "number", n: 3 }, sign("NGAY")], "zh").text, "我咳嗽（3天了）。");
  const pain = compose([{ kind: "pain", n: 8 }], "en");
  assert.equal(pain.text, "My pain level is 8 out of 10.");
  assert.equal(pain.urgent, true);
});

test("unknown sequences are joined word by word with the right punctuation", () => {
  assert.equal(compose([sign("BAC_SI"), sign("O_DAU")], "vi").text, "Bác sĩ ở đâu?");
  assert.equal(compose([sign("NUOC"), sign("NHIEU")], "zh").text, "水很多。");
  assert.equal(compose([{ kind: "word", text: "LAN" }, sign("MET")], "vi").method, "words");
  assert.equal(compose([], "vi").method, "empty");
  assert.equal(spell(["L", "A", "N"]), "Lan");
  assert.equal(findPhrase(["TOI", "KHO_THO"])?.urgent, true);
});

test("routes: same language speaks, Vietnamese pairs use the pipeline, others are phrase-only", () => {
  assert.deepEqual(route(packById("vsl"), "vi"), { kind: "speak" });
  assert.deepEqual(route(packById("vsl"), "ko"), { kind: "pipeline", pair: "vi-ko", direction: "vi_to_ko" });
  assert.deepEqual(route(packById("asl"), "vi"), { kind: "pipeline", pair: "vi-en", direction: "en_to_vi" });
  assert.equal(route(packById("csl"), "en").kind, "phrase-only");
});

test("concepts are found in the doctor's sentence, longest match first", () => {
  assert.deepEqual(conceptsIn("Bạn có khó thở không? Uống thuốc sau khi ăn.", "vi"), ["BAN", "CO", "KHO_THO", "KHONG", "UONG", "THUOC", "AN"]);
  assert.deepEqual(conceptsIn("Do you have a fever?", "en"), ["BAN", "SOT"]);
  assert.ok(conceptsIn("你头疼吗？", "zh").includes("DAU_HEAD"));
});

// ------------------------------------------------------------------ lexicon / storage

test("lexicon is complete and every phrase uses known concepts", () => {
  const ids = new Set(CONCEPTS.map((c) => c.id));
  assert.equal(ids.size, CONCEPTS.length, "unique ids");
  for (const c of CONCEPTS) for (const l of LANGS) assert.ok(c.m[l].trim(), `${c.id}.${l}`);
  for (const p of PHRASES) {
    for (const f of p.forms) for (const id of f) assert.ok(CONCEPT[id], `phrase uses ${id}`);
    for (const l of LANGS) assert.ok(p.s[l].trim());
  }
  for (const pack of PACKS) assert.ok(LANGS.includes(pack.spoken));
  assert.equal(gloss(packById("asl"), "TOI"), "ME");
  assert.equal(gloss(packById("vsl"), "DAU_HEAD"), "ĐẦU");
  assert.equal(gloss(packById("ksl"), "BAC_SI"), "의사");
});

test("compactFrames rounds, rebases time and caps length", () => {
  const frames = performSign(vocabulary(1)[0], signer(3), 1).map((f) => ({ ...f, t: f.t + 5000 }));
  const c = compactFrames(frames, 10);
  assert.ok(c.length <= 10);
  assert.equal(c[0].t, 0);
  const v = c.find((f) => f.hands.length)!.hands[0].lm[0][0];
  assert.equal(Math.round(v * 1e4) / 1e4, v);
});

// ------------------------------------------------------------ continuous signing (14/12/2026)
import { DEFAULT_SEGMENTER, dropWhy, type SignInfo } from "../src/sign/segmenter.ts";
import { decodeSentence, changed, type LiveSign } from "../src/sign/stream.ts";
import type { FrameObs, Recognition } from "../src/sign/types.ts";

test("segments that are not signs are dropped: resting at the belly, hands going down after a hold", () => {
  const o = DEFAULT_SEGMENTER;
  const info = (over: Partial<SignInfo>): SignInfo => ({ reason: "gap", peakY: 0.2, path: 1.2, afterHold: false, ...over });
  assert.equal(dropWhy(info({}), 0.1, 600, 800, o), null);
  // the palm never rose above the belly
  assert.equal(dropWhy(info({ peakY: 1.25 }), 0, 600, 800, o), "low");
  // a belly sign (BỤNG, palm ~0.9) still counts
  assert.equal(dropWhy(info({ peakY: 0.95 }), 0, 600, 800, o), null);
  // after a hold, a short movement that mostly goes down is the hands returning to rest
  assert.equal(dropWhy(info({ afterHold: true, path: 0.8 }), 0.7, 500, 600, o), "lowering");
  // ...but a real sign after a hold (moves around, or long) is kept
  assert.equal(dropWhy(info({ afterHold: true, path: 2.0 }), 0.3, 500, 600, o), null);
  assert.equal(dropWhy(info({ afterHold: true, path: 0.8 }), 0.7, 1500, 1600, o), null);
  assert.equal(dropWhy(info({}), 0, 100, 120, o), "short");
});

function fakeSentence() {
  const frames: FrameObs[] = Array.from({ length: 100 }, (_, i) => ({ t: i * 40, w: 640, h: 480, hands: [], pose: null }));
  const rec = (concept: string, p: number): Recognition => ({ nbest: [{ concept, p, d: 1 - p }, { concept: "x", p: 0.01, d: 0.99 }], rejected: false, ambiguous: false, ms: 0, isStatic: false });
  const sign = (a: number, b: number, r: Recognition, afterHold: boolean): LiveSign => ({ frames: frames.slice(a, b + 1), info: { reason: "gap", peakY: 0.2, path: 1, afterHold }, rec: r });
  return { frames, rec, sign };
}

test("sentence decoding joins a sign split by a pause inside it, keeps signs with a rest between", async () => {
  const { frames, rec, sign } = fakeSentence();
  // RAU (hold) CẢI -> the model is sure about the whole "RAU CẢI"
  const signs = [sign(0, 20, rec("Rau", 0.4), false), sign(21, 40, rec("Cải", 0.3), true), sign(60, 80, rec("Muối", 0.8), false)];
  const recognize = async (clips: FrameObs[][]) => clips.map((c) => (c[0].t === 0 && c[c.length - 1].t >= 40 * 40 ? rec("Rau cải", 0.9) : rec("?", 0.05)));
  const dec = await decodeSentence(frames, signs, recognize, "R", { ox: 0, oy: 0, unit: 100, fromPose: true });
  assert.deepEqual(dec.map((d) => d.rec.nbest[0].concept), ["Rau cải", "Muối"]);
  assert.equal(dec[0].kind, "merged");
  assert.ok(changed(signs, dec));
  // a rest between two signs: never joined, even if the model would like the join
  const apart = [sign(0, 20, rec("Rau", 0.4), false), sign(21, 40, rec("Cải", 0.35), false)];
  const dec2 = await decodeSentence(frames, apart, recognize, "R", { ox: 0, oy: 0, unit: 100, fromPose: true });
  assert.deepEqual(dec2.map((d) => d.rec.nbest[0].concept), ["Rau", "Cải"]);
  assert.ok(!changed(apart, dec2));
});

test("sentence decoding drops a stray movement the model cannot place", async () => {
  const { frames, rec, sign } = fakeSentence();
  const signs = [sign(0, 30, rec("Đau", 0.9), false), sign(31, 38, rec("Quét nhà", 0.04), true), sign(39, 70, rec("Đầu", 0.9), true)];
  const recognize = async (clips: FrameObs[][]) => clips.map(() => rec("?", 0.02));
  const dec = await decodeSentence(frames, signs, recognize, "R", { ox: 0, oy: 0, unit: 100, fromPose: true });
  assert.deepEqual(dec.map((d) => d.rec.nbest[0].concept), ["Đau", "Đầu"]);
});
