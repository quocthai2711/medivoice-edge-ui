// Tập kí (practice): the verdict is the model's reading of one attempt, and the practice panel
// reads the guide's own data (web/public/huong-dan-ki-hieu.html) with the guide's own code.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { decodeForm, frameAt, signSteps } from "../src/sign/guideDraw.js";
import { guideDataFromPage } from "../src/sign/guideData.ts";
import { practiceVerdict, step } from "../src/sign/practice.ts";
import type { Recognition } from "../src/sign/types.ts";

const rec = (pairs: [string, number][], extra: Partial<Recognition> = {}): Recognition => ({
  nbest: pairs.map(([concept, p]) => ({ concept, p, d: 1 - p })),
  rejected: false,
  ambiguous: false,
  ms: 1,
  isStatic: false,
  ...extra,
});

test("verdict: right when the first reading is the target", () => {
  const v = practiceVerdict([rec([["g:Suối", 0.6], ["g:Mổ", 0.1]])], "g:Suối");
  assert.equal(v.kind, "right");
  assert.equal(v.rank, 1);
  assert.equal(v.count, 1);
  assert.equal(v.unsure, false);
});

test("verdict: wrong, with the target's place among the first three readings", () => {
  const v = practiceVerdict([rec([["g:Suối", 0.6], ["g:Buổi chiều", 0.07], ["g:Mổ", 0.06], ["g:Thác", 0.05]])], "g:Mổ");
  assert.equal(v.kind, "wrong");
  assert.equal(v.rank, 3);
  assert.equal(practiceVerdict([rec([["g:A", 0.5], ["g:B", 0.2], ["g:C", 0.1], ["g:D", 0.1]])], "g:D").rank, 0);
});

test("verdict: unsure when the model rejects or two readings tie", () => {
  assert.equal(practiceVerdict([rec([["g:A", 0.3]], { rejected: true })], "g:A").unsure, true);
  assert.equal(practiceVerdict([rec([["g:A", 0.4], ["g:B", 0.38]], { ambiguous: true })], "g:B").unsure, true);
});

test("verdict: nothing read", () => {
  assert.equal(practiceVerdict([], "g:A").kind, "none");
  assert.equal(practiceVerdict([rec([])], "g:A").kind, "none");
});

test("verdict: several signs in one attempt, the one read as the target counts, else the surest", () => {
  const two = [rec([["g:Thác", 0.79]]), rec([["g:Mổ", 0.4]])];
  const hit = practiceVerdict(two, "g:Mổ");
  assert.equal(hit.kind, "right");
  assert.equal(hit.count, 2);
  const miss = practiceVerdict(two, "g:Suối");
  assert.equal(miss.kind, "wrong");
  assert.equal(miss.main?.nbest[0].concept, "g:Thác");
});

test("next / previous wrap around", () => {
  assert.equal(step(0, -1, 5), 4);
  assert.equal(step(4, 1, 5), 0);
  assert.equal(step(2, 1, 5), 3);
  assert.equal(step(0, 1, 0), 0);
});

const PAGE = new URL("../public/huong-dan-ki-hieu.html", import.meta.url);

test("the guide page's data parses and every simple-set model label has a guide sign", { skip: !existsSync(PAGE) }, () => {
  const data = guideDataFromPage(readFileSync(PAGE, "utf8"));
  for (const [pack, model] of [
    ["vsl", "vsl_basic"],
    ["asl", "asl_basic"],
  ] as const) {
    const signs = data.packs[pack]?.signs ?? [];
    assert.ok(signs.length > 50, `${pack}: ${signs.length} signs`);
    const meta = new URL(`../../models/sign/${model}.json`, import.meta.url);
    if (!existsSync(meta)) continue;
    const labels: string[] = JSON.parse(readFileSync(meta, "utf8")).labels;
    const have = new Set(signs.filter((s) => !s.skip && s.forms.length).map((s) => s.label.normalize("NFC")));
    const missing = labels.filter((l) => !have.has(l.normalize("NFC")));
    assert.deepEqual(missing, [], `${model} labels without a guide sign`);
  }
  assert.throws(() => guideDataFromPage("<html></html>"));
});

test("shared guide code: frames decode, keyframes and loop timing stay in the clip", { skip: !existsSync(PAGE) }, () => {
  const data = guideDataFromPage(readFileSync(PAGE, "utf8"));
  const sign = data.packs.vsl.signs.find((s) => s.forms.length)!;
  const form = sign.forms[0];
  const d = decodeForm(form);
  assert.ok(d.fr.length > 5);
  assert.ok(d.k0 >= 0 && d.k1 < d.fr.length && d.k0 <= d.k1);
  for (const t of [0, form.ms / 2, form.ms * 3, -10]) {
    const k = frameAt(form, t, false);
    assert.ok(k >= 0 && k < d.fr.length, `t=${t}: frame ${k}`);
  }
  assert.ok(signSteps(sign, form).steps.length > 0);
});

test("shared guide code: a shake mark replaces the hold step and is listed as the added motion", () => {
  const form = { data: "", ms: 1000, desc: { steps: ["Tay phải: nắm tay.", "Giữ yên một nhịp.", "Tay trái thả lỏng."] } };
  const marked = signSteps({ label: "V", cat: "chu_cai", vi: "V", en: "V", forms: [form], mark: { id: "lac", name: "Lắc tay", how: "Lắc nhẹ." } }, form);
  assert.deepEqual(marked.steps, ["Tay phải: nắm tay.", "Tay trái thả lỏng."]);
  assert.equal(marked.mark, "Lắc nhẹ.");
  const plain = signSteps({ label: "A", cat: "chu_cai", vi: "A", en: "A", forms: [form], note: "Nắm tay." }, form);
  assert.deepEqual(plain, { steps: ["Nắm tay."], mark: null });
});
