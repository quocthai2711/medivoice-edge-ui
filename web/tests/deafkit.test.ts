// Medication card text in the four languages, and the "understood?" replies.
import assert from "node:assert/strict";
import { test } from "node:test";
import { compose, type Token } from "../src/sign/compose.ts";
import { UNCLEAR, UNDERSTOOD, medLines, medTotal, type MedCard } from "../src/sign/deafkit.ts";

const card: MedCard = { name: "Paracetamol 500 mg", amount: 1, times: ["morning", "evening"], meal: "after", days: 5 };

test("medication card reads naturally in every language", () => {
  assert.deepEqual(medLines(card, "vi"), { dose: "Mỗi lần 1 viên", when: "Ngày 2 lần: sáng, tối", meal: "Uống sau khi ăn", days: "Trong 5 ngày" });
  assert.deepEqual(medLines(card, "en"), { dose: "Each time 1 tablet", when: "2 times a day: morning, evening", meal: "After meals", days: "For 5 days" });
  assert.equal(medLines(card, "zh").when, "每天2次：早上、晚上");
  assert.equal(medLines({ ...card, amount: 0.5 }, "ko").dose, "한 번에 반 정");
  assert.equal(medTotal(card), 10);
  assert.equal(medTotal({ ...card, amount: 0.5, times: ["noon"], days: 7 }), 3.5);
});

test("understood / not understood are curated phrases in all languages", () => {
  const toks = (c: string[]): Token[] => c.map((concept) => ({ kind: "sign", concept, alts: [], uncertain: false }));
  assert.equal(compose(toks(UNDERSTOOD.concepts), "vi").text, "Tôi hiểu.");
  assert.equal(compose(toks(UNCLEAR.concepts), "en").text, "I don't understand.");
  assert.equal(compose(toks(UNCLEAR.concepts), "ko").method, "phrase");
});
