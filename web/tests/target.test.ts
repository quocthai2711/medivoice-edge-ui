// Several people in the picture: target.ts must follow one signer and give the recogniser only
// that person's body and hands (web/src/sign/target.ts).
//
//   node --test web/tests/target.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { type Detections, SignerTracker, assignHands } from "../src/sign/target.ts";
import type { HandObs } from "../src/sign/types.ts";

const W = 640;
const H = 480;

/** A person facing the camera: shoulder midpoint (cx, cy) and shoulder width u, all normalised.
 *  `raised` puts the wrists at chest height, otherwise at the hips. */
function person(cx: number, cy: number, u: number, raised: [boolean, boolean] = [false, false]): number[][] {
  // POSE_KEEP order: nose, l eye, r eye, mouth l, mouth r, l sh, r sh, l el, r el, l wr, r wr, l hip, r hip
  // a camera facing the person: their LEFT side is on the image RIGHT
  const uy = (u * W) / H; // same length in y
  const ls = [cx + u / 2, cy];
  const rs = [cx - u / 2, cy];
  const wr = (side: number, up: boolean) => [cx + side * u * (up ? 0.25 : 0.55), cy + uy * (up ? 0.45 : 1.4)];
  return [
    [cx, cy - 0.9 * uy],
    [cx + 0.1 * u, cy - 1.0 * uy],
    [cx - 0.1 * u, cy - 1.0 * uy],
    [cx + 0.07 * u, cy - 0.78 * uy],
    [cx - 0.07 * u, cy - 0.78 * uy],
    ls,
    rs,
    [cx + 0.7 * u, cy + 0.7 * uy],
    [cx - 0.7 * u, cy + 0.7 * uy],
    wr(1, raised[0]),
    wr(-1, raised[1]),
    [cx + 0.35 * u, cy + 1.6 * uy],
    [cx - 0.35 * u, cy + 1.6 * uy],
  ].map((p) => [p[0], p[1], 0.99]);
}

/** A hand whose wrist is at the given pose wrist (small offset), 21 points. */
function handAt(p: number[][], idx: 9 | 10, side: "L" | "R", score = 0.9, id = 0): HandObs {
  const [x, y] = p[idx];
  const lm = Array.from({ length: 21 }, (_, i) => [x + 0.002 * (i % 5) + 0.0001 * id, y - 0.004 * Math.floor(i / 4), 0]);
  return { side, score, lm };
}

function det(t: number, persons: number[][][], hands: HandObs[]): Detections {
  return { t, w: W, h: H, persons, hands };
}

test("one person: both hands are theirs, side from the pose wrist", () => {
  const p = person(0.5, 0.45, 0.3, [true, true]);
  // the hand model calls both hands "R": the pose wrists settle it
  const d = det(0, [p], [handAt(p, 9, "R"), handAt(p, 10, "R")]);
  const r = new SignerTracker().update(d);
  assert.equal(r.target, 0);
  assert.equal(r.frame.hands.length, 2);
  assert.deepEqual(r.frame.hands.map((h) => h.side).sort(), ["L", "R"]);
  assert.equal(r.people, 1);
});

test("a bystander's raised hands never reach the recogniser", () => {
  const signer = person(0.45, 0.45, 0.3, [false, true]);
  const other = person(0.85, 0.5, 0.17, [true, true]);
  const hands = [handAt(other, 9, "L", 0.99, 1), handAt(other, 10, "R", 0.98, 2), handAt(signer, 10, "R", 0.8, 3)];
  // MediaPipe's order of people is not guaranteed: the bystander comes first
  const r = new SignerTracker().update(det(0, [other, signer], hands));
  assert.equal(r.target, 1);
  assert.equal(r.frame.hands.length, 1);
  assert.equal(r.frame.hands[0], hands[2]);
  assert.equal(r.otherHands.length, 2);
  assert.equal(r.frame.pose![5][0], signer[5][0]);
});

test("a hand near nobody is dropped", () => {
  const p = person(0.3, 0.45, 0.25, [true, false]);
  const stray: HandObs = handAt(person(0.9, 0.2, 0.25, [true, true]), 9, "L");
  const { owner } = assignHands(det(0, [p], [handAt(p, 9, "L"), stray]), [
    { mid: [0.3 * W, 0.45 * H], unit: 0.25 * W, ok: true },
  ] as never);
  assert.deepEqual(owner, [0, -1]);
});

test("the target does not jump to a bigger person while the signer is signing", () => {
  const tr = new SignerTracker();
  const signer = person(0.35, 0.45, 0.28, [true, true]);
  let r = tr.update(det(0, [signer], [handAt(signer, 9, "L"), handAt(signer, 10, "R")]));
  assert.equal(r.target, 0);
  // someone larger steps in front at the side, hands down, for 3 s; the signer keeps signing
  const big = person(0.75, 0.5, 0.4);
  for (let t = 33; t < 3000; t += 33) {
    r = tr.update(det(t, [big, signer], [handAt(signer, 9, "L"), handAt(signer, 10, "R")]));
    assert.equal(r.target, 1, `jumped at ${t} ms`);
  }
});

test("a clearly better signer takes over only after a steady while, when the first one rests", () => {
  const tr = new SignerTracker();
  const a = person(0.3, 0.45, 0.18);
  for (let t = 0; t < 1000; t += 33) tr.update(det(t, [a], []));
  const b = person(0.6, 0.45, 0.32, [true, true]);
  let switchedAt = -1;
  for (let t = 1000; t < 3500; t += 33) {
    const r = tr.update(det(t, [a, b], [handAt(b, 9, "L"), handAt(b, 10, "R")]));
    if (r.target === 1 && switchedAt < 0) switchedAt = t - 1000;
  }
  assert.ok(switchedAt >= 850 && switchedAt <= 1200, `switched after ${switchedAt} ms`);
});

test("at the start the person who keeps signing wins over a first-frame guess", () => {
  const tr = new SignerTracker();
  // two people of the same size; only b moves the hands (signing), a stands still with hands up
  const a = person(0.3, 0.45, 0.26, [true, true]);
  let last = -1;
  for (let t = 0; t < 1500; t += 33) {
    const k = Math.sin(t / 90) * 0.04;
    const b = person(0.7, 0.45, 0.26, [true, true]);
    const hb = [handAt(b, 9, "L"), handAt(b, 10, "R")].map((h) => ({ ...h, lm: h.lm.map((p) => [p[0] + k, p[1] - k, 0]) }));
    b[9] = [b[9][0] + k, b[9][1] - k, 0.99];
    b[10] = [b[10][0] + k, b[10][1] - k, 0.99];
    last = tr.update(det(t, [a, b], [handAt(a, 9, "L"), handAt(a, 10, "R"), ...hb])).target;
  }
  assert.equal(last, 1);
});

test("a tapped person is followed even when someone else looks more like a signer", () => {
  const tr = new SignerTracker();
  const a = person(0.45, 0.45, 0.32, [true, true]);
  const b = person(0.82, 0.5, 0.16, [true, false]);
  const hands = [handAt(a, 9, "L"), handAt(a, 10, "R"), handAt(b, 9, "L", 0.9, 5)];
  let d = det(0, [a, b], hands);
  assert.equal(tr.update(d).target, 0);
  assert.ok(tr.lockAt(0.82, 0.55, d));
  for (let t = 33; t < 2000; t += 33) {
    d = det(t, [a, b], hands);
    const r = tr.update(d);
    assert.equal(r.target, 1);
    assert.ok(r.locked);
    assert.equal(r.frame.hands.length, 1);
  }
  // b leaves the picture: after 2.5 s the lock is released and a is followed again
  let back = -1;
  for (let t = 2000; t < 5500; t += 33) {
    const r = tr.update(det(t, [a], [handAt(a, 9, "L"), handAt(a, 10, "R")]));
    if (r.target === 0 && back < 0) back = t;
  }
  assert.ok(back >= 4400 && back <= 4700, `back at ${back} ms`);
  assert.equal(tr.isLocked, false);
});

test("no body found: falls back to the two most confident hands", () => {
  const p = person(0.5, 0.45, 0.3, [true, true]);
  const hs = [handAt(p, 9, "L", 0.6), handAt(p, 10, "R", 0.95), handAt(p, 10, "R", 0.9, 9)];
  const r = new SignerTracker().update(det(0, [], hs));
  assert.equal(r.frame.hands.length, 2);
  assert.deepEqual(r.frame.hands.map((h) => h.score), [0.95, 0.9]);
  assert.equal(r.frame.pose, null);
});
