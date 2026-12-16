// Drawing landmarks: the live overlay on the (mirrored) camera view and the replay of a taught
// example as a moving skeleton ("how this sign was taught").

import { HAND_BONES } from "./geometry.ts";
import { type FrameObs, type HandObs, P_LEL, P_LHIP, P_LSH, P_LWR, P_NOSE, P_REL, P_RHIP, P_RSH, P_RWR } from "./types.ts";

const DOM = "#1f5bd8";
const NON = "#0f8a47";
const BODY = "rgba(255,255,255,0.55)";

export interface DrawOptions {
  /** Draw as a mirror (selfie view). */
  mirror: boolean;
  dominant: "L" | "R";
  /** Map frame → canvas with object-fit: cover (live view) or contain (replay). */
  fit: "cover" | "contain";
  /** Rest line (normalised y in the frame) under which hands count as lowered. */
  restLine?: number | null;
  body?: boolean;
  lineScale?: number;
  /** Other people in the picture (not followed): drawn faint so the user sees who is ignored. */
  others?: number[][][];
  otherHands?: HandObs[];
}

const OTHER = "rgba(160,170,185,0.45)";

function mapper(frame: FrameObs, cw: number, ch: number, o: DrawOptions) {
  const s = o.fit === "cover" ? Math.max(cw / frame.w, ch / frame.h) : Math.min(cw / frame.w, ch / frame.h);
  const ox = (cw - frame.w * s) / 2;
  const oy = (ch - frame.h * s) / 2;
  return (x: number, y: number): [number, number] => {
    const px = (o.mirror ? 1 - x : x) * frame.w * s + ox;
    return [px, y * frame.h * s + oy];
  };
}

export function drawFrame(ctx: CanvasRenderingContext2D, frame: FrameObs | null, o: DrawOptions): void {
  const { width: cw, height: ch } = ctx.canvas;
  ctx.clearRect(0, 0, cw, ch);
  if (!frame) return;
  const map = mapper(frame, cw, ch, o);
  const k = (o.lineScale ?? 1) * Math.max(1, cw / 640);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (o.restLine != null) {
    const [, y] = map(0, o.restLine);
    ctx.save();
    ctx.setLineDash([8 * k, 8 * k]);
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.lineWidth = 1.5 * k;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(cw, y);
    ctx.stroke();
    ctx.restore();
  }
  const drawBody = (pose: number[][], color: string, width: number) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    const seg = (a: number, b: number) => {
      const [x1, y1] = map(pose[a][0], pose[a][1]);
      const [x2, y2] = map(pose[b][0], pose[b][1]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    seg(P_LSH, P_RSH);
    seg(P_LSH, P_LEL);
    seg(P_LEL, P_LWR);
    seg(P_RSH, P_REL);
    seg(P_REL, P_RWR);
    seg(P_LSH, P_LHIP);
    seg(P_RSH, P_RHIP);
    seg(P_LHIP, P_RHIP);
    const [nx, ny] = map(pose[P_NOSE][0], pose[P_NOSE][1]);
    const [lx] = map(pose[P_LSH][0], pose[P_LSH][1]);
    const [rx] = map(pose[P_RSH][0], pose[P_RSH][1]);
    const r = Math.abs(lx - rx) * 0.3;
    ctx.beginPath();
    ctx.arc(nx, ny, r, 0, Math.PI * 2);
    ctx.stroke();
  };
  for (const p of o.others ?? []) drawBody(p, OTHER, 2 * k);
  for (const hand of o.otherHands ?? []) {
    const pts = hand.lm.map((p) => map(p[0], p[1]));
    ctx.strokeStyle = OTHER;
    ctx.lineWidth = 2 * k;
    for (const [a, b] of HAND_BONES) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }
  }
  if (frame.pose && o.body !== false) drawBody(frame.pose, BODY, 3 * k);
  for (const hand of frame.hands) {
    const color = hand.side === o.dominant ? DOM : NON;
    const pts = hand.lm.map((p) => map(p[0], p[1]));
    ctx.strokeStyle = "rgba(255,255,255,0.9)";
    ctx.lineWidth = 6 * k;
    for (const [a, b] of HAND_BONES) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 3.2 * k;
    for (const [a, b] of HAND_BONES) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }
    ctx.fillStyle = color;
    for (const i of [4, 8, 12, 16, 20]) {
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], 4 * k, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

/** Size a canvas to its CSS box (device pixels) and return its 2-D context. */
export function fitCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D | null {
  const r = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return canvas.getContext("2d");
}
