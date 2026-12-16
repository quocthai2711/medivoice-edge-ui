import { memo, useCallback, useEffect, useRef, useState } from "react";
import type { Snapshot, Turn } from "../api";
import { Mascot } from "./Mascot";
import { useLaneMascotSize } from "./MascotTrack";
import { useMascotDirector } from "./director";
import { HELD_SAY, useMascotPlay } from "./play";
import type { PoseId } from "./poses";
import "./mascot.css";

// Vivi living on the blocks of a screen. The top edges of the cards (and the line under a tab
// row) are ledges she stands on; only the stretches of a ledge where she covers no button, field
// or text count. She runs along a ledge easing in and out, pauses for an idle pose, now and then
// jumps down or up to another block in an arc and lands with a squash. When the app works she
// makes her way, ledge by ledge, to where it happens: the mic while it listens, the translation
// while it is translated and read out.
//
// Her place is kept relative to the block she stands on and read from it every frame, so she
// moves with the page when it scrolls (no lag). Her character: curious (she turns to a pointer
// that comes close and says hello), a bit clumsy (a fast scroll shakes her), and she peeks over
// the end of a ledge before going on.

/** Blocks whose top edge is a ledge. */
const BLOCKS =
  ".panel, .source-card, .target-card, .session, .conv-list > li, .lx-ticket, .lx-unit, .lx-p-card, .sum-window, .lf-src-wrap, .lf-tgt-wrap, [data-ledge]";
/** Rows whose bottom line is a ledge (she stands on the line). */
const LINES = ".subtabs, .conv-bar, .lx-tabs, .page-head";
/** Never stand on these. */
const OBSTACLE =
  "button, a[href], input, textarea, select, label, [role=tab], [role=radio], .chip, p, li, h1, h2, h3, strong, video, canvas, img, .skeleton, .speaking, .field-label, .lang-tag, .segmented";

type Spot = "mic" | "source" | "output" | "side";
const SPOT: Partial<Record<PoseId, Spot>> = {
  listen: "mic",
  nod: "mic",
  miccheck: "mic",
  transcribe: "source",
  think: "source",
  translate: "output",
  speak: "output",
  done: "output",
  heart: "output",
  celebrate: "output",
  confused: "output",
  error: "output",
  blocked: "output",
  alert: "output",
  loading: "side",
};
const SPOT_BLOCKS: Record<Spot, string[]> = {
  mic: [".source-card", ".subtabs", ".conv-bar", ".df-micbox"],
  source: [".source-card", ".conv-list > li:last-child"],
  output: [".target-card", ".conv-list > li:last-child", ".conv-bar"],
  side: [".session"],
};
const SPOT_END: Record<Spot, number> = { mic: 0, source: 0.5, output: 1, side: 0.5 };

const WALK = 52; // px / s
const RUN = 118;
const URGENT = 220;

const SHAKE_LINES = ["Ối, rung quá!", "Từ từ thôi nè!", "Bám chặt nha!"];
const HELLO: [PoseId, string][] = [
  ["wave", "Chào bạn!"],
  ["shy", "Hi hi…"],
  ["look", "Bạn tìm gì đó?"],
  ["heart", "Mình ở đây nè!"],
];
const CHATTER = ["Uống nước chưa nè?", "Cần dịch gì cứ gọi mình!", "Mình đi dạo xíu…", "Hôm nay bạn ổn không?"];

interface Ledge {
  el: Element;
  /** which line of the block: its top edge, a row's bottom line, or the screen's floor */
  edge: "top" | "bottom" | "floor";
  /** range of her left side, relative to the block's left */
  rx0: number;
  rx1: number;
}
type Step =
  | { k: "move"; to: number; v: number }
  | { k: "hop"; ledge: Ledge; to: number }
  | { k: "pause"; ms: number };
type Phase = "stand" | "walk" | "run" | "hop" | "land";

const visible = (r: DOMRect) => r.width > 2 && r.height > 2;
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const smooth = (u: number) => u * u * (3 - 2 * u);
const pick = <T,>(a: readonly T[]) => a[Math.floor(Math.random() * a.length)];

/** Where a ledge is now: y of the feet and x of the block's left, viewport px. */
function where(l: Ledge): { y: number; left: number } {
  const r = l.el.getBoundingClientRect();
  if (l.edge === "floor") return { y: Math.min(r.bottom, window.innerHeight) - 6, left: r.left };
  return { y: l.edge === "top" ? r.top + 1 : r.bottom, left: r.left };
}
const same = (a: Ledge, b: Ledge) => a.el === b.el && a.edge === b.edge && a.rx0 <= b.rx1 + 8 && b.rx0 <= a.rx1 + 8;

function findLedges(root: Element, s: number): Ledge[] {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const obs: DOMRect[] = [];
  root.querySelectorAll(OBSTACLE).forEach((el) => {
    if (el.closest(".mv-ledge")) return;
    const r = el.getBoundingClientRect();
    if (visible(r)) obs.push(r);
  });
  const pad = s * 0.14;
  const out: Ledge[] = [];
  const scan = (el: Element, edge: Ledge["edge"], y: number, left: number, l: number, r: number) => {
    if (y - s < 4 || y > vh - 4) return;
    const a = Math.max(4, l + 4);
    const b = Math.min(vw - 4, r - 4) - s;
    if (b < a) return;
    let start = -1;
    let last = -1;
    const top = y - s + pad;
    for (let x = a; x <= b + 0.1; x += 6) {
      const free = !obs.some((o) => x + pad < o.right + 3 && x + s - pad > o.left - 3 && top < o.bottom + 3 && y - 2 > o.top - 3);
      if (free) {
        if (start < 0) start = x;
        last = x;
      }
      if ((!free || x + 6 > b + 0.1) && start >= 0) {
        out.push({ el, edge, rx0: start - left, rx1: last - left });
        start = -1;
      }
    }
  };
  // a ledge counts only where it is really on screen: inside every scrolling box around it
  const view = (el: Element) => {
    const v = { t: 0, b: vh, l: 0, r: vw };
    for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (/(auto|scroll|hidden|clip)/.test(cs.overflowY + cs.overflowX)) {
        const r = a.getBoundingClientRect();
        v.t = Math.max(v.t, r.top);
        v.b = Math.min(v.b, r.bottom);
        v.l = Math.max(v.l, r.left);
        v.r = Math.min(v.r, r.right);
      }
      if (a === root) break;
    }
    return v;
  };
  const add = (el: Element, edge: "top" | "bottom") => {
    const r = el.getBoundingClientRect();
    if (!visible(r) || r.width < s + 8) return;
    const y = edge === "top" ? r.top + 1 : r.bottom;
    const v = view(el);
    if (y < v.t + 2 || y > v.b - 2) return; // her feet must stand inside the scrolling box
    scan(el, edge, y, r.left, Math.max(r.left, v.l), Math.min(r.right, v.r));
  };
  root.querySelectorAll(BLOCKS).forEach((el) => add(el, "top"));
  root.querySelectorAll(LINES).forEach((el) => add(el, "bottom"));
  if (!out.length) {
    // a dense screen with no free edge in view: she waits in the bottom corner until one shows
    const r = root.getBoundingClientRect();
    const x = Math.min(r.right, vw) - s - 14 - r.left;
    out.push({ el: root, edge: "floor", rx0: x, rx1: x });
  }
  return out;
}

export const MascotLedges = memo(function MascotLedges({
  snap,
  history,
  connected,
  scope,
  greet = "",
}: {
  snap: Snapshot | null;
  history: Turn[];
  connected: boolean;
  /** The screen she lives on. */
  scope: React.RefObject<HTMLElement | null>;
  /** Said once when the screen opens. */
  greet?: string;
}) {
  const size = useLaneMascotSize();
  const d = useMascotDirector(snap, history, connected);
  const p = useMascotPlay(d);
  const { play } = p;
  const pose = p.state.pose;
  const spot = SPOT[pose] ?? null;
  const idle = !spot && pose !== "sleep" && pose !== "loading";

  const el = useRef<HTMLDivElement>(null);
  const [phase, setPhase] = useState<Phase>("stand");
  const [facing, setFacing] = useState<1 | -1>(1);
  const [onRight, setOnRight] = useState(false);
  const [drag, setDrag] = useState(false);
  const [shown, setShown] = useState(false);
  /** A pointer close by: she looks at it (1 = to her right). */
  const [peer, setPeer] = useState<1 | -1 | 0>(0);

  // the engine lives in a ref: it runs every animation frame without React renders
  const eng = useRef({
    ledges: [] as Ledge[],
    scanned: 0,
    ledge: null as Ledge | null,
    /** x relative to the ledge's block (standing / running); absolute x, y while in the air */
    rx: 0,
    x: -400,
    y: -400,
    steps: [] as Step[],
    cur: null as null | { step: Step; t0: number; x0: number; y0: number; rx0: number; dur: number },
    spot: null as Spot | null,
    urgent: false,
    dragging: false,
    idleUntil: 0,
    lastY: NaN,
    shakeAt: 0,
    helloAt: 0,
    chatAt: performance.now() + 30_000,
    idle: true,
  });
  const live = useRef({ setPhase, setFacing, setOnRight, setShown, play, size });
  live.current = { setPhase, setFacing, setOnRight, setShown, play, size };
  eng.current.idle = idle;

  useEffect(() => {
    if (greet) play("wave", greet, 2800);
  }, [greet, play]);

  useEffect(() => {
    const e = eng.current;
    e.urgent = d.urgent;
    if (e.spot !== spot) {
      e.spot = spot;
      e.steps = [];
      e.idleUntil = 0;
    }
  }, [spot, d.urgent]);

  useEffect(() => {
    const e = eng.current;
    let raf = 0;
    const draw = () => {
      const s = live.current.size;
      if (el.current) el.current.style.transform = `translate(${e.x}px, ${e.y - s + s * 0.07}px)`;
    };
    /** standing or running on a ledge: read where the block is now */
    const stick = () => {
      if (!e.ledge) return;
      const w = where(e.ledge);
      e.x = w.left + e.rx;
      e.y = w.y;
    };
    const rescan = (now: number) => {
      const root = scope.current;
      if (!root) return;
      e.ledges = findLedges(root, live.current.size);
      e.scanned = now;
      if (e.cur?.step.k === "hop" || e.dragging) return;
      const mine = e.ledge ? e.ledges.find((l) => same(l, e.ledge!) && e.rx >= l.rx0 - 12 && e.rx <= l.rx1 + 12) : null;
      if (mine) {
        e.ledge = mine;
        if (!e.cur) e.rx = clamp(e.rx, mine.rx0, mine.rx1);
        return;
      }
      if (!e.ledges.length) return;
      // her ledge is gone (scrolled away, screen changed): jump to the nearest one
      const first = !e.ledge;
      const best = nearest(e.ledges, e.x, e.y);
      const w = where(best);
      e.steps = [{ k: "hop", ledge: best, to: clamp(e.x - w.left, best.rx0, best.rx1) }];
      e.cur = null;
      e.ledge = null;
      if (first) {
        e.x = w.left + best.rx1;
        e.y = w.y - 160; // drops in from above
        live.current.setShown(true);
      }
    };
    const plan = (now: number) => {
      const cur = e.ledge;
      if (!cur || !e.ledges.length) return;
      const s = live.current.size;
      const run = e.urgent ? URGENT : RUN;
      if (e.spot) {
        const tgt = spotLedge(e.ledges, e.spot, cur, e.x, e.y);
        const end = SPOT_END[e.spot];
        if (tgt && !same(tgt, cur)) {
          const wt = where(tgt);
          const wantAbs = wt.left + tgt.rx0 + (tgt.rx1 - tgt.rx0) * end;
          const take = clamp(wantAbs - where(cur).left, cur.rx0, cur.rx1);
          if (Math.abs(take - e.rx) > 20) e.steps.push({ k: "move", to: take, v: run });
          e.steps.push({ k: "hop", ledge: tgt, to: clamp(wantAbs - wt.left, tgt.rx0, tgt.rx1) });
        } else {
          const l = tgt ?? cur;
          const want = l.rx0 + (l.rx1 - l.rx0) * end;
          if (Math.abs(want - e.rx) > 8) e.steps.push({ k: "move", to: want, v: run });
          else e.steps.push({ k: "pause", ms: 600 });
        }
        return;
      }
      if (now < e.idleUntil) return;
      const wc = where(cur);
      const others = e.ledges.filter((l) => {
        if (same(l, cur)) return false;
        const dy = Math.abs(where(l).y - wc.y);
        return dy > 12 && dy < 360;
      });
      if (others.length && Math.random() < 0.38) {
        const tgt = pick(others);
        const wt = where(tgt);
        const to = tgt.rx0 + Math.random() * (tgt.rx1 - tgt.rx0);
        const take = clamp(wt.left + to - wc.left, cur.rx0, cur.rx1);
        if (Math.abs(take - e.rx) > 20) e.steps.push({ k: "move", to: take, v: Math.random() < 0.5 ? RUN : WALK });
        e.steps.push({ k: "hop", ledge: tgt, to });
      } else if (cur.rx1 - cur.rx0 > s * 0.6) {
        const mid = (cur.rx0 + cur.rx1) / 2;
        const span = cur.rx1 - cur.rx0;
        const far = e.rx < mid ? cur.rx1 - Math.random() * span * 0.2 : cur.rx0 + Math.random() * span * 0.2;
        e.steps.push({ k: "move", to: far, v: Math.random() < 0.55 ? RUN : WALK });
      }
      e.steps.push({ k: "pause", ms: 1300 + Math.random() * 2800 });
    };
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      if (now - e.scanned > 450) rescan(now);
      if (e.dragging) return;
      const c0 = e.cur;
      if (!c0 || c0.step.k !== "hop") {
        stick();
        // fell out of view while the page scrolled: look for a new ledge now
        if (e.ledge && (e.y < 0 || e.y > window.innerHeight + 4)) e.scanned = 0;
        // a fast scroll shakes her (she holds on, a little clumsy)
        if (e.ledge && !Number.isNaN(e.lastY) && Math.abs(e.y - e.lastY) > 22 && now - e.shakeAt > 7000 && e.idle) {
          e.shakeAt = now;
          live.current.play("boing", pick(SHAKE_LINES), 1100);
        }
        e.lastY = e.y;
      } else e.lastY = NaN;
      if (!e.cur) {
        if (!e.steps.length) plan(now);
        // now and then she says something of her own while idle
        if (e.idle && now > e.chatAt && !e.steps.length) {
          e.chatAt = now + 45_000 + Math.random() * 40_000;
          live.current.play("look", pick(CHATTER), 2600);
        }
        const step = e.steps.shift();
        if (!step) {
          draw();
          return;
        }
        let dur = 0;
        if (step.k === "move") {
          const dist = Math.abs(step.to - e.rx);
          dur = dist < 1 ? 0 : (dist / step.v) * 1000 + 260; // + easing in and out
          if (dist >= 1) {
            live.current.setFacing(step.to > e.rx ? 1 : -1);
            live.current.setPhase(step.v >= RUN ? "run" : "walk");
          }
        } else if (step.k === "hop") {
          const wt = where(step.ledge);
          const tx = wt.left + step.to;
          const dist = Math.hypot(tx - e.x, wt.y - e.y);
          dur = clamp(420 + dist * 1.1, 480, 1150);
          if (Math.abs(tx - e.x) > 2) live.current.setFacing(tx > e.x ? 1 : -1);
          live.current.setPhase("hop");
        } else dur = step.ms;
        e.cur = { step, t0: now, x0: e.x, y0: e.y, rx0: e.rx, dur };
      }
      const c = e.cur!;
      const u = c.dur ? clamp((now - c.t0) / c.dur, 0, 1) : 1;
      if (c.step.k === "move") {
        e.rx = c.rx0 + (c.step.to - c.rx0) * smooth(u);
        stick();
      } else if (c.step.k === "hop") {
        // the landing place is read every frame: she lands right even while the page scrolls
        const wt = where(c.step.ledge);
        const tx = wt.left + c.step.to;
        const up = Math.max(0, c.y0 - wt.y);
        const lift = 34 + up * 0.62;
        e.x = c.x0 + (tx - c.x0) * u;
        e.y = c.y0 + (wt.y - c.y0) * u - lift * 4 * u * (1 - u);
      }
      draw();
      if (u >= 1) {
        const st = c.step;
        e.cur = null;
        if (st.k === "hop") {
          e.ledge = st.ledge;
          e.rx = st.to;
          stick();
          live.current.setPhase("land");
          e.steps.unshift({ k: "pause", ms: 380 });
        } else {
          live.current.setPhase("stand");
          // at the end of a ledge she peeks over the edge first
          const l = e.ledge;
          if (st.k === "move" && l && e.idle && (e.rx - l.rx0 < 10 || l.rx1 - e.rx < 10) && Math.random() < 0.45) {
            live.current.play("look", "", 1500);
            e.steps.unshift({ k: "pause", ms: 1500 });
          }
        }
        live.current.setOnRight(e.x + live.current.size / 2 > window.innerWidth / 2);
      }
    };
    raf = requestAnimationFrame(tick);
    const soon = () => (e.scanned = 0);
    window.addEventListener("resize", soon);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", soon);
    };
  }, [scope]);

  // curious: a pointer coming close makes her turn to it, and now and then say hello
  useEffect(() => {
    const e = eng.current;
    let last = 0;
    const on = (ev: PointerEvent) => {
      const now = performance.now();
      if (now - last < 120) return;
      last = now;
      const s = live.current.size;
      const cx = e.x + s / 2;
      const cy = e.y - s / 2;
      const near = Math.hypot(ev.clientX - cx, ev.clientY - cy) < s * 2.2;
      setPeer(near && e.idle && !e.cur ? (ev.clientX > cx ? 1 : -1) : 0);
      if (near && e.idle && !e.dragging && now - e.helloAt > 14_000) {
        e.helloAt = now;
        const [ps, line] = pick(HELLO);
        live.current.play(ps, line, 1800);
      }
    };
    window.addEventListener("pointermove", on, { passive: true });
    return () => window.removeEventListener("pointermove", on);
  }, []);

  // drag her anywhere; let go and she falls onto the block below
  const grip = useRef<{ id: number; dx: number; dy: number; x0: number; y0: number; moved: boolean } | null>(null);
  const onDown = (ev: React.PointerEvent) => {
    if (p.locked || ev.button !== 0) return;
    const e = eng.current;
    ev.currentTarget.setPointerCapture(ev.pointerId);
    grip.current = { id: ev.pointerId, dx: ev.clientX - e.x, dy: ev.clientY - e.y, x0: ev.clientX, y0: ev.clientY, moved: false };
  };
  const onMove = (ev: React.PointerEvent) => {
    const g = grip.current;
    if (!g || g.id !== ev.pointerId) return;
    if (!g.moved && Math.hypot(ev.clientX - g.x0, ev.clientY - g.y0) < 6) return;
    const e = eng.current;
    if (!g.moved) {
      g.moved = true;
      e.dragging = true;
      e.cur = null;
      e.steps = [];
      e.ledge = null;
      setDrag(true);
      p.grab();
    }
    e.x = clamp(ev.clientX - g.dx, 4, window.innerWidth - size - 4);
    e.y = clamp(ev.clientY - g.dy, size, window.innerHeight - 4);
    if (el.current) el.current.style.transform = `translate(${e.x}px, ${e.y - size + size * 0.07}px)`;
  };
  const onUp = (ev: React.PointerEvent, tapped: boolean) => {
    const g = grip.current;
    if (!g || g.id !== ev.pointerId) return;
    grip.current = null;
    const e = eng.current;
    if (g.moved) {
      e.dragging = false;
      setDrag(false);
      const below = e.ledges.filter((l) => {
        const w = where(l);
        return w.y >= e.y - 4 && e.x + size > w.left + l.rx0 && e.x < w.left + l.rx1 + size;
      });
      const best = below.sort((a, b) => where(a).y - where(b).y)[0] ?? nearest(e.ledges, e.x, e.y);
      if (best) e.steps = [{ k: "hop", ledge: best, to: clamp(e.x - where(best).left, best.rx0, best.rx1) }];
      e.idleUntil = performance.now() + 8000;
      p.drop();
    } else if (tapped) p.tap();
  };
  const cancel = useCallback(() => {
    grip.current = null;
    eng.current.dragging = false;
    setDrag(false);
  }, []);

  const moving = phase === "walk" || phase === "run";
  const show: PoseId = drag ? "held" : phase === "hop" ? "boing" : phase === "land" ? "land" : moving ? (phase === "run" ? "run" : "walk") : pose;
  // standing: face a pointer close by, else the work (mic left, loudspeaker right), else the middle
  const rest: 1 | -1 = peer || (spot === "mic" ? -1 : spot === "output" ? 1 : onRight ? -1 : 1);
  const say = drag ? HELD_SAY : moving || phase === "hop" ? "" : p.state.say;

  return (
    <div
      ref={el}
      className={`mv-ledge${onRight ? " on-right" : ""}${drag ? " is-dragging" : ""}${phase === "hop" ? " is-hopping" : ""}${shown ? "" : " is-hidden"}`}
      style={{ pointerEvents: p.locked ? "none" : undefined }}
      aria-hidden
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={(ev) => onUp(ev, true)}
      onPointerCancel={(ev) => {
        onUp(ev, false);
        cancel();
      }}
    >
      {say && (
        <span className="mv-say" key={say}>
          {say}
        </span>
      )}
      <Mascot pose={show} size={size} facing={drag || moving || phase === "hop" ? facing : rest} />
    </div>
  );
});

function nearest(ls: Ledge[], x: number, y: number): Ledge {
  let best = ls[0];
  let bd = Infinity;
  for (const l of ls) {
    const w = where(l);
    const a = w.left + l.rx0;
    const b = w.left + l.rx1;
    const dx = x < a ? a - x : x > b ? x - b : 0;
    const dd = Math.hypot(dx, w.y - y);
    if (dd < bd) [best, bd] = [l, dd];
  }
  return best;
}

/** A ledge on the block where this part of the work happens. */
function spotLedge(ls: Ledge[], spot: Spot, cur: Ledge, x: number, y: number): Ledge | null {
  for (const sel of SPOT_BLOCKS[spot]) {
    const on = ls.filter((l) => l.el.matches(sel));
    if (!on.length) continue;
    const mine = on.find((l) => same(l, cur));
    if (mine) return mine;
    const end = SPOT_END[spot];
    return on.sort((a, b) => {
      if (end === 0) return where(a).left + a.rx0 - (where(b).left + b.rx0);
      if (end === 1) return where(b).left + b.rx1 - (where(a).left + a.rx1);
      return Math.abs(where(a).y - y) - Math.abs(where(b).y - y) || Math.abs(where(a).left - x) - Math.abs(where(b).left - x);
    })[0];
  }
  return null;
}
