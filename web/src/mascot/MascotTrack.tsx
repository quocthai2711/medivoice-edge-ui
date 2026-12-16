import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { Snapshot, Turn } from "../api";
import { Mascot } from "./Mascot";
import { placedByState, useMascotDirector } from "./director";
import { HELD_SAY, useMascotPlay } from "./play";
import type { PoseId } from "./poses";
import "./mascot.css";

const DROP_HOLD_MS = 20_000;
const STROLL_MS = 18_000;

/** Vivi walking along a bar. The director gives a pose and a place (0..1); this component
 *  walks there (walk or run pose while moving, facing the way it goes) and then plays the pose.
 *  Tap her for a reaction; drag her along the bar and she stays where she is dropped until the
 *  app's state sends her somewhere else. */
export const MascotTrack = memo(function MascotTrack({
  snap,
  history,
  connected,
  size = 64,
  bubble = true,
  className = "",
}: {
  snap: Snapshot | null;
  history: Turn[];
  connected: boolean;
  size?: number;
  bubble?: boolean;
  className?: string;
}) {
  const d = useMascotDirector(snap, history, connected);
  const p = useMascotPlay(d);
  // Where the user dropped her. Idle strolls wait 20 s; the app's work moves her at once.
  const [dropped, setDropped] = useState<{ x: number; base: number; at: number } | null>(null);
  const stale =
    dropped !== null && dropped.base !== d.x && (placedByState(d.pose) || Date.now() - dropped.at > DROP_HOLD_MS);
  useEffect(() => {
    if (stale) setDropped(null);
  }, [stale]);
  // Idle strolls are rare and short (calm on a big screen): the director suggests a new place
  // every few seconds; she takes one at most every STROLL_MS and only half the way. The app's
  // work (listening at the mic end, speaking at the loudspeaker end) moves her at once.
  const stroll = useRef({ shown: d.x, seen: d.x, at: 0 });
  const st = stroll.current;
  if (placedByState(d.pose)) {
    st.shown = d.x;
    st.seen = d.x;
  } else if (d.x !== st.seen) {
    st.seen = d.x;
    const now = Date.now();
    if (now - st.at > STROLL_MS) {
      st.at = now;
      st.shown = st.shown + (d.x - st.shown) * 0.5;
    }
  }
  const x = dropped && !stale ? dropped.x : st.shown;
  const { drop } = p;
  const onDrop = useCallback(
    (nx: number) => {
      setDropped({ x: nx, base: d.x, at: Date.now() });
      drop();
    },
    [d.x, drop],
  );
  return (
    <Walker
      x={x}
      pose={p.state.pose}
      say={bubble ? p.state.say : ""}
      urgent={d.urgent}
      size={size}
      className={className}
      interactive={!p.locked}
      onTap={p.tap}
      onGrab={p.grab}
      onDrop={onDrop}
    />
  );
});

/** Vivi's height on the blocks of a screen (MascotLedges): window height / 10, 60–84 px; a
 *  phone keeps her at 64–72 px and a short window at 56 px, so she still reads as a character. */
export function useLaneMascotSize(): number {
  const pick = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    let s = Math.round(h / 10);
    if (w <= 700) s = Math.max(48, Math.min(s, 54));
    else if (h < 560) s = Math.min(s, 56);
    return Math.max(48, Math.min(84, s));
  };
  const [size, setSize] = useState(pick);
  useEffect(() => {
    const onResize = () => setSize(pick());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  return size;
}

/** Vivi's height on the status bar: window height / 7.5, 88–120 px (≈120 on a
 *  14" tablet, ≈96 on a 1080p laptop at 125%), so she reads from across the desk. */
export function useBarMascotSize(): number {
  const pick = () => Math.round(Math.min(120, Math.max(88, window.innerHeight / 7.5)));
  const [size, setSize] = useState(pick);
  useEffect(() => {
    const onResize = () => setSize(pick());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  return size;
}

interface Grip {
  id: number;
  x0: number;
  y0: number;
  start: number;
  at: number;
  moved: boolean;
}

export function Walker({
  x,
  pose,
  say,
  urgent,
  size,
  className = "",
  interactive = false,
  onTap,
  onGrab,
  onDrop,
}: {
  x: number;
  pose: PoseId;
  say: string;
  urgent: boolean;
  size: number;
  className?: string;
  interactive?: boolean;
  onTap?: () => void;
  onGrab?: () => void;
  /** Dropped at this place on the bar (0..1). */
  onDrop?: (x: number) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [moving, setMoving] = useState(false);
  const [facing, setFacing] = useState<1 | -1>(1);
  const [dur, setDur] = useState(0);
  const [dragPx, setDragPx] = useState<number | null>(null);
  const lastPx = useRef<number | null>(null);
  const grip = useRef<Grip | null>(null);

  useLayoutEffect(() => {
    const el = track.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const span = Math.max(0, width - size);
  const basePx = Math.max(0, Math.min(1, x)) * span;

  useEffect(() => {
    if (!width) return;
    const prev = lastPx.current;
    lastPx.current = basePx;
    if (prev === null || Math.abs(basePx - prev) < 4) {
      setDur(0);
      return;
    }
    // an unhurried walk that starts and stops softly (ease-in-out); a run for an emergency
    const speed = urgent ? 280 : 70; // px per second
    const ms = Math.min(urgent ? 2600 : 6000, Math.max(700, (Math.abs(basePx - prev) / speed) * 1000));
    setFacing(basePx > prev ? 1 : -1);
    setDur(ms);
    setMoving(true);
    const t = window.setTimeout(() => setMoving(false), ms);
    return () => window.clearTimeout(t);
  }, [basePx, width, urgent]);

  const dragging = dragPx !== null;
  const px = dragging ? dragPx : basePx;

  const end = (e: React.PointerEvent, tapped: boolean) => {
    const g = grip.current;
    if (!g || g.id !== e.pointerId) return;
    grip.current = null;
    if (g.moved) {
      lastPx.current = g.at; // the drop place is where she is: no walk back
      setDragPx(null);
      setMoving(false);
      setDur(0);
      onDrop?.(span ? g.at / span : 0.5);
    } else if (tapped) {
      onTap?.();
    }
  };
  const handlers = interactive
    ? {
        onPointerDown: (e: React.PointerEvent) => {
          if (e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          grip.current = { id: e.pointerId, x0: e.clientX, y0: e.clientY, start: px, at: px, moved: false };
        },
        onPointerMove: (e: React.PointerEvent) => {
          const g = grip.current;
          if (!g || g.id !== e.pointerId) return;
          const dx = e.clientX - g.x0;
          if (!g.moved && Math.hypot(dx, e.clientY - g.y0) < 6) return;
          if (!g.moved) {
            g.moved = true;
            onGrab?.();
          }
          const nx = Math.max(0, Math.min(span, g.start + dx));
          if (Math.abs(nx - g.at) > 1) setFacing(nx > g.at ? 1 : -1);
          g.at = nx;
          setDragPx(nx);
        },
        onPointerUp: (e: React.PointerEvent) => end(e, true),
        onPointerCancel: (e: React.PointerEvent) => end(e, false),
      }
    : {};

  // While standing still Vivi faces the middle of the bar, or the loudspeaker while speaking.
  const restFacing: 1 | -1 = pose === "speak" ? 1 : pose === "listen" || pose === "nod" || pose === "miccheck" ? -1 : facing;
  const shown: PoseId = dragging ? "held" : moving ? (urgent ? "run" : "walk") : pose;
  const bubble = dragging ? HELD_SAY : moving ? "" : say;

  return (
    <div className={`mv-track ${className}`} ref={track} aria-hidden>
      <div
        className={`mv-walker${interactive ? " is-touchable" : ""}${dragging ? " is-dragging" : ""}`}
        style={{
          transform: `translate(${px}px, ${dragging ? -12 : 0}px)`,
          transitionDuration: `${dragging ? 0 : dur}ms`,
          transitionTimingFunction: "cubic-bezier(0.45, 0, 0.55, 1)",
        }}
        {...handlers}
      >
        {bubble && (
          <span className="mv-say" key={bubble}>
            {bubble}
          </span>
        )}
        <Mascot pose={shown} size={size} facing={dragging || moving ? facing : restFacing} />
      </div>
    </div>
  );
}
