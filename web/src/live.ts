// Live state from the server-sent event stream (src/web/server.py), held in one module-level
// store so each component can subscribe to the part it shows:
//
//   useLive()            whole state (snapshot + session history + connection); for the shell
//   useSnap(select)      one slice of the snapshot; re-renders only when that slice changes
//   useMeter() /         microphone level and elapsed time at meter rate (~12 per second). These
//   subscribeMeter(fn)   arrive as small "meter" events and never touch the snapshot, so a level
//                        meter does not re-render the screen around it.
//
// Snapshots are merged with structural sharing: any part that did not change keeps its object
// identity, so React.memo components and useSnap selectors skip work for free. The server only
// sends a "state" event when something changed.
import { useEffect, useState, useSyncExternalStore } from "react";
import { get, type Snapshot, type Turn } from "./api";

export interface Live {
  snap: Snapshot | null;
  history: Turn[];
  connected: boolean;
}

/** Microphone meter: single-sentence recording (`active`, `elapsed_s`, `level`) and the
 *  "Nói theo" practice recorder (`practice_level`). Levels are 0..1. */
export interface Meter {
  active: boolean;
  elapsed_s: number;
  level: number;
  practice_level: number;
}

/** Reuse `prev` wherever `next` is deep-equal to it (JSON values only). Returns `prev` itself
 *  when nothing changed. */
export function shareStructure<T>(prev: T, next: T): T {
  if (prev === next) return prev;
  if (typeof prev !== "object" || typeof next !== "object" || prev === null || next === null) return next;
  const pa = Array.isArray(prev);
  if (pa !== Array.isArray(next)) return next;
  if (pa) {
    const p = prev as unknown[];
    const n = next as unknown[];
    let same = p.length === n.length;
    const out = new Array(n.length);
    for (let i = 0; i < n.length; i++) {
      out[i] = i < p.length ? shareStructure(p[i], n[i]) : n[i];
      if (out[i] !== p[i]) same = false;
    }
    return same ? prev : (out as T);
  }
  const p = prev as Record<string, unknown>;
  const n = next as Record<string, unknown>;
  const keys = Object.keys(n);
  let same = keys.length === Object.keys(p).length;
  const out: Record<string, unknown> = {};
  for (const k of keys) {
    out[k] = k in p ? shareStructure(p[k], n[k]) : n[k];
    if (out[k] !== p[k] || !(k in p)) same = false;
  }
  return same ? prev : (out as T);
}

// ------------------------------------------------------------------ store
let live: Live = { snap: null, history: [], connected: false };
const subs = new Set<() => void>();

function setLive(patch: Partial<Live>): void {
  let changed = false;
  for (const k of Object.keys(patch) as (keyof Live)[]) {
    if (patch[k] !== live[k]) changed = true;
  }
  if (!changed) return;
  live = { ...live, ...patch };
  subs.forEach((f) => f());
}

function subscribeLive(fn: () => void): () => void {
  subs.add(fn);
  startLive();
  return () => {
    subs.delete(fn);
  };
}

const getLive = (): Live => live;

export function useLive(): Live {
  return useSyncExternalStore(subscribeLive, getLive);
}

/** One slice of the snapshot. `select` must return a primitive or a part of the snapshot
 *  itself (not a new object), so the result is stable while that part is unchanged. */
export function useSnap<T>(select: (snap: Snapshot | null) => T): T {
  return useSyncExternalStore(subscribeLive, () => select(live.snap));
}

// ------------------------------------------------------------------ meter
const METER_ZERO: Meter = { active: false, elapsed_s: 0, level: 0, practice_level: 0 };
let meter: Meter = METER_ZERO;
const meterSubs = new Set<(m: Meter) => void>();

function setMeter(next: Meter): void {
  const m = meter;
  if (m.active === next.active && m.elapsed_s === next.elapsed_s && m.level === next.level && m.practice_level === next.practice_level) {
    return;
  }
  meter = next;
  meterSubs.forEach((f) => f(next));
}

export function getMeter(): Meter {
  return meter;
}

/** Call `fn` on every meter change (not called at subscribe time; read getMeter() for the
 *  current value). Use it to write a CSS variable or a text node without a React render. */
export function subscribeMeter(fn: (m: Meter) => void): () => void {
  meterSubs.add(fn);
  return () => {
    meterSubs.delete(fn);
  };
}

const subscribeMeterStore = (fn: () => void) => subscribeMeter(fn);

/** Meter as React state, for a small leaf component (it re-renders ~12 times a second while
 *  a meter is running). */
export function useMeter(): Meter {
  return useSyncExternalStore(subscribeMeterStore, getMeter);
}

// ------------------------------------------------------------------ session history
// Turns by request id (ids only grow for the life of the server process).
let turns = new Map<number, Turn>();
let fetching = false;
let refetchWanted = false;

function sortedTurns(): Turn[] {
  return Array.from(turns.values()).sort((a, b) => a.request_id - b.request_id);
}

async function refetchHistory(): Promise<void> {
  if (fetching) {
    refetchWanted = true;
    return;
  }
  fetching = true;
  try {
    const res = await get<{ items: Turn[] }>("/api/history");
    const next = new Map<number, Turn>();
    for (const t of res.items) {
      const old = turns.get(t.request_id);
      next.set(t.request_id, old ? shareStructure(old, t) : t);
    }
    turns = next;
    setLive({ history: shareStructure(live.history, sortedTurns()) });
  } catch {
    /* the stream will retry */
  } finally {
    fetching = false;
    if (refetchWanted) {
      refetchWanted = false;
      void refetchHistory();
    }
  }
}

/** Merge the snapshot's newest turns. Returns the new history array when it changed. */
function mergeTail(s: Snapshot): Turn[] | null {
  let changed = false;
  if (s.history_count === 0 && turns.size > 0) {
    // "Phiên mới" cleared the session.
    turns = new Map();
    changed = true;
  }
  for (const t of s.history_tail) {
    const old = turns.get(t.request_id);
    const next = old ? shareStructure(old, t) : t;
    if (next !== old) {
      turns.set(t.request_id, next);
      changed = true;
    }
  }
  if (turns.size > s.history_count) {
    // Fewer turns on the server than here: a new session started, or the server's history
    // cap dropped its oldest turns. Ids only grow, so the newest `history_count` are current.
    const ids = Array.from(turns.keys()).sort((a, b) => a - b);
    for (const id of ids.slice(0, ids.length - s.history_count)) turns.delete(id);
    changed = true;
  }
  if (turns.size < s.history_count) {
    // More than the snapshot's tail is missing (first load, reconnect).
    void refetchHistory();
    return null;
  }
  return changed ? sortedTurns() : null;
}

// ------------------------------------------------------------------ stream
let es: EventSource | null = null;
let running = false;
let retryTimer = 0;
let retryMs = 1000;

function onState(ev: Event): void {
  const parsed = JSON.parse((ev as MessageEvent).data) as Snapshot;
  const snap = live.snap ? shareStructure(live.snap, parsed) : parsed;
  setMeter({
    active: snap.recording.active,
    elapsed_s: snap.recording.elapsed_s,
    level: snap.recording.level,
    practice_level: snap.practice?.level ?? 0,
  });
  const history = mergeTail(snap);
  setLive(history ? { snap, history } : { snap });
}

function onMeter(ev: Event): void {
  const m = JSON.parse((ev as MessageEvent).data) as Partial<Meter>;
  setMeter({
    active: !!m.active,
    elapsed_s: m.elapsed_s ?? 0,
    level: m.level ?? 0,
    practice_level: m.practice_level ?? 0,
  });
}

function onBle(ev: Event): void {
  // Bluetooth readings: the health screen refreshes its history.
  window.dispatchEvent(new CustomEvent("mv-ble", { detail: JSON.parse((ev as MessageEvent).data) }));
}

function openStream(): void {
  if (!running || es) return;
  const src = new EventSource("/api/stream");
  es = src;
  src.addEventListener("state", onState);
  src.addEventListener("meter", onMeter);
  src.addEventListener("ble", onBle);
  src.onopen = () => {
    retryMs = 1000;
    setLive({ connected: true });
    void refetchHistory();
  };
  src.onerror = () => {
    setLive({ connected: false });
    // While the server is unreachable the browser retries by itself (retry: 1000). When it
    // gives up (an HTTP error while the server restarts) reconnect here, backing off to 8 s.
    if (src.readyState === EventSource.CLOSED && es === src) {
      closeStream();
      retryTimer = window.setTimeout(openStream, retryMs);
      retryMs = Math.min(retryMs * 2, 8000);
    }
  };
}

function closeStream(): void {
  window.clearTimeout(retryTimer);
  if (es) {
    es.close();
    es = null;
  }
}

// A hidden page kept by the browser's back/forward cache must not hold the stream open (each
// one would keep a connection to the local server); reopen when the page is shown again.
function onPageHide(): void {
  closeStream();
}
function onPageShow(ev: PageTransitionEvent): void {
  if (ev.persisted) openStream();
}

/** Open the state stream (once; it lives as long as the page). main.tsx calls this before
 *  React renders, so the first snapshot is already on its way while the shell mounts. */
export function startLive(): void {
  if (running) return;
  running = true;
  if (new URLSearchParams(window.location.search).has("static")) {
    // Screenshot mode (headless capture): one snapshot, no open stream, no animation.
    document.documentElement.classList.add("no-motion");
    void get<Snapshot>("/api/state").then((s) => {
      onState(new MessageEvent("state", { data: JSON.stringify(s) }));
      setLive({ connected: true });
      void refetchHistory();
    });
    return;
  }
  window.addEventListener("pagehide", onPageHide);
  window.addEventListener("pageshow", onPageShow);
  openStream();
}

/** Re-render every `ms` while `active` (timers). For an elapsed clock prefer <Elapsed> in
 *  ui.tsx, which keeps the ticking inside one small component. */
export function useTicker(active: boolean, ms = 250): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setNow(Date.now()), ms);
    return () => window.clearInterval(id);
  }, [active, ms]);
  return now;
}
