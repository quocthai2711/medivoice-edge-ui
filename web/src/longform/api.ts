// "Đoạn dài" (long passage) state from src/web/longform_routes.py: its own SSE stream.
// "longform" events carry the whole state; "longform-tick" events (level, elapsed time, the
// words being heard, stats: several a second) carry everything except the sentences, which
// are kept from the last full event. Unchanged sentences keep their object identity.
import { useEffect, useState } from "react";
import { get, type Emergency, type Kind } from "../api";
import { shareStructure } from "../live";

export interface LFSentence {
  id: number;
  no: number;
  paragraph: number;
  text: string;
  translation: string;
  /** provisional: translated at a pause, may still change once; open: the speaker went on,
   *  being heard again; final. */
  status: "provisional" | "open" | "final";
  revision: number;
  kind: Kind | "pending";
  reasons: string[];
  emergency?: Emergency | null;
  lag_s: number | null;
  mt_ms: number | null;
  start_s: number;
  end_s: number;
  reason: string;
  term_hits?: string[];
}

export interface LFStats {
  audio_s: number;
  sentences: number;
  revised: number;
  engine: string;
  asr_rtf: number | null;
  rtf: number | null;
  mt_p50_ms: number | null;
  lag_p50_s: number | null;
  lag_p90_s: number | null;
  decodes?: number;
  simulated: boolean;
}

export interface LFState {
  version: number;
  phase: "idle" | "loading" | "listening" | "finishing" | "done" | "error";
  active: boolean;
  source: "" | "mic" | "file" | "replay" | "simulated";
  file_name: string;
  lang: string;
  target: string;
  pair: string;
  fake: boolean;
  mic_replay: boolean;
  started_at: number | null;
  finished_at: number | null;
  elapsed_s: number;
  total_s: number | null;
  speed: number;
  level: number;
  sentences: LFSentence[];
  tail: string;
  stats: LFStats;
  warning: string;
  error: string;
  reading: { active: boolean; sentence_id: number | null };
  live_read: boolean;
}

export function useLongForm(): LFState | null {
  const [state, setState] = useState<LFState | null>(null);
  useEffect(() => {
    let es: EventSource | null = null;
    let closed = false;
    if (new URLSearchParams(window.location.search).has("static")) {
      void get<LFState>("/api/longform/state").then((s) => !closed && setState(s));
      return () => {
        closed = true;
      };
    }
    void get<LFState>("/api/longform/state").then((s) => !closed && setState((old) => old ?? s));
    const open = () => {
      if (closed || es) return;
      es = new EventSource("/api/longform/stream");
      es.addEventListener("longform", (ev) => {
        const next = JSON.parse((ev as MessageEvent).data) as LFState;
        setState((old) => (old ? shareStructure(old, next) : next));
      });
      es.addEventListener("longform-tick", (ev) => {
        const tick = JSON.parse((ev as MessageEvent).data) as Omit<LFState, "sentences">;
        setState((old) => (old ? shareStructure(old, { ...tick, sentences: old.sentences }) : old));
      });
    };
    const close = () => {
      es?.close();
      es = null;
    };
    // A page kept in the back/forward cache must not hold the stream open.
    const onShow = (ev: PageTransitionEvent) => {
      if (ev.persisted) open();
    };
    window.addEventListener("pagehide", close);
    window.addEventListener("pageshow", onShow);
    open();
    return () => {
      closed = true;
      window.removeEventListener("pagehide", close);
      window.removeEventListener("pageshow", onShow);
      close();
    };
  }, []);
  return state;
}

export function secs(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(digits).replace(".", ",")} s`;
}

export function num(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toFixed(digits).replace(".", ",");
}
