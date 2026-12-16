// Calls to /api/learn/* and the one shared "what is playing" state of the module.
// Own fetch wrapper: learning errors carry a `reason` (session_gone, ...) besides the status.
import { useSyncExternalStore } from "react";
import type { Lang, SpeakResult } from "./types";

export class LearnError extends Error {
  status: number;
  reason: string;
  constructor(status: number, message: string, reason = "") {
    super(message);
    this.status = status;
    this.reason = reason;
  }
}

/** 409: the pipeline is held by a translation, a batch or another learner action. */
export const isBusy = (e: unknown): boolean => e instanceof LearnError && e.status === 409;
/** 404 session_gone: the server restarted, the session is too old or the learner switched. */
export const isGone = (e: unknown): boolean => e instanceof LearnError && e.reason === "session_gone";
export const errText = (e: unknown): string =>
  e instanceof Error ? e.message : typeof e === "string" ? e : "Có lỗi chưa rõ. Thử lại sau giây lát.";

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method,
      cache: "no-store",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new LearnError(0, "Không kết nối được máy chủ cục bộ. Kiểm tra ứng dụng còn chạy rồi thử lại.", "offline");
  }
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    const d = data as { message?: string; detail?: string; reason?: string } | null;
    throw new LearnError(res.status, d?.message || d?.detail || `Lỗi máy chủ (${res.status})`, d?.reason || "");
  }
  return data as T;
}

export const lget = <T>(path: string): Promise<T> => call<T>("GET", path);
export const lpost = <T>(path: string, body: unknown = {}): Promise<T> => call<T>("POST", path, body);
export const ldel = <T>(path: string): Promise<T> => call<T>("DELETE", path);

// ------------------------------------------------------------------ audio
// The laptop has one pair of speakers and the server plays one sound at a time (a second
// request gets 409), so the module keeps one "now playing" key. A play call lasts as long as
// the sound does: the key is the real playing state, not a guess.
let playing: string | null = null;
const subs = new Set<() => void>();
function setPlaying(key: string | null): void {
  if (playing === key) return;
  playing = key;
  subs.forEach((f) => f());
}
const subscribe = (fn: () => void) => {
  subs.add(fn);
  return () => {
    subs.delete(fn);
  };
};
/** Key of the sound being played by this window, or null. */
export function usePlaying(): string | null {
  return useSyncExternalStore(subscribe, () => playing);
}
export const isPlaying = (): boolean => playing !== null;

export interface PlayOutcome {
  ok: boolean;
  /** Nothing was sent: another sound of this window is still playing. */
  skipped?: boolean;
  busy?: boolean;
  gone?: boolean;
  message?: string;
  seconds?: number;
}

/** Run one play call under `key`. Never throws: the outcome says what happened. */
export async function play(key: string, run: () => Promise<SpeakResult>): Promise<PlayOutcome> {
  if (playing !== null) return { ok: false, skipped: true };
  setPlaying(key);
  try {
    const r = await run();
    if (!r.ok) return { ok: false, message: r.message || "Không phát được âm thanh." };
    return { ok: true, seconds: r.seconds };
  } catch (e) {
    return { ok: false, busy: isBusy(e), gone: isGone(e), message: errText(e) };
  } finally {
    setPlaying(null);
  }
}

export type SpeakWhat = { ref: string } | { text: string } | { card_id: string };

export const speakItem = (key: string, lang: Lang, what: SpeakWhat, slow = false): Promise<PlayOutcome> =>
  play(key, () => lpost<SpeakResult>("/api/learn/speak", { lang, slow, ...what }));

export const speakExercise = (key: string, sessionId: string, exerciseId: string, slow = false, part?: string): Promise<PlayOutcome> =>
  play(key, () => lpost<SpeakResult>(`/api/learn/session/${sessionId}/speak`, { exercise_id: exerciseId, slow, part }));

export const playAttempt = (key: string): Promise<PlayOutcome> =>
  play(key, () => lpost<SpeakResult>("/api/learn/attempt/play"));
