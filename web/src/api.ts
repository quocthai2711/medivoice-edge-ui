// Types and calls for the local MediVoice server (src/web/server.py). Same origin, no network.

export type Kind = "ok" | "advisory" | "blocked" | "error";

export interface Outcome {
  request_id: number;
  kind: Kind;
  origin: string;
  source_text: string;
  translated_text: string;
  source_lang: string;
  target_lang: string;
  codes: string[];
  reasons: string[];
  error: string;
  engine: string;
  asr_confidence: number | null;
  asr_ms: number | null;
  mt_ms: number | null;
  tts_first_ms: number | null;
  total_ms: number | null;
  is_current: boolean;
  confirmed: boolean;
  needs_confirm: boolean;
  emergency?: Emergency | null;
}

/** Emergency phrase found in a turn (src/clinical/emergency.py, configs/emergency_terms.json).
 *  "alert" = affirmative mention (red alert); "notice" = negated / asked / conditional. */
export interface Emergency {
  level: "alert" | "notice";
  severity: "critical" | "high";
  severity_label: string;
  concept: string;
  label: string;
  concepts: string[];
  labels?: string[];
  reason: "" | "negated" | "question" | "conditional";
  reason_label: string;
  phrase_source: string;
  phrase_target: string;
  phrase_source_from_list: boolean;
  phrase_target_from_list: boolean;
  found_in: string[];
}

export interface Turn {
  request_id: number;
  time: string;
  source_lang: string;
  target_lang: string;
  source_text: string;
  translated_text: string;
  kind: Kind;
  codes: string[];
  reasons: string[];
  origin?: string;
  engine?: string;
  asr_confidence?: number | null;
  asr_ms: number | null;
  mt_ms: number | null;
  tts_first_ms: number | null;
  total_ms: number | null;
  emergency?: Emergency | null;
}

export interface Pair {
  id: string;
  label: string;
  status: "ready" | "loading" | "preparing" | "error";
  active: boolean;
  note: string;
}

/** Nhanh / Chính xác for one language (Korean first); see src/web/backend.py translation_modes(). */
export interface TranslationMode {
  mode: "fast" | "accurate";
  /** Modes installed on this machine; the others in `options` show disabled. */
  modes: string[];
  options: string[];
  /** false with a reason ("đang chuẩn bị", "chưa cài cặp này") when switching is not possible. */
  available: boolean;
  reason: string;
  /** Trade-off per mode: the pipeline's measured text, or a neutral one. */
  notes: Record<string, string>;
  measured: boolean;
}

export interface BatchSummary {
  id: number;
  state: "collecting" | "running" | "done" | "cancelled";
  lang: string;
  play: boolean;
  total: number;
  done: number;
  errors: number;
  p50_ms: number | null;
  p95_ms: number | null;
  under_2s: number;
  measured: number;
}

export interface BatchRow {
  index: number;
  name: string;
  status: "waiting" | "running" | "done" | "error";
  detected_lang: string;
  direction: string;
  source_text: string;
  translated_text: string;
  outcome: Kind | "";
  safety_codes: string[];
  audio_s: number;
  asr_ms: number | null;
  mt_ms: number | null;
  tts_first_ms: number | null;
  total_ms: number | null;
  error: string;
}

export interface Snapshot {
  version: number;
  fake: boolean;
  mic_replay: string | null;
  stage: string;
  banner: string;
  worker_status: string;
  /** "<src>_to_<tgt>" inside the active pair, e.g. "vi_to_en", "zh_to_vi". */
  direction: string;
  /** Active language pair id: "vi-en" | "vi-zh" | "vi-ko". */
  pair: string;
  source_lang: string;
  target_lang: string;
  model_tier: string;
  effective_tier: string;
  voice: "female" | "male";
  auto_play: boolean;
  /** Emergency alert beeps (Cài đặt), off by default. */
  alert_sound?: boolean;
  models: Record<string, string>;
  tts_note: string;
  transcript: string;
  asr_confidence: number | null;
  mismatch_warning: string | null;
  outcome: Outcome | null;
  recording: { active: boolean; elapsed_s: number; level: number; max_s: number };
  speaking: boolean;
  busy: boolean;
  continuous: { active: boolean; started_at: number | null; segments: { phase: string; source_text: string }[] };
  /** Latest Hội thoại run: its turns have request_id > after (visit summary). */
  conv_run?: { after: number; started: number; stopped: number | null } | null;
  history_count: number;
  history_tail: Turn[];
  pairs: Pair[];
  translation_modes?: Record<string, TranslationMode>;
  batch: BatchSummary | null;
  guard: string | null;
  practice: { active: boolean; phase?: string; lang?: string; level?: number };
  /** "android" on the tablet build (android/): laptop-only screens are hidden. */
  platform?: string;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function handle<T>(res: Response): Promise<T> {
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    const d = data as { message?: string; detail?: string } | null;
    throw new ApiError(res.status, d?.message || d?.detail || `Lỗi máy chủ (${res.status})`);
  }
  return data as T;
}

export async function get<T>(path: string): Promise<T> {
  return handle<T>(await fetch(path, { cache: "no-store" }));
}

export async function post<T = { ok: boolean; message?: string }>(path: string, body?: unknown): Promise<T> {
  return handle<T>(
    await fetch(path, {
      method: "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    }),
  );
}

export async function postBytes<T>(path: string, data: Blob | ArrayBuffer): Promise<T> {
  return handle<T>(await fetch(path, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: data }));
}

export const LANG_VI: Record<string, string> = {
  vi: "Tiếng Việt",
  en: "Tiếng Anh",
  zh: "Tiếng Trung",
  ko: "Tiếng Hàn",
};

/** Short names for direction labels: "Việt → Hàn". */
export const LANG_NAME: Record<string, string> = { vi: "Việt", en: "Anh", zh: "Trung", ko: "Hàn" };

export const LANG_SHORT: Record<string, string> = { vi: "VI", en: "EN", zh: "ZH", ko: "KO" };

export function ms(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (v >= 1000) return `${(v / 1000).toFixed(v >= 10000 ? 1 : 2).replace(".", ",")} s`;
  return `${Math.round(v)} ms`;
}

export function clock(totalSeconds: number): string {
  const s = Math.max(0, Math.floor(totalSeconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(sec).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}
