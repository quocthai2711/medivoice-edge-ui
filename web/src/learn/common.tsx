// Shared pieces of "Học câu cơ bản": the contract types (types.ts), names and icons, the
// learner's choices kept on this laptop, and the small components every view uses.
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { CircleAlert, Snail, Star, Volume2 } from "lucide-react";
import { useSnap } from "../live";
import { toast } from "../ui";
import { errText, speakItem, usePlaying, type PlayOutcome, type SpeakWhat } from "./api";
import type { Foreign, Lang, Phrase, Profile, SkipKind, Speaker, SrsItem } from "./types";

export type * from "./types";

// ------------------------------------------------------------------ names
export const LANGS: readonly Lang[] = ["en", "zh", "ko", "vi"];
export const TARGETS: { id: Lang; label: string; sub?: string }[] = [
  { id: "en", label: "Tiếng Anh" },
  { id: "zh", label: "Tiếng Trung" },
  { id: "ko", label: "Tiếng Hàn" },
  { id: "vi", label: "Tiếng Việt", sub: "cho người nước ngoài" },
];
export const MEANING_LANGS: { id: Foreign; label: string }[] = [
  { id: "en", label: "English" },
  { id: "zh", label: "中文" },
  { id: "ko", label: "한국어" },
];
export const LANG_NAME: Record<Lang, string> = { vi: "tiếng Việt", en: "tiếng Anh", zh: "tiếng Trung", ko: "tiếng Hàn" };
export const LANG_TITLE: Record<Lang, string> = { vi: "Tiếng Việt", en: "Tiếng Anh", zh: "Tiếng Trung", ko: "Tiếng Hàn" };
export const ROMAN_NAME: Partial<Record<Lang, string>> = { zh: "pinyin", ko: "phiên âm Latinh" };

export const SPEAKER: Record<string, string> = { staff: "Nhân viên y tế", patient: "Người bệnh", both: "Ai cũng dùng" };
export const speakerLine = (s: Speaker | undefined): string =>
  s === "staff" ? "Nhân viên y tế nói" : s === "patient" ? "Người bệnh nói" : s === "both" ? "Ai cũng dùng" : "";

export const isCjk = (lang: Lang | undefined): boolean => lang === "zh" || lang === "ko";
/** Class for a text in `lang`: CJK text uses the installed Windows CJK fonts. */
export const tx = (lang: Lang | undefined, cls = ""): string => (isCjk(lang) ? `${cls} cjk`.trim() : cls);

export function roman(p: Phrase, lang: Lang): string {
  return lang === "zh" ? p.zh_pinyin : lang === "ko" ? p.ko_rr : "";
}
/** What the phrase means, in the learner's own language. */
export function meaning(p: Phrase, lang: Lang, meaningLang: Foreign): string {
  return lang === "vi" ? p[meaningLang] : p.vi;
}
export function meaningLangOf(lang: Lang, meaningLang: Foreign): Lang {
  return lang === "vi" ? meaningLang : "vi";
}

/** "2026-11-24" -> "24/11". */
export function shortDay(day: string | null | undefined): string {
  if (!day) return "";
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(day);
  return m ? `${m[3]}/${m[2]}` : day;
}
const WEEKDAY = ["CN", "T2", "T3", "T4", "T5", "T6", "T7"];
export function weekday(day: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(day);
  if (!m) return "";
  return WEEKDAY[new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3])).getDay()];
}
export const pct = (n: number): string => `${Math.round(n)}%`;

// ------------------------------------------------------------------ choices kept on this laptop
export function stored<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const v = localStorage.getItem(key) as T | null;
    return v && allowed.includes(v) ? v : fallback;
  } catch {
    return fallback;
  }
}
export function store(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* private window: keep in memory */
  }
}
export function storedSkip(): SkipKind[] {
  try {
    const raw = JSON.parse(localStorage.getItem("mv.learn.skip") || "[]") as unknown;
    return Array.isArray(raw) ? (raw.filter((x) => x === "speak" || x === "listen" || x === "type") as SkipKind[]) : [];
  } catch {
    return [];
  }
}

// ------------------------------------------------------------------ live state, narrowly
/** Why the pipeline is taken by something outside the learning module ("" when it is free).
 *  Subscribes to three small facts of the snapshot, not to the snapshot. */
export function usePipelineHold(): string {
  const code = useSnap((s) =>
    !s
      ? ""
      : s.continuous.active
        ? "conv"
        : s.batch?.state === "running" || s.guard === "batch"
          ? "batch"
          : s.stage === "RECORDING_MIC" || s.stage === "TRANSCRIBING_ASR" || s.stage === "TRANSLATING_MT"
            ? "turn"
            : "",
  );
  return code === "conv"
    ? "Màn hình Phiên dịch đang nghe hội thoại. Dừng hội thoại để nghe và nói ở đây."
    : code === "batch"
      ? "Đang chạy loạt file WAV. Phần nghe và nói dùng lại được khi loạt chạy xong."
      : code === "turn"
        ? "Đang phiên dịch một câu. Phần nghe và nói dùng lại được ngay sau đó."
        : "";
}
export const useFake = (): boolean => useSnap((s) => !!s?.fake);

// ------------------------------------------------------------------ loading data
export interface Loaded<T> {
  data: T | null;
  error: string;
  loading: boolean;
  reload: () => void;
  set: (value: T) => void;
}
/** Load once per `key`; keeps the last good data on screen while a reload runs. */
export function useLoad<T>(load: () => Promise<T>, key: string): Loaded<T> {
  const [state, setState] = useState<{ key: string; data: T | null; error: string; loading: boolean }>({
    key,
    data: null,
    error: "",
    loading: true,
  });
  const [tick, setTick] = useState(0);
  const loadRef = useRef(load);
  loadRef.current = load;
  useEffect(() => {
    let live = true;
    setState((s) => (s.key === key ? { ...s, loading: true } : { key, data: null, error: "", loading: true }));
    loadRef.current().then(
      (data) => live && setState({ key, data, error: "", loading: false }),
      (e) => live && setState((s) => ({ key, data: s.key === key ? s.data : null, error: errText(e), loading: false })),
    );
    return () => {
      live = false;
    };
  }, [key, tick]);
  const reload = useCallback(() => setTick((n) => n + 1), []);
  const set = useCallback((value: T) => setState((s) => ({ ...s, data: value, error: "" })), []);
  const fresh = state.key === key;
  return { data: fresh ? state.data : null, error: fresh ? state.error : "", loading: fresh ? state.loading : true, reload, set };
}

// ------------------------------------------------------------------ small components
export function Stars({ n, of = 3, size = 20, label }: { n: number; of?: number; size?: number; label?: string }) {
  return (
    <span className="stars" role="img" aria-label={label ?? `${n} trên ${of} sao`}>
      {Array.from({ length: of }, (_, i) => (
        <Star key={i} size={size} className={i < n ? "star on" : "star"} aria-hidden style={{ ["--i" as string]: i }} />
      ))}
    </span>
  );
}

/** Learner badge: initial on the profile colour (colours 0-7 of the contract). */
export function Avatar({ profile, size = 32 }: { profile: Pick<Profile, "name" | "color">; size?: number }) {
  // Vietnamese given names come last ("Bác sĩ Minh" -> M); a note in brackets is not the name.
  const words = profile.name.replace(/\(.*?\)/g, " ").trim().split(/\s+/).filter((w) => /^\p{L}/u.test(w));
  const initial = (words.pop() || profile.name.trim() || "?").charAt(0).toUpperCase();
  return (
    <span className={`lx-avatar lx-c${profile.color % 8}`} style={{ width: size, height: size, fontSize: Math.round(size * 0.44) }} aria-hidden>
      {initial}
    </span>
  );
}

export function Bar({ value, max = 100, tone = "", label }: { value: number; max?: number; tone?: "" | "ok" | "amber"; label: string }) {
  const frac = max > 0 ? Math.max(0, Math.min(1, value / max)) : 0;
  return (
    <span className={`lx-bar ${tone}`} role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={Math.round(Math.min(value, max))}>
      <span style={{ transform: `scaleX(${frac})` }} />
    </span>
  );
}

/** Memory strength of one item: five steps (the spaced-repetition boxes), with words. */
export function Strength({ state, due }: { state: SrsItem | null | undefined; due?: boolean }) {
  const steps = state ? Math.max(1, Math.min(5, state.box + 1)) : 0;
  const word = !state ? "Chưa học" : due ? "Đến hạn ôn" : steps >= 4 ? "Nhớ chắc" : steps >= 2 ? "Đang nhớ" : "Mới học";
  return (
    <span className={`lx-strength${due ? " due" : ""}`} role="img" aria-label={`${word}${state ? `, mức ${steps} trên 5` : ""}`}>
      <span className="lx-strength-steps" aria-hidden>
        {[1, 2, 3, 4, 5].map((i) => (
          <i key={i} className={i <= steps ? "on" : ""} />
        ))}
      </span>
      <span className="lx-strength-word" aria-hidden>
        {word}
      </span>
    </span>
  );
}

/** Show a failed play as a toast (busy pipeline, no voice, ...). */
export function tellPlay(out: PlayOutcome): void {
  if (!out.ok && !out.skipped && out.message) toast(out.message);
}

/** One audio control. `k` names the sound; the button shows the real playing state. */
export function HearButton({
  k,
  slow = false,
  onPlay,
  disabled,
  label,
  size = "",
  iconOnly = false,
}: {
  k: string;
  slow?: boolean;
  onPlay: () => void;
  disabled?: boolean;
  label?: string;
  size?: "" | "sm" | "lg";
  iconOnly?: boolean;
}) {
  const playing = usePlaying();
  const mine = playing === k;
  const text = label ?? (slow ? "Nghe chậm" : "Nghe");
  const Icon = slow ? Snail : Volume2;
  return (
    <button
      type="button"
      className={`btn btn-quiet lx-hear${size ? ` btn-${size}` : ""}${mine ? " is-playing" : ""}${iconOnly ? " lx-icon-btn" : ""}`}
      onClick={onPlay}
      disabled={disabled || (playing !== null && !mine)}
      aria-busy={mine}
      aria-label={iconOnly ? text : undefined}
      title={iconOnly ? text : undefined}
    >
      {mine ? <Wave /> : <Icon size={size === "sm" ? 16 : 18} aria-hidden />}
      {!iconOnly && <span>{text}</span>}
    </button>
  );
}

export function Wave() {
  return (
    <span className="lx-wave" role="img" aria-label="đang phát">
      <i />
      <i />
      <i />
    </span>
  );
}

/** Nghe / Nghe chậm for one phrase, word or free text. */
export function HearPair({
  k,
  lang,
  what,
  disabled,
  size = "",
  iconOnly = false,
}: {
  k: string;
  lang: Lang;
  what: SpeakWhat;
  disabled?: boolean;
  size?: "" | "sm" | "lg";
  iconOnly?: boolean;
}) {
  return (
    <span className="lx-hear-pair">
      <HearButton k={k} onPlay={() => void speakItem(k, lang, what).then(tellPlay)} disabled={disabled} size={size} iconOnly={iconOnly} />
      <HearButton k={`${k}:slow`} slow onPlay={() => void speakItem(`${k}:slow`, lang, what, true).then(tellPlay)} disabled={disabled} size={size} iconOnly={iconOnly} />
    </span>
  );
}

/** Honest placeholder while a view's data is on its way: the shape of the rows to come. */
export function Skeleton({ rows = 4, label = "Đang tải…" }: { rows?: number; label?: string }) {
  return (
    <div className="lx-skel" role="status" aria-label={label}>
      {Array.from({ length: rows }, (_, i) => (
        <span key={i} style={{ width: `${88 - ((i * 17) % 40)}%` }} />
      ))}
    </div>
  );
}

export function Problem({ title, message, onRetry, children }: { title: string; message: string; onRetry?: () => void; children?: ReactNode }) {
  return (
    <div className="lx-problem" role="alert">
      <CircleAlert size={20} aria-hidden />
      <div>
        <strong>{title}</strong>
        <p>{message}</p>
        {children}
        {onRetry && (
          <button type="button" className="btn btn-quiet btn-sm" onClick={onRetry}>
            Thử lại
          </button>
        )}
      </div>
    </div>
  );
}

export function Note({ tone = "", icon, children }: { tone?: "" | "warn" | "info"; icon?: ReactNode; children: ReactNode }) {
  return (
    <p className={`lx-note ${tone}`} role="note">
      {icon ?? <CircleAlert size={16} aria-hidden />}
      <span>{children}</span>
    </p>
  );
}

/** Said once, quietly, where content is browsed. */
export function DraftNote({ extra }: { extra?: ReactNode }) {
  return (
    <p className="lx-draft">
      Nội dung học là bản nháp nhóm MediVoice soạn với máy hỗ trợ, đang chờ người bản ngữ duyệt. Hãy hỏi lại người bản ngữ trước khi
      dùng một câu trong khám chữa bệnh.{extra ? <> {extra}</> : null}
    </p>
  );
}

const SKIP_ROWS: { id: SkipKind; label: string; hint: string }[] = [
  { id: "speak", label: "Bài nói", hint: "Cần micro và chỗ nói được thành tiếng." },
  { id: "listen", label: "Bài nghe", hint: "Cần loa hoặc tai nghe." },
  { id: "type", label: "Bài gõ chữ", hint: "Nghe chép và điền từ bằng bàn phím." },
];
/** "Cách học lúc này": the three kinds of exercise a learner can leave out. */
export function SkipSwitches({ skip, onChange }: { skip: SkipKind[]; onChange: (next: SkipKind[]) => void }) {
  return (
    <>
      {SKIP_ROWS.map((r) => (
        <label key={r.id} className="switch lx-pop-row">
          <input type="checkbox" checked={!skip.includes(r.id)} onChange={() => onChange(skip.includes(r.id) ? skip.filter((x) => x !== r.id) : [...skip, r.id])} />
          <span>
            {r.label}
            <small>{r.hint}</small>
          </span>
        </label>
      ))}
    </>
  );
}
/** Position a native popover under its button (right edges aligned), inside the window. */
export function placeUnder(pop: HTMLElement, anchor: HTMLElement | null): void {
  if (!anchor) return;
  const r = anchor.getBoundingClientRect();
  pop.style.top = `${Math.round(r.bottom + 8)}px`;
  pop.style.right = `${Math.max(12, Math.round(window.innerWidth - r.right))}px`;
}

/** Two-step confirmation in place (no dialog): the row itself asks. */
export function useConfirm(): { asking: string | null; ask: (id: string) => void; cancel: () => void } {
  const [asking, setAsking] = useState<string | null>(null);
  return { asking, ask: setAsking, cancel: () => setAsking(null) };
}
