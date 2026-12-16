import { memo, useCallback, useEffect, useRef, useState } from "react";
import { AudioLines, Eye, EyeOff, Minimize2, Siren, Square } from "lucide-react";
import { LANG_VI, post, type Snapshot, type Turn } from "../api";
import { Elapsed, act } from "../ui";
import { isAlert } from "../clinical/Emergency";
import { MascotTrack } from "../mascot/MascotTrack";
import "../styles/stage.css";

// "Phụ đề trực tiếp": the full-screen view for a long (24/7) session and for the second, big
// display. Only the latest translation, large, in the middle; its source line small above it;
// the previous translation fading out above that; Vivi on the bar at the bottom. Controls appear
// when the pointer moves and hide after a few seconds.
//
// Open it with the Toàn màn hình button / F4, or load  /?view=stage  on another screen (that
// window has no other UI: it mirrors the same local server).

const PHASE: Record<string, string> = {
  listening: "Đang nghe",
  speaking: "Đang nghe",
  queued: "Chờ dịch",
  transcribing: "Đang nhận dạng",
  translating: "Đang dịch",
};

/** Big text for short sentences, smaller as they grow; capped by height too (wide screens).
 *  `scale` < 1 when two lines share the middle (source above the translation). */
function sizeFor(text: string, scale = 1): string {
  const n = [...text].length;
  const [vw, vh] = n <= 32 ? [6.4, 11] : n <= 70 ? [5, 8.6] : n <= 130 ? [3.9, 6.6] : n <= 220 ? [3.1, 5.2] : [2.5, 4.2];
  // a phone held upright has height to spare: lines may wrap more, so the width allows more
  const tall = typeof window !== "undefined" && window.innerHeight > window.innerWidth * 1.2 ? 1.75 : 1;
  return `min(${(vw * scale * tall).toFixed(2)}vw, ${(vh * scale).toFixed(2)}vh)`;
}

/** With the source shown, both lines share one size scale (the longer one decides), the source
 *  at 85 % of the translation: close in size, never dimmed. */
function pairSizes(src: string, tgt: string): { src: string; tgt: string } {
  const longer = [...src].length > [...tgt].length ? src : tgt;
  return { tgt: sizeFor(longer, 0.86), src: sizeFor(longer, 0.86 * 0.85) };
}

function useWakeLock(on: boolean) {
  useEffect(() => {
    if (!on || !("wakeLock" in navigator)) return;
    let lock: { release: () => Promise<void> } | null = null;
    let alive = true;
    const grab = async () => {
      try {
        lock = await (navigator as unknown as { wakeLock: { request: (t: "screen") => Promise<{ release: () => Promise<void> }> } }).wakeLock.request(
          "screen",
        );
      } catch {
        /* not allowed (battery saver, background tab): the screen may dim, nothing else breaks */
      }
    };
    const onVis = () => {
      if (alive && document.visibilityState === "visible") void grab();
    };
    void grab();
    document.addEventListener("visibilitychange", onVis);
    return () => {
      alive = false;
      document.removeEventListener("visibilitychange", onVis);
      void lock?.release().catch(() => undefined);
    };
  }, [on]);
}

export function LiveStage({
  snap,
  history,
  connected,
  standalone = false,
  onClose,
}: {
  snap: Snapshot | null;
  history: Turn[];
  connected: boolean;
  /** true for /?view=stage: no app behind it, never closes itself. */
  standalone?: boolean;
  onClose?: () => void;
}) {
  const [showSource, setShowSource] = useState(() => {
    try {
      return localStorage.getItem("mv.stage.source") !== "0";
    } catch {
      return true;
    }
  });
  const [chrome, setChrome] = useState(true);
  const [isFull, setIsFull] = useState(!!document.fullscreenElement);
  const hideTimer = useRef(0);
  useWakeLock(true);

  useEffect(() => {
    try {
      localStorage.setItem("mv.stage.source", showSource ? "1" : "0");
    } catch {
      /* ignore */
    }
  }, [showSource]);

  // Controls show on pointer movement and hide after 3.5 s.
  const poke = useCallback(() => {
    setChrome(true);
    window.clearTimeout(hideTimer.current);
    hideTimer.current = window.setTimeout(() => setChrome(false), 3500);
  }, []);
  useEffect(() => {
    poke();
    window.addEventListener("pointermove", poke);
    window.addEventListener("pointerdown", poke);
    return () => {
      window.removeEventListener("pointermove", poke);
      window.removeEventListener("pointerdown", poke);
      window.clearTimeout(hideTimer.current);
    };
  }, [poke]);

  const close = useCallback(() => {
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => undefined);
    onClose?.();
  }, [onClose]);

  // Leaving browser full screen (Esc, F11) also leaves the stage, except on the dedicated screen.
  useEffect(() => {
    const on = () => {
      const full = !!document.fullscreenElement;
      setIsFull(full);
      if (!full && !standalone) onClose?.();
    };
    document.addEventListener("fullscreenchange", on);
    return () => document.removeEventListener("fullscreenchange", on);
  }, [standalone, onClose]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !standalone) {
        e.stopPropagation();
        close();
      } else if (e.key === "s" || e.key === "S") {
        setShowSource((v) => !v);
      } else if (e.key === "F4" && !standalone) {
        e.preventDefault();
        close();
      }
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [close, standalone]);

  const goFull = () => void document.documentElement.requestFullscreen?.().catch(() => undefined);

  const active = !!snap?.continuous.active;
  const toggle = () => act(() => post(active ? "/api/conversation/stop" : "/api/conversation/start"));

  const last = history[history.length - 1];
  const prev = history[history.length - 2];
  const inflight = active
    ? (snap?.continuous.segments ?? []).filter((s) => PHASE[s.phase] && s.phase !== "listening" && s.phase !== "speaking")
    : [];
  const pending = inflight[inflight.length - 1];
  const stageBusy = snap?.stage === "TRANSCRIBING_ASR" || snap?.stage === "TRANSLATING_MT";
  const alert = !!last && isAlert(last.emergency);
  const [a, b] = (snap?.pair || "vi-en").split("-");

  return (
    <div className={`stage ${alert ? "stage-alert" : ""} ${chrome ? "" : "stage-calm"}`} role="dialog" aria-label="Phụ đề trực tiếp">
      <header className="stage-top">
        <div className="stage-brand">
          <span className="stage-dot" data-on={active || snap?.stage === "RECORDING_MIC"} aria-hidden />
          <strong className="stage-name">MediVoice Edge</strong>
          <span className="stage-pair">
            {LANG_VI[a] ?? a} ⇄ {LANG_VI[b] ?? b}
          </span>
          {active && (
            <span className="stage-clock num">
              <Elapsed since={snap?.continuous.started_at} /> · {history.length} câu
            </span>
          )}
          {!connected && <span className="stage-warn">Mất kết nối máy chủ cục bộ…</span>}
        </div>
        <div className="stage-actions">
          <button
            className="stage-btn"
            onClick={() => setShowSource((v) => !v)}
            aria-pressed={showSource}
            aria-keyshortcuts="S"
            aria-label={showSource ? "Ẩn câu gốc" : "Hiện câu gốc"}
          >
            {showSource ? <EyeOff size={18} aria-hidden /> : <Eye size={18} aria-hidden />}
            <span className="stage-btn-label">{showSource ? "Ẩn câu gốc" : "Hiện câu gốc"}</span>
          </button>
          {snap && (
            <button className={`stage-btn ${active ? "stage-stop" : "stage-go"}`} onClick={toggle} aria-pressed={active}>
              {active ? <Square size={16} fill="currentColor" aria-hidden /> : <AudioLines size={18} aria-hidden />}
              {active ? "Dừng nghe" : "Bắt đầu nghe"}
            </button>
          )}
          {standalone && !isFull && (
            <button className="stage-btn" onClick={goFull}>
              Toàn màn hình
            </button>
          )}
          {!standalone && (
            <button className="stage-btn" onClick={close} aria-keyshortcuts="Escape F4" aria-label="Thoát">
              <Minimize2 size={18} aria-hidden />
              <span className="stage-btn-label">Thoát</span>
            </button>
          )}
        </div>
      </header>

      <main className="stage-main" aria-live="polite">
        {prev && last && <PrevLine t={prev} key={`p-${prev.request_id}`} />}
        {last ? (
          <CurrentLine t={last} showSource={showSource} key={`c-${last.request_id}`} />
        ) : (
          <div className="stage-empty">
            <p className="stage-empty-big">{active ? "Mời bắt đầu nói…" : "Bản dịch sẽ hiện ở đây"}</p>
            <p>
              Nghe cả {LANG_VI[a]?.toLowerCase()} và {LANG_VI[b]?.toLowerCase()} · tự tách câu, dịch và đọc to
            </p>
          </div>
        )}
        {(pending || stageBusy) && (
          <p className="stage-pending">
            <span className="stage-pending-phase">{pending ? PHASE[pending.phase] : snap?.stage === "TRANSCRIBING_ASR" ? "Đang nhận dạng" : "Đang dịch"}</span>
            {pending?.source_text && showSource && <span className="stage-pending-src">{pending.source_text}</span>}
          </p>
        )}
      </main>

      <footer className="stage-bar">
        <MascotTrack snap={snap} history={history} connected={connected} size={118} />
      </footer>
      <p className="stage-note">Bản dịch máy · không thay thế phiên dịch viên y tế</p>
    </div>
  );
}

const CurrentLine = memo(function CurrentLine({ t, showSource }: { t: Turn; showSource: boolean }) {
  const cjk = t.target_lang === "zh" || t.target_lang === "ko";
  const srcCjk = t.source_lang === "zh" || t.source_lang === "ko";
  const alert = isAlert(t.emergency);
  const sizes = showSource ? pairSizes(t.source_text, t.translated_text) : { src: "", tgt: sizeFor(t.translated_text) };
  return (
    <section className={`stage-turn stage-${t.kind}`}>
      <div className="stage-meta">
        <span className="stage-lang">
          {LANG_VI[t.source_lang] ?? t.source_lang} → {LANG_VI[t.target_lang] ?? t.target_lang}
        </span>
        {alert && (
          <span className="stage-em">
            <Siren size={18} aria-hidden /> CẤP CỨU · {t.emergency!.label}
          </span>
        )}
      </div>
      {showSource && (
        <p className={`stage-src ${srcCjk ? "cjk" : ""}`} lang={t.source_lang} style={{ fontSize: sizes.src }}>
          {t.source_text}
        </p>
      )}
      {t.kind === "blocked" ? (
        <p className="stage-blocked">ĐÃ CHẶN · KHÔNG PHÁT — mời nói lại rõ hơn</p>
      ) : t.kind === "error" ? (
        <p className="stage-blocked">Chưa dịch được câu này — mời nói lại</p>
      ) : (
        <p className={`stage-tgt ${cjk ? "cjk" : ""}`} lang={t.target_lang} style={{ fontSize: sizes.tgt }}>
          {t.translated_text}
        </p>
      )}
      {t.kind === "advisory" && <p className="stage-advisory">Có số, liều hoặc phủ định: hãy đối chiếu với câu gốc</p>}
    </section>
  );
});

const PrevLine = memo(function PrevLine({ t }: { t: Turn }) {
  if (t.kind === "blocked" || t.kind === "error") return null;
  return (
    <p className={`stage-prev ${t.target_lang === "zh" || t.target_lang === "ko" ? "cjk" : ""}`} lang={t.target_lang}>
      {t.translated_text}
    </p>
  );
});
