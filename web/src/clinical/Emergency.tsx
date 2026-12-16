// "Cảnh báo cấp cứu": a red banner at the top of the workspace and a flashing red frame around
// the window while an emergency turn is not acknowledged. Works in both flows (it reads the
// session history). prefers-reduced-motion: the frame stays steady red instead of flashing.
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeftRight, Check, Siren } from "lucide-react";
import { LANG_VI, type Emergency, type Turn } from "../api";
import { alertSoundEnabled, playAlertSound, scrollToTurn } from "./bus";

const ACK_KEY = "mv.emAck";

function loadAcked(): Set<number> {
  try {
    const raw = sessionStorage.getItem(ACK_KEY);
    return new Set(raw ? (JSON.parse(raw) as number[]) : []);
  } catch {
    return new Set();
  }
}

function saveAcked(ids: Set<number>): void {
  try {
    sessionStorage.setItem(ACK_KEY, JSON.stringify([...ids].slice(-400)));
  } catch {
    /* keep in memory */
  }
}

export function isAlert(e: Emergency | null | undefined): e is Emergency {
  return !!e && e.level === "alert";
}

export const EmergencyAlert = memo(function EmergencyAlert({ history, onShow }: { history: Turn[]; onShow?: () => void }) {
  const [acked, setAcked] = useState<Set<number>>(loadAcked);
  const pending = useMemo(
    () =>
      history
        .map((t, i) => ({ t, no: i + 1 }))
        .filter(({ t }) => isAlert(t.emergency) && !acked.has(t.request_id)),
    [history, acked],
  );
  const current = pending[pending.length - 1];
  const announced = useRef<Set<number>>(new Set());
  const ackRef = useRef<HTMLButtonElement>(null);

  // A new alert: frame on, optional sound, focus on "Đã xử lý".
  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("em-on", !!current);
    if (current && !announced.current.has(current.t.request_id)) {
      announced.current.add(current.t.request_id);
      if (alertSoundEnabled()) playAlertSound();
      ackRef.current?.focus({ preventScroll: true });
      // The banner pushes the feed down: keep the alerting turn in view.
      const rid = current.t.request_id;
      window.requestAnimationFrame(() =>
        (document.getElementById(`turn-${rid}`) ?? document.getElementById(`mini-${rid}`))?.scrollIntoView({ block: "nearest" }),
      );
    }
    return () => root.classList.remove("em-on");
  }, [current?.t.request_id]);

  // "Phiên mới" cleared the session: forget acknowledgements of ids that no longer exist.
  useEffect(() => {
    if (history.length === 0 && acked.size) {
      setAcked(new Set());
      saveAcked(new Set());
    }
  }, [history.length, acked.size]);

  if (!current) return null;
  const { t, no } = current;
  const e = t.emergency as Emergency;
  const blocked = t.kind === "blocked";

  const ack = () => {
    const next = new Set(acked);
    next.add(t.request_id);
    setAcked(next);
    saveAcked(next);
  };

  return (
    <>
      <div className="em-frame" aria-hidden />
      <section className="em-banner" role="alert" aria-labelledby="em-title">
        <span className="em-icon" aria-hidden>
          <Siren size={34} strokeWidth={2.2} />
        </span>
        <div className="em-main">
          <h2 id="em-title" className="em-title">
            Cảnh báo cấp cứu: {e.label}
            <span className="em-sev">{e.severity_label}</span>
          </h2>
          <p className="em-phrase">
            <span lang={t.source_lang} className={t.source_lang === "zh" || t.source_lang === "ko" ? "cjk" : ""}>
              {e.phrase_source}
            </span>
            <ArrowLeftRight size={24} aria-label="nghĩa là" />
            <span lang={t.target_lang} className={t.target_lang === "zh" || t.target_lang === "ko" ? "cjk" : ""}>
              {e.phrase_target}
            </span>
          </p>
          <p className="em-meta">
            Câu {String(no).padStart(2, "0")} · {t.time.slice(0, 5)} · người nói {LANG_VI[t.source_lang]?.replace(/^Tiếng/, "tiếng") ?? t.source_lang}
            {e.phrase_target_from_list || blocked ? " · từ ngữ đối chiếu lấy từ danh sách đã duyệt" : ""}
            {blocked ? " · bản dịch của câu này bị cổng an toàn chặn" : ""}
            {(e.labels ?? []).filter((l) => l !== e.label).length > 0
              ? ` · cũng nhắc: ${(e.labels ?? []).filter((l) => l !== e.label).join(", ").toLowerCase()}`
              : ""}
            {pending.length > 1 ? ` · còn ${pending.length - 1} cảnh báo khác` : ""}
          </p>
          <p className="em-src" lang={t.source_lang}>
            “{t.source_text}”
          </p>
        </div>
        <div className="em-actions">
          <button
            className="btn em-view"
            onClick={() => {
              onShow?.();
              window.setTimeout(() => scrollToTurn(t.request_id), 80);
            }}
          >
            Xem câu
          </button>
          <button ref={ackRef} className="btn btn-lg em-ack" onClick={ack}>
            <Check size={20} aria-hidden />
            Đã xử lý
          </button>
        </div>
      </section>
    </>
  );
});

/** Small note on a turn whose emergency phrase was negated, asked or conditional. */
export function EmergencyNote({ e }: { e: Emergency | null | undefined }) {
  if (!e || e.level !== "notice") return null;
  return (
    <span className="em-note" title="Không báo đỏ: cụm từ cấp cứu ở dạng phủ định, câu hỏi hoặc điều kiện">
      Nhắc đến “{e.phrase_source}” · {e.reason_label}
    </span>
  );
}
