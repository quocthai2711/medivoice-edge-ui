import { memo, useLayoutEffect, useMemo, useRef, type CSSProperties } from "react";
import { ArrowLeftRight, AudioLines, FileText, Mic, Siren, Square } from "lucide-react";
import { LANG_NAME, LANG_VI, ms, type Snapshot, type Turn } from "../api";
import { useMeter } from "../live";
import { Dots, Elapsed, SafetyLine, scrollToEnd, useFollowFeed } from "../ui";
import { openSummary } from "../clinical/bus";
import { EmergencyNote, isAlert } from "../clinical/Emergency";
import { SaveTurn } from "../learn/SaveTurnSlot";

const PHASE: Record<string, string> = {
  listening: "Đang nghe",
  queued: "Chờ xử lý",
  transcribing: "Đang nhận dạng",
  translating: "Đang dịch",
};

export function ConversationView({
  snap,
  history,
  onToggle,
}: {
  snap: Snapshot;
  history: Turn[];
  onToggle: () => void;
}) {
  const active = snap.continuous.active;
  const started = snap.continuous.started_at;
  const segments = snap.continuous.segments;
  const feed = useRef<HTMLDivElement>(null);
  const { pinned, follow } = useFollowFeed(feed, 140);
  // Fixed to the active pair: both of its languages are listened for, no direction to pick.
  const otherLang = `tiếng ${LANG_NAME[(snap.pair || "vi-en").split("-")[1]] ?? "Anh"}`;
  const inflight = useMemo(() => {
    // A sentence whose card is already in the feed is finished, whatever phase the
    // controller last wrote on its live segment.
    const done = new Set(history.slice(-8).map((t) => t.source_text.trim()));
    return segments.filter(
      (s) => s.phase !== "speaking" && PHASE[s.phase] && !(s.source_text && done.has(s.source_text.trim())),
    );
  }, [segments, history]);
  const batchRunning = snap.batch?.state === "running";

  // Follow the newest sentence unless the reader scrolled up to read an earlier one.
  useLayoutEffect(() => {
    const el = feed.current;
    if (el && pinned) scrollToEnd(el);
  }, [history.length, inflight.length, inflight[inflight.length - 1]?.source_text, pinned]);

  const lastId = history[history.length - 1]?.request_id;

  return (
    <div className="conv">
      <div className={`conv-bar ${active ? "is-live" : ""}`}>
        <div className="conv-status">
          {active ? (
            <>
              <span className="conv-live">
                <i className="rec-dot" aria-hidden />
                Đang nghe liên tục
              </span>
              <span className="conv-clock num" aria-label="Thời gian đã nghe">
                <Elapsed since={started} />
              </span>
              <span className="conv-count">{history.length} câu đã dịch</span>
            </>
          ) : (
            <span className="conv-idle">
              {`Nghe cả tiếng Việt và ${otherLang}, tự tách câu, dịch và đọc to.`}
            </span>
          )}
        </div>
        <div className="conv-actions">
          {!active && history.length > 0 && (
            <>
              <button
                className="btn btn-quiet btn-lg"
                onClick={() => openSummary({ after: 0, origin: "session" })}
                title="Tóm tắt các câu đã dịch trong phiên thành phiếu song ngữ"
              >
                <FileText size={19} aria-hidden />
                Phiếu tóm tắt
              </button>
            </>
          )}
          <button
            className={`btn btn-lg ${active ? "btn-stop" : "btn-rec"}`}
            onClick={onToggle}
            disabled={batchRunning}
            aria-pressed={active}
            aria-keyshortcuts="F1"
          >
            {active ? <Square size={18} fill="currentColor" aria-hidden /> : <AudioLines size={20} aria-hidden />}
            {active ? "Dừng" : "Bắt đầu nghe"}
          </button>
        </div>
      </div>

      <div className="conv-feed" ref={feed} aria-live="polite">
        {history.length === 0 && inflight.every((s) => s.phase === "listening") ? (
          active ? (
            <ConvListening otherLang={otherLang} hearing={segments.some((s) => s.phase === "speaking")} />
          ) : (
            <ConvIntro pair={snap.pair || "vi-en"} />
          )
        ) : (
          <ol className="conv-list">
            <ConvCards history={history} speakingId={snap.speaking ? lastId : undefined} />
            {active &&
              inflight.map((s, i) => (
                <li key={`seg-${i}-${s.phase}`} className="conv-pending">
                  <span className="pending-phase">
                    {PHASE[s.phase]}
                    <Dots />
                  </span>
                  {s.source_text && <span className="pending-src">{s.source_text}</span>}
                </li>
              ))}
          </ol>
        )}
      </div>
      {!pinned && history.length > 0 && (
        <button className="btn btn-quiet btn-sm conv-jump" onClick={follow}>
          Xuống câu mới nhất
        </button>
      )}
    </div>
  );
}

// Each language's own name, so a speaker who does not read Vietnamese still finds theirs.
const NATIVE: Record<string, string> = { vi: "Tiếng Việt", en: "English", zh: "中文", ko: "한국어" };

/** Before the first "Bắt đầu nghe": the pair's two languages, no fixed roles (either person can
 *  be the clinician, the patient or a relative; the app tells the languages apart by itself). */
function ConvIntro({ pair }: { pair: string }) {
  const [a, b] = (pair || "vi-en").split("-");
  const seat = (code: string, cls: string) => (
    <div className={`seat ${cls}`}>
      <b translate="no">{NATIVE[code] ?? code}</b>
      <small>{code === "vi" ? "Một người nói tiếng Việt" : `Một người nói tiếng ${LANG_NAME[code] ?? code}`}</small>
    </div>
  );
  return (
    <div className="conv-intro">
      <div className="conv-seats">
        {seat(a ?? "vi", "seat-a")}
        <span className="seat-link" aria-hidden>
          <ArrowLeftRight size={26} />
        </span>
        {seat(b ?? "en", "seat-b")}
      </div>
      <p className="conv-tips">
        {"Bấm Bắt đầu nghe (F1) rồi hai người nói lần lượt, mỗi người một thứ tiếng. Máy tự nhận ai đang nói tiếng nào, dịch và đọc cho người kia."}
      </p>
    </div>
  );
}

/** Listening, no sentence yet: a microphone ring that follows the real input level. */
function ConvListening({ otherLang, hearing }: { otherLang: string; hearing: boolean }) {
  return (
    <div className={`conv-listen ${hearing ? "is-hearing" : ""}`}>
      <ListenOrb />
      <strong>{hearing ? "Đang nghe một câu…" : "Đang nghe… cứ nói tự nhiên"}</strong>
      <p>
        {`Nghe tiếng Việt và ${otherLang}. Nói xong một câu, ngừng khoảng nửa giây để máy tách câu và dịch.`}
      </p>
    </div>
  );
}

/** Leaf component: re-renders at meter rate without touching the screen around it. */
function ListenOrb() {
  const m = useMeter();
  const level = Math.min(1, Math.sqrt(Math.max(0, m.level)) * 2.2);
  return (
    <span className="listen-orb" style={{ "--lv": level.toFixed(3) } as CSSProperties} aria-hidden>
      <span className="listen-ring" />
      <span className="listen-core">
        <Mic size={34} />
      </span>
    </span>
  );
}

/** The finished cards. Re-rendered only when the session's turns change or the spoken card
 *  changes; each card re-renders only when its own turn does. */
const ConvCards = memo(function ConvCards({ history, speakingId }: { history: Turn[]; speakingId: number | undefined }) {
  // A card that arrives while you watch slides in. A whole session that appears at once
  // (opening the app mid-session, reconnecting) does not start hundreds of animations:
  // only turns newer than the last bulk load animate.
  const seen = useRef({ count: 0, bulkUpTo: 0 });
  const s = seen.current;
  if (history.length === 0) s.bulkUpTo = 0;
  else if (history.length - s.count > 3) s.bulkUpTo = history[history.length - 1].request_id;
  s.count = history.length;
  return (
    <>
      {history.map((t, i) => (
        <ConvCard
          key={t.request_id}
          t={t}
          n={i + 1}
          speaking={t.request_id === speakingId}
          arriving={t.request_id > s.bulkUpTo}
        />
      ))}
    </>
  );
});

const ConvCard = memo(function ConvCard({
  t,
  n,
  speaking,
  arriving,
}: {
  t: Turn;
  n: number;
  speaking: boolean;
  arriving: boolean;
}) {
  const fromVi = t.source_lang === "vi";
  const alert = isAlert(t.emergency);
  return (
    <li
      id={`turn-${t.request_id}`}
      className={`conv-card conv-${t.kind} ${fromVi ? "from-vi" : "from-en"} ${alert ? "conv-emergency" : ""} ${arriving ? "is-arriving" : ""}`}
    >
      <div className="stub" aria-hidden>
        <span className="stub-n num">{String(n).padStart(2, "0")}</span>
        <span className="stub-t">{t.time.slice(0, 5)}</span>
      </div>
      <div className="conv-body">
        <div className="conv-meta">
          <span className="lang-tag">
            {LANG_VI[t.source_lang] ?? t.source_lang} → {LANG_VI[t.target_lang] ?? t.target_lang} · dịch máy
          </span>
          {alert && (
            <span className="em-chip">
              <Siren size={13} aria-hidden /> CẤP CỨU · {t.emergency!.label}
            </span>
          )}
          <EmergencyNote e={t.emergency} />
          {speaking && (
            <span className="speaking">
              <span className="bars" aria-hidden>
                <i />
                <i />
                <i />
                <i />
              </span>
              Đang đọc
            </span>
          )}
          <span className="conv-ms">
            {t.total_ms !== null ? (
              <span className={t.total_ms < 2000 ? "fast" : "slow"}>{ms(t.total_ms)}</span>
            ) : t.kind === "blocked" ? (
              "không phát"
            ) : (
              `dịch ${ms(t.mt_ms)}`
            )}
          </span>
          {(t.kind === "ok" || t.kind === "advisory") && <SaveTurn requestId={t.request_id} compact />}
        </div>
        <p className="conv-src" lang={t.source_lang}>
          {t.source_text}
        </p>
        {t.kind === "blocked" ? (
          <div className="conv-blocked-body">
            <span className="stamp stamp-sm">ĐÃ CHẶN · KHÔNG PHÁT</span>
            <SafetyLine kind="blocked" reasons={t.reasons} />
          </div>
        ) : t.kind === "error" ? (
          <p className="conv-err">Không dịch được câu này.</p>
        ) : (
          <>
            <p className="conv-tgt" lang={t.target_lang}>
              {t.translated_text}
            </p>
            {t.kind === "advisory" && <SafetyLine kind="advisory" reasons={t.reasons} autoPlay />}
          </>
        )}
      </div>
    </li>
  );
});
