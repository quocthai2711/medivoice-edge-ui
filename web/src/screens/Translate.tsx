import { Suspense, memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  ArrowLeftRight,
  ArrowRight,
  AudioLines,
  ChevronDown,
  FileText,
  Keyboard,
  Maximize2,
  Mic,
  Play,
  RotateCcw,
  ScrollText,
  Square,
  Volume2,
  X,
} from "lucide-react";
import { LANG_NAME, LANG_VI, ms, post, type Outcome, type Pair, type Snapshot, type Turn } from "../api";
import { getMeter, subscribeMeter, type Meter } from "../live";
import { BrandMark, Dots, SafetyLine, Stamp, act, lazyScreen, openStage, useNoSafetyGate } from "../ui";
import { openSummary, sheetOpen } from "../clinical/bus";
import { EmergencyNote, isAlert } from "../clinical/Emergency";
import { ConversationView } from "./Conversation";
import { SaveTurn } from "../learn/SaveTurnSlot";

export type TranslateMode = "single" | "conversation" | "longform";
export const TRANSLATE_MODES: TranslateMode[] = ["single", "conversation", "longform"];

const LongFormScreen = lazyScreen(() => import("./LongForm").then((m) => m.default));

export function preloadTranslateParts(): Promise<unknown> {
  return LongFormScreen.preload();
}

function LongFormPending() {
  return (
    <div className="conv-empty longform-pending" role="status">
      <Dots label="đang mở" />
      <strong>Đang mở Đoạn dài…</strong>
    </div>
  );
}

const BUSY = new Set(["RECORDING_MIC", "TRANSCRIBING_ASR", "TRANSLATING_MT"]);

function isTypingTarget(el: EventTarget | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  const tag = el.tagName;
  return tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT" || el.isContentEditable;
}

export function TranslateScreen({
  snap,
  history,
  mode,
  setMode,
}: {
  snap: Snapshot;
  history: Turn[];
  mode: TranslateMode;
  setMode: (m: TranslateMode) => void;
}) {
  const draftRef = useRef<() => string>(() => "");
  const spaceDown = useRef<{ at: number; started: boolean } | null>(null);
  const contActive = snap.continuous.active;
  const batchRunning = snap.batch?.state === "running";

  const recording = snap.stage === "RECORDING_MIC";
  const record = useCallback(
    (action: "toggle" | "start" | "stop" = "toggle") => act(() => post("/api/translate/record", { action })),
    [],
  );
  const toggleRecord = useCallback(() => void record("toggle"), [record]);
  const translate = useCallback(() => void act(() => post("/api/translate/text", { text: draftRef.current() })), []);
  const swap = useCallback(() => act(() => post("/api/translate/direction", {})), []);
  const escape = () => {
    if (snap.speaking) void act(() => post("/api/translate/stop_audio"));
    else if (BUSY.has(snap.stage)) void act(() => post("/api/translate/cancel"));
  };
  const toggleConversation = async () => {
    const stopping = contActive;
    const run = snap.conv_run;
    const res = await act(() => post(stopping ? "/api/conversation/stop" : "/api/conversation/start"));
    if (stopping && res && run) openSummary({ after: run.after, origin: "conversation" });
    return res;
  };

  // Keyboard: F1/Space speak, F2 swap, F3 or Ctrl+Enter translate, Esc stop/cancel, Ctrl+M mode.
  const keys = useRef<{ down: (e: KeyboardEvent) => void; up: (e: KeyboardEvent) => void } | null>(null);
  useLayoutEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (sheetOpen()) return;
      const typing = isTypingTarget(e.target);
      const ctrlM = (e.key === "m" || e.key === "M") && e.ctrlKey;
      if (mode === "longform" && e.key !== "Escape" && !ctrlM) return;
      if (e.key === "F1") {
        e.preventDefault();
        if (mode === "conversation") void toggleConversation();
        else void record("toggle");
        return;
      }
      if (e.key === "F2") {
        e.preventDefault();
        if (mode === "single") void swap();
        return;
      }
      if (e.key === "F3" || (e.key === "Enter" && (e.ctrlKey || e.metaKey))) {
        e.preventDefault();
        if (mode === "single") translate();
        return;
      }
      if (e.key === "Escape") {
        escape();
        return;
      }
      if (e.key === "F4") {
        e.preventDefault();
        openStage();
        return;
      }
      if (ctrlM) {
        e.preventDefault();
        if (!contActive) setMode(TRANSLATE_MODES[(TRANSLATE_MODES.indexOf(mode) + 1) % TRANSLATE_MODES.length]);
        return;
      }
      if (e.code === "Space" && !typing && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault();
        if (e.repeat) return;
        if (mode === "conversation") {
          void toggleConversation();
          return;
        }
        if (recording) {
          spaceDown.current = null;
          void record("stop");
        } else {
          spaceDown.current = { at: performance.now(), started: true };
          void record("start");
        }
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code !== "Space" || mode !== "single") return;
      const d = spaceDown.current;
      spaceDown.current = null;
      if (d?.started && performance.now() - d.at > 600) void record("stop");
    };
    keys.current = { down, up };
  });
  useEffect(() => {
    const down = (e: KeyboardEvent) => keys.current?.down(e);
    const up = (e: KeyboardEvent) => keys.current?.up(e);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  const pairLocked = contActive || batchRunning || BUSY_STAGES.has(snap.stage);

  return (
    <div className="translate">
      <TxHead
        mode={mode}
        setMode={setMode}
        contActive={contActive}
        batchRunning={batchRunning}
        pairs={snap.pairs}
        pairLocked={pairLocked}
      />

      {mode === "single" ? (
        <div className="tx-body">
          <SingleLive
            snap={snap}
            history={history}
            draftRef={draftRef}
            onRecord={toggleRecord}
            onTranslate={translate}
            onSwap={swap}
            pairLocked={pairLocked}
            disabled={batchRunning}
          />
        </div>
      ) : mode === "conversation" ? (
        <ConversationView snap={snap} history={history} onToggle={toggleConversation} />
      ) : (
        <div className="longform-slot">
          <Suspense fallback={<LongFormPending />}>
            <LongFormScreen snap={snap} />
          </Suspense>
        </div>
      )}
    </div>
  );
}

const BUSY_STAGES = new Set(["RECORDING_MIC", "TRANSCRIBING_ASR", "TRANSLATING_MT"]);

/** Compact pair selector shown in header only for Hội thoại / Đoạn dài (Từng câu embeds it in LangBar). */
const PairPick = memo(function PairPick({ pairs, locked }: { pairs: Pair[]; locked: boolean }) {
  const loading = pairs.find((p) => p.active && p.status === "loading");
  const short = (label: string) => label.split(/⇄|↔/)[1]?.trim() || label;
  return (
    <div className="pair-pick">
      <span className="pair-pick-vi" aria-hidden>
        Việt ⇄
      </span>
      <div className="segmented segmented-sm" role="radiogroup" aria-label="Cặp ngôn ngữ (với tiếng Việt)">
        {pairs.map((p) => (
          <button
            key={p.id}
            role="radio"
            aria-checked={p.active}
            aria-pressed={p.active}
            aria-label={p.label}
            title={locked && !p.active ? "Dừng lượt đang chạy rồi mới đổi cặp được" : p.status === "preparing" ? p.note || "Đang chuẩn bị" : p.label}
            disabled={!p.active && (locked || (p.status !== "ready" && p.status !== "loading"))}
            onClick={() => {
              if (!p.active) void act(() => post("/api/translate/pair", { pair: p.id }));
            }}
          >
            {short(p.label)}
          </button>
        ))}
      </div>
      {loading && <span className="chip chip-info">đang nạp</span>}
    </div>
  );
});

/** App header: logo top-left on mobile/tablet, quiet mode switch and compact tools. */
const TxHead = memo(function TxHead({
  mode,
  setMode,
  contActive,
  batchRunning,
  pairs,
  pairLocked,
}: {
  mode: TranslateMode;
  setMode: (m: TranslateMode) => void;
  contActive: boolean;
  batchRunning: boolean;
  pairs: Pair[];
  pairLocked: boolean;
}) {
  return (
    <header className="tx-head">
      <div className="tx-brand-row">
        <div className="tx-brand" aria-label="MediVoice Edge">
          <BrandMark />
          <span className="tx-brand-name">MediVoice</span>
        </div>

        <div className="tx-tools">
          <button
            className="btn btn-soft btn-sm"
            onClick={openStage}
            aria-keyshortcuts="F4"
            aria-label="Toàn màn hình"
            title="Phụ đề toàn màn hình"
          >
            <Maximize2 size={16} aria-hidden />
            <span className="btn-label">Toàn màn hình</span>
          </button>
          <button className="btn btn-ghost btn-sm tx-kb-btn" popoverTarget="kb-help" aria-label="Phím tắt" title="Phím tắt">
            <Keyboard size={17} aria-hidden />
            <span className="btn-label">Phím tắt</span>
          </button>
          <button
            className="btn btn-ghost btn-sm"
            onClick={() => act(() => post("/api/session/reset"))}
            disabled={batchRunning || contActive}
            aria-label="Phiên mới"
            title="Phiên mới"
          >
            <RotateCcw size={16} aria-hidden />
            <span className="btn-label">Phiên mới</span>
          </button>
        </div>
      </div>

      <div className="tx-mode-row">
        <div className="segmented tx-mode-seg" role="group" aria-label="Cách dịch">
          <button
            aria-pressed={mode === "single"}
            disabled={contActive}
            onClick={() => setMode("single")}
            aria-keyshortcuts="Control+M"
          >
            <Mic size={17} aria-hidden />
            Từng câu
          </button>
          <button aria-pressed={mode === "conversation"} onClick={() => setMode("conversation")} aria-keyshortcuts="Control+M">
            <AudioLines size={17} aria-hidden />
            Hội thoại
          </button>
          <button
            aria-pressed={mode === "longform"}
            disabled={contActive}
            onClick={() => setMode("longform")}
            aria-keyshortcuts="Control+M"
          >
            <ScrollText size={17} aria-hidden />
            Đoạn dài
          </button>
        </div>

        {mode !== "single" && pairs.length > 0 && <PairPick pairs={pairs} locked={pairLocked} />}
      </div>

      <ShortcutHelp />
    </header>
  );
});

/** Unified single-line language bar: [ Source ] ⇄ [ Target ].
 *  Whichever side is the non-Vietnamese language lets the user switch between installed pairs. */
function LangBar({
  snap,
  locked,
  onSwap,
}: {
  snap: Snapshot;
  locked: boolean;
  onSwap: () => void;
}) {
  const [swapped, setSwapped] = useState(false);
  const src = snap.source_lang;
  const tgt = snap.target_lang;
  const activePair = snap.pair || "vi-en";
  const loading = snap.pairs.find((p) => p.active && p.status === "loading");
  const usablePairs = snap.pairs.filter((p) => p.active || p.status === "ready" || p.status === "loading");

  const changePair = (pairId: string) => {
    if (pairId !== activePair) void act(() => post("/api/translate/pair", { pair: pairId }));
  };

  const renderSlot = (lang: string, roleLabel: string) => {
    const label = LANG_VI[lang] ?? LANG_NAME[lang] ?? lang;
    if (lang === "vi" || usablePairs.length <= 1) {
      return <span className="lang-slot-fixed">{label}</span>;
    }
    return (
      <div className="lang-select-wrap">
        <span className="lang-select-face" aria-hidden>
          <span>{label}</span>
          <ChevronDown size={15} />
        </span>
        <select
          className="lang-slot-select"
          value={activePair}
          disabled={locked}
          aria-label={roleLabel}
          onChange={(e) => changePair(e.target.value)}
        >
          {usablePairs.map((p) => {
            const code = p.id.split("-")[1] ?? p.id;
            return (
              <option key={p.id} value={p.id}>
                {LANG_VI[code] ?? LANG_NAME[code] ?? p.label}
              </option>
            );
          })}
        </select>
      </div>
    );
  };

  return (
    <div className="lang-bar-wrap">
      <div className="lang-bar" role="group" aria-label="Ngôn ngữ và chiều dịch">
        <div className="lang-slot">{renderSlot(src, "Ngôn ngữ nguồn")}</div>
        <button
          type="button"
          className={`lang-swap${swapped ? " is-flipped" : ""}`}
          disabled={locked}
          onClick={() => {
            setSwapped((s) => !s);
            onSwap();
          }}
          aria-label="Đổi chiều dịch"
          aria-keyshortcuts="F2"
          title="Đổi chiều dịch (F2)"
        >
          <ArrowLeftRight size={18} aria-hidden />
        </button>
        <div className="lang-slot">{renderSlot(tgt, "Ngôn ngữ đích")}</div>
      </div>
      {loading && <span className="chip chip-info">đang nạp</span>}
      {snap.mismatch_warning && <span className="chip chip-warn">{snap.mismatch_warning}</span>}
    </div>
  );
}

// ----------------------------------------------------------------------------
function SingleLive({
  snap,
  history,
  draftRef,
  onRecord,
  onTranslate,
  onSwap,
  pairLocked,
  disabled,
}: {
  snap: Snapshot;
  history: Turn[];
  draftRef: React.MutableRefObject<() => string>;
  onRecord: () => void;
  onTranslate: () => void;
  onSwap: () => void;
  pairLocked: boolean;
  disabled: boolean;
}) {
  const [draft, setDraft] = useState(snap.transcript);
  const lastServer = useRef(snap.transcript);
  useEffect(() => {
    if (snap.transcript !== lastServer.current) {
      lastServer.current = snap.transcript;
      setDraft(snap.transcript);
    }
  }, [snap.transcript]);
  draftRef.current = () => draft;

  const o = snap.outcome;
  const stage = snap.stage;
  const recording = stage === "RECORDING_MIC";
  const working = stage === "TRANSCRIBING_ASR" || stage === "TRANSLATING_MT";
  const text = draft.trim();
  const translated = !!o && o.is_current && o.source_text.trim() === text;
  const pendingText = text.length > 0 && !translated && !working && !recording;
  const src = snap.source_lang;

  return (
    <div className="single">
      <section className="turn" aria-label="Lượt dịch hiện tại">
        <LangBar snap={snap} locked={pairLocked || recording || working} onSwap={onSwap} />

        <div className="tx-cards">
          <div className={`source-card${recording ? " is-listening" : ""}`}>
            <div className="source-top">
              <label className="field-label" htmlFor="src-text">
                {LANG_VI[src]}
              </label>
              {draft.length > 0 && !recording && !working && (
                <button
                  type="button"
                  className="source-clear"
                  onClick={() => setDraft("")}
                  aria-label="Xóa nội dung"
                  title="Xóa"
                >
                  <X size={16} aria-hidden />
                </button>
              )}
            </div>
            <textarea
              id="src-text"
              className="source-input"
              value={draft}
              placeholder={recording ? "Đang nghe…" : `Nhập hoặc bấm micro để nói…`}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey) {
                  e.preventDefault();
                  onTranslate();
                }
              }}
              rows={2}
              maxLength={500}
              disabled={disabled}
              spellCheck={false}
              enterKeyHint="send"
            />
            {(pendingText || (snap.asr_confidence !== null && translated)) && (
              <div className="source-foot">
                {snap.asr_confidence !== null && translated && (
                  <span className={`chip ${snap.asr_confidence < 0.72 ? "chip-warn" : ""}`}>
                    {Math.round(snap.asr_confidence * 100)}%
                  </span>
                )}
                {pendingText && (
                  <button
                    className="btn btn-primary btn-sm tx-send-btn"
                    onClick={onTranslate}
                    disabled={!text || working || recording || disabled}
                    aria-keyshortcuts="Enter F3"
                  >
                    Dịch
                    <ArrowRight size={15} aria-hidden />
                  </button>
                )}
              </div>
            )}
          </div>

          <TranslationCard
            outcome={o}
            stage={stage}
            targetLang={snap.target_lang}
            speaking={snap.speaking}
            autoPlay={snap.auto_play}
            fake={snap.fake}
            working={working}
            recording={recording}
          />
        </div>

        <RecordDock
          recording={recording}
          busy={working}
          maxS={snap.recording.max_s}
          onRecord={onRecord}
          quiet={pendingText}
          disabled={disabled}
        />
      </section>

      <SessionAside history={history} />
    </div>
  );
}

/** The session's turns, newest first (the 80 latest). */
const SessionAside = memo(function SessionAside({ history }: { history: Turn[] }) {
  return (
    <aside className="session" aria-label="Các lượt trong phiên">
      <div className="session-head">
        <h2>Các lượt</h2>
        <span className="chip">{history.length}</span>
        <button
          className="btn btn-quiet btn-sm session-summary"
          onClick={() => openSummary({ after: 0, origin: "session" })}
          disabled={history.length === 0}
          title="Phiếu tóm tắt buổi khám"
          aria-label="Phiếu tóm tắt buổi khám"
        >
          <FileText size={15} aria-hidden />
          Tóm tắt
        </button>
      </div>
      {history.length === 0 ? (
        <div className="empty session-empty">Chưa có lượt nào</div>
      ) : (
        <ol className="session-list">
          {history
            .slice(-80)
            .reverse()
            .map((t) => (
              <MiniTurn key={t.request_id} t={t} />
            ))}
        </ol>
      )}
    </aside>
  );
});

const MiniTurn = memo(function MiniTurn({ t }: { t: Turn }) {
  return (
    <li id={`mini-${t.request_id}`} className={`mini mini-${t.kind} ${isAlert(t.emergency) ? "mini-emergency" : ""}`}>
      <div className="mini-meta">
        <span className="mini-dir">
          {t.source_lang.toUpperCase()} → {t.target_lang.toUpperCase()}
        </span>
        <span>{t.time}</span>
        {isAlert(t.emergency) && <span className="em-chip">CẤP CỨU</span>}
        {t.total_ms !== null ? (
          <span className={`mini-ms ${t.total_ms < 2000 ? "fast" : "slow"}`}>{ms(t.total_ms)}</span>
        ) : (
          <span className="mini-ms">{ms(t.mt_ms)}</span>
        )}
      </div>
      <p className="mini-src">{t.source_text}</p>
      {t.kind === "blocked" ? <p className="mini-blocked">ĐÃ CHẶN · KHÔNG PHÁT</p> : <p className="mini-tgt">{t.translated_text}</p>}
    </li>
  );
});

const TranslationCard = memo(function TranslationCard({
  outcome: o,
  stage,
  targetLang: tgt,
  speaking: playing,
  autoPlay,
  fake,
  working,
  recording,
}: {
  stage: string;
  targetLang: string;
  speaking: boolean;
  autoPlay: boolean;
  fake: boolean;
  outcome: Outcome | null;
  working: boolean;
  recording: boolean;
}) {
  const noGate = useNoSafetyGate();
  let body: React.ReactNode;
  if (working) {
    body = (
      <div className="tgt-working">
        <span className="tgt-phase">
          {stage === "TRANSCRIBING_ASR" ? "Đang nhận dạng" : noGate ? "Đang dịch" : "Đang dịch"}
          <Dots />
        </span>
        <div className="skeleton" />
        <div className="skeleton short" />
      </div>
    );
  } else if (!o) {
    body = <p className="tgt-placeholder">{recording ? "Đang nghe…" : "Bản dịch hiện ở đây"}</p>;
  } else if (o.kind === "blocked") {
    body = (
      <>
        <Stamp>ĐÃ CHẶN · KHÔNG PHÁT</Stamp>
        <SafetyLine kind="blocked" reasons={o.reasons} />
      </>
    );
  } else if (o.kind === "error") {
    body = (
      <>
        <Stamp>LỖI DỊCH</Stamp>
        <p className="tgt-help">{o.error}</p>
      </>
    );
  } else {
    body = (
      <>
        <p className={`tgt-text ${tgt === "zh" || tgt === "ko" ? "cjk" : ""}`} lang={tgt}>
          {o.translated_text}
        </p>
        <SafetyLine kind={o.kind} reasons={o.reasons} autoPlay={autoPlay} />
        <EmergencyNote e={o.emergency} />
      </>
    );
  }

  const canPlay = !!o && (o.kind === "ok" || o.kind === "advisory") && o.is_current && !working;
  return (
    <div className={`target-card ${o?.kind === "advisory" && !working ? "is-advisory" : ""} ${o?.kind === "blocked" && !working ? "is-blocked" : ""}`}>
      <div className="target-top">
        <span className="field-label">{LANG_VI[tgt]}</span>
        {canPlay && (
          <div className="target-actions">
            <SaveTurn key={o!.request_id} requestId={o!.request_id} />
            {playing ? (
              <>
                <span className="speaking">
                  <span className="bars" aria-hidden>
                    <i />
                    <i />
                    <i />
                    <i />
                  </span>
                  Đang đọc
                </span>
                <button
                  className="btn btn-quiet btn-sm"
                  onClick={() => act(() => post("/api/translate/stop_audio"))}
                  aria-keyshortcuts="Escape"
                >
                  <Square size={13} fill="currentColor" aria-hidden /> Dừng
                </button>
              </>
            ) : o!.needs_confirm ? (
              <button className="btn btn-primary btn-sm" onClick={() => act(() => post("/api/translate/confirm"))}>
                <Volume2 size={16} aria-hidden /> Phát
              </button>
            ) : (
              <button className="btn btn-quiet btn-sm" onClick={() => act(() => post("/api/translate/replay"))}>
                <Play size={15} aria-hidden /> Phát lại
              </button>
            )}
          </div>
        )}
      </div>
      <div className="target-body">{body}</div>
      {o && !working && <LatencyStrip o={o} simulated={fake} />}
    </div>
  );
});

export function LatencyStrip({ o, simulated }: { o: Pick<Outcome, "asr_ms" | "mt_ms" | "tts_first_ms" | "total_ms" | "kind">; simulated: boolean }) {
  const noGate = useNoSafetyGate();
  const total = o.total_ms;
  return (
    <dl className="latency" aria-label={simulated ? "Thời gian giả lập" : "Thời gian đo được"}>
      <div>
        <dt>Nhận dạng</dt>
        <dd>{o.asr_ms ? ms(o.asr_ms) : "gõ tay"}</dd>
      </div>
      <div>
        <dt>{noGate ? "Dịch" : "Dịch + kiểm tra"}</dt>
        <dd>{ms(o.mt_ms)}</dd>
      </div>
      <div>
        <dt>Âm thanh đầu</dt>
        <dd>{o.kind === "blocked" ? "không phát" : ms(o.tts_first_ms)}</dd>
      </div>
      <div className="latency-total">
        <dt>Tổng</dt>
        <dd className={total === null ? "" : total < 2000 ? "fast" : "slow"}>
          {ms(total)}
        </dd>
      </div>
      {simulated && <span className="latency-note">giả lập</span>}
    </dl>
  );
}

/** Integrated centered voice dock: pill-shaped on idle, expands live timer & waveform ring while recording. */
const RecordDock = memo(function RecordDock({
  recording,
  busy,
  maxS,
  onRecord,
  quiet,
  disabled,
}: {
  recording: boolean;
  busy: boolean;
  maxS: number;
  onRecord: () => void;
  quiet: boolean;
  disabled: boolean;
}) {
  const button = useRef<HTMLButtonElement>(null);
  const elapsed = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const paint = (m: Meter) => {
      button.current?.style.setProperty("--lvl", Math.min(1, m.level * 4).toFixed(3));
      if (elapsed.current) elapsed.current.textContent = `${m.elapsed_s.toFixed(1).replace(".", ",")} s`;
    };
    paint(getMeter());
    return subscribeMeter(paint);
  }, [recording]);
  return (
    <div className="mic-dock">
      <button
        ref={button}
        type="button"
        className={`mic-pill${recording ? " is-live" : ""}${quiet && !recording ? " is-quiet" : ""}`}
        onClick={onRecord}
        disabled={disabled || busy}
        aria-pressed={recording}
        aria-keyshortcuts="F1 Space"
      >
        <span className="mic-pill-orb" aria-hidden>
          <span className="rec-ring" />
          {recording ? <Square size={20} fill="currentColor" /> : <Mic size={24} />}
        </span>
        <span className="mic-pill-label">
          {recording ? (
            <span className="num">
              <span ref={elapsed} /> / {Math.round(maxS)} s · Dừng
            </span>
          ) : busy ? (
            "Đang xử lý…"
          ) : (
            "Nhấn để nói"
          )}
        </span>
      </button>
    </div>
  );
});

function ShortcutHelp() {
  const rows: [string[], string][] = [
    [["F1"], "Bắt đầu / dừng nói"],
    [["Space"], "Giữ để nói, thả ra để dịch"],
    [["F2"], "Đổi chiều dịch"],
    [["Enter", "F3"], "Dịch câu đã gõ"],
    [["Esc"], "Dừng đọc hoặc hủy"],
    [["Ctrl", "M"], "Đổi chế độ dịch"],
    [["F4"], "Phụ đề toàn màn hình"],
  ];
  return (
    <div id="kb-help" className="kb-help" popover="auto" role="dialog" aria-label="Phím tắt">
      <h2>Phím tắt</h2>
      <dl>
        {rows.map(([keys, what]) => (
          <div key={what}>
            <dt>
              {keys.map((k, i) => (
                <span key={k}>
                  {i > 0 && (k === "M" ? " + " : " / ")}
                  <kbd>{k}</kbd>
                </span>
              ))}
            </dt>
            <dd>{what}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
