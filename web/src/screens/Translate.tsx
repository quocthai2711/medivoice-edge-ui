import { Suspense, memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  AudioLines,
  FileAudio,
  FileText,
  Keyboard,
  Maximize2,
  Mic,
  Play,
  RotateCcw,
  ScrollText,
  Square,
  Type,
  Volume2,
} from "lucide-react";
import { LANG_NAME, LANG_VI, ms, post, type Outcome, type Pair, type Snapshot, type Turn } from "../api";
import { getMeter, subscribeMeter, type Meter } from "../live";
import { Dots, SafetyLine, Stamp, act, lazyScreen, openStage, useNoSafetyGate } from "../ui";
import { openSummary, sheetOpen } from "../clinical/bus";
import { EmergencyNote, isAlert } from "../clinical/Emergency";
import { ConversationView } from "./Conversation";
import { SaveTurn } from "../learn/SaveTurnSlot";

export type TranslateMode = "single" | "conversation" | "longform";
export const TRANSLATE_MODES: TranslateMode[] = ["single", "conversation", "longform"];
type SingleTab = "live" | "files";

// "Đoạn dài" (one speaker, a long passage) is its own screen, screens/LongForm.tsx, and
// "Nạp file WAV" its own panel, screens/Batch.tsx: both are separate chunks, fetched when first
// opened or when the browser is idle (App calls preloadTranslateParts). Like Hội thoại, Đoạn dài
// has no pair or direction control here: the pair comes from Cài đặt, the source language is
// chosen inside that screen.
const LongFormScreen = lazyScreen(() => import("./LongForm").then((m) => m.default));
const BatchPanel = lazyScreen(() => import("./Batch").then((m) => m.BatchPanel));

export function preloadTranslateParts(): Promise<unknown> {
  return Promise.all([LongFormScreen.preload(), BatchPanel.preload()]);
}

function LongFormPending() {
  return (
    <div className="conv-empty longform-pending" role="status">
      <strong>Đoạn dài · đang chuẩn bị</strong>
      <p>Một người nói liền một đoạn dài; app tự tách câu, dịch và đọc. Cặp ngôn ngữ lấy từ Cài đặt.</p>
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
  const [tab, setTab] = useState<SingleTab>(() =>
    new URLSearchParams(window.location.search).get("tab") === "files" ? "files" : "live",
  );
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
  const swap = () => act(() => post("/api/translate/direction", {}));
  const setDirection = useCallback(
    (direction: string) => void act(() => post("/api/translate/direction", { direction })),
    [],
  );
  const escape = () => {
    if (snap.speaking) void act(() => post("/api/translate/stop_audio"));
    else if (BUSY.has(snap.stage)) void act(() => post("/api/translate/cancel"));
  };
  const toggleConversation = async () => {
    const stopping = contActive;
    const run = snap.conv_run;
    const res = await act(() => post(stopping ? "/api/conversation/stop" : "/api/conversation/start"));
    // Dừng: the visit summary of this conversation opens straight away.
    if (stopping && res && run) openSummary({ after: run.after, origin: "conversation" });
    return res;
  };

  // Keyboard: F1/Space speak, F2 swap, F3 or Ctrl+Enter translate, Esc stop/cancel, Ctrl+M mode.
  // The window listeners are attached once and call the handlers of the latest render.
  const keys = useRef<{ down: (e: KeyboardEvent) => void; up: (e: KeyboardEvent) => void } | null>(null);
  useLayoutEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (sheetOpen()) return; // the visit summary sheet owns the keyboard
      const typing = isTypingTarget(e.target);
      const ctrlM = (e.key === "m" || e.key === "M") && e.ctrlKey;
      // Đoạn dài owns its own keys; only Esc (stop audio) and Ctrl+M stay global.
      if (mode === "longform" && e.key !== "Escape" && !ctrlM) return;
      if (e.key === "F1") {
        e.preventDefault();
        if (mode === "conversation") void toggleConversation();
        else if (tab === "live") void record("toggle");
        return;
      }
      if (e.key === "F2") {
        e.preventDefault();
        if (mode === "single") void swap();
        return;
      }
      if (e.key === "F3" || (e.key === "Enter" && (e.ctrlKey || e.metaKey))) {
        e.preventDefault();
        if (mode === "single" && tab === "live") translate();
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
        if (tab !== "live") return;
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
      // Held down = push-to-talk: releasing ends the sentence. A quick tap keeps listening
      // until the speaker stops (auto end-of-speech) or Space is pressed again.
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


  return (
    <div className="translate">
      <TxHead
        mode={mode}
        setMode={setMode}
        contActive={contActive}
        batchRunning={batchRunning}
        pairs={snap.pairs}
        pairLocked={contActive || batchRunning || BUSY_STAGES.has(snap.stage)}
      />


      {mode === "single" ? (
        <div className="tx-body">
          <div className="subtabs" role="tablist" aria-label="Nguồn câu">
            <button role="tab" aria-selected={tab === "live"} onClick={() => setTab("live")}>
              <Type size={16} aria-hidden />
              Nói hoặc gõ
            </button>
            <button role="tab" aria-selected={tab === "files"} onClick={() => setTab("files")}>
              <FileAudio size={16} aria-hidden />
              <span className="tab-label">Nạp file WAV</span>
              {snap.batch && snap.batch.total > 0 && (
                <span className="tab-count">
                  {snap.batch.done}/{snap.batch.total}
                </span>
              )}
            </button>
          </div>
          {tab === "live" ? (
            <SingleLive
              snap={snap}
              history={history}
              draftRef={draftRef}
              onRecord={toggleRecord}
              onTranslate={translate}
              onDirection={setDirection}
              disabled={batchRunning}
            />
          ) : (
            <Suspense
              fallback={
                <div className="empty" role="status">
                  <Dots label="đang mở" /> Đang mở màn hình…
                </div>
              }
            >
              <BatchPanel snap={snap} />
            </Suspense>
          )}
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

/** Stages during which the translation pair must not change. */
const BUSY_STAGES = new Set(["RECORDING_MIC", "TRANSCRIBING_ASR", "TRANSLATING_MT"]);

/** The language pair, switched right here: "Việt ⇄ [Anh | Trung | Hàn]". A pair whose models are
 *  not on this machine is shown disabled; while the app is busy the switch waits. */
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

/** Flow switch, the language pair and the session tools. */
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
  /** Busy (conversation, file batch, a turn in progress): the pair cannot change now. */
  pairLocked: boolean;
}) {
  return (
    <header className="tx-head">
      <div className="segmented" role="group" aria-label="Cách dịch">
        <button
          aria-pressed={mode === "single"}
          disabled={contActive}
          onClick={() => setMode("single")}
          aria-keyshortcuts="Control+M"
        >
          <Mic size={19} aria-hidden />
          Từng câu
        </button>
        <button aria-pressed={mode === "conversation"} onClick={() => setMode("conversation")} aria-keyshortcuts="Control+M">
          <AudioLines size={19} aria-hidden />
          Hội thoại
        </button>
        <button
          aria-pressed={mode === "longform"}
          disabled={contActive}
          onClick={() => setMode("longform")}
          aria-keyshortcuts="Control+M"
        >
          <ScrollText size={19} aria-hidden />
          Đoạn dài
        </button>
      </div>

      {pairs.length > 0 && <PairPick pairs={pairs} locked={pairLocked} />}

      <div className="tx-tools">
        <button className="btn btn-soft btn-sm" onClick={openStage} aria-keyshortcuts="F4" title="Chỉ hiện bản dịch, chữ lớn, giữa màn hình">
          <Maximize2 size={16} aria-hidden />
          <span className="btn-label">Toàn màn hình</span>
        </button>
        <button className="btn btn-ghost btn-sm" popoverTarget="kb-help">
          <Keyboard size={17} aria-hidden />
          <span className="btn-label">Phím tắt</span>
        </button>
        <button
          className="btn btn-ghost btn-sm"
          onClick={() => act(() => post("/api/session/reset"))}
          disabled={batchRunning || contActive}
          title="Xóa các lượt trong phiên này"
        >
          <RotateCcw size={16} aria-hidden />
          <span className="btn-label">Phiên mới</span>
        </button>
      </div>
      <ShortcutHelp />
    </header>
  );
});

// ----------------------------------------------------------------------------
function SingleLive({
  snap,
  history,
  draftRef,
  onRecord,
  onTranslate,
  onDirection,
  disabled,
}: {
  snap: Snapshot;
  history: Turn[];
  draftRef: React.MutableRefObject<() => string>;
  onRecord: () => void;
  onTranslate: () => void;
  onDirection: (direction: string) => void;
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
  // The two directions of the active pair, Vietnamese first: "Việt → Hàn" | "Hàn → Việt".
  const [a, b] = (snap.pair || "vi-en").split("-");
  const directions = [
    [`${a}_to_${b}`, `${LANG_NAME[a] ?? a} → ${LANG_NAME[b] ?? b}`],
    [`${b}_to_${a}`, `${LANG_NAME[b] ?? b} → ${LANG_NAME[a] ?? a}`],
  ];

  return (
    <div className="single">
      <section className="turn" aria-label="Lượt dịch hiện tại">
        <div className="direction">
          <div className="segmented dir-seg" role="radiogroup" aria-label="Chiều dịch" aria-keyshortcuts="F2">
            {directions.map(([id, label]) => (
              <button
                key={id}
                role="radio"
                aria-checked={snap.direction === id}
                aria-pressed={snap.direction === id}
                disabled={recording || working}
                onClick={() => {
                  if (snap.direction !== id) onDirection(id);
                }}
              >
                {label}
              </button>
            ))}
          </div>
          {snap.mismatch_warning && <span className="chip chip-warn">{snap.mismatch_warning}</span>}
        </div>

        <div className="source-row">
          <RecordDock
            recording={recording}
            busy={working}
            maxS={snap.recording.max_s}
            onRecord={onRecord}
            quiet={pendingText}
            disabled={disabled}
          />
          <div className="source-card">
            <label className="field-label" htmlFor="src-text">
              Câu nguồn · {LANG_VI[src]}
            </label>
            <textarea
              id="src-text"
              className="source-input"
              value={draft}
              placeholder={
                recording
                  ? "Đang nghe… nói hết câu rồi dừng, app tự nhận ra."
                  : `Bấm micro rồi nói, hoặc gõ câu tiếng ${LANG_NAME[src] ?? src} vào đây.`
              }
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
            />
            <div className="source-foot">
              {snap.asr_confidence !== null && translated && (
                <span className={`chip ${snap.asr_confidence < 0.72 ? "chip-warn" : ""}`}>
                  Nhận dạng tin cậy {Math.round(snap.asr_confidence * 100)}%
                </span>
              )}
              <button
                className={`btn ${pendingText ? "btn-primary" : "btn-quiet"}`}
                onClick={onTranslate}
                disabled={!text || working || recording || disabled}
                aria-keyshortcuts="Enter F3"
              >
                Dịch
              </button>
            </div>
          </div>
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
      </section>

      <SessionAside history={history} />
    </div>
  );
}

/** The session's turns, newest first (the 80 latest). Re-rendered only when the turns change;
 *  each row only when its own turn does. */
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
          title="Phiếu tóm tắt buổi khám: các câu đã dịch thành phiếu song ngữ để in hoặc quét QR"
          aria-label="Phiếu tóm tắt buổi khám"
        >
          <FileText size={15} aria-hidden />
          Tóm tắt
        </button>
      </div>
      {history.length === 0 ? (
        <div className="empty session-empty">
          <strong>Chưa có lượt nào</strong>
          Mỗi câu đã dịch được ghi ở đây cùng thời gian xử lý đo được.
        </div>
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
          <span className="mini-ms">{ms(t.mt_ms)} dịch</span>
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
          {stage === "TRANSCRIBING_ASR" ? "Đang nhận dạng giọng nói" : noGate ? "Đang dịch" : "Đang dịch và kiểm tra an toàn"}
          <Dots />
        </span>
        <div className="skeleton" />
        <div className="skeleton short" />
      </div>
    );
  } else if (!o) {
    body = (
      <p className="tgt-placeholder">
        {recording
          ? "Đang nghe… nói hết câu rồi dừng, app tự nhận ra."
          : noGate
            ? "Bản dịch hiện ở đây và được đọc to ngay."
            : "Bản dịch hiện ở đây và được đọc to ngay sau khi qua kiểm tra số, liều, đơn vị và phủ định."}
      </p>
    );
  } else if (o.kind === "blocked") {
    body = (
      <>
        <Stamp>ĐÃ CHẶN · KHÔNG PHÁT</Stamp>
        <SafetyLine kind="blocked" reasons={o.reasons} />
        <p className="tgt-help">Nói lại rõ hơn hoặc sửa câu nguồn rồi bấm Dịch.</p>
      </>
    );
  } else if (o.kind === "error") {
    body = (
      <>
        <Stamp>LỖI · KHÔNG CÓ BẢN DỊCH</Stamp>
        <p className="tgt-help">{o.error}. Hãy thử lại.</p>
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
        <span className="field-label">Bản dịch máy · {LANG_VI[tgt]}</span>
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
                  Đang đọc qua loa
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
                <Volume2 size={16} aria-hidden /> Tôi đã đối chiếu · phát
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
        <dt>Đến âm thanh đầu</dt>
        <dd>{o.kind === "blocked" ? "không phát" : ms(o.tts_first_ms)}</dd>
      </div>
      <div className="latency-total">
        <dt>Tổng, hết câu → có tiếng</dt>
        <dd className={total === null ? "" : total < 2000 ? "fast" : "slow"}>
          {ms(total)}
          {total !== null && <small>{total < 2000 ? "dưới 2 giây" : "trên 2 giây"}</small>}
        </dd>
      </div>
      <span className="latency-note">{simulated ? "giả lập" : "đo trên máy này"}</span>
    </dl>
  );
}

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
  // The live mic level and the elapsed time arrive about 12 times a second ("meter" events,
  // live.ts). They go straight to the ring's CSS variable and the timer's text: no React
  // render while the speaker talks.
  useLayoutEffect(() => {
    const paint = (m: Meter) => {
      button.current?.style.setProperty("--lvl", Math.min(1, m.level * 4).toFixed(3));
      if (elapsed.current) elapsed.current.textContent = `${m.elapsed_s.toFixed(1).replace(".", ",")} s`;
    };
    paint(getMeter());
    return subscribeMeter(paint);
  }, [recording]);
  return (
    <div className="dock">
      <button
        ref={button}
        className={`rec ${recording ? "rec-on" : quiet ? "rec-quiet" : ""}`}
        onClick={onRecord}
        disabled={disabled || busy}
        aria-pressed={recording}
        aria-keyshortcuts="F1 Space"
      >
        <span className="rec-ring" aria-hidden />
        {recording ? <Square size={34} fill="currentColor" aria-hidden /> : <Mic size={40} aria-hidden />}
        <span className="visually-hidden">{recording ? "Dừng thu" : "Bắt đầu nói"}</span>
      </button>
      <div className="dock-text">
        {recording ? (
          <>
            <strong className="dock-title num">
              {/* text written by the meter subscription above */}
              <span ref={elapsed} />
              <span className="dock-limit"> / {Math.round(maxS)} s</span>
            </strong>
            <span>Bấm để dừng</span>
          </>
        ) : busy ? (
          <>
            <strong className="dock-title">Đang xử lý</strong>
            <span className="key-hint">Esc để hủy</span>
          </>
        ) : (
          <>
            <strong className="dock-title">Bấm để nói</strong>
            <span className="key-hint">hoặc giữ Space</span>
          </>
        )}
      </div>
    </div>
  );
});

/** The one place the keyboard shortcuts are written down (native popover, light dismiss). */
function ShortcutHelp() {
  const rows: [string[], string][] = [
    [["F1"], "Từng câu: bắt đầu / dừng nói. Hội thoại: bắt đầu / dừng nghe"],
    [["Space"], "Giữ để nói, thả ra để dịch. Bấm nhanh: app tự dừng khi hết câu"],
    [["F2"], "Đổi chiều dịch (Từng câu)"],
    [["Enter", "F3"], "Dịch câu đã gõ. Shift+Enter xuống dòng"],
    [["Esc"], "Dừng đọc hoặc hủy lượt đang xử lý"],
    [["Ctrl", "M"], "Chuyển Từng câu → Hội thoại → Đoạn dài"],
    [["F4"], "Phụ đề toàn màn hình (Esc để thoát, S ẩn/hiện câu gốc)"],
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
