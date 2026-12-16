// One player for every kind of session (lesson, review, quiz, unit test, vocabulary, placement,
// role-play, own phrases, free practice). The server builds and grades; the player shows one
// exercise at a time, sends the answer, shows what came back, and asks wrong ones once more at
// the end (the server does not count a second answer, so nothing is double-counted).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Keyboard, SkipForward, SlidersHorizontal } from "lucide-react";
import { useSnap } from "../live";
import { Dots } from "../ui";
import { errText, isBusy, isGone, isPlaying, ldel, lpost, speakExercise, type PlayOutcome } from "./api";
import {
  LANG_NAME,
  Note,
  Problem,
  SPEAKER,
  Skeleton,
  SkipSwitches,
  Stars,
  placeUnder,
  tx,
  type Answer,
  type Exercise,
  type Finish,
  type Level,
  type Session,
  type SessionRequest,
  type SessionState,
  type SkipKind,
} from "./common";
import { useLearn } from "./context";
import { ExerciseView, PlayerCtx, type Draft, type KeyFn, type PlayerApi } from "./Exercises";
import { Feedback } from "./Feedback";
import { FinishView } from "./Finish";
import "./player.css";

/** Sessions in which a wrong answer comes back once at the end. Tests and role-plays do not. */
const REDO_MODES = new Set(["lesson", "review", "vocab", "my", "practice"]);
const STATIC = new URLSearchParams(window.location.search).has("static");

type Phase = "loading" | "run" | "finishing" | "done" | "gone" | "error";

export function Player({ request, onExit }: { request: SessionRequest; onExit: () => void }) {
  const learn = useLearn();
  const { lang, meaningLang, ownLang, hold, skip, setSkip, langStatus } = learn;
  const [round, setRound] = useState(0);
  const [phase, setPhase] = useState<Phase>("loading");
  const [error, setError] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [queue, setQueue] = useState<string[]>([]);
  const [pos, setPos] = useState(0);
  const [fb, setFb] = useState<Answer | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [checking, setChecking] = useState(false);
  const [listening, setListening] = useState(false);
  const [notice, setNotice] = useState("");
  const [tally, setTally] = useState<SessionState | null>(null);
  const [xp, setXp] = useState(0);
  const [best, setBest] = useState<Record<string, Answer>>({});
  const [events, setEvents] = useState<{ goal: boolean; level: Level | null }>({ goal: false, level: null });
  const [asking, setAsking] = useState(false);
  const [result, setResult] = useState<Finish | null>(null);
  const keyRef = useRef<KeyFn | null>(null);
  const stage = useRef<HTMLDivElement>(null);
  const posRef = useRef(0);
  posRef.current = pos;
  const practicePhase = useSnap((s) => (s?.practice?.active ? (s.practice.phase ?? "listening") : ""));
  const skipRef = useRef(skip);
  skipRef.current = skip;

  // ------------------------------------------------------------------ start
  useEffect(() => {
    let live = true;
    setPhase("loading");
    setSession(null);
    setResult(null);
    lpost<Session>("/api/learn/session", { ...request, lang, meaning_lang: meaningLang, skip: skipRef.current }).then(
      (s) => {
        if (!live) {
          void ldel(`/api/learn/session/${s.id}`).catch(() => undefined);
          return;
        }
        setSession(s);
        setQueue(s.exercises.map((e) => e.id));
        setPos(0);
        setFb(null);
        setDraft(null);
        setNotice("");
        setTally(s.state);
        setXp(0);
        setBest({});
        setEvents({ goal: false, level: null });
        setPhase("run");
      },
      (e) => {
        if (!live) return;
        setError(errText(e));
        setPhase("error");
      },
    );
    return () => {
      live = false;
    };
    // A session belongs to the language and request it was started with.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [round]);

  const byId = useMemo(() => Object.fromEntries((session?.exercises ?? []).map((e) => [e.id, e])) as Record<string, Exercise>, [session]);
  const sid = session?.id ?? "";
  const ex: Exercise | undefined = phase === "run" ? byId[queue[pos]] : undefined;
  const firstPass = session ? session.exercises.length : 0;
  const isRedo = pos >= firstPass;
  const ungraded = ex?.kind === "card" || ex?.kind === "line";

  const noSound = !session ? "" : !session.caps.tts ? `Chưa có giọng đọc ${LANG_NAME[lang]} trên máy này.` : listening ? "Đang nghe bạn nói." : hold;
  const noMic = !session
    ? ""
    : !session.caps.asr
      ? `Chưa có bộ nhận dạng ${LANG_NAME[lang]} trên máy này. Mở «Cách học» để làm buổi không có bài nói.`
      : hold;

  const gone = useCallback(() => setPhase("gone"), []);

  const onOutcome = useCallback(
    (out: PlayOutcome) => {
      if (out.ok || out.skipped) return;
      if (out.gone) gone();
      else setNotice(out.message || "Không phát được âm thanh.");
    },
    [gone],
  );

  const hear = useCallback(
    (e: Exercise, slow = false, part?: string) => {
      if (!sid) return;
      setNotice("");
      void speakExercise(`x:${e.id}${part ? `:${part}` : ""}${slow ? ":slow" : ""}`, sid, e.id, slow, part).then(onOutcome);
    },
    [sid, onOutcome],
  );

  // ------------------------------------------------------------------ answers
  const apply = useCallback(
    (e: Exercise, a: Answer, redoable: boolean) => {
      setFb(a);
      setTally(a.session);
      setXp((n) => n + (a.xp_gained ?? 0));
      setBest((b) => (b[e.id] && (b[e.id].score ?? 0) >= (a.score ?? 0) ? b : { ...b, [e.id]: a }));
      if (a.goal_reached || a.level_up) setEvents((ev) => ({ goal: ev.goal || !!a.goal_reached, level: a.level_up ?? ev.level }));
      if (redoable && a.verdict !== "correct" && a.verdict !== "seen") setQueue((q) => [...q, e.id]);
    },
    [],
  );

  const finish = useCallback(async () => {
    if (!sid) return;
    setPhase("finishing");
    try {
      setResult(await lpost<Finish>(`/api/learn/session/${sid}/finish`));
      setPhase("done");
      learn.refresh();
    } catch (e) {
      if (isGone(e)) gone();
      else {
        setError(errText(e));
        setPhase("error");
      }
    }
  }, [sid, gone, learn]);

  const advance = useCallback(() => {
    setFb(null);
    setDraft(null);
    setNotice("");
    keyRef.current = null;
    if (posRef.current + 1 < queue.length) setPos(posRef.current + 1);
    else void finish();
  }, [queue.length, finish]);

  const send = useCallback(
    async (e: Exercise, answer: Draft): Promise<Answer | null> => {
      try {
        return await lpost<Answer>(`/api/learn/session/${sid}/answer`, { exercise_id: e.id, answer });
      } catch (err) {
        if (isGone(err)) gone();
        else setNotice(isBusy(err) ? errText(err) : `Chưa gửi được câu trả lời: ${errText(err)}`);
        return null;
      }
    },
    [sid, gone],
  );

  const check = useCallback(async () => {
    if (!ex || checking || listening || fb) return;
    if (ungraded) {
      setChecking(true);
      const a = await send(ex, {});
      setChecking(false);
      if (a) {
        setTally(a.session);
        advance();
      }
      return;
    }
    if (!draft || ex.kind === "speak") return;
    setChecking(true);
    const a = await send(ex, draft);
    setChecking(false);
    if (a) apply(ex, a, !isRedo && !!session && REDO_MODES.has(session.mode));
  }, [ex, checking, listening, fb, ungraded, draft, send, advance, apply, isRedo, session]);

  const say = useCallback(async () => {
    if (!ex || ex.kind !== "speak" || listening || checking || isPlaying()) return;
    setListening(true);
    setNotice("");
    const a = await send(ex, {});
    setListening(false);
    if (!a) return;
    if (!a.ok) {
      // No speech, recogniser not ready: not a try. Say why and leave the microphone ready.
      setTally(a.session);
      setNotice(a.message || "Chưa chấm được lần nói này.");
      return;
    }
    apply(ex, a, false);
    if (langStatus && !langStatus.loaded) learn.refresh();
  }, [ex, listening, checking, send, apply, langStatus, learn]);

  const skipOne = useCallback(async () => {
    if (!ex || checking || listening) return;
    if (!isRedo && !fb) {
      setChecking(true);
      const a = await send(ex, { skip: true });
      setChecking(false);
      if (!a) return;
      setTally(a.session);
    }
    advance();
  }, [ex, checking, listening, isRedo, fb, send, advance]);

  const checkRef = useRef(check);
  checkRef.current = check;

  // ------------------------------------------------------------------ arrival of an exercise
  useEffect(() => {
    if (!ex || !sid) return;
    const el = stage.current;
    if (el) el.scrollTop = session?.mode === "roleplay" ? el.scrollHeight : 0;
    const auto = ex.audio && (ex.kind === "card" || ("autoplay" in ex && ex.autoplay));
    if (!auto || STATIC || noSound) return;
    const at = pos;
    const timer = window.setTimeout(() => {
      void speakExercise(`x:${ex.id}`, sid, ex.id).then((out) => {
        onOutcome(out);
        // Role-play: once the other role has spoken, it is the learner's turn.
        if (out.ok && ex.kind === "line" && posRef.current === at) window.setTimeout(() => posRef.current === at && void checkRef.current(), 450);
      });
    }, 280);
    return () => window.clearTimeout(timer);
    // Only when a new exercise arrives.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ex?.id, pos, sid]);

  // ------------------------------------------------------------------ leaving
  const leave = useCallback(() => {
    if (sid) void ldel(`/api/learn/session/${sid}`).catch(() => undefined);
    onExit();
  }, [sid, onExit]);
  const askLeave = useCallback(() => {
    if (phase !== "run" || !tally || tally.answered + tally.seen + tally.skipped === 0) leave();
    else setAsking(true);
  }, [phase, tally, leave]);
  const restart = useCallback(() => {
    if (sid) void ldel(`/api/learn/session/${sid}`).catch(() => undefined);
    setAsking(false);
    setRound((n) => n + 1);
  }, [sid]);

  // ------------------------------------------------------------------ keyboard
  const primary = useCallback(() => {
    if (asking) return;
    if (fb) advance();
    else void check();
  }, [asking, fb, advance, check]);

  useEffect(() => {
    if (phase !== "run") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.isComposing || e.keyCode === 229) return; // an input method is composing (zh, ko)
      if (document.querySelector(":popover-open")) return;
      const t = e.target;
      if (e.key === "F1") {
        e.preventDefault();
        void say();
      } else if (e.key === "F2") {
        e.preventDefault();
        if (ex && (ex.audio || fb) && ex.kind !== "match" && !noSound) hear(ex, e.shiftKey);
      } else if (e.key === "Escape") {
        e.preventDefault();
        if (asking) setAsking(false);
        else askLeave();
      } else if (e.key === "Enter") {
        if (t instanceof HTMLButtonElement && t.dataset.lx !== "opt") return; // the focused button acts
        if (t instanceof HTMLSelectElement || t instanceof HTMLAnchorElement) return;
        e.preventDefault();
        primary();
      } else if (!(t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement)) {
        if (keyRef.current?.(e)) e.preventDefault();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [phase, ex, fb, noSound, asking, say, hear, askLeave, primary]);

  const api = useMemo<PlayerApi>(
    () => ({ sid, lang, ownLang, hear, noSound, listening, phase: practicePhase, noMic, say: () => void say() }),
    [sid, lang, ownLang, hear, noSound, listening, practicePhase, noMic, say],
  );

  // ------------------------------------------------------------------ render
  if (phase === "loading" || phase === "finishing") {
    return (
      <div className="lx-player">
        <div className="lx-p-stage">
          <Skeleton rows={5} label={phase === "loading" ? "Đang soạn bài tập…" : "Đang tổng kết buổi học…"} />
        </div>
      </div>
    );
  }
  if (phase === "error") {
    return (
      <div className="lx-player">
        <div className="lx-p-stage">
          <Problem title="Chưa mở được buổi học này" message={error}>
            <p className="lx-problem-actions">
              <button type="button" className="btn btn-primary" onClick={onExit}>
                <ArrowLeft size={17} aria-hidden />
                Về Học câu
              </button>
              <button type="button" className="btn btn-quiet" onClick={() => setRound((n) => n + 1)}>
                Thử lại
              </button>
            </p>
          </Problem>
        </div>
      </div>
    );
  }
  if (phase === "gone") {
    return (
      <div className="lx-player">
        <div className="lx-p-stage">
          <Problem
            title="Buổi học này không còn trên máy"
            message="Ứng dụng vừa khởi động lại, buổi học để quá lâu, hoặc người học đã đổi. Những câu đã trả lời vẫn được lưu; chỉ phần còn dở của buổi này mất."
          >
            <p className="lx-problem-actions">
              <button type="button" className="btn btn-primary" onClick={() => setRound((n) => n + 1)}>
                Bắt đầu buổi mới
              </button>
              <button type="button" className="btn btn-quiet" onClick={onExit}>
                Về Học câu
              </button>
            </p>
          </Problem>
        </div>
      </div>
    );
  }
  if (!session) return null;
  if (phase === "done" && result) {
    return (
      <div className="lx-player">
        <div className="lx-p-stage">
          <FinishView result={result} session={session} request={request} events={events} onExit={onExit} onAgain={() => setRound((n) => n + 1)} />
        </div>
      </div>
    );
  }
  if (!ex) return null;

  const total = firstPass;
  const doneCount = Math.min(pos, total) + (fb && !isRedo ? 1 : 0);
  const redoTotal = queue.length - total;
  const skipped = session.caps.skip;
  const canCheck = ungraded || (!!draft && ex.kind !== "speak");
  const spokenOk = ex.kind === "speak" && !!fb;
  const lastOne = pos + 1 >= queue.length;

  return (
    <PlayerCtx.Provider value={api}>
      <div className="lx-player">
        <header className="lx-p-top">
          <button type="button" className="btn btn-ghost btn-sm" onClick={askLeave}>
            <ArrowLeft size={16} aria-hidden />
            Thoát
          </button>
          <h1 className="lx-p-title">{session.title_vi}</h1>
          <div className="lx-p-progress" role="progressbar" aria-label="Tiến độ buổi học" aria-valuemin={0} aria-valuemax={total} aria-valuenow={doneCount}>
            <span style={{ transform: `scaleX(${total ? doneCount / total : 0})` }} />
          </div>
          <span className="lx-p-count num">{isRedo ? `Hỏi lại ${pos - total + 1}/${redoTotal}` : `${Math.min(pos + 1, total)}/${total}`}</span>
          <span className="chip chip-info num" aria-label={`${xp} XP trong buổi này`}>
            {xp > 0 ? `+${xp}` : "0"} XP
          </span>
          <PlayerMode skip={skip} onApply={(next) => { setSkip(next); skipRef.current = next; restart(); }} />
          <button type="button" className="btn btn-ghost btn-sm" popoverTarget="lx-keys">
            <Keyboard size={17} aria-hidden />
            Phím tắt
          </button>
          <ShortcutHelp />
        </header>

        {asking && (
          <div className="lx-p-ask" role="alertdialog" aria-label="Thoát buổi học">
            <p>
              <strong>Thoát buổi học?</strong> Những câu đã trả lời vẫn được lưu. {session.mode === "lesson" ? "Bài học chỉ được tính xong khi làm hết." : ""}
            </p>
            <button type="button" className="btn btn-stop btn-sm" onClick={leave}>
              Thoát
            </button>
            <button type="button" className="btn btn-quiet btn-sm" onClick={() => setAsking(false)} autoFocus>
              Học tiếp
            </button>
          </div>
        )}

        <div className="lx-p-stage" ref={stage}>
          <div className="lx-p-col">
            {(skipped.length > 0 || !session.caps.tts || !session.caps.asr) && pos === 0 && !fb && (
              <Note tone="info">
                {[
                  !session.caps.tts ? `Chưa có giọng đọc ${LANG_NAME[lang]} trên máy: buổi này không có bài nghe.` : skipped.includes("listen") ? "Buổi này không có bài nghe." : "",
                  !session.caps.asr ? `Chưa có bộ nhận dạng ${LANG_NAME[lang]}: buổi này không có bài nói.` : skipped.includes("speak") ? "Buổi này không có bài nói." : "",
                  skipped.includes("type") ? "Buổi này không có bài gõ chữ." : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                {skipped.length > 0 ? " Đổi trong «Cách học»." : ""}
              </Note>
            )}
            {session.mode === "roleplay" && <Thread session={session} upto={pos} best={best} />}
            <section className="lx-p-card" data-kind={ex.kind === "fill" ? `fill_${ex.mode}` : ex.kind} aria-label={`Bài tập ${Math.min(pos + 1, total)} trên ${total}`}>
              <ExerciseView key={`${ex.id}:${pos}`} ex={ex} fb={fb} locked={checking || !!fb} setDraft={setDraft} keyRef={keyRef} />
              {ex.kind === "speak" && langStatus && langStatus.listen && !langStatus.loaded && !fb && (
                <Note tone="info">Lần nói {LANG_NAME[lang]} đầu tiên: máy cần 10–30 giây để nạp bộ nhận dạng. Cứ nói bình thường rồi chờ kết quả.</Note>
              )}
            </section>
          </div>
        </div>

        <footer className={`lx-p-dock${fb ? " has-fb" : ""}`}>
          {notice && (
            <p className="lx-p-notice" role="alert">
              {notice}
            </p>
          )}
          {fb && (
            <div className="lx-p-fbwrap">
              <Feedback ex={ex} fb={fb} redo={queue.indexOf(ex.id, pos + 1) > 0} noSound={noSound} onHear={(slow) => hear(ex, slow)} />
            </div>
          )}
          <div className="lx-p-actions">
            {!ungraded && !fb && (
              <button type="button" className="btn btn-ghost" onClick={() => void skipOne()} disabled={checking || listening}>
                <SkipForward size={17} aria-hidden />
                Bỏ qua
              </button>
            )}
            {!ungraded && !fb && !isRedo && <span className="lx-muted lx-skip-note">Bỏ qua tính là chưa làm được</span>}
            <span className="lx-spacer" />
            {ex.kind === "speak" && !fb ? (
              <span className="lx-muted">Nói xong, kết quả hiện ở đây</span>
            ) : (
              <button type="button" className="btn btn-primary btn-lg lx-p-go" onClick={primary} disabled={(!fb && !canCheck) || checking || listening}>
                {checking ? <Dots label="đang kiểm tra" /> : null}
                {fb || ungraded ? (lastOne ? "Xong buổi học" : "Tiếp tục") : "Kiểm tra"}
                <ArrowRight size={18} aria-hidden />
              </button>
            )}
            {spokenOk && <span className="visually-hidden">Bấm micro để nói lại, hoặc Tiếp tục.</span>}
          </div>
        </footer>
      </div>
    </PlayerCtx.Provider>
  );
}

/** Role-play: the conversation so far (the app's lines and the learner's own turns). */
function Thread({ session, upto, best }: { session: Session; upto: number; best: Record<string, Answer> }) {
  const past = session.exercises.slice(0, Math.min(upto, session.exercises.length));
  if (!past.length) return null;
  return (
    <ol className="lx-thread" aria-label="Hội thoại đến lúc này">
      {past.map((e) => {
        const mine = e.kind !== "line";
        const a = best[e.id];
        const text = "text" in e && e.text ? e.text : a?.solution?.text;
        const speaker = "speaker" in e ? e.speaker : "";
        return (
          <li key={e.id} className={mine ? "mine" : ""}>
            <span className="lx-thread-who">{mine ? "Bạn" : SPEAKER[speaker ?? ""] || "Người kia"}</span>
            <span className={tx(e.lang, "lx-thread-text")} lang={e.lang}>
              {text ?? "…"}
            </span>
            {mine && a && e.kind === "speak" ? <Stars n={a.stars ?? 0} size={14} /> : null}
            {mine && !a ? <span className="lx-muted">bỏ qua</span> : null}
          </li>
        );
      })}
    </ol>
  );
}

/** "Cách học" inside a session: changing it starts this session again with new exercises. */
function PlayerMode({ skip, onApply }: { skip: SkipKind[]; onApply: (next: SkipKind[]) => void }) {
  const btn = useRef<HTMLButtonElement>(null);
  const pop = useRef<HTMLDivElement>(null);
  const [next, setNext] = useState(skip);
  const changed = next.length !== skip.length || next.some((k) => !skip.includes(k));
  return (
    <>
      <button ref={btn} type="button" className="btn btn-ghost btn-sm" popoverTarget="lx-player-mode">
        <SlidersHorizontal size={16} aria-hidden />
        Cách học
      </button>
      <div
        ref={pop}
        id="lx-player-mode"
        className="lx-pop"
        popover="auto"
        role="dialog"
        aria-label="Cách học lúc này"
        onBeforeToggle={(e) => {
          placeUnder(e.currentTarget, btn.current);
          if (e.newState === "open") setNext(skip);
        }}
      >
        <h2>Cách học lúc này</h2>
        <p className="lx-pop-lede">Không nói được, không bật loa được hay không gõ được chữ? Tắt loại bài đó rồi bắt đầu lại buổi này. Câu đã trả lời vẫn được lưu.</p>
        <SkipSwitches skip={next} onChange={setNext} />
        <button
          type="button"
          className="btn btn-primary btn-sm lx-pop-foot"
          disabled={!changed}
          onClick={() => {
            pop.current?.hidePopover();
            onApply(next);
          }}
        >
          Áp dụng và bắt đầu lại buổi này
        </button>
      </div>
    </>
  );
}

/** The one written list of the player's keys (as Phiên dịch does for its own). */
function ShortcutHelp() {
  const rows: [string[], string][] = [
    [["1", "9"], "Chọn đáp án; đặt hoặc gỡ một ô khi xếp câu; chọn câu khi ghép cặp"],
    [["a", "e"], "Ghép cặp: chọn nghĩa ở cột phải"],
    [["Enter"], "Kiểm tra, rồi sang câu tiếp"],
    [["F2"], "Nghe câu. Shift + F2: nghe chậm"],
    [["F1"], "Bài nói: bắt đầu nói"],
    [["Backspace"], "Xếp câu: gỡ ô vừa đặt"],
    [["Tab", "Space"], "Đi tới một nút và bấm nút đó"],
    [["Esc"], "Thoát buổi học (hỏi lại trước khi thoát)"],
  ];
  return (
    <div id="lx-keys" className="lx-pop lx-keys" popover="auto" role="dialog" aria-label="Phím tắt khi học">
      <h2>Phím tắt khi học</h2>
      <dl>
        {rows.map(([keys, what]) => (
          <div key={what}>
            <dt>
              {keys.map((k, i) => (
                <span key={k}>
                  {i > 0 && (keys[0] === "1" || keys[0] === "a" ? " – " : " / ")}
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
