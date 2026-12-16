// "Học câu cơ bản": the shell of the learning module. It owns the language being learned, the
// active learner's overview and the running session; every view is its own chunk, fetched when
// first opened (Hôm nay comes with the shell, the player is fetched ahead on idle).
import { Component, Suspense, lazy, memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Check, ChevronDown, CircleAlert, SlidersHorizontal, UsersRound } from "lucide-react";
import type { Snapshot } from "../api";
import { onIdle, toast } from "../ui";
import { errText, lget, lpost } from "../learn/api";
import {
  Avatar,
  LANGS,
  MEANING_LANGS,
  Note,
  Problem,
  Skeleton,
  SkipSwitches,
  TARGETS,
  meaningLangOf,
  placeUnder,
  store,
  stored,
  storedSkip,
  usePipelineHold,
  type Foreign,
  type Lang,
  type Overview,
  type Profiles,
  type SessionRequest,
  type SkipKind,
} from "../learn/common";
import { Ctx, type LearnCtx, type ViewId } from "../learn/context";
import { Home } from "../learn/Home";
import "../learn/learn.css";

const loadPlayer = () => import("../learn/Player");
const Player = lazy(() => loadPlayer().then((m) => ({ default: m.Player })));
const PathView = lazy(() => import("../learn/PathView").then((m) => ({ default: m.PathView })));
const Vocab = lazy(() => import("../learn/Vocab").then((m) => ({ default: m.Vocab })));
const Dialogues = lazy(() => import("../learn/Dialogues").then((m) => ({ default: m.Dialogues })));
const Primer = lazy(() => import("../learn/Primer").then((m) => ({ default: m.Primer })));
const MyPhrases = lazy(() => import("../learn/MyPhrases").then((m) => ({ default: m.MyPhrases })));
const Phrasebook = lazy(() => import("../learn/Phrasebook").then((m) => ({ default: m.Phrasebook })));
const Progress = lazy(() => import("../learn/Progress").then((m) => ({ default: m.Progress })));
const People = lazy(() => import("../learn/People").then((m) => ({ default: m.People })));

const TABS: { id: ViewId; label: string }[] = [
  { id: "home", label: "Hôm nay" },
  { id: "path", label: "Lộ trình" },
  { id: "vocab", label: "Từ vựng" },
  { id: "dialogues", label: "Hội thoại" },
  { id: "sounds", label: "Phát âm" },
  { id: "my", label: "Câu của tôi" },
  { id: "book", label: "Sổ tay" },
  { id: "progress", label: "Tiến độ" },
];
const VIEW_IDS: readonly ViewId[] = [...TABS.map((t) => t.id), "people"];

function initialView(): ViewId {
  // ?learn=<view> opens a view directly (screenshots, web/tools/capture_learn_screens.py).
  const q = new URLSearchParams(window.location.search).get("learn") as ViewId | null;
  return q && VIEW_IDS.includes(q) ? q : "home";
}

/** App.tsx hands every screen the live snapshot; the learning module subscribes to the few
 *  facts it needs instead (learn/common.tsx), so a snapshot does not re-render it. */
export function LearnScreen(_props: { snap: Snapshot }) {
  return <LearnModule />;
}

const LearnModule = memo(function LearnModule() {
  const [lang, setLang] = useState<Lang>(() => stored("mv.learn.lang", LANGS, "en"));
  const [meaningLang, setMeaningLang] = useState<Foreign>(() => stored("mv.learn.meaning", ["en", "zh", "ko"] as const, "en"));
  const [skip, setSkip] = useState<SkipKind[]>(storedSkip);
  const [view, setView] = useState<ViewId>(initialView);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [overviewError, setOverviewError] = useState("");
  const [epoch, setEpoch] = useState(0);
  const [tick, setTick] = useState(0);
  const [run, setRun] = useState<{ req: SessionRequest; n: number } | null>(null);
  const runs = useRef(0);
  const hold = usePipelineHold();

  useEffect(() => store("mv.learn.lang", lang), [lang]);
  useEffect(() => store("mv.learn.meaning", meaningLang), [meaningLang]);
  useEffect(() => store("mv.learn.skip", JSON.stringify(skip)), [skip]);

  useEffect(() => {
    let live = true;
    lget<Overview>(`/api/learn/overview?lang=${lang}`).then(
      (o) => {
        if (!live) return;
        setOverview(o);
        setOverviewError("");
      },
      (e) => live && setOverviewError(errText(e)),
    );
    return () => {
      live = false;
    };
  }, [lang, epoch, tick]);

  // The player is the next thing a learner opens: fetch its code once the shell is up.
  useEffect(() => onIdle(() => void loadPlayer().catch(() => undefined)), []);

  const refresh = useCallback(() => setTick((n) => n + 1), []);
  const bump = useCallback(() => setEpoch((n) => n + 1), []);
  const start = useCallback((req: SessionRequest) => setRun({ req, n: (runs.current += 1) }), []);
  const go = useCallback((v: ViewId) => {
    setRun(null);
    setView(v);
  }, []);
  const exit = useCallback(() => {
    setRun(null);
    setTick((n) => n + 1);
    setEpoch((n) => n + 1); // the views re-read what the session changed
  }, []);

  const fresh = overview?.lang === lang ? overview : null;
  const ctx = useMemo<LearnCtx>(
    () => ({
      lang,
      meaningLang,
      ownLang: meaningLangOf(lang, meaningLang),
      status: overview?.status ?? null,
      langStatus: overview?.status?.[lang],
      overview: fresh,
      overviewError,
      skip,
      setSkip,
      hold,
      epoch,
      refresh,
      bump,
      start,
      go,
    }),
    [lang, meaningLang, overview, fresh, overviewError, skip, hold, epoch, refresh, bump, start, go],
  );

  if (run) {
    return (
      <Ctx.Provider value={ctx}>
        <Suspense fallback={<div className="page learn"><Skeleton rows={5} label="Đang mở buổi học…" /></div>}>
          <Player key={run.n} request={run.req} onExit={exit} />
        </Suspense>
      </Ctx.Provider>
    );
  }

  const storage = overview?.storage;
  return (
    <Ctx.Provider value={ctx}>
      <div className="page learn">
        <header className="lx-head">
          <h1 className="page-title">Học câu cơ bản</h1>
          <div className="lx-head-tools">
            <div className="lx-lang">
              <div className="segmented lx-lang-seg" role="group" aria-label="Ngôn ngữ đang học">
                {TARGETS.map((t) => {
                  const st = overview?.status?.[t.id];
                  const preparing = !!st && !st.speak && !st.listen;
                  return (
                    <button key={t.id} type="button" aria-pressed={lang === t.id} onClick={() => setLang(t.id)}>
                      <span>{t.label}</span>
                      {t.sub ? <small>{t.sub}</small> : preparing ? <small>{st.note || "đang chuẩn bị"}</small> : null}
                    </button>
                  );
                })}
              </div>
              {lang === "vi" && (
                <div className="lx-meaning">
                  <span className="field-label">
                    Nghĩa hiện bằng · <span lang="en">Meanings in</span>
                  </span>
                  <div className="segmented segmented-sm" role="group" aria-label="Ngôn ngữ của nghĩa">
                    {MEANING_LANGS.map((m) => (
                      <button key={m.id} type="button" aria-pressed={meaningLang === m.id} onClick={() => setMeaningLang(m.id)} lang={m.id}>
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
            <StudyMode skip={skip} setSkip={setSkip} />
            <LearnerMenu overview={overview} epoch={epoch} onSwitched={bump} onManage={() => go("people")} />
          </div>
        </header>

        <nav className="lx-tabs" aria-label="Các phần của Học câu">
          {TABS.map((t) => (
            <button key={t.id} type="button" aria-current={view === t.id ? "page" : undefined} onClick={() => setView(t.id)}>
              {t.label}
              {t.id === "my" && fresh && fresh.my.total > 0 ? <span className="lx-tab-n num">{fresh.my.total}</span> : null}
            </button>
          ))}
        </nav>

        {storage && !storage.saved && (
          <Note tone="warn">
            <strong>{storage.save_error || "Chưa lưu được tiến độ học."}</strong> Kết quả vẫn hiện trên màn hình nhưng sẽ mất khi tắt ứng dụng. Thư mục
            data/learn_progress của máy cần ghi được.
          </Note>
        )}
        {storage?.recovered && (
          <Note tone="info">
            Tệp tiến độ cũ không đọc được ({storage.recovered.reason}) nên đã được để riêng thành «{storage.recovered.file}». Tiến độ bắt đầu
            lại; tệp cũ vẫn còn trên máy.
          </Note>
        )}
        {overview && overview.content.warnings.length > 0 && (
          <Note tone="info">Một tệp nội dung học không hợp lệ nên máy giữ bản đọc được gần nhất: {overview.content.warnings.join("; ")}</Note>
        )}

        <ViewBoundary key={`${view}:${lang}`}>
          <Suspense fallback={<Skeleton rows={6} />}>
            {view === "home" && <Home />}
            {view === "path" && <PathView />}
            {view === "vocab" && <Vocab />}
            {view === "dialogues" && <Dialogues />}
            {view === "sounds" && <Primer />}
            {view === "my" && <MyPhrases />}
            {view === "book" && <Phrasebook />}
            {view === "progress" && <Progress />}
            {view === "people" && <People />}
          </Suspense>
        </ViewBoundary>
      </div>
    </Ctx.Provider>
  );
});

/** A view whose code could not be fetched (server stopped) says so and offers to retry. */
class ViewBoundary extends Component<{ children: ReactNode }, { error: string }> {
  state = { error: "" };
  static getDerivedStateFromError(e: unknown): { error: string } {
    return { error: errText(e) };
  }
  render(): ReactNode {
    if (!this.state.error) return this.props.children;
    return (
      <Problem title="Chưa mở được phần này" message="Máy chủ cục bộ có thể đang khởi động lại. Các phần khác vẫn dùng được." onRetry={() => this.setState({ error: "" })} />
    );
  }
}

/** "Cách học lúc này": leave out speaking, listening or typing exercises (a quiet room, no
 *  loudspeaker, no keyboard for the script). Applies to sessions started from now on. */
function StudyMode({ skip, setSkip }: { skip: SkipKind[]; setSkip: (s: SkipKind[]) => void }) {
  const btn = useRef<HTMLButtonElement>(null);
  return (
    <>
      <button ref={btn} type="button" className="btn btn-quiet lx-mode-btn" popoverTarget="lx-study-mode">
        <SlidersHorizontal size={17} aria-hidden />
        Cách học
        {skip.length > 0 && <span className="chip chip-warn">bớt {skip.length}</span>}
      </button>
      <div
        id="lx-study-mode"
        className="lx-pop"
        popover="auto"
        role="dialog"
        aria-label="Cách học lúc này"
        onBeforeToggle={(e) => placeUnder(e.currentTarget, btn.current)}
      >
        <h2>Cách học lúc này</h2>
        <p className="lx-pop-lede">Tắt loại bài chưa làm được ở chỗ đang ngồi. Áp dụng cho các buổi học bắt đầu từ bây giờ.</p>
        <SkipSwitches skip={skip} onChange={setSkip} />
      </div>
    </>
  );
}

/** Who is learning: the active profile, a switch to another one, and the way to manage them. */
function LearnerMenu({
  overview,
  epoch,
  onSwitched,
  onManage,
}: {
  overview: Overview | null;
  epoch: number;
  onSwitched: () => void;
  onManage: () => void;
}) {
  const btn = useRef<HTMLButtonElement>(null);
  const pop = useRef<HTMLDivElement>(null);
  const [list, setList] = useState<Profiles | null>(null);
  const [open, setOpen] = useState(false);
  const [switching, setSwitching] = useState("");

  useEffect(() => {
    if (!open) return;
    let live = true;
    lget<Profiles>("/api/learn/profiles").then(
      (p) => live && setList(p),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [open, epoch]);

  const activate = async (id: string) => {
    setSwitching(id);
    try {
      setList(await lpost<Profiles>(`/api/learn/profiles/${id}/activate`));
      pop.current?.hidePopover();
      onSwitched();
    } catch (e) {
      toast(errText(e));
    } finally {
      setSwitching("");
    }
  };

  const me = overview?.profile;
  return (
    <>
      <button ref={btn} type="button" className="lx-learner" popoverTarget="lx-learner-menu" aria-label={me ? `Người học: ${me.name}. Đổi người học` : "Người học"}>
        {me ? <Avatar profile={me} size={34} /> : <span className="lx-avatar lx-c0" style={{ width: 34, height: 34 }} aria-hidden />}
        <span className="lx-learner-text">
          <strong>{me?.name ?? "…"}</strong>
          <small>{me ? `Cấp ${me.level.level} · ${me.level.title_vi}` : "Đang mở hồ sơ"}</small>
        </span>
        <ChevronDown size={16} aria-hidden />
      </button>
      <div
        ref={pop}
        id="lx-learner-menu"
        className="lx-pop lx-pop-people"
        popover="auto"
        role="dialog"
        aria-label="Người học"
        onBeforeToggle={(e) => {
          placeUnder(e.currentTarget, btn.current);
          setOpen(e.newState === "open");
        }}
      >
        <h2>Ai đang học?</h2>
        {!list ? (
          // Only while the menu is open: a closed popover holds no "loading" placeholder.
          open && <Skeleton rows={2} />
        ) : (
          <ul className="lx-people-list">
            {list.profiles.map((p) => (
              <li key={p.id}>
                <button type="button" onClick={() => (p.active ? pop.current?.hidePopover() : void activate(p.id))} disabled={!!switching} aria-current={p.active ? "true" : undefined}>
                  <Avatar profile={p} size={30} />
                  <span className="lx-learner-text">
                    <strong>{p.name}</strong>
                    <small>
                      Cấp {p.level.level} · {p.xp} XP{p.streak > 0 ? ` · ${p.streak} ngày liền` : ""}
                    </small>
                  </span>
                  {p.active ? <Check size={18} aria-label="đang học" /> : switching === p.id ? <span className="lx-muted">đang đổi…</span> : null}
                </button>
              </li>
            ))}
          </ul>
        )}
        <button
          type="button"
          className="btn btn-quiet btn-sm lx-pop-foot"
          onClick={() => {
            pop.current?.hidePopover();
            onManage();
          }}
        >
          <UsersRound size={16} aria-hidden />
          Thêm, sửa người học và mục tiêu
        </button>
        {!overview && (
          <p className="lx-pop-lede">
            <CircleAlert size={14} aria-hidden /> Chưa đọc được hồ sơ.
          </p>
        )}
      </div>
    </>
  );
}
