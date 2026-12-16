import { Suspense, memo, useCallback, useEffect, useRef, useState } from "react";
import {
  BookOpenText,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Hand,
  HeartPulse,
  Languages,
  Menu,
  Settings,
  ShieldCheck,
  TriangleAlert,
  X,
} from "lucide-react";
import type { Snapshot, Turn } from "./api";
import { useLive } from "./live";
import { BrandMark, Elapsed, ScreenBoundary, ScreenLoading, Toaster, lazyScreen, onIdle } from "./ui";
import { TRANSLATE_MODES, TranslateScreen, preloadTranslateParts, type TranslateMode } from "./screens/Translate";
import { EmergencyAlert } from "./clinical/Emergency";
import { syncAlertSound, type SummaryRequest } from "./clinical/bus";
import { MascotLedges } from "./mascot/MascotLedges";

// Supporting screens are fetched on demand (each is its own chunk) and preloaded when the
// browser is idle, so the translation screen starts with less code and navigation stays instant.
const HealthScreen = lazyScreen(() => import("./screens/Health").then((m) => m.HealthScreen));
const LearnScreen = lazyScreen(() => import("./screens/Learn").then((m) => m.LearnScreen));
const SignScreen = lazyScreen(() => import("./screens/Sign").then((m) => m.SignScreen));
const SettingsScreen = lazyScreen(() => import("./screens/Settings").then((m) => m.SettingsScreen));
const SummarySheet = lazyScreen(() => import("./clinical/Summary").then((m) => m.SummarySheet));
const LiveStage = lazyScreen(() => import("./screens/LiveStage").then((m) => m.LiveStage));
const MascotGallery = lazyScreen(() => import("./mascot/Gallery").then((m) => m.MascotGallery));

// ?view=stage: this window is only the full-screen subtitles (a second, big display).
// ?mascot=gallery: Vivi's whole pose set (booth sheet, design review).
const QUERY = new URLSearchParams(window.location.search);
const STANDALONE_STAGE = QUERY.get("view") === "stage";
const GALLERY = QUERY.get("mascot") === "gallery";

type MobileNavVariant = "1" | "2" | "3";
const NAV_STORAGE_KEY = "mv.navMode";

function readMobileNav(): MobileNavVariant {
  const q = QUERY.get("nav");
  if (q === "1" || q === "2" || q === "3") return q;
  try {
    const saved = localStorage.getItem(NAV_STORAGE_KEY);
    if (saved === "1" || saved === "2" || saved === "3") return saved;
  } catch {
    /* ignore */
  }
  return "3";
}

type Route = "dich" | "ki-hieu" | "suc-khoe" | "hoc" | "cai-dat";
/** Screens without Vivi's status bar get the floating Vivi, with a hello for the screen. */
const DOCK_GREET: Record<string, string> = {
  "suc-khoe": "Cùng theo dõi sức khỏe nhé!",
  hoc: "Học vài câu mới nào!",
  "cai-dat": "Cài đặt ở đây nè!",
  longform: "Đoạn dài: mình dịch từng câu!",
  "ki-hieu": "Kí đi, mình xem tay bạn nè!",
};
const ROUTES: Route[] = ["dich", "ki-hieu", "suc-khoe", "hoc", "cai-dat"];
const ROUTE_NAME: Record<Route, string> = {
  dich: "Phiên dịch",
  "ki-hieu": "Giao tiếp với người Điếc",
  "suc-khoe": "Sức khỏe · Trạm Xa",
  hoc: "Học câu cơ bản",
  "cai-dat": "Cài đặt",
};

const NAV_ITEMS: {
  id: Route;
  label: string;
  shortLabel: string;
  sub: string;
  Icon: typeof Languages;
  preload?: () => Promise<unknown>;
}[] = [
  { id: "dich", label: "Phiên dịch", shortLabel: "Dịch", sub: "Từng câu · Hội thoại", Icon: Languages },
  {
    id: "ki-hieu",
    label: "Người Điếc",
    shortLabel: "Kí hiệu",
    sub: "Kí hiệu VSL · ASL",
    Icon: Hand,
    preload: SignScreen.preload,
  },
  {
    id: "suc-khoe",
    label: "Sức khỏe · Trạm Xa",
    shortLabel: "Sức khỏe",
    sub: "Huyết áp, nhịp mạch",
    Icon: HeartPulse,
    preload: HealthScreen.preload,
  },
  {
    id: "hoc",
    label: "Học câu cơ bản",
    shortLabel: "Học",
    sub: "Anh · Trung · Hàn",
    Icon: BookOpenText,
    preload: LearnScreen.preload,
  },
  {
    id: "cai-dat",
    label: "Cài đặt",
    shortLabel: "Cài đặt",
    sub: "Ngôn ngữ, giọng, model",
    Icon: Settings,
    preload: SettingsScreen.preload,
  },
];

function routeFromHash(): Route {
  const h = window.location.hash.replace(/^#\/?/, "");
  if (h === "he-thong") return "cai-dat"; // old link: Hệ thống is now part of Cài đặt
  return ROUTES.includes(h as Route) ? (h as Route) : "dich";
}

/** One line for the rail: are the models that serve the active pair usable? */
function modelLine(models: Record<string, string>, tier: string, fake: boolean): { cls: string; text: string } {
  const states = [models.asr, models[tier], models.tts];
  if (states.includes("ERROR")) return { cls: "dot dot-bad", text: "Lỗi model · xem Cài đặt" };
  if (states.includes("LOADING")) return { cls: "dot dot-busy", text: "Đang nạp model…" };
  if (models[tier] === "READY") return { cls: "dot dot-ok", text: fake ? "Model giả lập" : "Model sẵn sàng" };
  return { cls: "dot", text: "Model nạp khi dùng" };
}

export function App() {
  if (GALLERY) {
    return (
      <Suspense fallback={<ScreenLoading />}>
        <MascotGallery />
      </Suspense>
    );
  }
  if (STANDALONE_STAGE) return <StandaloneStage />;
  return <MainApp />;
}

function StandaloneStage() {
  const live = useLive();
  return (
    <Suspense fallback={<ScreenLoading />}>
      <LiveStage snap={live.snap} history={live.history} connected={live.connected} standalone />
    </Suspense>
  );
}

function MainApp() {
  const live = useLive();
  const [route, setRoute] = useState<Route>(routeFromHash);
  const [railHidden, setRailHidden] = useState(false);
  const [mobileNav, setMobileNav] = useState<MobileNavVariant>(readMobileNav);
  const [mode, setMode] = useState<TranslateMode>(() => {
    const q = new URLSearchParams(window.location.search).get("mode");
    if (TRANSLATE_MODES.includes(q as TranslateMode)) return q as TranslateMode;
    try {
      const saved = localStorage.getItem("mv.mode") as TranslateMode;
      return TRANSLATE_MODES.includes(saved) ? saved : "single";
    } catch {
      return "single";
    }
  });

  useEffect(() => {
    const on = () => setRoute(routeFromHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  // Sync mobile nav variant if changed in another tab (e.g. nav-concepts.html) when not pinned by ?nav=
  useEffect(() => {
    if (QUERY.get("nav")) return;
    const onStorage = (e: StorageEvent) => {
      if (e.key === NAV_STORAGE_KEY && (e.newValue === "1" || e.newValue === "2" || e.newValue === "3")) {
        setMobileNav(e.newValue);
      }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem("mv.mode", mode);
    } catch {
      /* private window: keep in memory */
    }
  }, [mode]);

  // Fetch the other screens' code once the first screen is up (after the first snapshot, so
  // these downloads never compete with it).
  const ready = !!live.snap;
  useEffect(() => {
    if (!ready) return;
    onIdle(() => {
      void preloadTranslateParts();
      void SettingsScreen.preload();
      void HealthScreen.preload();
      void LearnScreen.preload();
      void SummarySheet.preload();
      void LiveStage.preload();
    });
  }, [ready]);

  // A running conversation always brings its mode back.
  const contActive = !!live.snap?.continuous.active;
  useEffect(() => {
    if (contActive) setMode("conversation");
  }, [contActive]);

  const go = useCallback((r: Route) => {
    window.location.hash = `/${r}`;
    setRoute(r);
  }, []);
  const showTranslate = useCallback(() => go("dich"), [go]);
  const workspace = useRef<HTMLElement>(null);
  const dockGreet = DOCK_GREET[route === "dich" ? (mode === "longform" ? "longform" : "") : route] ?? "";

  const snap = live.snap;
  syncAlertSound(snap?.alert_sound);
  // Tablet build: hide what only the laptop back end serves (styles/base.css: [data-laptop-only]).
  const platform = snap?.platform ?? "";
  useEffect(() => {
    document.documentElement.dataset.platform = platform;
  }, [platform]);
  const line = modelLine(snap?.models ?? {}, snap?.effective_tier ?? "vinai_ct2", !!snap?.fake);

  return (
    <div className={`shell${railHidden ? " rail-hidden" : ""}`} data-mnav={mobileNav}>
      <MobileNav
        variant={mobileNav}
        route={route}
        go={go}
        fake={!!snap?.fake}
        contActive={contActive}
        startedAt={contActive ? (snap?.continuous.started_at ?? null) : null}
        connected={live.connected}
        lineCls={snap ? line.cls : ""}
        lineText={snap ? line.text : ""}
      />

      <div className="rail-host">
        <button
          type="button"
          className="rail-toggle"
          aria-expanded={!railHidden}
          aria-label={railHidden ? "Hiện thanh công cụ" : "Ẩn thanh công cụ"}
          title={railHidden ? "Hiện thanh công cụ" : "Ẩn thanh công cụ"}
          onClick={() => setRailHidden((v) => !v)}
        >
          <ChevronLeft className="rail-arrow-side" size={16} aria-hidden />
          <ChevronDown className="rail-arrow-bottom" size={16} aria-hidden />
        </button>
        <Rail
          route={route}
          go={go}
          fake={!!snap?.fake}
          micReplay={snap?.mic_replay ?? null}
          startedAt={contActive ? (snap?.continuous.started_at ?? null) : null}
          contActive={contActive}
          connected={live.connected}
          lineCls={snap ? line.cls : ""}
          lineText={snap ? line.text : ""}
        />
      </div>

      <main className="workspace" ref={workspace}>
        <EmergencyAlert history={live.history} onShow={showTranslate} />
        {!snap ? (
          <div className="page">
            <div className="empty">
              <strong>Đang mở MediVoice Edge…</strong>
              Máy chủ cục bộ đang khởi động.
            </div>
          </div>
        ) : (
          <ScreenBoundary key={route} name={ROUTE_NAME[route]}>
            <Suspense fallback={<ScreenLoading />}>
              {route === "dich" ? (
                <TranslateScreen snap={snap} history={live.history} mode={mode} setMode={setMode} />
              ) : route === "suc-khoe" ? (
                <HealthScreen snap={snap} />
              ) : route === "hoc" ? (
                <LearnScreen snap={snap} />
              ) : route === "ki-hieu" ? (
                <SignScreen snap={snap} history={live.history} />
              ) : (
                <SettingsScreen snap={snap} />
              )}
            </Suspense>
          </ScreenBoundary>
        )}
      </main>
      {/* Vivi lives on the blocks of every screen (mascot/MascotLedges.tsx). */}
      {snap && <MascotLedges snap={snap} history={live.history} connected={live.connected} scope={workspace} greet={dockGreet} />}
      <SummaryHost history={live.history} />
      <StageHost snap={snap} history={live.history} connected={live.connected} />
      <Toaster />
    </div>
  );
}

/** 3 collapsible mobile navigation concepts (active on phone portrait & landscape):
 *  - variant "1": Top-left Logo button -> elevated dropdown Popover menu
 *  - variant "2": Floating Logo trigger -> smooth Slide-over Drawer
 *  - variant "3": Collapsible Floating Logo Capsule -> expands into multi-button pill dock */
const MobileNav = memo(function MobileNav({
  variant,
  route,
  go,
  fake,
  contActive,
  startedAt,
  connected,
  lineCls,
  lineText,
}: {
  variant: MobileNavVariant;
  route: Route;
  go: (r: Route) => void;
  fake: boolean;
  contActive: boolean;
  startedAt: number | null;
  connected: boolean;
  lineCls: string;
  lineText: string;
}) {
  const [open, setOpen] = useState(false);

  const pick = (r: Route) => {
    go(r);
    setOpen(false);
  };

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  const active = NAV_ITEMS.find((x) => x.id === route) ?? NAV_ITEMS[0];
  const ActiveIcon = active.Icon;

  if (variant === "1") {
    return (
      <div className="mnav mnav-v1">
        <header className="mnav1-bar">
          <button
            type="button"
            className={`mnav1-trigger${open ? " is-open" : ""}`}
            aria-expanded={open}
            aria-haspopup="menu"
            aria-label="Mở menu điều hướng"
            onClick={() => setOpen((v) => !v)}
          >
            <BrandMark />
            <span className="mnav1-brand-name">MediVoice</span>
            <ChevronDown size={15} className="mnav1-chev" aria-hidden />
          </button>

          <div className="mnav1-meta">
            {contActive ? (
              <span className="mnav-live-pill">
                <i className="rec-dot" aria-hidden />
                <Elapsed since={startedAt} />
              </span>
            ) : (
              <span className="mnav1-route-pill">
                <ActiveIcon size={14} aria-hidden />
                <span>{active.shortLabel}</span>
              </span>
            )}
          </div>
        </header>

        {open && (
          <>
            <div className="mnav-scrim" onClick={() => setOpen(false)} aria-hidden />
            <nav className="mnav1-pop" aria-label="Điều hướng">
              <div className="mnav-pop-list">
                {NAV_ITEMS.map(({ id, label, Icon, preload }) => (
                  <button
                    key={id}
                    type="button"
                    className="mnav-row"
                    aria-current={route === id ? "page" : undefined}
                    onClick={() => pick(id)}
                    onPointerEnter={preload}
                  >
                    <Icon size={19} aria-hidden />
                    <span className="mnav-row-label">{label}</span>
                    {id === "dich" && contActive && <i className="rec-dot" aria-hidden />}
                  </button>
                ))}
              </div>
              <div className="mnav-pop-foot">
                <span className="mnav-status-ok">
                  <ShieldCheck size={14} aria-hidden />
                  {connected ? "Ngoại tuyến" : "Đang kết nối…"}
                </span>
                {lineText && (
                  <span className="mnav-status-model">
                    <span className={lineCls} aria-hidden />
                    {lineText}
                  </span>
                )}
              </div>
            </nav>
          </>
        )}
      </div>
    );
  }

  if (variant === "2") {
    return (
      <div className="mnav mnav-v2">
        {!open && (
          <button
            type="button"
            className="mnav2-fab"
            aria-expanded={false}
            aria-label="Mở menu điều hướng"
            onClick={() => setOpen(true)}
          >
            <BrandMark />
            <Menu size={18} className="mnav2-menu-ic" aria-hidden />
            {contActive && <i className="rec-dot mnav-dot-badge" aria-hidden />}
          </button>
        )}

        {open && (
          <>
            <div className="mnav-scrim is-dark" onClick={() => setOpen(false)} aria-hidden />
            <aside className="mnav2-drawer" aria-label="Điều hướng">
              <div className="mnav2-head">
                <div className="mnav2-brand">
                  <BrandMark />
                  <div>
                    <div className="mnav2-brand-name">MediVoice Edge</div>
                    <div className="mnav2-brand-sub">Phiên dịch y tế</div>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm mnav2-close"
                  aria-label="Đóng menu"
                  onClick={() => setOpen(false)}
                >
                  <X size={18} aria-hidden />
                </button>
              </div>

              <nav className="mnav2-list">
                {NAV_ITEMS.map(({ id, label, sub, Icon, preload }) => (
                  <button
                    key={id}
                    type="button"
                    className="mnav2-item"
                    aria-current={route === id ? "page" : undefined}
                    onClick={() => pick(id)}
                    onPointerEnter={preload}
                  >
                    <Icon size={20} aria-hidden />
                    <span className="mnav2-item-text">
                      <strong>{label}</strong>
                      <small>{sub}</small>
                    </span>
                    {id === "dich" && contActive && <i className="rec-dot" aria-hidden />}
                  </button>
                ))}
              </nav>

              <div className="mnav2-foot">
                <span className="mnav-status-ok">
                  <ShieldCheck size={15} aria-hidden />
                  {connected ? "Ngoại tuyến hoàn toàn" : "Đang kết nối…"}
                </span>
                {lineText && (
                  <span className="mnav-status-model">
                    <span className={lineCls} aria-hidden />
                    {lineText}
                  </span>
                )}
              </div>
            </aside>
          </>
        )}
      </div>
    );
  }

  // variant === "3": Expandable Floating Logo Capsule (unified across Phone, Tablet, and PC/Laptop)
  return (
    <div className="mnav mnav-v3">
      {open && <div className="mnav-scrim" onClick={() => setOpen(false)} aria-hidden />}
      <nav className={`mnav3-dock${open ? " is-open" : ""}`} aria-label="Điều hướng">
        {!open ? (
          <button
            type="button"
            className="mnav3-pill"
            aria-expanded={false}
            aria-label="Mở thanh điều hướng"
            onClick={() => setOpen(true)}
          >
            <BrandMark />
            {contActive && <i className="rec-dot" aria-hidden />}
            <ChevronRight size={15} className="mnav3-chev" aria-hidden />
          </button>
        ) : (
          <div className="mnav3-expanded">
            <div className="mnav3-items">
              {NAV_ITEMS.map(({ id, shortLabel, label, Icon, preload }) => (
                <button
                  key={id}
                  type="button"
                  className="mnav3-btn"
                  aria-current={route === id ? "page" : undefined}
                  aria-label={label}
                  onClick={() => pick(id)}
                  onPointerEnter={preload}
                >
                  <Icon size={18} aria-hidden />
                  <span>{shortLabel}</span>
                </button>
              ))}
            </div>
            <div className="mnav3-status" aria-label="Trạng thái">
              <span className="mnav3-sep" aria-hidden />
              <span className="mnav-status-ok" title={connected ? "Ngoại tuyến hoàn toàn" : "Đang kết nối…"}>
                <ShieldCheck size={15} aria-hidden />
                <span>{connected ? "Ngoại tuyến" : "Đang kết nối…"}</span>
              </span>
              {fake && <span className="mnav3-fake-chip">Giả lập</span>}
            </div>
            <button
              type="button"
              className="mnav3-close"
              aria-label="Thu gọn menu"
              onClick={() => setOpen(false)}
            >
              <X size={16} aria-hidden />
            </button>
          </div>
        )}
      </nav>
    </div>
  );
});

/** The rail only changes with navigation, connection and model readiness, not with every
 *  state snapshot. */
const Rail = memo(function Rail({
  route,
  go,
  fake,
  micReplay,
  startedAt,
  contActive,
  connected,
  lineCls,
  lineText,
}: {
  route: Route;
  go: (r: Route) => void;
  fake: boolean;
  micReplay: string | null;
  startedAt: number | null;
  contActive: boolean;
  connected: boolean;
  lineCls: string;
  lineText: string;
}) {
  return (
    <aside className="rail" aria-label="Điều hướng">
      <div className="brand">
        <BrandMark />
        <div className="brand-text">
          <div className="brand-name">MediVoice Edge</div>
          <div className="brand-sub">Phiên dịch y tế</div>
        </div>
      </div>

      {fake && (
        <div className="fake-flag" role="note">
          <TriangleAlert size={16} aria-hidden style={{ flex: "none", marginTop: 1 }} />
          <span>
            <strong>CHẾ ĐỘ GIẢ LẬP</strong>
            Dữ liệu mẫu, không chạy model.
          </span>
        </div>
      )}
      {micReplay && (
        <div className="fake-flag" role="note">
          <TriangleAlert size={16} aria-hidden style={{ flex: "none", marginTop: 1 }} />
          <span>
            <strong>MICRO GIẢ LẬP</strong>
            Phát lại WAV trong “{micReplay}”.
          </span>
        </div>
      )}

      <nav className="nav">
        <button
          className="nav-main"
          aria-current={route === "dich" ? "page" : undefined}
          aria-label="Phiên dịch"
          title="Phiên dịch"
          onClick={() => go("dich")}
        >
          <span className="nav-main-top">
            <Languages size={24} aria-hidden />
            <span>Phiên dịch</span>
          </span>
          {contActive && (
            <span className="nav-live">
              <i className="rec-dot" aria-hidden />
              <span>
                Đang nghe · <Elapsed since={startedAt} />
              </span>
            </span>
          )}
        </button>
        <div className="nav-sep" role="separator" />
        <button
          className="nav-item"
          aria-current={route === "ki-hieu" ? "page" : undefined}
          aria-label="Người Điếc"
          title="Người Điếc"
          onClick={() => go("ki-hieu")}
          onPointerEnter={SignScreen.preload}
          onFocus={SignScreen.preload}
        >
          <Hand size={20} aria-hidden />
          <span className="nav-text">
            Người Điếc
            <small>Kí hiệu VSL · ASL</small>
          </span>
        </button>
        <button
          className="nav-item"
          aria-current={route === "suc-khoe" ? "page" : undefined}
          aria-label="Sức khỏe · Trạm Xa"
          title="Sức khỏe · Trạm Xa"
          onClick={() => go("suc-khoe")}
          onPointerEnter={HealthScreen.preload}
          onFocus={HealthScreen.preload}
        >
          <HeartPulse size={20} aria-hidden />
          <span className="nav-text">
            Sức khỏe · Trạm Xa
            <small>Huyết áp, nhịp mạch</small>
          </span>
        </button>
        <button
          className="nav-item"
          aria-current={route === "hoc" ? "page" : undefined}
          aria-label="Học câu cơ bản"
          title="Học câu cơ bản"
          onClick={() => go("hoc")}
          onPointerEnter={LearnScreen.preload}
          onFocus={LearnScreen.preload}
        >
          <BookOpenText size={20} aria-hidden />
          <span className="nav-text">
            Học câu cơ bản
            <small>Anh · Trung · Hàn</small>
          </span>
        </button>
        <button
          className="nav-item"
          aria-current={route === "cai-dat" ? "page" : undefined}
          aria-label="Cài đặt"
          title="Cài đặt"
          onClick={() => go("cai-dat")}
          onPointerEnter={SettingsScreen.preload}
          onFocus={SettingsScreen.preload}
        >
          <Settings size={20} aria-hidden />
          <span className="nav-text">
            Cài đặt
            <small>Ngôn ngữ, giọng, model</small>
          </span>
        </button>
      </nav>

      <div className="rail-foot">
        <div className="offline-line">
          <ShieldCheck size={17} aria-hidden />
          <span>{connected ? "Ngoại tuyến hoàn toàn" : "Đang kết nối…"}</span>
        </div>
        {lineText && (
          <div className="model-line" role="status">
            <span className={lineCls} aria-hidden />
            <span>{lineText}</span>
          </div>
        )}
      </div>
    </aside>
  );
});

/** Mounts the full-screen subtitles when asked (openStage). */
function StageHost({ snap, history, connected }: { snap: Snapshot | null; history: Turn[]; connected: boolean }) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const on = () => setOpen(true);
    window.addEventListener("mv-stage", on);
    return () => window.removeEventListener("mv-stage", on);
  }, []);
  const close = useCallback(() => setOpen(false), []);
  if (!open) return null;
  return (
    <ScreenBoundary name="Phụ đề trực tiếp" quiet resetKey={open}>
      <Suspense fallback={null}>
        <LiveStage snap={snap} history={history} connected={connected} onClose={close} />
      </Suspense>
    </ScreenBoundary>
  );
}

/** Listens for "open the visit summary" (Hội thoại → Dừng, the Tóm tắt buttons, ?summary=session
 *  for screenshots) and mounts the sheet, whose code is fetched on first use or on idle. */
const SummaryHost = memo(function SummaryHost({ history }: { history: Turn[] }) {
  const [request, setRequest] = useState<SummaryRequest | null>(null);
  useEffect(() => {
    const on = (ev: Event) => setRequest({ ...(ev as CustomEvent<SummaryRequest>).detail });
    window.addEventListener("mv-summary", on);
    let timer = 0;
    if (new URLSearchParams(window.location.search).get("summary") === "session") {
      // ?summary=session opens the sheet on load (screenshots, web/tools/capture_clinical.py).
      timer = window.setTimeout(() => setRequest({ after: 0, origin: "session" }), 50);
    }
    return () => {
      window.removeEventListener("mv-summary", on);
      window.clearTimeout(timer);
    };
  }, []);
  if (!request) return null;
  return (
    <ScreenBoundary name="Phiếu tóm tắt" quiet resetKey={request}>
      <Suspense fallback={null}>
        <SummarySheet history={history} request={request} />
      </Suspense>
    </ScreenBoundary>
  );
});
