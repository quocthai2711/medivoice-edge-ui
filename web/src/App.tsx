import { Suspense, memo, useCallback, useEffect, useRef, useState } from "react";
import { BookOpenText, Hand, HeartPulse, Languages, Settings, ShieldCheck, TriangleAlert } from "lucide-react";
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
    <div className="shell">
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
          <div className="brand-sub">Phiên dịch y tế, chạy trên máy</div>
        </div>
      </div>

      {fake && (
        <div className="fake-flag" role="note">
          <TriangleAlert size={16} aria-hidden style={{ flex: "none", marginTop: 1 }} />
          <span>
            <strong>CHẾ ĐỘ GIẢ LẬP</strong>
            Câu nói, bản dịch và số đo là dữ liệu mẫu; không chạy model.
          </span>
        </div>
      )}
      {micReplay && (
        <div className="fake-flag" role="note">
          <TriangleAlert size={16} aria-hidden style={{ flex: "none", marginTop: 1 }} />
          <span>
            <strong>MICRO GIẢ LẬP</strong>
            Micro phát lại file WAV trong “{micReplay}”; model và thời gian là thật.
          </span>
        </div>
      )}

      <nav className="nav">
        <button className="nav-main" aria-current={route === "dich" ? "page" : undefined} onClick={() => go("dich")}>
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
          onClick={() => go("ki-hieu")}
          onPointerEnter={SignScreen.preload}
          onFocus={SignScreen.preload}
        >
          <Hand size={20} aria-hidden />
          <span className="nav-text">
            Người Điếc
            <small>Kí hiệu VSL · ASL · chữ to</small>
          </span>
        </button>
        <button
          className="nav-item"
          aria-current={route === "suc-khoe" ? "page" : undefined}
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
          <span>{connected ? "Ngoại tuyến hoàn toàn" : "Đang kết nối máy chủ cục bộ…"}</span>
        </div>
        {lineText && (
          <div className="model-line" role="status">
            <span className={lineCls} aria-hidden />
            <span>{lineText}</span>
          </div>
        )}
        <p className="disclaimer">Bản nghiên cứu. Không thay thế phiên dịch viên hay đánh giá lâm sàng.</p>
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
