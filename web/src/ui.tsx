import {
  Component,
  lazy,
  memo,
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ComponentType,
  type ErrorInfo,
  type ReactNode,
  type RefObject,
} from "react";
import { AlertTriangle, Ban, CheckCircle2, CircleAlert } from "lucide-react";
import { clock, type Kind } from "./api";
import { useSnap } from "./live";

// ------------------------------------------------------------------ toast
type Listener = (msg: string) => void;
const listeners = new Set<Listener>();
export function toast(msg: string): void {
  listeners.forEach((l) => l(msg));
}
export const Toaster = memo(function Toaster() {
  const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => {
    let timer = 0;
    const l: Listener = (m) => {
      setMsg(m);
      window.clearTimeout(timer);
      timer = window.setTimeout(() => setMsg(null), 4200);
    };
    listeners.add(l);
    return () => {
      listeners.delete(l);
      window.clearTimeout(timer);
    };
  }, []);
  if (!msg) return null;
  return (
    <div className="toast" role="status">
      <CircleAlert size={18} aria-hidden />
      {msg}
    </div>
  );
});

/** Run an API call; show its error message as a toast. */
export async function act<T>(fn: () => Promise<T>): Promise<T | undefined> {
  try {
    return await fn();
  } catch (e) {
    toast(e instanceof Error ? e.message : String(e));
    return undefined;
  }
}

// ------------------------------------------------------------------ performance primitives
// One shared timer for every running clock on screen (it only runs while a clock is mounted).
let tickNow = Date.now();
let tickTimer = 0;
const tickSubs = new Set<() => void>();
function subscribeTick(fn: () => void): () => void {
  tickSubs.add(fn);
  if (tickSubs.size === 1) {
    tickNow = Date.now();
    tickTimer = window.setInterval(() => {
      tickNow = Date.now();
      tickSubs.forEach((f) => f());
    }, 250);
  }
  return () => {
    tickSubs.delete(fn);
    if (tickSubs.size === 0) window.clearInterval(tickTimer);
  };
}

/** Elapsed mm:ss since `since` (epoch seconds), as plain text. It re-renders only itself, and
 *  only when the shown text changes (once a second; all clocks on screen change in the same
 *  commit), so a running clock never re-renders the screen around it. */
export function Elapsed({ since }: { since: number | null | undefined }) {
  const text = useSyncExternalStore(subscribeTick, () => clock(since ? tickNow / 1000 - since : 0));
  return <>{text}</>;
}

/** Put a scrolling feed at its newest item. A short hop keeps the stylesheet's smooth scroll;
 *  a long jump (opening a long session) is instant instead of flying past every card. */
export function scrollToEnd(el: HTMLElement): void {
  const gap = el.scrollHeight - el.scrollTop - el.clientHeight;
  if (gap <= 0) return;
  if (gap > 2 * el.clientHeight) el.scrollTo({ top: el.scrollHeight, behavior: "instant" });
  else el.scrollTop = el.scrollHeight;
}

/** "Follow the newest item" for a scrolling feed (Hội thoại, Đoạn dài). `pinned` turns false
 *  when the reader scrolls up, and true again within `slack` px of the end; `follow()` jumps
 *  to the end and pins. Scrolling down (the feed's own scroll to a new item) never unpins, so
 *  the "newest" button does not flash while a tall card arrives. The caller keeps a pinned
 *  feed at its end with scrollToEnd() in a layout effect. */
export function useFollowFeed(feed: RefObject<HTMLElement | null>, slack = 140): { pinned: boolean; follow: () => void } {
  const [pinned, setPinned] = useState(true);
  const state = useRef(true);
  useEffect(() => {
    const el = feed.current;
    if (!el) return;
    let lastTop = el.scrollTop;
    const set = (v: boolean) => {
      if (state.current !== v) {
        state.current = v;
        setPinned(v);
      }
    };
    const on = () => {
      const top = el.scrollTop;
      if (el.scrollHeight - top - el.clientHeight < slack) set(true);
      else if (top < lastTop - 1) set(false);
      lastTop = top;
    };
    el.addEventListener("scroll", on, { passive: true });
    return () => el.removeEventListener("scroll", on);
  }, [feed, slack]);
  const follow = useCallback(() => {
    const el = feed.current;
    if (el) scrollToEnd(el);
    state.current = true;
    setPinned(true);
  }, [feed]);
  return { pinned, follow };
}

/** Run `fn` when the browser is idle (after first paint), e.g. to preload the other screens. */
export function onIdle(fn: () => void, timeout = 2500): void {
  const ric = (window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number })
    .requestIdleCallback;
  if (ric) ric(fn, { timeout });
  else window.setTimeout(fn, 400);
}

/** A code-split screen. `Screen.preload()` fetches its chunk ahead of time (on idle, or on
 *  hover/focus of its nav button); once fetched the screen renders synchronously, so opening
 *  it is instant. Before that it suspends: wrap it in <Suspense>. */
export function lazyScreen<P extends object>(
  load: () => Promise<ComponentType<P>>,
): ComponentType<P> & { preload: () => Promise<void> } {
  let Loaded: ComponentType<P> | null = null;
  let pending: Promise<void> | null = null;
  const preload = () => {
    pending ??= load().then(
      (C) => {
        Loaded = C;
      },
      (err) => {
        pending = null; // let a later attempt retry the download
        throw err;
      },
    );
    return pending;
  };
  const Suspending = lazy(() => preload().then(() => ({ default: Loaded as ComponentType<P> })));
  function Screen(props: P) {
    // Decided once per mount: switching component type later would remount the screen.
    const [Direct] = useState(() => Loaded);
    return Direct ? <Direct {...props} /> : <Suspending {...props} />;
  }
  return Object.assign(Screen, { preload: () => preload().catch(() => undefined) });
}

/** Honest placeholder while a screen's code is being fetched from the local server. */
export function ScreenLoading() {
  return (
    <div className="page">
      <div className="empty" role="status">
        <Dots label="đang mở" /> Đang mở màn hình…
      </div>
    </div>
  );
}

/** Error boundary for one screen: a screen that throws shows this note instead of blanking
 *  the whole app; the rail and the other screens keep working. Give it `key={route}` so
 *  moving to another screen clears the error. `quiet`: for an overlay (no page of its own),
 *  render nothing and say so in a toast; a new `resetKey` then tries again. */
export class ScreenBoundary extends Component<
  { name: string; quiet?: boolean; resetKey?: unknown; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  componentDidUpdate(prev: { resetKey?: unknown }): void {
    if (this.state.failed && prev.resetKey !== this.props.resetKey) this.setState({ failed: false });
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[MediVoice] màn hình "${this.props.name}" lỗi:`, error, info.componentStack);
    if (this.props.quiet) toast(`${this.props.name} gặp lỗi. Tải lại giao diện rồi thử lại.`);
  }

  render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    if (this.props.quiet) return null;
    return (
      <div className="page">
        <div className="empty screen-error" role="alert">
          <strong>Màn hình {this.props.name} gặp lỗi</strong>
          Các màn hình khác vẫn dùng được. Tải lại giao diện không làm mất các lượt đã dịch trong phiên.
          <p>
            <button className="btn btn-quiet" onClick={() => window.location.reload()}>
              Tải lại giao diện
            </button>
          </p>
        </div>
      </div>
    );
  }
}

// ------------------------------------------------------------------ bits
export function Dots({ label }: { label?: string }) {
  return (
    <span className="dots" role="img" aria-label={label ?? "đang xử lý"}>
      <i />
      <i />
      <i />
    </span>
  );
}

export function BrandMark() {
  // Two speech turns facing each other around a clinic cross: the interpreter's counter.
  return (
    <svg className="brand-mark" viewBox="0 0 40 40" aria-hidden>
      <rect x="0" y="0" width="40" height="40" rx="11" fill="#1F5BD8" />
      <path d="M8 11.5a4 4 0 0 1 4-4h9a4 4 0 0 1 4 4v5a4 4 0 0 1-4 4h-5.5L11 24v-3.6a4 4 0 0 1-3-3.9z" fill="#fff" />
      <path
        d="M32 21.5a4 4 0 0 0-4-4h-1.5v.5a6 6 0 0 1-6 6H17v1a4 4 0 0 0 4 4h4.5l4 3.4v-3.7a4 4 0 0 0 2.5-3.7z"
        fill="#9DBBF5"
      />
      <path d="M15.6 10.4h1.8v2.7h2.7v1.8h-2.7v2.7h-1.8v-2.7h-2.7v-1.8h2.7z" fill="#DC3E43" />
    </svg>
  );
}

/** The tablet build (Android) has no safety gate yet: never claim a check that did not run. */
export function useNoSafetyGate(): boolean {
  return useSnap((s) => s?.platform === "android");
}

export function SafetyLine({ kind, reasons, autoPlay }: { kind: Kind; reasons: string[]; autoPlay?: boolean }) {
  const noGate = useNoSafetyGate();
  if (kind === "ok" && noGate) {
    return (
      <div className="safety safety-unchecked">
        <CircleAlert size={18} aria-hidden />
        <span>Bản máy tính bảng chưa kiểm tra số · liều: đối chiếu số với câu gốc.</span>
      </div>
    );
  }
  if (kind === "ok") {
    return (
      <div className="safety safety-ok">
        <CheckCircle2 size={18} aria-hidden />
        <span>Đạt kiểm tra số · liều · đơn vị · phủ định</span>
      </div>
    );
  }
  if (kind === "advisory") {
    return (
      <div className="safety safety-warn">
        <AlertTriangle size={18} aria-hidden />
        <span>
          <strong>Cần đối chiếu:</strong> {reasons.join("; ")}.{" "}
          {autoPlay ? "Bản dịch vẫn được hiện và phát." : "Bản dịch vẫn được hiện."}
        </span>
      </div>
    );
  }
  if (kind === "blocked") {
    return (
      <div className="safety safety-bad">
        <Ban size={18} aria-hidden />
        <span>{reasons.join("; ") || "Bị chặn bởi cổng an toàn"}. Bản dịch được giữ kín, không phát.</span>
      </div>
    );
  }
  return null;
}

export function Stamp({ children }: { children: ReactNode }) {
  return (
    <div className="stamp" role="status">
      {children}
    </div>
  );
}

export function StateDot({ state }: { state: string | undefined }) {
  const cls =
    state === "READY" ? "dot dot-ok" : state === "LOADING" ? "dot dot-busy" : state === "ERROR" ? "dot dot-bad" : "dot";
  return <span className={cls} aria-hidden />;
}

export function stateWord(state: string | undefined, fake = false): string {
  if (fake && state === "READY") return "Giả lập";
  switch (state) {
    case "READY":
      return "Sẵn sàng";
    case "LOADING":
      return "Đang nạp";
    case "ERROR":
      return "Lỗi";
    default:
      return "Nạp khi dùng";
  }
}

/** Open the full-screen subtitles (Toàn màn hình button, F4). Call from a click or key handler:
 *  browsers only grant full screen inside a user gesture. */
export function openStage(): void {
  void document.documentElement.requestFullscreen?.().catch(() => undefined);
  window.dispatchEvent(new CustomEvent("mv-stage"));
}
