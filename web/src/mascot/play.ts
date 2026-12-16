// Touch play: what Vivi does when someone taps or drags her. The app's state always wins: while
// she shows what the app is doing (listening, translating, speaking, a result, an alert), a tap
// only gets a short reminder of that, never a joke pose that would hide it.
import { useCallback, useEffect, useRef, useState } from "react";
import type { MascotState } from "./director";
import { POSE, type PoseId } from "./poses";

/** Poses that report the app's work: a tap answers with this line instead of playing. */
const BUSY_SAY: Partial<Record<PoseId, string>> = {
  listen: "Mình đang nghe nè!",
  nod: "Mình đang nghe nè!",
  miccheck: "Nói to hơn chút nhé",
  transcribe: "Đang chép lời…",
  think: "Chờ mình xíu nha",
  translate: "Đang dịch, chờ xíu!",
  speak: "Đang đọc bản dịch",
  loading: "Đang nạp model…",
  run: "",
};
/** Result poses (a finished turn, a warning, an error): short, left alone. */
const RESULT: ReadonlySet<PoseId> = new Set<PoseId>(["done", "celebrate", "heart", "confused", "error", "blocked", "cheer", "bow", "wake"]);

const TAPS: readonly [PoseId, string][] = [
  ["giggle", "Hihi, nhột quá!"],
  ["spin", "Xoay một vòng nè!"],
  ["boing", "Boing boing!"],
  ["wave", "Chào bạn!"],
  ["heart", "Thương bạn ghê!"],
  ["shy", "Ngại quá à…"],
  ["dance", "Nhảy cùng mình nha!"],
];
const LANDS = ["Hạ cánh!", "Chỗ này xinh nè!", "Ở đây nha!"];
export const HELD_SAY = "Ối, bay nè!";

interface Shot {
  pose: PoseId | null; // null = keep the app's pose, only say something
  say: string;
  until: number;
}

export interface MascotPlay {
  /** What to show: the director's state, or a touch reaction on top of it. */
  state: MascotState;
  /** An alert is on screen: no touch at all. */
  locked: boolean;
  tap: () => void;
  grab: () => void;
  drop: () => void;
  play: (pose: PoseId, say: string, ms?: number) => void;
}

export function useMascotPlay(base: MascotState): MascotPlay {
  const [shot, setShot] = useState<Shot | null>(null);
  const taps = useRef<number[]>([]);
  const nextTap = useRef(0);
  const nextLand = useRef(0);

  useEffect(() => {
    if (!shot) return;
    const t = window.setTimeout(() => setShot(null), Math.max(0, shot.until - Date.now()));
    return () => window.clearTimeout(t);
  }, [shot]);

  const locked = base.pose === "alert";
  const busy = base.pose in BUSY_SAY;
  const result = RESULT.has(base.pose);

  const play = useCallback((pose: PoseId, say: string, ms?: number) => {
    setShot({ pose, say, until: Date.now() + (ms ?? POSE[pose].ms ?? 1500) });
  }, []);

  const tap = useCallback(() => {
    if (locked || result) return;
    const now = Date.now();
    if (busy) {
      const say = BUSY_SAY[base.pose];
      if (say) setShot({ pose: null, say, until: now + 1600 });
      return;
    }
    taps.current = taps.current.filter((t) => now - t < 4000).concat(now);
    if (taps.current.length >= 6) {
      taps.current = [];
      play("dizzy", "Chóng mặt quá…");
      return;
    }
    const [pose, say] = TAPS[nextTap.current++ % TAPS.length];
    play(pose, say);
  }, [locked, result, busy, base.pose, play]);

  const grab = useCallback(() => setShot(null), []);
  const drop = useCallback(() => {
    if (locked || busy || result) return;
    play("land", LANDS[nextLand.current++ % LANDS.length], 1400);
  }, [locked, busy, result, play]);

  let state = base;
  if (shot && !locked) {
    if (shot.pose === null) state = { ...base, say: shot.say };
    else if (!busy && !result) state = { ...base, pose: shot.pose, say: shot.say };
  }
  return { state, locked, tap, grab, drop, play };
}
