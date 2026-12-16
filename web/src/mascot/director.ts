// Picks Vivi's pose, place on the bar and speech bubble from the app's real state. Nothing here
// invents progress: "done" follows a finished turn in the history, "speak" follows the speaker,
// "transcribe"/"translate" follow the pipeline stage or the conversation's live segments.
import { useEffect, useRef, useState } from "react";
import type { Snapshot, Turn } from "../api";
import { getMeter } from "../live";
import { POSE, type PoseId } from "./poses";

export interface MascotState {
  pose: PoseId;
  /** 0..1 along the bar: left = microphone side, right = loudspeaker side. */
  x: number;
  say: string;
  urgent: boolean;
}

/** Where each activity happens on the bar. Poses not listed stay where Vivi is. */
const PLACE: Partial<Record<PoseId, number>> = {
  listen: 0.1,
  nod: 0.1,
  miccheck: 0.1,
  transcribe: 0.36,
  think: 0.36,
  translate: 0.58,
  speak: 0.88,
  alert: 0.5,
  loading: 0.5,
};

/** True when the app's state (not an idle stroll) puts Vivi at a fixed place on the bar. */
export function placedByState(pose: PoseId): boolean {
  return PLACE[pose] !== undefined;
}

const IDLE_TO_SLEEP_MS = 90_000;
const THANKS = /(cảm ơn|cám ơn|thank|谢谢|謝謝|감사|고맙)/i;

interface OneShot {
  pose: PoseId;
  until: number;
  say: string;
}

function resultShot(t: Turn, count: number, now: number): OneShot {
  const hold = (p: PoseId) => now + (POSE[p].ms ?? 1600);
  if (t.emergency?.level === "alert") return { pose: "alert", until: now + 5000, say: `Cấp cứu · ${t.emergency.label}` };
  if (t.kind === "blocked") return { pose: "blocked", until: hold("blocked"), say: "Đã chặn · không phát" };
  if (t.kind === "error") return { pose: "error", until: hold("error"), say: "Chưa dịch được câu này" };
  if (t.kind === "advisory") return { pose: "confused", until: hold("confused"), say: "Nhớ đối chiếu số, liều" };
  if (THANKS.test(`${t.source_text} ${t.translated_text}`)) return { pose: "heart", until: hold("heart"), say: "Không có chi!" };
  if (count > 0 && count % 10 === 0) return { pose: "celebrate", until: hold("celebrate"), say: `${count} câu rồi!` };
  return { pose: "done", until: now + 1300, say: "Xong!" };
}

/** Pose of the live pipeline, or null when nothing is happening. */
function activity(snap: Snapshot): PoseId | null {
  const models = snap.models ?? {};
  if (Object.values(models).includes("LOADING")) return "loading";
  if (snap.speaking) return "speak";
  const st = snap.stage;
  if (st === "TRANSCRIBING_ASR") return "transcribe";
  if (st === "TRANSLATING_MT") return "translate";
  if (st === "RECORDING_MIC") {
    const m = getMeter();
    if (m.elapsed_s > 3 && m.level < 0.004) return "miccheck";
    return m.level > 0.02 ? "nod" : "listen";
  }
  if (snap.continuous?.active) {
    const phases = new Set(snap.continuous.segments.map((s) => s.phase));
    if (phases.has("translating")) return "translate";
    if (phases.has("transcribing")) return "transcribe";
    if (phases.has("queued")) return "think";
    if (phases.has("speaking")) return "nod";
    return "listen";
  }
  return null;
}

const IDLE_MOVES: [PoseId, number][] = [
  ["idle", 5],
  ["look", 4],
  ["walk", 5],
  ["wave", 1],
  ["dance", 1],
  ["shy", 1],
  ["bow", 0.6],
];

function pickIdle(): PoseId {
  const total = IDLE_MOVES.reduce((a, [, w]) => a + w, 0);
  let r = Math.random() * total;
  for (const [p, w] of IDLE_MOVES) {
    r -= w;
    if (r <= 0) return p;
  }
  return "idle";
}

export function useMascotDirector(snap: Snapshot | null, history: Turn[], connected: boolean): MascotState {
  const [, setTick] = useState(0);
  const st = useRef({
    shot: null as OneShot | null,
    lastSeenId: -1,
    primed: false,
    lastActive: Date.now(),
    asleep: false,
    idlePose: "peek" as PoseId,
    idleUntil: Date.now() + 2400,
    x: 0.5,
    contActive: false,
    snapSeen: false,
  });

  // Re-evaluate a few times a second (timers, meter level); cheap: a ref read and one setState.
  useEffect(() => {
    const id = window.setInterval(() => setTick((n) => (n + 1) % 1_000_000), 350);
    return () => window.clearInterval(id);
  }, []);

  const s = st.current;
  const now = Date.now();
  const last = history[history.length - 1];

  // A newly finished turn (not the history that was already there when the page opened).
  if (last) {
    if (!s.primed) {
      s.lastSeenId = last.request_id;
    } else if (last.request_id > s.lastSeenId) {
      s.lastSeenId = last.request_id;
      s.shot = resultShot(last, history.length, now);
    }
  } else if (s.primed) {
    s.lastSeenId = -1;
  }
  s.primed = true;

  // Conversation start / stop.
  const cont = !!snap?.continuous?.active;
  if (!s.snapSeen && snap) {
    s.snapSeen = true;
    s.contActive = cont; // opening the page mid-conversation is not a "start"
  }
  if (cont !== s.contActive) {
    s.contActive = cont;
    s.shot = cont
      ? { pose: "cheer", until: now + 1800, say: "Bắt đầu nghe!" }
      : { pose: "bow", until: now + 2000, say: "Cảm ơn đã dùng MediVoice" };
  }

  let pose: PoseId;
  let say = "";
  if (!connected || !snap) {
    pose = "loading";
    say = "Đang kết nối…";
  } else {
    const act = activity(snap);
    const shot = s.shot && s.shot.until > now ? s.shot : null;
    if (!shot) s.shot = null;
    if (act) s.lastActive = now;

    if (shot && (shot.pose === "alert" || act !== "speak" || now < shot.until - 600)) {
      // A result shows first; the loudspeaker takes over for its last moment.
      pose = shot.pose;
      say = shot.say;
      s.lastActive = now;
    } else if (act) {
      if (s.asleep) {
        s.asleep = false;
        s.shot = { pose: "wake", until: now + 1300, say: "A, có người!" };
        pose = "wake";
        say = s.shot.say;
      } else {
        pose = act;
        if (act === "miccheck") say = "Nói to hơn chút nhé";
        else if (act === "loading") say = "Đang nạp model…";
      }
    } else if (now - s.lastActive > IDLE_TO_SLEEP_MS) {
      s.asleep = true;
      pose = "sleep";
    } else {
      if (now > s.idleUntil) {
        s.idlePose = pickIdle();
        s.idleUntil = now + (POSE[s.idlePose].ms ?? 3000) + 2500 + Math.random() * 4000;
        if (s.idlePose === "walk") s.x = 0.15 + Math.random() * 0.7;
      }
      pose = s.idlePose === "walk" ? "idle" : s.idlePose; // the track adds the walk while moving
    }
  }

  const place = PLACE[pose];
  if (place !== undefined) s.x = place;
  return { pose, x: s.x, say, urgent: pose === "alert" };
}
