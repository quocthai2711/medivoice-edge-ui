// MediaPipe landmark runtime for the sign screen (browser only).
//
// Hand landmarker on every frame, pose landmarker (upper body) every other frame: the body moves
// slowly and is only the reference frame. Both run on the GPU when WebGL works and fall back to
// the CPU. The runtime and models are served offline by the local server (/api/sign/assets/*,
// from models/mediapipe/).
//
// Several people can stand in the picture (a ward, a waiting room): the engine finds up to
// MAX_PEOPLE bodies and 2 hands per body, and target.ts picks the signer and their hands. With one
// person in the picture the cost is the same as before (the landmark models run per detection).

import type { HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import { type FrameObs, type HandObs, POSE_KEEP } from "./types.ts";
import type { Detections } from "./target.ts";

export const MAX_PEOPLE = 3;

const BASE = "/api/sign/assets";

export interface EngineInfo {
  delegate: "GPU" | "CPU";
  pose: boolean;
  loadMs: number;
}

export interface FrameTiming {
  handMs: number;
  poseMs: number;
}

type Source = HTMLVideoElement | HTMLImageElement;

function sizeOf(src: Source): { w: number; h: number } {
  return src instanceof HTMLVideoElement ? { w: src.videoWidth, h: src.videoHeight } : { w: src.naturalWidth, h: src.naturalHeight };
}

export class LandmarkEngine {
  info: EngineInfo;
  private hand: HandLandmarker;
  private pose: PoseLandmarker | null;
  private lastPersons: number[][][] = [];
  private frameNo = 0;
  private lastTs = 0;

  private constructor(hand: HandLandmarker, pose: PoseLandmarker | null, info: EngineInfo) {
    this.hand = hand;
    this.pose = pose;
    this.info = info;
  }

  static async create(withPose: boolean): Promise<LandmarkEngine> {
    const t0 = performance.now();
    const vision = await import("@mediapipe/tasks-vision");
    const files = await vision.FilesetResolver.forVisionTasks(`${BASE}/wasm`);
    const make = async (delegate: "GPU" | "CPU") => {
      const hand = await vision.HandLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: `${BASE}/hand_landmarker.task`, delegate },
        runningMode: "VIDEO",
        numHands: 2 * MAX_PEOPLE,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      let pose: PoseLandmarker | null = null;
      if (withPose) {
        try {
          pose = await vision.PoseLandmarker.createFromOptions(files, {
            baseOptions: { modelAssetPath: `${BASE}/pose_landmarker_lite.task`, delegate },
            runningMode: "VIDEO",
            numPoses: MAX_PEOPLE,
          });
        } catch {
          pose = null; // hands alone still work (location then comes from the palm size)
        }
      }
      return { hand, pose };
    };
    let delegate: "GPU" | "CPU" = "GPU";
    let made: Awaited<ReturnType<typeof make>>;
    try {
      made = await make("GPU");
    } catch {
      delegate = "CPU";
      made = await make("CPU");
    }
    return new LandmarkEngine(made.hand, made.pose, { delegate, pose: !!made.pose, loadMs: performance.now() - t0 });
  }

  /** Landmarks of one frame: every person and hand found (target.ts picks the signer). `frame`
   *  is the unfiltered view (first person, all hands). Timestamps must increase; equal ones are
   *  nudged. */
  detect(src: Source, now: number): { frame: FrameObs; det: Detections; timing: FrameTiming } | null {
    const { w, h } = sizeOf(src);
    if (!w || !h) return null;
    const ts = Math.max(now, this.lastTs + 1);
    this.lastTs = ts;
    const t0 = performance.now();
    const res = this.hand.detectForVideo(src, ts);
    const t1 = performance.now();
    let poseMs = 0;
    if (this.pose && this.frameNo % 2 === 0) {
      const p = this.pose.detectForVideo(src, ts);
      poseMs = performance.now() - t1;
      // [x, y, visibility] per kept point; target.ts uses the visibility, FrameObs gets [x, y]
      this.lastPersons = (p.landmarks ?? []).map((lm) => POSE_KEEP.map((i) => [lm[i].x, lm[i].y, lm[i].visibility ?? 1]));
    }
    this.frameNo++;
    const hands: HandObs[] = (res.landmarks ?? []).map((lm, i) => ({
      side: (res.handedness?.[i]?.[0]?.categoryName === "Left" ? "L" : "R") as "L" | "R",
      score: res.handedness?.[i]?.[0]?.score ?? 0,
      lm: lm.map((p) => [p.x, p.y, p.z]),
    }));
    const first = this.lastPersons[0];
    return {
      frame: { t: now, w, h, hands, pose: first ? first.map((q) => [q[0], q[1]]) : null },
      det: { t: now, w, h, hands, persons: this.lastPersons },
      timing: { handMs: t1 - t0, poseMs },
    };
  }

  close(): void {
    try {
      this.hand.close();
      this.pose?.close();
    } catch {
      /* already closed */
    }
  }
}
