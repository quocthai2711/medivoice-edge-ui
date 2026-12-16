// Shared data shapes of the sign-language recogniser (web/src/sign/).
//
// Everything stored or exchanged is RAW landmarks as MediaPipe gives them (normalised image
// coordinates of the unmirrored camera frame), never derived features: a better feature
// extractor later re-reads the same recordings.

/** One hand: 21 points [x, y, z] (x, y in 0..1 of the frame; z relative depth, x scale). */
export interface HandObs {
  /** The signer's own hand (anatomical), not the viewer's left/right. */
  side: "L" | "R";
  score: number;
  lm: number[][];
}

/** One camera frame after landmark detection. */
export interface FrameObs {
  /** Milliseconds (performance.now() or recording-relative). */
  t: number;
  /** Frame size in pixels (landmarks are normalised to it). */
  w: number;
  h: number;
  hands: HandObs[];
  /** Upper-body points in POSE_KEEP order, [x, y] normalised; null without pose. */
  pose: number[][] | null;
}

/** MediaPipe pose indices kept per frame (order = local index). */
export const POSE_KEEP = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24] as const;
export const P_NOSE = 0;
export const P_LEYE = 1;
export const P_REYE = 2;
export const P_MOUTH_L = 3;
export const P_MOUTH_R = 4;
export const P_LSH = 5;
export const P_RSH = 6;
export const P_LEL = 7;
export const P_REL = 8;
export const P_LWR = 9;
export const P_RWR = 10;
export const P_LHIP = 11;
export const P_RHIP = 12;

export type TemplateKind = "sign" | "letter" | "number";

/** One taught example of a sign (stored by src/web/sign_routes.py). */
export interface SignTemplate {
  id: string;
  concept: string;
  kind: TemplateKind;
  /** Dominant hand of the person who recorded it. */
  dominant: "L" | "R";
  source: "record" | "correction" | "import" | "synthetic";
  signer: string;
  created: number;
  frames: FrameObs[];
}

/** One candidate of a recognised segment. */
export interface Candidate {
  concept: string;
  /** Calibrated probability among candidates (0..1). */
  p: number;
  /** Raw match distance (lower = closer). */
  d: number;
}

export interface Recognition {
  /** Best first; empty when nothing is taught. */
  nbest: Candidate[];
  /** Best candidate is too far from every example of its sign (likely not a known sign). */
  rejected: boolean;
  /** Best and second best are nearly tied. */
  ambiguous: boolean;
  /** Milliseconds spent matching. */
  ms: number;
  /** Segment looked like a held handshape rather than a movement. */
  isStatic: boolean;
  /** Matched with the other hand as dominant (the hand setting looked wrong). */
  handFlipped?: boolean;
}
