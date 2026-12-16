// Types of guideDraw.js (plain JavaScript so make_guide.py can paste it into the guide page).

/** One recorded way of making a sign in the guide data (make_guide.py: forms[]). */
export interface GuideForm {
  /** base64 int8 frames (guide_clips.py). */
  data: string;
  /** Clip length in milliseconds. */
  ms: number;
  /** Measured description: steps, start / end frame indexes (kf), free text. */
  desc?: { steps?: string[]; text?: string; kf?: [number, number]; [k: string]: unknown } | null;
  /** Data source name. */
  src?: string;
}

/** One sign of a guide set (make_guide.py pack_data / full_pack). */
export interface GuideSign {
  /** The model's label (dataset gloss). */
  label: string;
  cat: string;
  vi: string;
  en: string;
  /** Present when the sign was left out of the model (too few clips). */
  skip?: string;
  /** Simple sets only: the demo-only added motion the model learned for this sign. */
  mark?: { id: string; name: string; how: string };
  forms: GuideForm[];
  /** Hand-written description (letters and numbers). */
  note?: string;
  /** Test accuracy of the model on this sign. */
  acc?: { n: number; top1: number };
  /** Signs the model often reads this one as. */
  mix?: string[];
}

export interface DecodedForm {
  fr: { pose: ([number, number] | null)[]; hands: ([number, number][] | null)[] }[];
  hold: number;
  ext: number;
  k0: number;
  k1: number;
  trail: [number, number][];
  tlen: number;
}

export interface GuideColors {
  bone: string;
  dom: string;
  non: string;
  paper2: string;
  line: string;
}

export const HAND_BONES: [number, number][];
export function decodeForm(form: GuideForm): DecodedForm;
export function drawForm(cv: HTMLCanvasElement, form: GuideForm, k: number, opts: { trail?: boolean; mirror?: boolean; col: GuideColors }): void;
export function frameAt(form: GuideForm, t: number, slow: boolean): number;
export function signSteps(sign: GuideSign, form: GuideForm | undefined): { steps: string[]; mark: string | null };
