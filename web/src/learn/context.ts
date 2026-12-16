// What every view of the learning module shares: the language being learned, the active
// learner's overview, and the two things a view can ask the shell to do (start a session,
// open another view).
import { createContext, useContext } from "react";
import type { Foreign, Lang, LangStatus, Overview, SessionRequest, SkipKind, StatusMap } from "./types";

export type ViewId = "home" | "path" | "vocab" | "dialogues" | "sounds" | "my" | "book" | "progress" | "people";

export interface LearnCtx {
  lang: Lang;
  /** For learners of Vietnamese: the language meanings are shown in. */
  meaningLang: Foreign;
  /** The learner's own language for this `lang` (meanings, glosses). */
  ownLang: Lang;
  status: StatusMap | null;
  langStatus: LangStatus | undefined;
  overview: Overview | null;
  overviewError: string;
  /** Exercise kinds left out of new sessions on this laptop right now. */
  skip: SkipKind[];
  setSkip: (skip: SkipKind[]) => void;
  /** "" when the pipeline is free; else why listening and speaking are paused. */
  hold: string;
  /** Changes when the active learner or their progress was replaced: views reload on it. */
  epoch: number;
  /** Re-read the overview (after a session, a goal change, a saved phrase). */
  refresh: () => void;
  /** The active learner changed or was reset: reload everything. */
  bump: () => void;
  start: (req: SessionRequest) => void;
  go: (view: ViewId) => void;
}

export const Ctx = createContext<LearnCtx | null>(null);

export function useLearn(): LearnCtx {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useLearn outside the learning module");
  return ctx;
}
