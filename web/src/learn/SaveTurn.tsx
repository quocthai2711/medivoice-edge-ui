// "Lưu vào Câu của tôi": the one small control the learning module puts on the translation
// screens (through SaveTurnSlot.tsx, which loads this file as its own chunk). It keeps its own
// state: the turn's card around it is memoised and gets no new prop. Styles: styles/learn.css.
import { memo, useState } from "react";
import { BookmarkCheck, BookmarkPlus } from "lucide-react";
import { post } from "../api";
import { toast } from "../ui";

// Turns saved from this window (request ids only grow for the life of the server process).
const saved = new Set<number>();

/** Save a finished, non-blocked turn as an own phrase. Render it only for such a turn. */
export const SaveTurn = memo(function SaveTurn({ requestId, compact = false }: { requestId: number; compact?: boolean }) {
  const [state, setState] = useState<"idle" | "saving" | "saved">(() => (saved.has(requestId) ? "saved" : "idle"));
  const save = async () => {
    setState("saving");
    try {
      await post<{ ok: boolean; duplicate: boolean }>("/api/learn/my", { request_id: requestId });
      saved.add(requestId);
      setState("saved");
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e));
      setState("idle");
    }
  };
  const done = state === "saved";
  const label = done ? "Đã lưu vào Câu của tôi" : "Lưu câu này vào Câu của tôi (Học câu cơ bản)";
  return (
    <button type="button" className={`save-turn${done ? " is-saved" : ""}`} onClick={() => void save()} disabled={state !== "idle"} title={label} aria-label={compact ? label : undefined}>
      {done ? <BookmarkCheck size={16} aria-hidden /> : <BookmarkPlus size={16} aria-hidden />}
      {!compact && (done ? "Đã lưu" : "Lưu để học")}
    </button>
  );
});
