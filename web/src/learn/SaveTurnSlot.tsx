// The translation screens' side of "Lưu vào Câu của tôi". The button's code (SaveTurn.tsx) is
// its own small chunk, fetched when the browser is idle, so the entry chunk carries only this
// slot: no learning code. Until the chunk is in (a moment after start) the slot shows nothing.
import { Suspense } from "react";
import { lazyScreen, onIdle } from "../ui";

interface Props {
  requestId: number;
  compact?: boolean;
}

const Button = lazyScreen<Props>(() => import("./SaveTurn").then((m) => m.SaveTurn));
onIdle(() => void Button.preload(), 4000);

/** Render it only on a finished, non-blocked turn (kind "ok" or "advisory"). */
export function SaveTurn(props: Props) {
  return (
    <Suspense fallback={null}>
      <Button {...props} />
    </Suspense>
  );
}
