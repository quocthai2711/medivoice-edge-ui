// Small shared helpers for the clinical features: opening the visit summary from any view,
// jumping to a turn, and the optional emergency alert sound (WebAudio, generated, no file).

export interface SummaryRequest {
  /** Turns with request_id > after (0 = the whole session). */
  after: number;
  upto?: number | null;
  /** What the sheet summarises, for its subtitle. */
  origin: "conversation" | "session";
}

export function openSummary(req: SummaryRequest): void {
  window.dispatchEvent(new CustomEvent<SummaryRequest>("mv-summary", { detail: req }));
}

/** True while a modal clinical sheet owns the keyboard (Translate's F-keys stand down). */
export function sheetOpen(): boolean {
  return document.documentElement.classList.contains("sheet-open");
}

/** Scroll to a turn card (Hội thoại) or its row in the session list (Từng câu) and flash it. */
export function scrollToTurn(rid: number): boolean {
  const el = document.getElementById(`turn-${rid}`) ?? document.getElementById(`mini-${rid}`);
  if (!el) return false;
  el.scrollIntoView({ block: "center", behavior: "smooth" });
  el.classList.remove("turn-flash");
  // Restart the highlight animation.
  void (el as HTMLElement).offsetWidth;
  el.classList.add("turn-flash");
  window.setTimeout(() => el.classList.remove("turn-flash"), 2600);
  return true;
}

// ----------------------------------------------------------------- alert sound
// The setting lives on the server (Cài đặt, logs/web/settings.json); App mirrors it here from
// every state snapshot so the emergency alert can read it synchronously.
let soundOn = false;

export function alertSoundEnabled(): boolean {
  return soundOn;
}

export function syncAlertSound(on: boolean | undefined): void {
  soundOn = !!on;
}

let ctx: AudioContext | null = null;

/** Three short two-tone pulses (~1.3 s), generated in the browser. */
export function playAlertSound(): void {
  try {
    const Ctor = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return;
    ctx = ctx ?? new Ctor();
    if (ctx.state === "suspended") void ctx.resume();
    const t0 = ctx.currentTime + 0.02;
    for (let i = 0; i < 3; i++) {
      for (const [k, freq] of [960, 720].entries()) {
        const start = t0 + i * 0.44 + k * 0.18;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.value = freq;
        gain.gain.setValueAtTime(0.0001, start);
        gain.gain.exponentialRampToValueAtTime(0.32, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.16);
        osc.connect(gain).connect(ctx.destination);
        osc.start(start);
        osc.stop(start + 0.18);
      }
    }
  } catch {
    /* audio is optional */
  }
}
