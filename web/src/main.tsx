import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles/base.css";
import "./styles/translate.css";
import "./styles/health.css";
import "./styles/learn.css";
import "./styles/settings.css";
import "./styles/clinical.css";
import "./styles/responsive.css";
import "./styles/board.css";
import { App } from "./App";
import { startLive } from "./live";
import { startUiTranslator } from "./i18n";

// The stylesheets above stay in the entry bundle on purpose (their cascade order matters and
// several screens share classes); only the screens' code is split (App.tsx, screens/Translate.tsx).
// ?display=board | panel: the RB3 kiosk on a 24" screen read from 2–3 m, or on the 7" touch
// panel (styles/board.css; the kiosk window picks one and zooms the page, board/display/).
const kioskDisplay = new URLSearchParams(window.location.search).get("display");
if (kioskDisplay === "board" || kioskDisplay === "panel") {
  document.documentElement.dataset.display = kioskDisplay;
}

// App-like feel on phones, iPads and laptops: block pinch-to-zoom / Safari gesture zoom
// so the interface stays locked at 1x like a native app in both portrait and landscape.
for (const ev of ["gesturestart", "gesturechange", "gestureend"] as const) {
  document.addEventListener(ev, (e) => e.preventDefault(), { passive: false });
}
document.addEventListener(
  "touchmove",
  (e) => {
    if (e.touches.length > 1) e.preventDefault();
  },
  { passive: false },
);
document.addEventListener(
  "wheel",
  (e) => {
    if (e.ctrlKey) e.preventDefault();
  },
  { passive: false },
);

startLive(); // ask for the first state snapshot before React mounts
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
// Interface language (Cài đặt › Ngôn ngữ giao diện): swaps the Vietnamese UI text in place.
startUiTranslator();
