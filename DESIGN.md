---
name: MediVoice Edge (web UI)
description: Offline medical interpreter for a bright clinic; translation first, health station and phrase learning beside it.
colors:
  hall: "#EDF2F8"
  hall-deep: "#E1E9F3"
  paper: "#FFFFFF"
  paper-2: "#F6F9FC"
  line: "#D8E1EC"
  line-strong: "#BCCBDC"
  ink: "#13203A"
  ink-2: "#3E4D66"
  ink-3: "#56657D"
  ink-4: "#7D8AA0"
  cobalt: "#1F5BD8"
  cobalt-deep: "#1849B0"
  cobalt-tint: "#E3EBFC"
  cobalt-mist: "#F0F5FE"
  coral: "#DC3E43"
  coral-deep: "#C2353A"
  coral-tint: "#FDE8E8"
  green: "#0F8A47"
  green-tint: "#DCF4E6"
  green-ink: "#0B6B3A"
  amber: "#E8950C"
  amber-tint: "#FFF1D6"
  amber-ink: "#8A5300"
  red: "#D92D20"
  red-tint: "#FDECEA"
  red-ink: "#B42318"
  chart-systolic: "#1F5BD8"
  chart-diastolic: "#00897B"
typography:
  family: "Be Vietnam Pro (self-hosted via @fontsource, 400/500/600/700); CJK falls back to Microsoft YaHei UI / Malgun Gothic"
  translation-single: { fontSize: "38px", fontWeight: 600, lineHeight: 1.25 }
  translation-card: { fontSize: "30px", fontWeight: 600, lineHeight: 1.28 }
  source: { fontSize: "19-22px", fontWeight: 400 }
  page-title: { fontSize: "26px", fontWeight: 700 }
  body: { fontSize: "15px", fontWeight: 400 }
  label: { fontSize: "12.5-13px", fontWeight: 600 }
  numerals: "tabular-nums everywhere"
rounded:
  control: "10px"
  card: "14px"
  panel: "20px"
  pill: "9999px"
motion:
  ease: "cubic-bezier(0.16, 1, 0.3, 1)"
  durations: "150-250ms controls; 320-420ms translation settle / card arrival / stamp"
  reduced: "prefers-reduced-motion collapses all animation"
---

# Design System: MediVoice Edge web UI

<!-- Derived from the shipped build: web/src/styles/{base,translate,health,learn}.css and
     web/src/**/*.tsx. Screens in docs/submission/ui/. Regenerate screenshots with
     web/tools/capture_screens.py (fake backend, labelled). -->

## Overview

**North star: "Quầy phiên dịch" (the interpreter's counter).** A calm, bright hospital counter between two people. The ground is a cool hall blue, the reading surfaces are white paper, ink is deep navy. Colour carries meaning only: cobalt marks where you are and the next action, coral is the microphone, green/amber/red are the safety gate. The earlier "phiếu số thứ tự" (queue ticket) survives as a small motif: each conversation card has a numbered stub with a dashed perforation.

The structure goes from the outside in. The rail names the purpose first: one large cobalt tile, **Phiên dịch**, then a separator and three quiet items (Sức khỏe · Trạm Xa, Học câu cơ bản, Cài đặt). Status that matters everywhere (offline, one model-readiness line, the research disclaimer, the fake-mode flag) lives once, at the foot of the rail; per-model detail is in Cài đặt.

## Layout

- Shell: 248 px rail + workspace; below 1200 px the rail collapses to a 76 px icon rail.
- Phiên dịch header: flow switch (Từng câu | Hội thoại | Đoạn dài; Ctrl+M cycles), the active pair read-only ("Việt ⇄ Hàn" + underlined "đổi trong Cài đặt"; a "đang nạp model" chip while it loads), then ghost Phím tắt (popover, the one written list of shortcuts) and Phiên mới. Under it one status strip (the controller's banner, `aria-live`).
- Từng câu: tabs "Nói hoặc gõ" | "Nạp file WAV". Main column: direction segmented control with the pair's two directions ("Việt → Hàn" | "Hàn → Việt", F2) → speak button beside the source card → translation card (largest text on screen, safety line, latency strip ASR · Dịch · Âm thanh đầu · Tổng with the 2 s target). Right column 330 px: the session's turns, newest first, with measured totals.
- Hội thoại: no direction or pair control; idle bar says which two languages it listens for; a bar with the live dot, a 34 px elapsed clock, the sentence count and one Start/Stop; below, a feed of cards (stub · language tag · source 19 px · translation 30 px); the sentence in progress is a small dashed card with bouncing dots. The feed follows the newest sentence unless the reader scrolls up ("Xuống câu mới nhất").
- Đoạn dài (`web/src/screens/LongForm.tsx`, `web/src/longform/longform.css`): the Hội thoại bar (live dot, 34 px clock with "/ total" for a file, a thin coral level bar, sentence count) with, when idle, a small segmented "Nói tiếng Việt | Nói tiếng <khác>" and one line on how it works; actions: file-speed select + "Nạp file WAV" (quiet) + one coral "Bắt đầu nghe" / navy "Dừng". Body: a bilingual document, not cards per sentence: a sticky header row (source language · câu gốc | target · bản dịch máy), white paragraph panels, rows = number · source 17 px · translation 23 px 600 (the largest text). Row states: grey italic + "đang nghe" tag (being spoken / reopened), "tạm" info chip (translated at a pause, may change once), neutral "đã sửa" chip, struck-through old translation while the new one is computed, dots while translating, the usual stamp/safety lines for blocked/advisory, red inset bar + CẤP CỨU chip for emergencies (and a red strip under the bar). A dashed "đang nghe" row closes the passage while words arrive. Footer: measured stats (Âm thanh, ASR RTF, Tổng RTF, Dịch p50, Trễ p50 / p90, câu, câu sửa; "giả lập" chip in fake mode) and the output actions: headphones checkbox "Đọc ngay từng câu (tai nghe)", Sao chép, Tải TXT, and "Đọc bản dịch" (the one cobalt action once the passage is done; navy "Dừng đọc" while reading). The headphones checkbox stays on this screen (it is about this session's audio, not an app setting).
- Supporting pages: 26 px title + one-line lede, then panels on the hall ground.

- Cài đặt: two panels side by side (Cặp ngôn ngữ 1.25fr | Đọc bản dịch 1fr), then an "Hệ thống" section heading with the offline chip and four panels (Model, Độ trễ, Máy chạy, Nhật ký). Below 1280 px everything stacks.

## Components

- **Pair chooser** (Cài đặt): radio rows (22 px ring, cobalt fill + check when active; 54 px tall), pair name 17 px, status at the right with a dot and a word (Sẵn sàng / Đang nạp / Có trên máy / Đang chuẩn bị / Lỗi model). A loading pair adds a 4 px indeterminate cobalt bar and one sentence. Locked (conversation, batch, a turn in flight) = dashed, with one amber line saying why.
- **Korean mode**: a two-cell segmented control (Nhanh | Chính xác), each cell with its trade-off line; disabled with a neutral "đang chuẩn bị" chip until the pipeline offers modes.
- **Phím tắt popover**: native `popover`, white card under the header's right edge, key chips (`kbd`) in a 112 px column and one line per action.

- **Record button**: 96 px coral circle (84 px on short screens); coral-tint when typed text is waiting (then Dịch is the coloured action); recording shows a stop square, a ripple and a ring scaled by the live mic level.
- **Buttons**: primary cobalt (one per view at most), quiet (white + hairline), ghost, soft (cobalt tint, repeated row actions), stop (navy), rec (coral). 42 px min height, 52 px for large.
- **Safety**: ok = green check line; advisory = amber tinted block, translation still spoken; blocked = red rubber stamp "ĐÃ CHẶN · KHÔNG PHÁT" tilted −2.5°, reasons in red, no translation text, no audio.
- **Chips**: neutral, ok, warn, bad, info; always text + optional icon.
- **Trend chart**: one y-axis (mmHg), systolic cobalt and diastolic teal (validated with the dataviz palette checker), personal baseline band as a faint cobalt fill, direct end labels + legend, crosshair tooltip; the history table is the table view.
- **Learning path**: lesson rows on a dashed path line; node = lesson icon, green check when done, solid cobalt for the next lesson (its "Bắt đầu / Học tiếp" is the page's only primary button); stars (amber) and phrases practised per lesson. Side column: Ôn lại and Đố nhanh (soft buttons), link to the full phrasebook. Today strip: streak, XP vs the daily goal (cobalt bar).
- **Practice card**: meaning 19 px, target 38 px (CJK 40 px), romanization 20 px cobalt; Nghe / Nghe chậm (quiet) and an 84 px coral mic "Nói theo" (coral-tint "Nói lại" after an attempt, when "Câu tiếp" becomes the cobalt action). Attempt = stars + score + per-word/syllable chips (heard: green; near: dotted amber outline; missed: amber with wavy underline) + a one-line Vietnamese hint + what ASR heard + a small "not a pronunciation test" note. Stars arrive one by one (110–160 ms stagger); reduced motion shows them at once.
- **Phrase row** (Sổ tay): meaning 15 px over the target 25 px and romanization in cobalt; actions Nghe (quiet), Luyện câu này (soft, opens the practice card).
- **Emergency alert** (`web/src/clinical/Emergency.tsx`, `styles/clinical.css`): a red-ink banner at the top of the workspace (siren icon, "Cảnh báo cấp cứu: <label>" + severity pill, the phrase in both languages at 34 px, turn number/time, the sentence) with "Xem câu" (white outline) and "Đã xử lý" (white, the one action); an 8 px red frame around the window pulsing once a second (well under 3 flashes/s); reduced motion and screenshot mode: steady red. The turn card keeps a 2 px red ring, red stub and a "CẤP CỨU" chip after acknowledgement. Notice-level mentions: small amber pill on the card.
- **Visit summary sheet** (`web/src/clinical/Summary.tsx`): modal over a dimmed workspace (it protects focus while the clinician reviews before export). Left: the paper itself, WYSIWYG (title in both languages, date/time/pair, amber "Bản dịch máy" notice, patient line blank unless typed, five sections with bilingual headings, rows = checkbox · two-language lines (medicines as a field grid: label · VI · other) · "Câu nói / Bản dịch máy" provenance line · "Câu NN" link + Sửa; unticked rows dim and strike through; emergency rows on red tint); footer = QR codes sized 3 px/module on screen and 0.42 mm/module on paper, method note, signature line. Right 320 px panel: patient field, A4/A5, count, what the QR holds, excluded turns, and the single cobalt action "In / Lưu PDF". Print stylesheet hides everything but the paper; `@page` follows the A4/A5 choice.

## Do / Don't

- Do keep the translation the largest text on any translation view.
- Do show only measured timings; label every simulated number "giả lập".
- Don't add a second coloured action next to the one that is next.
- Don't show VI⇄ZH / VI⇄KO as usable before the backend reports them.
- Don't let a blocked translation leak as text or sound anywhere (cards, side list, CSV, visit summary, QR).
- Don't use red for anything but safety blocks and emergencies; don't flash faster than once a second.
- Don't put a setting anywhere but Cài đặt, or a key hint on a button: shortcuts are written once, in Phím tắt.
