# Product

<!-- impeccable:product-schema 1 -->
<!-- UI-facing product context for the web app (src/web + web/). Model, benchmark and
     submission facts live in README.md and docs/submission/. -->

## Platform

Local web app on a Windows laptop, fully offline: a FastAPI server (`src/web`, bound to 127.0.0.1) drives the model pipeline through `DesktopController` and serves a prebuilt React UI (`web/dist`). `Run_MediVoice.bat` opens it in a Microsoft Edge app window (`msedge --app`). Microphone capture and audio playback stay in Python; the browser only uses the camera (health station). No CDN, no web fonts at runtime. The previous Tkinter UI stays available as `Run_MediVoice_Tk.bat`.

## Users

1. A Vietnamese clinician and a patient who speaks English (later Chinese or Korean), or the reverse, sharing one screen at about one metre in a bright clinic.
2. The OneVoice AI Challenge 2026 judges (Saigon AI Hub × Qualcomm): they feed sentences one at a time or as WAV files and run a 30-minute continuous conversation, and they score latency (end of utterance → start of audio < 2 s), translation quality, TTS, UX and business value.
3. People living far from care (Trạm Xa) measuring blood pressure and pulse at home or at a commune health station; the same people learning a few clinic phrases in another language.

## Product Purpose

Translation is the product. The app opens on Phiên dịch, one switch for three flows (Từng câu | Hội thoại | Đoạn dài):

- **Từng câu**: one direction control with exactly the two directions of the active pair ("Việt → Hàn" | "Hàn → Việt", F2 swaps); push-to-talk (big button, F1, hold Space) or type; source and translation on screen; the translation is spoken automatically after the safety gate. **Nạp file WAV**: one or many WAV files or a folder, run one by one, results table with per-stage measured times, CSV export.
- **Đoạn dài** (`web/src/screens/LongForm.tsx`, `src/pipeline/longform/`): one speaker talks for minutes (a doctor explaining a diagnosis, discharge advice, a short health talk), often with no clear pause between sentences and with pauses inside them. The speaker picks the source language (one of the pair's two: "Nói tiếng Việt | Nói tiếng Anh"), then Bắt đầu nghe (F1) or **Nạp file WAV** (a long recording played in at ×1 speaking pace, ×2 or as fast as possible). The app finds sentence ends from the words + the pause + the recogniser's punctuation (not pauses alone), translates each finished sentence while the speaker goes on, and shows a bilingual passage (source left, translation right, grouped in paragraphs). The sentence being spoken is grey ("đang nghe"); a sentence translated at a pause is marked "tạm" and may be revised once ("đã sửa") if the speaker continues it. Default is text-only while listening (a loudspeaker would feed the mic); **Đọc bản dịch** reads the finished passage, "Đọc ngay từng câu (tai nghe)" reads live. Safety gate, drug-name correction and emergency alert apply per sentence; Sao chép / Tải TXT export the passage; measured ASR RTF, total RTF, MT p50 and lag p50/p90 under it. Results: `docs/submission/ASR_RESULTS_2026-11.md` §10.
- **Hội thoại liên tục**: one Start/Stop and no direction or pair control (fixed to the active pair); the app listens hands-free for 30+ minutes, cuts sentences, detects which of the pair's two languages is spoken, translates and speaks; each finished sentence becomes a large card; nothing to click per sentence.

Clinical layer on top of both flows (no extra model, `src/clinical/`):

- **Phiếu tóm tắt buổi khám song ngữ**: opens by itself when a Hội thoại ends (Dừng), or from "Phiếu tóm tắt" / "Tóm tắt" beside the session. Groups what was actually said into symptoms, medicines & doses (drug lexicon + the safety gate's number/unit/negation parsing, fields written from fixed templates in both languages), measurements, advice/warnings and follow-up; each item links to its turn; blocked turns and questions are left out; the clinician unticks or edits items, types a patient name only if wanted, then prints or saves a PDF (A4/A5) from the print dialog. Header: "Bản dịch máy — cần nhân viên y tế xác nhận".
- **Mã QR**: the summary itself as plain UTF-8 text (no URL, no server), split into numbered codes of ≤ 700 bytes ("1/2", "2/2"), medicines and warnings first; anything left out is named.
- **Cảnh báo cấp cứu**: an emergency phrase in the sentence or its translation (curated list `configs/emergency_terms.json`, VI/EN/ZH/KO) raises a red banner with the phrase in both languages and a pulsing red frame until "Đã xử lý"; the turn stays marked. Negated, asked or conditional mentions ("không khó thở", "Chị có đau ngực không?", "Nếu khó thở thì quay lại") only get a small amber note. Optional generated alert sound (Cài đặt, off by default).

Supporting modules, reached from the rail and never competing with translation:

- **Sức khỏe · Trạm Xa**: photo of a BP monitor (webcam or upload) read offline → confirm/edit → saved with a category; camera pulse (rPPG, POS); optional Bluetooth cuff/watch; history and personal-baseline trend with plain-language reasons. Not a medical device.
- **Học câu cơ bản**: a path of 7 clinic situations (5–8 phrases each) in EN/ZH/KO for Vietnamese learners, or VI for foreign learners; one phrase at a time: hear it (normal / slow), meaning + pinyin / Revised Romanization, then "Nói theo": the target-language ASR transcribes the attempt and the app shows which words it heard, a 0–100 score, 1–3 stars and a hint (it measures whether the recogniser understood, not accent). Light gamification: XP, daily streak, "Ôn lại" spaced review, a 5-question quiz; progress in `data/learn_progress/` on the laptop. The full 138-phrase book stays searchable.
- **Cài đặt** (the only place settings live): language pair (Việt ⇄ Anh / Trung / Hàn with honest readiness and a loading bar while a pair's models load), Korean translation mode (Nhanh / Chính xác, with the pipeline's measured trade-off or a neutral "chậm hơn, chính xác hơn"; "đang chuẩn bị" until the pipeline offers it), auto-play, voice, emergency sound; below it **Hệ thống**: model readiness, the VI⇄EN model tier, measured latency of this session, host, anonymous audit log. Saved in `logs/web/settings.json` and restored at start. The translation screen shows the active pair read-only ("Việt ⇄ Hàn · đổi trong Cài đặt").

## Positioning

Offline medical interpreter on a CPU laptop: faster-whisper INT8 ASR, VinAI Translate v2 (CTranslate2 INT8), VieNeu-TTS / Piper. A safety gate checks numbers, doses, units and negation before anything is spoken.

## Product Principles

1. Translation dominates; supporting modules never take its space or its colour.
2. Each action lives in exactly one place; only the next action is coloured.
3. Speed first: auto-stop at the end of speech, auto-translate, auto-play after the gate (manual confirm is a setting).
4. Safety is visible: a blocked translation is stamped "ĐÃ CHẶN · KHÔNG PHÁT", hidden and silent; an advisory warning is amber and still spoken.
5. Honesty: only measured numbers; anything simulated says so (fake mode, sample data); VI⇄ZH / VI⇄KO show "đang chuẩn bị" until the backend reports them ready; health readings say "không phải thiết bị y tế".
6. Readable by two people at one metre: translation text 30–38 px, source 19–22 px, high contrast, light palette for a bright room.

## Accessibility & Inclusion

Keyboard for every translation action (F1/Space speak, F2 swap direction, F3/Enter translate, Esc stop/cancel, Ctrl+M cycles the three flows), written down once in the "Phím tắt" popover of the translation screen (no key hints on buttons); state never by colour alone (icon + words); reduced motion honoured; Vietnamese UI copy; CJK text uses installed Windows CJK fonts.
