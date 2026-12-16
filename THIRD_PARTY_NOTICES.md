# Third-party models, libraries and assets

MediVoice Edge source code is licensed under the GNU Affero General Public License v3.0 (`LICENSE`),
because it ships and runs VinAI Translate v2, which is AGPL-3.0. Every model below keeps its own
license. Weights are redistributed unmodified except where noted (INT8 conversion to CTranslate2;
upstream ONNX/GGUF exports are used as published). Revisions and SHA-256 digests are pinned in
`scripts/fetch_models.py` (`--verify` checks the local copy). Business-viability risks and
mitigations: `docs/submission/MODEL_SELECTION_AND_LICENSES.md`, section 7.

This file is a technical inventory, not legal advice.

## 1. Models shipped in the offline package (`models/`)

| Use | Model | Source @ revision | License | Obligations we meet |
|---|---|---|---|---|
| BP-monitor photo, second digit reader | PaddleOCR PP-OCRv4 text recogniser, ONNX export by RapidOCR (`models/health/ppocrv4_rec.onnx`, sha256 `48fc40f2…683b`) | huggingface.co/SWHL/RapidOCR `PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx` | Apache-2.0 (PaddleOCR, © PaddlePaddle Authors; RapidOCR export, © RapidAI) | keep license + notice |
| Sign language: hand and upper-body landmarks (in the browser, Ngôn ngữ kí hiệu screen) | Google MediaPipe `hand_landmarker.task` (sha256 `fbc2a300…cde1`) and `pose_landmarker_lite.task` (sha256 `59929e1d…574a`), `models/mediapipe/` | storage.googleapis.com/mediapipe-models `…/float16/1/` | Apache-2.0, © Google LLC | keep license + notice |
| VAD / endpointing | Silero VAD v6.2 (`silero_vad.onnx`) | github.com/snakers4/silero-vad tag `v6.2` | MIT, © 2020-present Silero Team | keep notice |
| Spoken language ID | whisper-tiny, CTranslate2 export | `Systran/faster-whisper-tiny` @ `d90ca5fe` (from `openai/whisper-tiny`) | MIT (Systran export; OpenAI Whisper weights released under MIT on GitHub; the HF card of `openai/whisper-tiny` is tagged Apache-2.0) | keep notice |
| ASR vi | gipformer-65M-rnnt INT8 (encoder/joiner INT8, decoder fp32) | `g-group-ai-lab/gipformer-65M-rnnt` @ `318322b0` | MIT | keep notice |
| ASR en | Parakeet-TDT-0.6B-v2 INT8, sherpa-onnx export | `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` @ `84b478d5` (from `nvidia/parakeet-tdt-0.6b-v2` @ `ae9ad070`) | CC-BY-4.0 | **attribution required**, see section 4 |
| ASR zh, ko | SenseVoice-Small INT8 (2024-07-17), sherpa-onnx export | `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` @ `2365baea` (from `FunAudioLLM/SenseVoiceSmall`) | FunASR Model Open Source License v1.1 (text shipped as `MODEL_LICENSE_FunASR.txt` next to the weights) | **attribute source and author, keep the model name**, see section 4 |
| ASR vi, fallback | PhoWhisper-small → CTranslate2 INT8 | `vinai/PhoWhisper-small` @ `a86b604c` | BSD-3-Clause | keep notice |
| ASR en, fallback | distil-small.en → CTranslate2 INT8 | `distil-whisper/distil-small.en` @ `9e4a67ca` | MIT | keep notice |
| MT vi→en | VinAI Translate v2 → CTranslate2 INT8 | `vinai/vinai-translate-vi2en-v2` @ `ae7baa85` | AGPL-3.0 | full source of this app given to every recipient under AGPL-3.0 |
| MT en→vi | VinAI Translate v2 → CTranslate2 INT8 | `vinai/vinai-translate-en2vi-v2` @ `82f8c91b` | AGPL-3.0 | as above |
| MT vi⇄ko (default, 13/11) | Meta NLLB-200 distilled 1.3B, CTranslate2 INT8 | `OpenNMT/nllb-200-distilled-1.3B-ct2-int8` @ `70f572ad` (from `facebook/nllb-200-distilled-1.3B`) | **CC-BY-NC-4.0** (non-commercial), © Meta | credit Meta; competition/evaluation use only — replace before any commercial use |
| MT vi⇄ko, "Chính xác" (accurate) mode, loaded only when chosen (13/11) | YanoljaNEXT-Rosetta-4B-2511 (Gemma-3 4B translation fine-tune by Yanolja NEXT), Q4_K_M GGUF quantised by mradermacher | `mradermacher/YanoljaNEXT-Rosetta-4B-2511-GGUF` @ `10171479` (from `yanolja/YanoljaNEXT-Rosetta-4B-2511` @ `59b3477d`), sha256 `f4fea794…60f7` | **Gemma Terms of Use** + Gemma Prohibited Use Policy (base `google/gemma-3-4b-pt`) | `NOTICE.txt` next to the weights; use restrictions passed on (section 3); modified (quantised) weights noted |
| MT vi⇄zh; vi⇄ko sentences with a drug name | Tencent HY-MT1.5-1.8B, Q4_K_M GGUF | `tencent/HY-MT1.5-1.8B-GGUF` @ `265b2e61` | Tencent HY Community License Agreement (`License.txt` next to the weights) | **Territory excludes the EU, the UK and South Korea**; copy of the agreement + `NOTICE.txt` shipped; Acceptable Use Policy passed on (section 3); disclose provider (section 4) |
| TTS vi | VieNeu-TTS v3 Turbo, ONNX INT8 (`onnx_int8/`, `denoiser.onnx`) | `pnnbao-ump/VieNeu-TTS-v3-Turbo` @ `61b85e3d` | Apache-2.0, author Phạm Nguyễn Ngọc Bảo | keep notice |
| TTS vi, codec | MOSS-Audio-Tokenizer-Nano (ONNX) | `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX` @ `ceff0d07` | Apache-2.0 | keep notice |
| TTS vi, fallback | Piper `vi_VN-vais1000-medium` | `rhasspy/piper-voices` @ `b4e358ff` | voice trained on VAIS-1000 corpus, CC-BY-4.0 | attribution, section 4 |
| TTS en, female | Piper `en_GB-cori-high` | `rhasspy/piper-voices` @ `b4e358ff` | LibriVox recordings, public domain | — |
| TTS en, male | Piper `en_US-john-medium` | `rhasspy/piper-voices` @ `b4e358ff` | dataset: LibriVox recordings, **public domain** | none (replaced `en_US-ryan-high`, CC BY-NC-SA, on 13/11/2026) |
| TTS zh | MeloTTS zh_en (VITS), sherpa-onnx export | `csukuangfj/vits-melo-tts-zh_en` @ `a0d5c6a2` (from github.com/myshell-ai/MeloTTS) | MIT, © 2024 MyShell.ai | keep notice |
| TTS ko (+ vi fallback of the ZH/KO stack) | Supertonic 3 INT8, sherpa-onnx export | github.com/k2-fsa/sherpa-onnx release `tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11` (from `Supertone/supertonic-3` @ `3cadd1ee`) | weights: **BigScience OpenRAIL-M** (text shipped as `LICENSE_OpenRAIL-M_weights.txt`); code: MIT, © 2025 Supertone Inc. | copy of the license shipped; use-based restrictions passed on (section 3) |

Measured and **not shipped**: NLLB-200 600M and 3.3B, MADLAD-400-3B, HY-MT1.5-7B (measured twice, 13/11),
Google TranslateGemma-4B Q4_K_M (Gemma Terms, 13/11) (all deleted),
VietASR zipformer (Apache-2.0), Kokoro v1.1 (Apache-2.0), whisper-small.en / distil-medium.en exports.
VinAI is also wired as an English pivot for an optional VI⇄KO 3-system vote (`mt.consensus`, off).

## 2. Libraries

Python runtime (`requirements-runtime.lock.txt`, `requirements-tts.lock.txt`):

| Library | License | Note |
|---|---|---|
| sherpa-onnx 2.0.1 (+ sherpa-onnx-core) | Apache-2.0 | transducer / SenseVoice ASR, Melo / Supertonic TTS |
| llama-cpp-python 0.3.36 (bundles llama.cpp / ggml) | MIT | HY-MT1.5 and Rosetta-4B (Gemma-3) inference |
| CTranslate2 4.8.4, faster-whisper 1.2.1 | MIT | VinAI MT, whisper-tiny LID, fallback ASR |
| ONNX Runtime 1.30 | MIT | Silero VAD, Piper |
| piper-tts 1.3.0 | GPL-3.0-or-later | compatible with AGPL-3.0 |
| vieneu SDK (in `.venv-tts`) | Apache-2.0 | |
| Transformers, Tokenizers, huggingface_hub, accelerate, safetensors | Apache-2.0 | |
| PyTorch (CPU) | BSD-3-Clause | |
| opencv-python-headless 5.0.0.93 | Apache-2.0; the wheel redistributes FFmpeg under LGPL-2.1 (see `cv2/LICENSE-3RD-PARTY.txt`) | BP-monitor photo OCR |
| bleak 3.1.0, winrt-* | MIT | Bluetooth LE vitals |
| @mediapipe/tasks-vision 1.2.3 (JS bundle in the web UI; WASM runtime `vision_wasm_internal.{js,wasm}` served from `models/mediapipe/wasm/`) | Apache-2.0, © Google LLC | sign-language landmarks, runs offline in the browser |
| FastAPI, pydantic, anyio | MIT | local web server |
| uvicorn, Starlette, click | BSD-3-Clause | |
| NumPy, SciPy, scikit-learn | BSD-3-Clause | |
| librosa | ISC | |
| soundfile, sounddevice | BSD-3-Clause / MIT | |
| webrtcvad-wheels | MIT | |
| QR Code generator library (Python) 1.8.0, © Project Nayuki, vendored as `src/clinical/qrcodegen.py` (notice kept in the file header) | MIT | QR codes of the visit summary (plain text, generated offline) |
| sacreBLEU, jiwer | Apache-2.0 | scoring only |

Web UI (`web/`, bundled into `web/dist` at build time; nothing loaded from a CDN):

| Package | License |
|---|---|
| React 19.3, React DOM | MIT |
| lucide-react 1.72 (icons) | ISC |
| Vite 8, @vitejs/plugin-react, TypeScript (build only, not shipped at runtime) | MIT / Apache-2.0 |
| **Be Vietnam Pro** font via `@fontsource/be-vietnam-pro` 5.3 (WOFF/WOFF2 in `web/dist/assets`) | **SIL Open Font License 1.1**, © 2021 The Be Vietnam Pro Project Authors (github.com/bettergui/BeVietnamPro) |

GPL-3.0, LGPL-2.1, Apache-2.0, BSD, MIT, ISC and OFL-1.1 components can be distributed together
with AGPL-3.0 code.

## 3. Use restrictions passed on to every user

Three shipped models carry use-based restrictions that we must pass on as enforceable terms. By using
this software you agree not to use it:

- **Tencent HY-MT1.5 (Tencent HY Community License, s.4–5 and Acceptable Use Policy):** outside the
  Territory (the EU, the UK and South Korea are excluded); to improve any other AI model with its
  output; in violation of any law; to harm yourself or others; to exploit or harm minors; to spread
  false information meant to harm others or influence elections; for fake online engagement; to
  defame or harass; for malware; to spread personal information to harm others; to publish
  machine-generated content without saying it is machine-generated; to impersonate someone; **to make
  high-stakes automated decisions in domains that affect an individual's safety, rights or wellbeing
  (including medicine/health)**; in a way that disrespects social ethics of other regions; for
  violent extremism; to discriminate; to exploit vulnerable groups; for military purposes; **for the
  unauthorized or unlicensed practice of any profession, including medical/health practice**.
- **YanoljaNEXT-Rosetta-4B (Gemma Terms of Use s.3.2 and the Gemma Prohibited Use Policy; used only
  in the VI⇄KO "Chính xác" mode):** for anything the Gemma Prohibited Use Policy forbids, including
  illegal activity, harm to minors, harassment or discrimination, privacy violations, malware,
  claiming generated content was made by a human, impersonation without disclosure, misleading claims
  of expertise in health, **the unauthorized or unlicensed practice of any profession, including
  medical/health practice, and automated decisions in domains that affect people's rights or
  well-being, such as healthcare** (ai.google.dev/gemma/prohibited_use_policy, s.2.2, 3.1–3.6).
- **Supertonic 3 (OpenRAIL-M, Attachment A):** to violate laws; to exploit or harm minors; to generate
  or spread false information meant to harm others; to spread personal information that could harm
  someone; to publish machine-generated content without disclosing it; to defame or harass; to
  impersonate people without consent; for fully automated decisions that adversely affect legal
  rights; to discriminate (social behaviour, predicted traits, protected characteristics); to exploit
  vulnerable groups; **to provide medical advice or interpret medical results**; for administration
  of justice, law enforcement or immigration decisions.

MediVoice Edge translates what a clinician or patient says; it does not give advice, interpret results
or make decisions. The translation screen does not yet label each output as machine-generated (only
the model status panel says "Dịch máy"); section 7 of the selection document lists this and the other
residual risks.

## 4. Required notices and attributions

- **Tencent HY:** "Tencent HY is licensed under the Tencent HY Community License Agreement, Copyright ©
  2025 Tencent. All Rights Reserved. The trademark rights of "Tencent HY" are owned by Tencent or its
  affiliate." (also in `models/mt/gguf/hy-mt1.5-1.8b/NOTICE.txt`). MediVoice Edge is built by the
  MediVoice Edge team (OneVoice AI Challenge 2026 entrant); **Tencent is not affiliated with,
  associated with, sponsoring or endorsing it.** The model file is unmodified.
- **Gemma / YanoljaNEXT-Rosetta-4B-2511:** "Gemma is provided under and subject to the Gemma Terms of
  Use found at ai.google.dev/gemma/terms." The accurate VI⇄KO mode uses YanoljaNEXT-Rosetta-4B-2511 by
  Yanolja NEXT Co., Ltd. (fine-tuned from google/gemma-3-4b-pt), quantised to GGUF Q4_K_M by
  mradermacher; text in `models/mt/gguf/rosetta-4b-2511/NOTICE.txt`.
- **Parakeet-TDT-0.6B-v2:** English speech recognition uses "parakeet-tdt-0.6b-v2" by NVIDIA,
  licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/), converted to ONNX and
  quantized to INT8 by the sherpa-onnx project. Changes: ONNX export and INT8 quantization (upstream);
  no further change.
- **SenseVoice-Small:** Chinese and Korean speech recognition uses SenseVoice-Small by Alibaba Group
  (FunAudioLLM, https://github.com/FunAudioLLM/SenseVoice), FunASR Model Open Source License v1.1;
  ONNX/INT8 export by the sherpa-onnx project.
- **Piper vi_VN-vais1000-medium:** trained on the VAIS-1000 Vietnamese Speech Synthesis Corpus,
  CC-BY-4.0 (https://ieee-dataport.org/documents/vais-1000-vietnamese-speech-synthesis-corpus).
- **Piper en_US-john-medium:** trained on public-domain LibriVox recordings (MODEL_CARD in rhasspy/piper-voices).
- **VinAI Translate v2:** © VinAI Research, AGPL-3.0; upstream copyright notices are kept.
- **Be Vietnam Pro:** © 2021 The Be Vietnam Pro Project Authors, SIL OFL 1.1.

## 5. Data

- `data/phase3_sample/` (VI-EN, `vi_zh/`, `vi_ko/`): OneVoice AI Challenge 2026 Round 3 sample sets
  published by the organizers (Saigon AI Hub), used to reproduce the benchmarks; `vi_zh/samples.jsonl`
  and `vi_ko/samples.jsonl` are also used by `configs/pairs.yaml` as style examples for HY-MT
  (never returned as answers; `memory.exact: false`).
- `data/phrasebook/phrasebook.json`, `configs/medical_terms/drug_lexicon.json`, hotword lists and
  `data/challenge/drugs/*.jsonl`: written by the team, same license as this repository.
- `data/health/samples/`: synthetic images rendered by `src/health/synth_lcd.py` (our own work).
  `data/health/real_photos.jsonl` lists Wikimedia Commons photos by URL with their licenses
  (`data/health/SOURCES.md`); the photos themselves are not redistributed.
- Camera pulse (rPPG, POS method, `web/src/health/rppg.ts`) and the personal-baseline trend engine
  (`src/health/trend.py`) are ported from AstroVitals, the team's own project.
