# MediVoice Edge

> **Bản công khai để chỉnh giao diện (UI/UX).** Bắt đầu từ [`HUONG_DAN_UI_THAI.md`](HUONG_DAN_UI_THAI.md): cách chạy
> giao diện với server giả lập, chỗ cần sửa và cách gửi lại. Bản này không có model, không có dữ liệu thi của Ban tổ chức,
> tài liệu nộp thi (`docs/submission/`) và trang hướng dẫn kí hiệu, nên vài liên kết bên dưới sẽ không mở được.

Phiên dịch giọng nói y khoa **chạy offline hoàn toàn trên một laptop Windows (chỉ CPU)**. Bài dự thi
OneVoice AI Challenge 2026 (Saigon AI Hub × Qualcomm), Vòng 3 (Prototype).

- **Phiên dịch là tính năng chính.** Bác sĩ/điều dưỡng nói tiếng Việt, người bệnh nói tiếng Anh,
  tiếng Trung (phổ thông) hoặc tiếng Hàn, hoặc ngược lại. Ba cặp: **VI⇄EN** (đo kỹ nhất), **VI⇄ZH**, **VI⇄KO**.
  Bản dịch chỉ được đọc ra sau khi qua **cổng an toàn** (số, liều, đơn vị, phủ định, tên thuốc).
- **Sức khỏe · Trạm Xa** (phụ trợ): chụp màn hình máy đo huyết áp → đọc SYS/DIA/mạch offline →
  người dùng xác nhận/sửa → lưu và phân loại theo ESH 2023; nhận số đo qua Bluetooth (tùy chọn);
  xu hướng so với mức thường ngày của chính người đó (port từ dự án AstroVitals). **Không phải thiết bị y tế.**
- **Học câu cơ bản** (phụ trợ): 138 câu dùng ở phòng khám × 4 ngôn ngữ (có pinyin / romanization),
  nghe bằng giọng TTS offline, "Nói theo" để ghi âm và chấm độ giống.

Lúc chạy không gọi cloud hay API nào; máy chủ web chỉ nghe ở `127.0.0.1`, giao diện không tải font
hay script từ mạng.

---

## 1. Kiến trúc

```
 Microsoft Edge (chế độ app, không thanh địa chỉ)
        │  HTTP + SSE, 127.0.0.1:8765          (giao diện React dựng sẵn: web/dist)
        ▼
 Máy chủ web FastAPI  ── src/web  (.venv) ─────────────────────────────────────────────────
   DesktopController: micro, Silero VAD tách câu, half-duplex, phát âm thanh, nạp file WAV
   TTS: Piper (en, vi dự phòng), MeloTTS (zh), Supertonic 3 (ko)
   Trạm Xa: OCR ảnh máy đo (OpenCV), SQLite cục bộ, BLE (bleak) · Học câu: sổ tay câu
        │ stdin/stdout JSON                          │ stdin/stdout
        ▼                                            ▼
 Worker mô hình (medivoice_desktop_app.py --worker)  Server VieNeu-TTS (.venv-tts)
   LID whisper-tiny → ASR theo ngôn ngữ              scripts/vieneu_tts_server.py
   → sửa tên thuốc → MT → cổng an toàn              (giọng Việt; tách môi trường vì xung đột
                                                      phiên bản thư viện với .venv)
```

Luồng một câu: **micro 16 kHz → VAD → nhận ngôn ngữ trong cặp → ASR → sửa thuật ngữ thuốc →
MT (+ n-best sửa lỗi khi cổng an toàn chặn) → cổng an toàn → TTS phát theo từng mệnh đề**.
Chi tiết tiến trình, luồng dữ liệu và vị trí từng bước kiểm tra an toàn:
[`docs/submission/ARCHITECTURE_2026-11.md`](docs/submission/ARCHITECTURE_2026-11.md).

### Mô hình (tất cả chạy CPU, INT8 hoặc Q4)

| Khâu | Ngôn ngữ | Mô hình | Đĩa | Giấy phép |
|---|---|---|---:|---|
| Tách câu | mọi | Silero VAD v6.2 (ONNX) | 2 MB | MIT |
| Nhận ngôn ngữ | mọi | whisper-tiny (CTranslate2, chạy INT8) | 75 MB | MIT |
| ASR | vi | gipformer-65M-rnnt INT8 (sherpa-onnx) + hotword tên thuốc | 74 MB | MIT |
| ASR | en | Parakeet-TDT-0.6B-v2 INT8 (sherpa-onnx) + hotword tên thuốc | 631 MB | CC-BY-4.0 (ghi công NVIDIA) |
| ASR | zh, ko | SenseVoice-Small INT8 2024-07-17 (sherpa-onnx) | 228 MB | FunASR Model License v1.1 |
| ASR dự phòng | vi / en | PhoWhisper-small / distil-small.en (faster-whisper INT8) | 240 / 164 MB | BSD-3 / MIT |
| MT | vi→en, en→vi | VinAI Translate v2 (CTranslate2 INT8, beam 5) | 2 × 420 MB | AGPL-3.0 |
| MT | vi⇄zh (+ câu vi⇄ko có tên thuốc) | Tencent HY-MT1.5-1.8B Q4_K_M (llama.cpp) + glossary thuốc + câu mẫu làm ví dụ văn phong | 1,08 GB | Tencent HY Community License |
| MT | vi⇄ko, chế độ **Nhanh** (mặc định) | NLLB-200 distilled 1.3B (CTranslate2 INT8, beam 2) + hậu xử lý 해요체 | 1,40 GB | CC-BY-NC-4.0 (phi thương mại) |
| MT | vi⇄ko, chế độ **Chính xác** (Cài đặt; chỉ nạp khi chọn) | YanoljaNEXT-Rosetta-4B-2511 Q4_K_M (llama.cpp) + hậu xử lý 해요체 | 2,49 GB | Gemma Terms of Use |
| TTS | vi | VieNeu-TTS v3 Turbo INT8 + MOSS codec | 285 MB | Apache-2.0 |
| TTS | vi (dự phòng) | Piper `vi_VN-vais1000-medium` | 60 MB | CC-BY-4.0 |
| TTS | en | Piper `en_GB-cori-high` (nữ) / `en_US-john-medium` (nam) | 109 / 64 MB | Public domain / public domain |
| TTS | zh | MeloTTS zh_en (VITS) | 182 MB | MIT |
| TTS | ko | Supertonic 3 INT8, 5 bước | 139 MB | OpenRAIL-M |

Tổng thư mục `models/` của gói: **≈ 8,3 GB** (19 mục trong `scripts/fetch_models.py --package-paths`, gồm cả
Rosetta-4B 2,49 GB cho chế độ Chính xác tiếng Hàn).
Trong cặp VI⇄ZH/VI⇄KO, `configs/pairs.yaml` khai báo PhoWhisper-small cho phía tiếng Việt mặc định và cho phép
chạy qua ASR tiếng Việt của app (`gipformer`). Nguồn, revision, SHA-256, điều kiện giấy phép
và phương án đã loại: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md),
[`docs/submission/MODEL_SELECTION_AND_LICENSES.md`](docs/submission/MODEL_SELECTION_AND_LICENSES.md).

---

## 2. Hai cách giám khảo đánh giá ↔ giao diện

App mở thẳng vào **Phiên dịch**. Chọn cặp ngôn ngữ ở đầu màn hình; cặp chưa nạp xong mô hình hiện
"đang chuẩn bị".

| Cách đánh giá của BTC | Trong app | Ghi chú |
|---|---|---|
| **Từng câu** (nói từng câu, hoặc đưa file WAV) | Chế độ **Từng câu**: giữ nút lớn / `F1` / giữ `Space` để nói, hoặc gõ câu rồi `Enter`. Tự dừng khi hết tiếng, tự dịch, tự phát sau cổng an toàn (xác nhận tay là một tùy chọn). | Mỗi lượt hiện thời gian đo được của từng khâu. |
| — theo lô file | **Nạp file WAV**: chọn một/nhiều file hoặc cả thư mục → chạy lần lượt qua đúng worker của app → bảng kết quả (văn bản nguồn, bản dịch, kết quả cổng an toàn, `asr_ms`, `mt_ms`, `tts_first_ms`, `total_ms`) → **Xuất CSV**. | `total_ms` = ASR + MT + tới mẫu âm thanh đầu tiên. |
| **Hội thoại liên tục 30 phút** | Chế độ **Hội thoại liên tục**: một nút Bắt đầu/Dừng. App nghe rảnh tay, tự tách câu (im lặng 900 ms, kéo tới 1600 ms khi câu rõ ràng còn dở), tự nhận ngôn ngữ nào trong cặp đang được nói, dịch và đọc; mỗi câu xong thành một thẻ lớn. | Half-duplex: khi app đang đọc bản dịch thì không bắt đầu câu mới (tránh dịch lại tiếng loa). Bộ nhớ cố định trong phiên dài. |
| **Một người nói đoạn dài 2–5 phút** | Chế độ **Đoạn dài**: giải mã lại vùng chờ bằng transducer, chấm xác suất hết câu từ ngữ cảnh từ vựng + dấu câu + khoảng lặng (`src/pipeline/longform/`), dịch câu tạm (`provisional`) rồi chốt/sửa một lần (`final`/`revised`). | Tránh cắt vụn khi lấy hơi 0,3–0,8 s giữa câu và tránh gộp khi nối sát hai câu 0,1–0,3 s; xuất `.txt` song ngữ. |
| **Đọc kịch bản 30 phút & đối chiếu điểm** | Nút **Xuất phiên** trên màn hình **Hội thoại** và **Từng câu**: tải CSV (UTF-8 BOM, mở đúng tiếng Việt trong Excel) và JSON gồm câu nghe được, bản dịch, trạng thái an toàn và thời gian từng khâu. | Kịch bản đọc ~150 lượt khoa nội trú: [`KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.md`](docs/submission/KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.md); chấm tự động bằng `scripts/score_session_scenario.py` đối chiếu `data/scenarios/inpatient_30m_150turns_ref.jsonl`. |

Phím tắt: `F1`/`Space` nói · `F2` đổi chiều · `F3`/`Enter` dịch chữ gõ · `Esc` dừng/hủy · `Ctrl+M` đổi
Từng câu → Hội thoại → Đoạn dài (cũng có trong nút **Phím tắt** của màn hình Phiên dịch). Bản dịch bị chặn hiện dấu **"ĐÃ CHẶN · KHÔNG PHÁT"** và không được đọc; cảnh báo
nhẹ hiện màu hổ phách và vẫn được đọc.

Bằng chứng từng lượt: `logs/benchmark/turns_YYYYMMDD.jsonl` (đặt `MEDIVOICE_LOG_TEXT=0` để không ghi
văn bản lâm sàng). Màn hình **Cài đặt** là nơi duy nhất đổi cặp ngôn ngữ (Việt ⇄ Anh / Trung / Hàn),
chế độ dịch tiếng Hàn (Nhanh / Chính xác), giọng đọc, tự đọc và âm báo cấp cứu (lưu ở
`logs/web/settings.json`); phần **Hệ thống** bên dưới hiện trạng thái mô hình, độ trễ đo được trong
phiên, trạng thái offline.

Ảnh giao diện: [`docs/submission/ui/`](docs/submission/ui/).

---

## 3. Cài đặt và chạy (Windows 10/11 x64)

Yêu cầu: CPU x86-64 có AVX2 (≥ 4 nhân), **16 GB RAM** (đề xuất; worker một cặp VI⇄ZH/KO Nhanh ~2,4–2,8 GB,
VI⇄KO Chính xác ~4,9 GB, VieNeu thêm ~1,5 GB), Microsoft Edge (có sẵn trên Windows), micro và loa.
Ổ đĩa: gói nén offline ~8,9 GB; sau giải nén và chạy cài đặt cần ~12 GB trống.

**Từ gói offline trên máy khác** (không cần Python sẵn, không cần mạng, không cần quyền Admin):
giải nén `MediVoiceEdge_<version>_win64_offline.zip` (kèm sẵn Python 3.12 portable trong `runtime\python`,
toàn bộ `wheelhouse\` và 19 mô hình), rồi bấm đúp:

1. `CAI_DAT.bat` — chạy **một lần đầu** để dựng `.venv`, `.venv-tts` từ `wheelhouse\` (pip `--no-index`),
   kiểm tra mô hình và tự kiểm tra (~6 phút trên Ryzen 5 + SSD).
2. `Run_MediVoice.bat` — các lần mở sau chỉ cần bấm file này.
3. `MediVoice_KiemTra.bat` — tự kiểm tra bất cứ lúc nào: thư viện, SHA-256 mô hình, micro/loa (bíp thử),
   RAM, cổng, Edge, dịch thử VI→EN và đọc thử, chặn mạng trong lúc kiểm tra.

Thư mục giải nén có thể có dấu tiếng Việt và khoảng trắng (đã thử `D:\Bản Demo MediVoice\`): các thư viện
C++ chỉ mở được đường dẫn ANSI (espeak-ng, bộ đọc hotword/lexicon của sherpa-onnx) nhận đường dẫn tương đối
ASCII qua `src/pipeline/native_path.py`. Gói kèm VC++ runtime cạnh `runtime\python\python.exe` cho máy
chưa cài VC++ Redistributable.

Hướng dẫn đầy đủ bằng tiếng Việt (kiểm tra mic/loa, xử lý lỗi thường gặp, quay demo kịch bản 30 phút):
[`HUONG_DAN_CAI_DAT_VA_SU_DUNG.md`](HUONG_DAN_CAI_DAT_VA_SU_DUNG.md).

**Từ repo** (cần Python 3.12 và mạng một lần để tải wheel + mô hình):

```powershell
powershell -ExecutionPolicy Bypass -File setup_windows.ps1        # tạo .venv, .venv-tts, tải mô hình đã ghim revision
Run_MediVoice.bat
```

`Run_MediVoice.bat` đặt `HF_HUB_OFFLINE=1`, chạy `python -m src.web --open` và mở Edge ở chế độ app.
Cửa sổ console hiện thời gian từng khâu; đóng nó để tắt app. Cổng khác: `set MEDIVOICE_WEB_PORT=8766`.

**Chế độ giả lập giao diện (không nạp mô hình)**: `.venv\Scripts\python.exe -m src.web --fake --open`.
Mọi kết quả trong chế độ này được ghi rõ là giả lập.

Mô hình: `scripts\fetch_models.py --list` (có/thiếu, dung lượng), `--verify` (SHA-256 của file đã ghim).
Giao diện được dựng sẵn trong `web/dist` (có trong git); chỉ cần Node 24 + pnpm nếu sửa giao diện:
`cd web && pnpm install && pnpm build`.

Đóng gói cho giám khảo: `build_offline_package.ps1 -DryRun` (liệt kê nội dung + dung lượng, không copy),
rồi `build_offline_package.ps1 -Version v2.0.0 -SkipWheels -OutDir E:\` (kiểm tra SHA-256 mô hình, chỉ lấy
wheel đúng file lock, chặn dữ liệu cá nhân, đổi .bat/.ps1 sang CRLF, kiểm tra danh mục zip64).

---

## 4. Kết quả

### 4.1 Kết quả đo trên laptop (máy rảnh)

Máy: Ryzen 5 5500U (6 nhân/12 luồng), 16 GB RAM, Windows 11, chỉ CPU, model chạy offline
(`HF_HUB_OFFLINE=1`), không chạy tác vụ nặng nào khác. Ngày đo 13/11/2026.

| Cặp, chiều | n | BLEU / chrF | ASR p50 | MT p50 | TTS âm thanh đầu p50 | Máy xử lý (ASR+MT+TTS đầu) p50 / p95 | RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| VI → EN | 100 | 36.22 / 55.90 | 265 ms | 277 ms | 129 ms | **0.69 / 1.10 s** | worker 2.5 GB + TTS 1.5 GB |
| EN → VI | 100 | 40.12 / 59.46 | 611 ms | 551 ms | 318 ms | **1.48 / 2.31 s** | như trên |
| VI → ZH | 60 | 34.51 / 34.91 | 108 ms | 2042 ms | 574 ms | **2.67 / 4.30 s** (p90) | 2.8 GB |
| ZH → VI | 60 | 32.93 / 58.01 | 112 ms | 1190 ms | 269 ms | **1.78 / 2.86 s** (p90) | 2.5 GB |
| VI → KO · Nhanh ¹ | 90 | 15.26 / 24.35 | 112 ms | 885 ms | 826 ms | **1.67 / 3.01 s** (p90) | 2.4 GB |
| KO → VI · Nhanh ¹ | 90 | 16.69 / 35.09 | 194 ms | 890 ms | 337 ms | **1.52 / 2.00 s** (p90) | 2.4 GB |
| VI → KO · Chính xác ¹ | 90 | **18.57 / 30.05** | 112 ms | 1679 ms | 929 ms | **2.71 / 3.76 s** (p90) | 4.9 GB |
| KO → VI · Chính xác ¹ | 90 | **21.72 / 42.91** | 194 ms | 1391 ms | 353 ms | **2.07 / 3.68 s** (p90) | 4.8 GB |
| VI ⇄ EN, hội thoại liên tục 30 phút | 240 câu | 0 lỗi, 0 bị chặn, 8 cảnh báo | 431 ms | 376 ms | 494 ms | **1.30 / 2.28 s** (max 2.96) | app 3.5 → 3.9 GB sau 30 phút |

- Lệnh: VI⇄EN `scripts\benchmark_btc_samples.py --auto-lang` (worker thật, tự nhận ngôn ngữ, 2 × 100 câu
  BTC; bằng chứng `data/reports/final_20261113/`); VI⇄ZH/KO `scripts\eval_pairs.py --directions <d>
  --limit 60 --tts-n 20` (+ `--vi-asr app` cho chiều VI→, tức ASR tiếng Việt gipformer như trong app;
  bằng chứng `data/reports/final_20261113_pairs/`). Độ trễ ZH/KO: TTS đo trên 20 câu đầu, cột cuối là p90.
- "Máy xử lý" = từ lúc có trọn câu âm thanh tới khi có âm thanh dịch đầu tiên. Khi nói trực tiếp phải cộng
  thêm thời gian app chờ im lặng để biết câu đã hết: 0,9 s (tối đa 1,6 s khi câu còn dở).
- MT của VI⇄ZH gồm 2 lần dịch (có ví dụ văn phong + bản đối chứng để chặn lỗi "ví dụ chiếm quyền"); VI⇄KO dịch
  một lần bằng NLLB-200 1.3B (chế độ **Nhanh**, mặc định) hoặc YanoljaNEXT-Rosetta-4B-2511 Q4_K_M (chế độ **Chính xác**).
- ¹ VI⇄KO đo ngày 13–14/11 trên **tập TEST** để riêng (90 câu chỉ số lẻ của bộ BTC; DEV = 90 câu chỉ số chẵn dùng để chọn hệ),
  `scripts\eval_pairs.py --split test --mode fast|accurate --tts-n 20` (+ `--vi-asr app` cho VI→KO), bằng chứng
  `data/reports/pairs/20261113_viko_modes/`. Máy **không rảnh** lúc đo (tiến trình huấn luyện dự án khác chạy song song).
  Trước khi chuẩn hoá đầu vào ASR (chiều 13/11), chế độ Nhanh đạt 12.55 / 22.02 (VI→KO) và 16.52 / 34.90 (KO→VI).
- Hội thoại 30 phút: web app thật (`python -m src.web --mic-replay`), micro được thay bằng phát lại 200 WAV
  BTC xen kẽ Việt/Anh (lặp lại), nên phần tách câu từ micro không nằm trong phép đo này (đo riêng ở 4.2).
  240 lượt trong 30 phút, nhận đúng ngôn ngữ 240/240, tiến trình không lần nào dừng; RAM toàn app tăng
  ~0,4 GB trong 30 phút. Bằng chứng `data/reports/final_20261113_soak30/`.
- EV-2748 trong bộ BTC gần như im lặng (đỉnh 0,007): ASR trả rỗng, câu đó tính là không dịch.
- Trên bộ BTC VI⇄ZH/KO câu tham chiếu giữ chữ số; VI⇄EN tham chiếu viết số bằng chữ.

### 4.2 Độ chính xác đã đo (có điều kiện kèm theo)

| Hạng mục | Kết quả | Điều kiện / lưu ý |
|---|---|---|
| ASR tiếng Việt, 100 WAV BTC | WER **1,23 %** (PhoWhisper-small trước đây 4,66 %) | WER chuẩn hóa (số viết thành chữ, bỏ dấu câu); đo lại 13/11 sau khi xóa quy tắc riêng cho câu mẫu BTC (trước đó 1,10 %) |
| ASR trên giọng thật (người dùng, 90 câu × 3 lần, 13,4 phút, đi buồng bệnh) | WER 3,29 % (vi) / 4,19 % (en); nhận đúng ngôn ngữ **269/270** | 12 câu vi để riêng: WER 2,0 % (phần lớn do người đọc lệch kịch bản); bản fine-tune bằng giọng này không được dùng vì làm BTC và tên thuốc kém đi (mục 9 ASR_RESULTS) |
| ASR tiếng Anh, 100 WAV BTC | WER **11,34 %** (distil-small.en 14,30 %) | câu EV-2748 gần như im lặng, tính vào mọi mô hình |
| VI→EN, WAV → ASR → MT, 100 câu BTC | BLEU **37,55** (trần với văn bản chuẩn 41,39) | chấm kiểu BTC (chữ thường, bỏ dấu câu); sau khi xóa 48 quy tắc sửa chữ viết riêng cho câu mẫu BTC (trước đó 37,88) |
| EN→VI, WAV → ASR → MT, 100 câu BTC | BLEU **39,72** | |
| Nhận ngôn ngữ trong cặp vi-en | 200/200 câu BTC; 58/60 câu tiếng Anh giọng Việt | câu giọng Việt là giọng TTS, không phải người thật |
| Tách câu Hội thoại (luồng 30 câu × 6, ngừng giữa câu 0,2–0,8 s) | precision 0,86 / recall 0,92, 0 lần gộp | âm thanh BTC ghép có nhiễu nền |
| Tách câu & dịch **Đoạn dài** (`tol = ±0,4 s`, nghỉ giữa câu 0,2–0,8 s, nối câu 0,1–0,8 s) | F1 ngắt câu: `btc_vi` **0,623** (chỉ khoảng lặng: 0,364), BLEU **30,91** vs 28,45; `btc_en` **0,618** vs 0,234, BLEU **40,45** vs 38,73; bài đọc thật 3,8 phút (`user_vi`): F1 **0,852**, WER **5,13 %**, RTF **0,043** | Bộ kết hợp từ vựng + dấu câu + khoảng lặng giảm cả lỗi cắt vụn lẫn gộp câu và giảm trễ dịch p90 3,8–6,2 s so với chỉ dựa vào khoảng lặng (`LONGFORM_RESULTS_2026-11.md`) |
| VI→ZH / ZH→VI, WAV → ASR → MT, 60 câu | BLEU 34,51 / 32,93 | n nhỏ; câu mẫu làm ví dụ văn phong (leave-one-out) + chặn ví dụ chiếm quyền |
| VI→KO / KO→VI, WAV → ASR → MT, 90 câu TEST, chế độ **Nhanh** | BLEU 15,26 / 16,69 (chrF 24,35 / 35,09; COMET-22 **85,93 / 82,56**) | NLLB-200 1.3B; chuẩn hoá văn bản ASR (`vi_lead_comma`, `vi_question_hint`, `ko_join_syllables`) + xác minh lại LID Hàn cho clip ngắn: trước đó 12,55 / 16,52. Từ văn bản chuẩn: 19,20 / 17,31 |
| VI→KO / KO→VI, WAV → ASR → MT, 90 câu TEST, chế độ **Chính xác** | BLEU **18,57 / 21,72** (chrF 30,05 / 42,91; COMET-22 **88,45 / 87,07**) | Rosetta-4B; EOU → âm thanh đầu p50 2,71 / 2,07 s (Nhanh 1,67 / 1,52 s), RSS tiến trình ~4,9 / 4,8 GB (Nhanh ~2,4 GB). Chọn trên DEV + xác nhận TEST, chi tiết `PAIRS_RESULTS_2026-11.md`. Tham chiếu tiếng Việt của bộ Kor có nhiễu |
| Tên thuốc đúng sau ASR + sửa thuật ngữ | vi 29,1 % · en 71,8 % | bộ thử tự tạo, giọng TTS; ngưỡng chỉnh trên chính bộ này → lạc quan |
| MT giữ đúng tên thuốc (văn bản chuẩn) | VI→EN 151/151 · EN→VI 78/78 | không đổi BLEU 200 câu BTC (600/600 bản dịch giống hệt) |
| OCR máy đo huyết áp | đúng cả 3 số: **69,0 %** trên 42 ảnh thật held-out (tâm thu + tâm trương 83,3 %); 86,3 % trên 300 ảnh tổng hợp | 2 bộ đọc (xử lý ảnh + PP-OCRv4) phải khớp mới báo "cao": 12/12 lần "cao" đúng; ảnh chụp cả máy từ xa còn yếu (43,8 %) |

Nguồn: [`ASR_RESULTS_2026-11.md`](docs/submission/ASR_RESULTS_2026-11.md),
[`LONGFORM_RESULTS_2026-11.md`](docs/submission/LONGFORM_RESULTS_2026-11.md),
[`PAIRS_RESULTS_2026-11.md`](docs/submission/PAIRS_RESULTS_2026-11.md),
[`MEDICAL_TERMS_RESULTS_2026-11.md`](docs/submission/MEDICAL_TERMS_RESULTS_2026-11.md),
[`HEALTH_STATION_2026-11.md`](docs/submission/HEALTH_STATION_2026-11.md).

### 4.3 Tái lập

```powershell
.venv\Scripts\python.exe scripts\benchmark_btc_samples.py                 # 200 WAV BTC qua đúng worker của app (VI⇄EN)
.venv\Scripts\python.exe scripts\eval_asr.py asr --presets gipformer-hot-spoken parakeet-hot-spoken --threads 4
.venv\Scripts\python.exe scripts\eval_asr.py e2e --auto-lang --tag router  # tự nhận ngôn ngữ, đường Hội thoại
.venv\Scripts\python.exe scripts\eval_longform.py eval --stream btc_vi --mt --mode all
.venv\Scripts\python.exe scripts\eval_longform.py eval-recording --wav data\user_recordings\longform\bao_passage_vi.wav --script data\user_recordings\longform\script_vi.json
.venv\Scripts\python.exe scripts\eval_pairs.py --split test --mode accurate --tts-n 20
.venv\Scripts\python.exe scripts\score_session_scenario.py --session session.json --scenario data\scenarios\inpatient_30m_150turns_ref.jsonl --out data\reports\scored_session
.venv\Scripts\python.exe scripts\eval_drug_terms.py btc --direct --tag after
.venv\Scripts\python.exe -m src.health.eval_ocr --n 300
.venv\Scripts\python.exe -m pytest -q                                      # cần requirements-dev.txt
```

Toàn bộ lệnh của từng thí nghiệm nằm ở cuối mỗi tài liệu kết quả. Kết quả ghi vào `data/reports/`
(không đưa vào git). Khi máy bận, đặt `MEDIVOICE_MT_THREADS=1`.

### 4.4 Quay demo và tự chấm điểm

1. App: cặp **Việt ⇄ Anh**, **Phiên mới**, màn hình **Hội thoại** → **Bắt đầu nghe**. Hai người đọc bản in
   [`KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.html`](docs/submission/KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.html)
   (150 lượt, 9 cảnh, 59 % tiếng Việt, ước tính ~30 phút): mỗi lượt một câu, chờ app đọc xong bản dịch;
   app nghe sai thì đọc lại câu đó một lần rồi đi tiếp.
2. **Dừng** → **Xuất phiên** (có ở Hội thoại và Từng câu) → tải JSON + CSV (UTF-8 BOM cho Excel).
3. Chấm:
   `.venv\Scripts\python.exe scripts\score_session_scenario.py --session <file.json> --scenario data\scenarios\inpatient_30m_150turns_ref.jsonl --out data\reports\scenario_eval\demo_<ngày>`
   → `report.md`, `per_turn.csv`, `summary.json` (BLEU/chrF theo chiều, WER nghe, nhận ngôn ngữ, tách/gộp/sót câu,
   cổng an toàn, độ trễ p50/p95, các câu tệ nhất).
4. Chạy thử không cần người: `scripts\synth_scenario_audio.py` (đọc kịch bản bằng giọng TTS của app) rồi
   `scripts\dryrun_scenario.py` (app thật ở cổng 8792, micro phát lại WAV, tắt loa, xuất phiên, chấm). Lần chạy thử
   15/11 (52 câu đầu, giọng tổng hợp): khớp 52/52, BLEU 47,2, chrF2 65,8, WER 0,9 %, nhận ngôn ngữ 100 %,
   `total_ms` p50 1,55 s / p95 2,13 s. Chi tiết: [`VIDEO_DEMO_PLAN.md` mục 6](docs/submission/VIDEO_DEMO_PLAN.md).

---

## 5. Giới hạn (nói thẳng)

- **VI→ZH chậm hơn mục tiêu 2 s**: máy xử lý mất ~2,7 s (p50) vì HY-MT sinh từng token trên
  CPU và dịch 2 lần để chặn lỗi; cộng 0,9 s chờ hết câu khi nói trực tiếp (mục 4.1). VI⇄EN, ZH→VI và
  VI⇄KO (NLLB, ~1,9–2,0 s p50 đo khi máy có tải) quanh hoặc dưới 2 s phần máy xử lý.
- **Câu mẫu BTC (VI⇄ZH/KO) chỉ là ví dụ văn phong cho HY-MT, không bao giờ là đáp án**:
  `configs/pairs.yaml` đặt `memory.exact: false`, nên app không trả bản tham chiếu khi câu nói trùng
  câu mẫu; mỗi câu nhận 2 cặp câu mẫu gần nhất làm ngữ cảnh, và một câu trùng nguyên văn câu mẫu
  không bao giờ được đưa chính câu mẫu đó làm ví dụ (`skip_identical`).
- **Flash cache VI⇄EN**: 3 trong 62 câu khẩn cấp dựng sẵn trùng câu mẫu BTC ("anh đã uống thuốc gì
  chưa", "anh giải thích lại chậm hơn được không", "have you taken any medication"). Đây là câu phòng
  khám phổ biến, được giữ có chủ ý; với 3 câu này app trả bản dịch đã duyệt sẵn chứ không qua MT.
- ASR tiếng Anh còn WER ~11 %; câu trả lời rất ngắn và tiếng Anh giọng Việt vẫn có thể bị nhận nhầm ngôn
  ngữ (2/60 trên giọng TTS). Hai người nói liền mạch không ngừng (khoảng lặng < 1 s) có thể bị gộp câu.
- Tên thuốc qua ASR còn yếu (tiếng Việt 29,1 % trên giọng tổng hợp đọc kiểu Việt hóa); trên giọng thật mới có vài câu thuốc trong bộ ghi âm đi buồng.
- VI⇄KO: BLEU thấp (15–22 từ audio) một phần vì tham chiếu nhiễu. Chế độ Nhanh (NLLB) không ép được thuật
  ngữ (câu có tên thuốc chuyển sang HY-MT ở cả hai chế độ); chế độ Chính xác (Rosetta-4B) tốt hơn rõ nhưng chậm
  hơn ~1 s và tốn thêm ~2,5 GB RAM; điểm rất cao của Rosetta trên câu mẫu BTC có thể một phần do trùng dữ liệu
  huấn luyện (không kiểm chứng được).
- Trạm Xa: OCR đúng đủ 3 số ở 69 % ảnh thật held-out (42 ảnh), chưa thử bằng webcam/điện thoại với máy đo thật; BLE chưa thử với thiết bị thật;
  đo mạch bằng camera (rPPG) chỉ mang tính tham khảo. Phân loại huyết áp theo một lần đo, không chẩn đoán.
- Giấy phép: NLLB-200 (VI⇄KO Nhanh) là CC-BY-NC-4.0, chỉ dùng phi thương mại; Rosetta-4B (VI⇄KO Chính xác)
  theo Gemma Terms of Use, chính sách cấm "hành nghề y không phép" và "quyết định tự động trong y tế". HY-MT không được dùng ở EU/Anh/Hàn Quốc và
  chính sách sử dụng cấm "hành nghề y" và "quyết định tự động rủi ro cao trong y tế"; Supertonic 3
  (OpenRAIL-M) cấm "đưa lời khuyên y tế". Xem mục rủi ro trong
  [`MODEL_SELECTION_AND_LICENSES.md`](docs/submission/MODEL_SELECTION_AND_LICENSES.md).
- Đây là công cụ hỗ trợ giao tiếp, không thay phiên dịch viên y khoa có chứng chỉ.

---

## 6. Cấu trúc repo

```
src/web/                 máy chủ FastAPI, SSE, Đoạn dài, xuất phiên CSV/JSON, nạp file WAV, Trạm Xa / Học câu
src/desktop/             DesktopController, client worker, ghi âm, log từng lượt
src/pipeline/            ASR (asr/), LID, Đoạn dài (longform/), MT (VinAI CT2), cặp ZH/KO (pairs/),
                         thuật ngữ thuốc (medical_terms/), cổng an toàn, flash cache, TTS, client VieNeu
src/health/              OCR máy đo huyết áp, phân loại ESH 2023, SQLite, BLE, xu hướng cá nhân
web/                     mã nguồn giao diện React (web/src) và bản dựng sẵn (web/dist)
configs/                 pipeline_config.yaml, pairs.yaml, medical_terms/ (từ điển thuốc, hotword)
data/phrasebook/         sổ tay 138 câu × 4 ngôn ngữ
data/scenarios/          kịch bản nội trú 30 phút (~150 lượt) kèm bản dịch chuẩn để chấm điểm tự động
data/phase3_sample/      mẫu BTC (VI-EN; vi_zh, vi_ko: samples.jsonl làm ví dụ văn phong cho HY-MT)
data/challenge/drugs/    bộ thử tên thuốc (văn bản; âm thanh tổng hợp tạo lại bằng eval_drug_terms.py synth)
scripts/                 tải mô hình, đánh giá ASR/MT/Đoạn dài, chấm điểm kịch bản, server VieNeu
docs/submission/         kết quả đo, kiến trúc, giấy phép, kịch bản bản đọc chữ to, ảnh giao diện
runtime/python/          CPython 3.12 portable cho gói cài đặt offline (không nằm trong git)
medivoice_desktop_app.py điểm vào của worker mô hình (--worker)
```

Mô hình không nằm trong git: có sẵn trong gói offline, hoặc `scripts/fetch_models.py` tải lại đúng revision.

## 7. Giấy phép

Mã nguồn: **AGPL-3.0** (`LICENSE`), vì app phân phối VinAI Translate v2 (AGPL-3.0); người nhận gói có
toàn bộ mã nguồn, kể cả mã giao diện `web/src`. Mỗi mô hình giữ giấy phép riêng, kèm ghi công bắt buộc:
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Đây là kiểm kê kỹ thuật, không phải tư vấn pháp lý.
