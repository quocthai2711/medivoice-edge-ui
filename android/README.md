# MediVoice cho máy tính bảng Android (thử nghiệm)

App chạy **offline hoàn toàn trên máy tính bảng**: micro, nhận giọng, dịch, giọng đọc đều trên máy.
Giao diện là đúng bản web của laptop (build riêng ra `web/dist-android`, có Vivi, phụ đề toàn màn hình,
câu gốc chữ lớn); một máy chủ nhỏ viết bằng Kotlin trong app trả lời các API của màn **Phiên dịch**
và màn **Người Điếc** (kí hiệu VSL · ASL qua camera trước). **Học câu cơ bản** và **Sức khỏe · Trạm Xa**
chạy đúng mã Python của laptop (`src/web/learn_*.py`, `health_adapter.py`, `src/health/`) trong một
CPython nhúng (Chaquopy, Python 3.10); micro, nhận giọng, giọng đọc và Bluetooth là của app Android
(`PyBridge.kt`, `Ble.kt`, `python/mv_bridge.py`).

| Phần | Trên tablet | Ghi chú |
|---|---|---|
| Nhận giọng | sherpa-onnx 2.0.1: gipformer 65M (vi), Parakeet TDT 0.6B (en), SenseVoice (zh, ko) | cùng model với laptop |
| Nhận dạng ngôn ngữ (Hội thoại) | Whisper tiny (sherpa-onnx) | |
| Dịch | HY-MT1.5-1.8B Q4_K_M qua llama.cpp (b13171), greedy | dùng cho cả 3 cặp; laptop dùng VinAI cho Việt⇄Anh |
| Giọng đọc | Supertonic 3 (vi, en, ko), MeloTTS (zh) | |
| Kí hiệu (Người Điếc) | MediaPipe hand + pose, ONNX Runtime Web, model VSL (1.084 từ) và ASL (316 kí hiệu) | chạy trong WebView, cùng file model với laptop (`Sign.kt` phục vụ) |
| Phiếu tóm tắt · QR · cảnh báo cấp cứu | `src/clinical` (visit_summary, summary_qr, emergency) + từ điển thuốc `configs/medical_terms` | mã của laptop |
| Nạp file WAV | WAV/MP3/FLAC/OGG/M4A (giải mã bằng MediaCodec), tự nhận ngôn ngữ, dịch + kiểm tra an toàn số/liều/phủ định (`safety_guard`, chế độ cảnh báo), đọc, bảng thời gian, CSV | mã của laptop (`src/web/batch.py`) |
| Đoạn dài | micro liên tục hoặc file, tách câu theo từ + khoảng lặng (`src/pipeline/longform`), dịch từng câu, đọc, TXT, tóm tắt | mã của laptop, kèm mô hình ranh giới câu `src/pipeline/longform/data`; Silero VAD qua sherpa-onnx (`Vad.compute`, khung 64 + 512 mẫu). Bài đọc 176 s: 37 câu như laptop, xong trong 97 s |
| Học câu cơ bản | bài học, từ vựng, hội thoại mẫu, đọc mẫu (thường / chậm 0,75×), Nói theo + chấm điểm, hồ sơ người học, Câu của tôi | mã của laptop; tiến độ lưu trong bộ nhớ riêng của app |
| Sức khỏe · Trạm Xa | đọc ảnh máy đo huyết áp (OpenCV 4.5), phân loại, lưu số đo (SQLite), mức thường ngày / xu hướng, máy đo Bluetooth (huyết áp, nhịp tim, SpO2) | mã của laptop; chưa có "bộ đọc số thứ hai" PP-OCR (cần onnxruntime cho Python) |
| Giọng đọc tiếng Trung ngắn | Piper zh_CN xiao_ya cho câu 1–3 chữ Hán | MeloTTS đọc một âm tiết gần như câm (爸, 妈, 药); xem `Speech.kt` |
| Màn hình | Từng câu, Hội thoại, Đoạn dài, Nạp WAV, Người Điếc, Sức khỏe, Học câu, toàn màn hình, Vivi, Cài đặt | như laptop |

Chưa có trên tablet: cổng an toàn số/liều/phủ định ở **Từng câu / Hội thoại** (Kotlin; Nạp WAV và Đoạn dài
đã có vì chạy mã Python của laptop), bộ đọc số thứ hai PP-OCR.

## Build (laptop Windows)

Công cụ nằm ở `D:\QBao projects\_tools\android` (JDK 17, Android SDK 35, NDK 27, CMake, Gradle 8.11.1,
mã nguồn llama.cpp b13171). Build giao diện web cho tablet trước (`cd web; pnpm build:android`, ra
`web/dist-android`; không đụng `web/dist` mà app laptop đang chạy), rồi:

```powershell
$T="D:\QBao projects\_tools\android"; $env:JAVA_HOME="$T\jdk17"; $env:GRADLE_USER_HOME="$T\gradle-home"
cd android
& "$T\gradle-8.11.1\bin\gradle.bat" assembleDebug
```

APK: `android/app/build/outputs/apk/debug/app-debug.apk` (chỉ arm64, ≈80 MB).

Phần Python cần thêm một Python 3.10 trên laptop để build (Chaquopy dùng nó cài numpy / OpenCV cho
Android): `uv python install 3.10` với `UV_PYTHON_INSTALL_DIR=D:\QBao projects\_tools\uv-python`,
hoặc chỉ đường khác bằng `-PbuildPython=...`. Lần build đầu tải numpy 1.26.2 và OpenCV 4.5.1 từ
chaquo.com (có thể chậm; pip đã đặt thời gian chờ 180 s, thử lại 10 lần).

## Cài lên máy tính bảng

1. Trên tablet: Cài đặt › Thông tin › bấm 7 lần "Số hiệu bản tạo" › Tùy chọn nhà phát triển › bật **Gỡ lỗi USB**. Cắm cáp USB‑C vào laptop, đồng ý "Cho phép gỡ lỗi".
2. Cài app: `adb install -r android\app\build\outputs\apk\debug\app-debug.apk`
3. Mở app MediVoice một lần (app tạo thư mục, báo thiếu model).
4. Chép model (≈2,6 GB, gồm cả model kí hiệu): `powershell -ExecutionPolicy Bypass -File android\push_models.ps1`
5. Mở lại app, cho phép micro; lần đầu mở màn Người Điếc, cho phép camera; lần đầu quét Bluetooth
   ở Sức khỏe, cho phép "Thiết bị lân cận".

Model nằm ở `/sdcard/Android/data/vn.medivoice.edge/files/models/` (gỡ app là xóa luôn).
