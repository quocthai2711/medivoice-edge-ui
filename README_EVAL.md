# MediVoice Edge · Eval mode Vòng 3

**Bổ sung Field Testing ngày 05/12/2026.** Dùng chế độ `--mic` khi BGK nói vào microphone của thiết bị Windows. Mỗi lượt dịch thành công xuất hai file WAV có cùng mã lượt để BGK nghe và đối chiếu. Khi chấm bộ WAV do BTC cấp, dùng lệnh chạy theo `manifest.csv` ở phần dưới.

- Tên đội: MediVoice Edge (Trịnh Quốc Bảo)
- Cặp ngôn ngữ đăng ký: Tiếng Việt ⇄ Tiếng Anh (`vi2en`, `en2vi`). Cùng gói còn chạy được `vi2zh`, `zh2vi`, `vi2ko`, `ko2vi`.
- Cách đóng gói: cli (Windows x64)
- Thiết bị và hệ điều hành trong video demo: laptop MSI Modern 14 B5M, AMD Ryzen 5 5500U (6 nhân / 12 luồng, AVX2), RAM 16 GB, Windows 11 Home 10.0.26200, chỉ dùng CPU (không GPU, không NPU). Video có thêm phần chạy thử trên Qualcomm RB3 Gen 2 (QCS6490, Ubuntu 24.04) tại VNG Campus ngày 12/11/2026; gói eval này là bản Windows đã dùng cho phần demo chính.
- Để BGK sắp lịch chấm, lần tự kiểm thử ngày 28/11/2026 xử lý 200 câu VI⇄EN trong khoảng 10 phút trên laptop demo, gồm 9–10 phút xử lý và dưới 1 phút nạp mô hình. Cùng máy đó xử lý 360 câu VI⇄ZH trong khoảng 27 phút và 360 câu VI⇄KO trong khoảng 17 phút.

## Riêng cho gói CLI
- Thiết bị và hệ điều hành cần chuẩn bị: PC/laptop Windows 10 hoặc 11 x64, CPU x86-64 có AVX2 và ít nhất 4 nhân, RAM 16 GB, còn trống khoảng 21 GB trên ổ đĩa (gói nén 8,1 GB, sau khi giải nén và cài khoảng 12 GB). Không cần GPU, NPU, driver, mạng hay quyền quản trị. Đã thử trên Windows 11 Home 10.0.26200 (Ryzen 5 5500U, 16 GB).
- Có bước setup không, có cần quyền quản trị không: có, chạy `setup.bat` một lần (khoảng 6–9 phút; lần cài thử từ gói này mất 8,5 phút): dựng `.venv` và `.venv-tts` từ `wheelhouse\` bằng `pip --no-index`, kiểm tra SHA-256 của mô hình. Chạy offline, không cần quyền quản trị.

## Cài đặt

Giải nén gói eval Windows x64 vào thư mục ngắn, ví dụ `D:\MediVoiceEdge`. Nếu dùng gói tháng 11 kèm bản bổ sung Field Testing, chép nội dung bản bổ sung vào thư mục chứa `run_eval.bat`, giữ nguyên các thư mục con và cho phép cập nhật tệp trùng tên. Mở Command Prompt tại đây. Với bản cài mới, chạy `setup.bat` một lần.

## Field Testing với microphone

**Trong ứng dụng MediVoice**, mở **Eval Mode → Log âm thanh**, chọn **Tạo phiên mới**, chọn chiều dịch rồi bấm **Thu một lượt**. Nói vào mic của máy chạy ứng dụng. Từng lượt hiện hai nút nghe riêng cho tiếng mic và tiếng dịch. Bấm **Tải ZIP của phiên** sau khi lượt cuối hoàn tất.

**Từ Windows**, có thể nhấp đúp `MediVoice_Audio_Log.bat`, chọn **1** để ghi hoặc **2** để xuất ZIP của một phiên đã ghi hay một thư mục kết quả chấm theo manifest. Các lệnh dưới dùng cho Command Prompt.

1. Cắm mic vào máy chạy eval. Trong **Settings → System → Sound → Input**, chọn mic đó làm thiết bị đầu vào mặc định và thử nói để kiểm tra mức âm thanh. Lưu các phiên chấm vào một thư mục riêng, ví dụ `D:\FieldLogs`.
2. Chạy lệnh dưới đây cho chiều Việt → Anh. Có thể thay `vi2en` bằng `en2vi` cho chiều Anh → Việt.

   ```bat
   run_eval.bat --mic "D:\FieldLogs" vi2en
   ```

3. Khi ứng dụng nhắc, nhấn **Enter** rồi nói một câu vào mic. Dừng nói ở cuối câu. Sau lượt dịch thành công, ứng dụng lưu WAV và phát bản dịch qua loa mặc định. Đợi loa đọc xong trước khi bắt đầu lượt sau. Nhập `q` rồi nhấn **Enter** ở giữa hai lượt để kết thúc phiên.
4. Mở thư mục `session_…` vừa tạo trong `D:\FieldLogs`. Tìm mã lượt trong `result.csv`. Bảng dưới dùng ví dụ `MIC_0001`.

   | File trong thư mục phiên | Nội dung để BGK đối chiếu |
   |---|---|
   | `input_audio\MIC_0001.wav` | **Input Audio Log** · Tiếng người nói do mic của thiết bị thu trong lượt này. |
   | `output_audio\MIC_0001.wav` | **Output Audio Log** · Tiếng đọc bản dịch do ứng dụng tổng hợp cho cùng lượt. |

5. Kiểm tra mỗi dòng `ok` có đủ hai WAV cùng mã, nghe thử và đối chiếu với bản dịch ở cột `output_text`. Nếu một lượt lỗi, giữ các file đã ghi, xem trạng thái trong `result.csv` và chi tiết trong `log.txt`. Mỗi lần mở chế độ ghi sẽ tạo một phiên mới.

## Xuất ZIP để bàn giao

Dùng lựa chọn **2** trong `MediVoice_Audio_Log.bat` hoặc lệnh sau. Thay `TEN_THU_MUC_PHIEN` bằng tên phiên thực tế. Khi xuất kết quả chấm theo manifest, dùng đường dẫn thư mục kết quả ở đối số đó.

```bat
run_eval.bat --export "D:\FieldLogs\TEN_THU_MUC_PHIEN"
```

Theo mặc định, ZIP nằm cạnh thư mục vừa xuất. Để chọn nơi lưu, thêm đường dẫn ZIP làm đối số cuối. Trong ZIP, BGK mở `audio_index.csv` để tìm WAV đầu vào và WAV bản dịch cùng mã trong `input_audio\` và `output_audio\`. `result.csv` và `log.txt` đi kèm phục vụ đối chiếu các lượt lỗi và thành công.

## Chấm tự động theo manifest

```bat
run_eval.bat "D:\duong dan\input" "D:\duong dan\output"
```

Thư mục `input` chứa `manifest.csv` và `audio\`. Chọn thư mục `output` riêng cho bộ chấm. Với lượt thành công, `output\input_audio\<id>.wav` chứa bản sao WAV do BTC cung cấp và `output\audio\<id>.wav` chứa tiếng đọc bản dịch. Ghép hai file theo `id` trong `output\result.csv`. File đầu vào của chế độ này có nguồn là bộ WAV của BTC. Để thu giọng nói tại chỗ, dùng `--mic`.

Lệnh chạy hết manifest rồi thoát với mã 0. Nếu thiếu manifest, sai cột hoặc chưa cài đặt, lệnh trả mã khác 0. Tiến độ in ra theo từng câu (ví dụ `37/200 VE_0037 ok 1210 ms`).

## Hành vi của chế độ chấm theo manifest

- Chế độ này đọc WAV, lấy chiều dịch từ manifest và ghi âm thanh bản dịch ra đĩa. Pipeline dùng mô hình của bản demo v2.0.0. `setup.bat` kiểm tra SHA-256 của mô hình theo `scripts\fetch_models.py`.
  - ASR: gipformer-65M (vi), Parakeet-TDT-0.6B-v2 (en), SenseVoice-Small (zh, ko), sherpa-onnx INT8.
  - MT: VinAI Translate v2 (vi⇄en, CTranslate2 INT8, beam 5); HY-MT1.5-1.8B Q4_K_M (vi⇄zh); vi⇄ko dùng chế độ Chính xác YanoljaNEXT-Rosetta-4B Q4_K_M (chế độ dịch chính xác nhất có trong gói).
  - Cổng an toàn lâm sàng (số, liều, đơn vị, phủ định, tên thuốc) như trong app, chế độ cảnh báo.
  - TTS: VieNeu-TTS v3 Turbo (vi), Piper en_GB-cori-high (en, giọng nữ như trong video), MeloTTS (zh), Supertonic 3 (ko).
- Mô hình nạp một lần trước vòng lặp (khi đổi cặp ngôn ngữ thì nạp cặp mới trước câu đầu tiên của cặp đó, ngoài phần đo `duration_ms`). Mỗi câu dịch độc lập, không dùng ngữ cảnh câu trước.
- `duration_ms`: từ lúc bắt đầu đọc file WAV đầu vào tới lúc ghi xong file WAV đầu ra (ASR → MT → TTS → chuẩn hóa âm lượng → ghi file). Không gồm nạp mô hình, ghi `result.csv` và log.
- Mỗi câu tối đa 60 giây; quá giờ thì ghi `timeout`, khởi động lại worker nếu cần rồi chạy câu tiếp theo. File hỏng thì ghi `error` và chạy tiếp. Câu dài hơn 15 giây được cắt ở chỗ ngắt nghỉ thành các đoạn ≤ 14,5 giây (giới hạn một lượt nói của app) rồi ghép bản dịch.
- `output\STARTED` tạo khi bắt đầu lượt mới (khi đó chỉ xóa nội dung bên trong `output`, không xóa thư mục). Nếu đã có `STARTED` thì chạy tiếp từ `id` đầu tiên chưa có trong `result.csv`, giữ nguyên kết quả cũ, log ghi nối tiếp.
- `result.csv`: UTF-8 không BOM, LF, đúng header `id,status,output_text,message,duration_ms`; flush và fsync sau mỗi dòng; ô không có xuống dòng hay tab; `message` tối đa 200 ký tự (chi tiết lỗi nằm trong `log.txt`).
- WAV đầu ra: PCM 16-bit, mono, tần số gốc của giọng đọc (Piper 22,05 kHz, VieNeu 48 kHz, MeloTTS/Supertonic 44,1 kHz), chuẩn hóa về −23 LUFS (ITU-R BS.1770) và đỉnh không vượt −1 dBFS, không clipping.
- Không mở micro, không phát ra loa, không dùng mạng (các tiến trình của app trao đổi qua pipe; log giám sát socket lấy mẫu 2 giây/lần trong mọi lượt tự kiểm thử ghi nhận 0 socket), giữ máy không ngủ trong lúc chạy.

## Bản nộp tháng 11 và kết quả chấm thử theo manifest

- Gói eval Windows dùng cùng bộ mô hình với bản demo `MediVoiceEdge_v2.0.0_win64_offline.zip` (SHA-256 của bản demo là `f25eb20757e8b6d55a4c0517261a81c00f37abb0aa13398125234da9e595968b`).
- Thư mục `selftest_output\` của lần nộp tháng 11 lưu kết quả chạy offline ngày 28/11/2026 trên 200 câu observe data VI⇄EN theo manifest. Kết quả đạt 200/200 `ok`, mã thoát 0. Khi đó đội đã kiểm tra định dạng CSV, thứ tự các dòng, WAV đầu ra, trạng thái khi dữ liệu lỗi, chiều dịch ngoài danh sách và khả năng tiếp tục lượt chấm bị gián đoạn. Các file hậu kiểm của buổi Field Testing nằm trong thư mục phiên tạo bằng `--mic`.
- Để hẹn demo trực tiếp, liên hệ đội qua luồng email của BTC.
