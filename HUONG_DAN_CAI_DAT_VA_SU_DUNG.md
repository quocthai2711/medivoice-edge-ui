# Hướng dẫn cài đặt và sử dụng MediVoice Edge (Gói Offline Windows 10/11)

Gói này chạy **100 % offline trên máy tính Windows 10/11 (64-bit)**:
- **Không cần cài sẵn Python** (đã kèm sẵn Python 3.12 riêng trong `runtime\python`).
- **Không cần kết nối Internet** (đã kèm toàn bộ thư viện trong `wheelhouse\` và 19 mô hình AI trong `models\`).
- **Không cần quyền Quản trị viên (Admin)**.

---

## 1. Cấu hình máy khuyên dùng

- **Hệ điều hành**: Windows 10 hoặc Windows 11 (64-bit).
- **CPU**: x86-64 có AVX2 (Intel Core i5 thế hệ 8+ hoặc AMD Ryzen 5 trở lên).
- **RAM**: **16 GB** (chế độ Việt ⇄ Anh dùng ~4 GB; bật chế độ *Chính xác* tiếng Hàn dùng ~5 GB).
- **Ổ cứng trống**: tối thiểu **20 GB** lúc giải nén và cài đặt (file zip ~7,7 GB + thư mục sau khi cài ~10,5 GB); cài xong có thể xóa file zip.
- **Trình duyệt**: Microsoft Edge (có sẵn trên mọi máy Windows 10/11).
- **Thiết bị âm thanh**: Micro (micro laptop hoặc tai nghe/mic rời) và Loa/Tai nghe.

---

## 2. Cài đặt và mở ứng dụng (chỉ 2 bước)

### Bước 1 — Giải nén gói
1. Giải nén file `MediVoiceEdge_v2.0.0_win64_offline.zip` ra ổ đĩa còn nhiều chỗ trống, nên đặt đường dẫn ngắn gọn gần gốc ổ đĩa, ví dụ:
   `D:\MediVoiceEdge\` hoặc `C:\MediVoiceEdge\`
   Tên thư mục có dấu tiếng Việt hoặc khoảng trắng vẫn chạy được (đã thử `D:\Bản Demo MediVoice\`), miễn là đường dẫn **ngắn** (dưới ~60 ký tự).
   *(Mẹo: giải nén nhanh nhất bằng **7-Zip** hoặc **WinRAR**. Dùng `tar` thì mở CMD **ngay trong thư mục đích** rồi gõ `tar -xf "đường\dẫn\MediVoiceEdge_v2.0.0_win64_offline.zip"` — không dùng `tar -C` với thư mục có dấu tiếng Việt vì `tar.exe` của Windows không đọc được dấu trong tham số `-C`. Extract All của Windows Explorer cũng được nhưng chậm hơn nhiều với gói 8 GB.)*
2. Mở vào bên trong thư mục vừa giải nén (nơi có thấy file `CAI_DAT.bat` và `Run_MediVoice.bat`).

### Bước 2 — Chạy cài đặt một lần duy nhất
1. Bấm đúp **`CAI_DAT.bat`**.
   - Nếu Windows hiện bảng xanh *"Windows protected your PC"* (SmartScreen): bấm **More info** → **Run anyway**.
2. Chờ khoảng **5 – 10 phút** (máy thử Ryzen 5 + SSD: 6 phút) để trình cài đặt tạo 2 môi trường `.venv` và `.venv-tts` từ thư mục `wheelhouse\` (không dùng mạng), kiểm tra đủ 19 mô hình và chạy tự kiểm tra.
3. Khi màn hình hiện **`CAI DAT HOAN TAT!`**, bấm phím bất kỳ để đóng cửa sổ cài đặt.

### Tự kiểm tra (chạy tự động ở cuối `CAI_DAT.bat`, chạy lại lúc nào cũng được)
- Bấm đúp **`MediVoice_KiemTra.bat`**: kiểm tra thư viện, đủ 19 mô hình (so mã SHA-256), liệt kê
  micro / loa Windows đang dùng và **phát một tiếng bíp 1 giây** ra loa mặc định, kiểm tra RAM, cổng
  8765, Microsoft Edge, rồi **dịch thử một câu Việt → Anh hoàn toàn offline** (chặn mạng trong lúc kiểm tra).
- Dòng `[LOI ]` cho biết cần sửa gì; dòng `[CHU Y]` chỉ là lưu ý (ví dụ RAM còn trống ít).

### Mở ứng dụng cho các lần sử dụng sau
- Bấm đúp **`Run_MediVoice.bat`**.
- Một cửa sổ đen (Console máy chủ cục bộ `127.0.0.1:8765`) sẽ mở ra, nạp mô hình trong vài giây và tự mở giao diện **MediVoice Edge** trong cửa sổ Microsoft Edge.
- Nếu cửa sổ Edge chưa tự bật, mở trình duyệt vào địa chỉ: **`http://127.0.0.1:8765`**.
- **Lưu ý**: Không đóng cửa sổ đen trong lúc đang dùng; đóng cửa sổ đen khi muốn tắt hẳn ứng dụng.

---

## 3. Kiểm tra Micro và Loa trước khi quay Demo

1. **Kiểm tra quyền Micro của Windows**:
   - Vào **Settings** → **Privacy & security** → **Microphone**.
   - Bật **Microphone access = On** và **Let desktop apps access your microphone = On**.
2. **Chọn đúng thiết bị Thu / Phát mặc định**:
   - Bấm biểu tượng **Loa** ở góc phải dưới thanh Taskbar → kiểm tra đúng Loa ngoài (để cả người đọc và máy quay nghe rõ) và đúng Micro đang dùng.
   - Vào **System → Sound → Input**, nói thử một câu và nhìn thanh **Volume / Test your microphone** nhấp nháy.
   - Tránh đặt micro sát ngay trước loa ngoài ở mức âm lượng quá lớn; để âm lượng loa vừa nghe (50–70 %) để hết câu đọc của máy không dội ngược vào phòng.
3. **Thử nhanh trong MediVoice Edge**:
   - Ở màn hình **Từng câu**, bấm nút **Micro đỏ** (hoặc phím `F1`), nói *"Xin chào bác sĩ, hôm nay tôi hơi đau đầu"* rồi dừng lại → vòng sáng quanh nút micro rung theo giọng nói → sau ~1–1,5 giây app hiện câu nhận dạng, bản dịch tiếng Anh và tự đọc to qua loa.

---

## 4. Các chế độ chính để trình diễn (Demo)

| Chế độ | Khi nào dùng | Cách thao tác nhanh |
|---|---|---|
| **Từng câu** | Một người nói từng câu hoặc gõ chữ, hoặc nạp hàng loạt file WAV | `F1` (hoặc giữ `Space`) để nói · `F2` đổi chiều dịch · `Enter` dịch câu gõ |
| **Hội thoại** | Hai người nói chuyện qua lại rảnh tay (ví dụ kịch bản 30 phút y tá – bệnh nhân) | Bấm **Bắt đầu nghe** (`F1`). App tự nhận tiếng Việt hay ngoại ngữ, dịch và đọc to. Bấm **Dừng** để mở **Phiếu tóm tắt kèm mã QR** |
| **Đoạn dài** | Bác sĩ / điều dưỡng giải thích liền mạch 2–5 phút (hoặc nạp file âm thanh dài) | Chọn ngôn ngữ người nói → bấm **Bắt đầu nghe** (hoặc **Nạp file** một bản ghi âm WAV/MP3 của bạn) |
| **Cài đặt** | Đổi cặp **Việt ⇄ Anh / Trung / Hàn**, chọn chế độ tiếng Hàn **Nhanh / Chính xác**, đổi giọng Nam / Nữ | Chế độ **Chính xác** tiếng Hàn dùng `Rosetta-4B` (~2 s/câu, tốn thêm ~2,5 GB RAM, dịch chuẩn hơn rõ rệt) |
| **Sức khỏe · Trạm Xa** | Chụp / tải ảnh màn hình máy đo huyết áp đọc số offline, phân loại ESH 2023 | Có sẵn ảnh mẫu trong `data\health\samples\` để thử ngay |
| **Học câu cơ bản** | 138 câu giao tiếp y tế × 4 ngôn ngữ, nghe mẫu & tập nói chấm điểm | Chọn bài học → bấm nghe mẫu → bấm **Nói theo** |

---

### Màn Người Điếc (kí hiệu) và bản quay kí hiệu

- Màn **Người Điếc** dùng model kí hiệu **bản đơn giản** (VSL 133, ASL 157 kí hiệu: chữ cái, số, gia đình, chào hỏi,
  giao tiếp, sinh hoạt, bệnh viện, cảm xúc). Chế độ **Tập kí**: chọn kí hiệu, xem hình hướng dẫn, kí thử trước camera.

## 5. Quy trình đọc kịch bản 30 phút, Xuất phiên và Chấm điểm

1. Mở kịch bản chữ to để đọc (chỉ có vai và câu thoại, không lẫn đáp án):
   - Mở bằng trình duyệt / in giấy A4: `docs\submission\KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.html`
   - Hoặc bản Markdown: `docs\submission\KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.md`
2. Trên app MediVoice Edge:
   - Vào **Cài đặt** kiểm tra cặp **Việt ⇄ Anh**, bật **Tự động phát giọng đọc**.
   - Quay lại **Phiên dịch**, bấm **Phiên mới** để làm sạch lịch sử, chuyển sang tab **Hội thoại** và bấm **Bắt đầu nghe**.
   - **Quy tắc đọc**: mỗi lượt đọc đúng 1 câu → **chờ app dịch và đọc xong bản dịch ra loa** → người tiếp theo mới đọc câu kế tiếp.
3. Kết thúc buổi đọc:
   - Bấm **Dừng** → bấm nút **Xuất phiên** trên màn hình **Hội thoại** (hoặc **Từng câu**) → tải cả **CSV (mở được bằng Excel)** và **JSON**.
   - File xuất được Edge lưu vào thư mục **Downloads / Tải xuống** của Windows (`%USERPROFILE%\Downloads`, tên `medivoice_session_<ngày giờ>.csv` / `.json`; xuất đoạn dài: `medivoice_doan_dai_...txt`; nạp hàng loạt WAV: `medivoice_batch_...csv`).
4. Chạy chấm điểm đối chiếu với đáp án chuẩn (`data\scenarios\inpatient_30m_150turns_ref.jsonl`):
   ```powershell
   .\.venv\Scripts\python.exe scripts\score_session_scenario.py --session "duong_dan\medivoice_session_....json" --scenario data\scenarios\inpatient_30m_150turns_ref.jsonl --out ket_qua_cham
   ```
   Script sẽ tự căn dòng (xử lý cả câu bị tách đôi, gộp hai câu, bỏ sót hay nói lặp lại) và xuất báo cáo `ket_qua_cham\report.md` + bảng Excel `ket_qua_cham\per_turn.csv` (BLEU/chrF theo chiều, WER/CER nghe, tỉ lệ đúng ngôn ngữ, lỗi ngắt câu, độ trễ và danh sách các câu điểm thấp nhất).

---

## 6. Xử lý các lỗi thường gặp

1. **Windows báo "Windows protected your PC" khi bấm `CAI_DAT.bat` hoặc `Run_MediVoice.bat`**:
   - Bấm **More info** → **Run anyway** (`CAI_DAT.bat` sẽ tự gỡ cờ chặn `Zone.Identifier` cho toàn bộ các file còn lại).
2. **`CAI_DAT.bat` báo lỗi đường dẫn quá dài (`No such file or directory` trong `site-packages`)**:
   - Do giải nén lồng nhiều tầng thư mục dài quá giới hạn 260 ký tự của Windows (`C:\Users\...\Downloads\MediVoiceEdge...\MediVoiceEdge...`).
   - **Cách sửa**: Dời thư mục ra gần gốc ổ đĩa như `D:\MediVoiceEdge` rồi chạy lại `CAI_DAT.bat`.
3. **Đã cài xong nhưng dời hoặc đổi tên thư mục**:
   - Cứ bấm đúp `Run_MediVoice.bat` bình thường — script sẽ tự cập nhật lại đường dẫn Python nội bộ trong `.venv\pyvenv.cfg`.
4. **Bấm nói nhưng thanh âm lượng không nhúc nhích / báo không tìm thấy Micro**:
   - Kiểm tra giắc cắm mic/tai nghe và quyền Microphone trong **Windows Settings → Privacy & security → Microphone**, sau đó tắt cửa sổ đen và mở lại `Run_MediVoice.bat`.
5. **Cổng `8765` đang bị ứng dụng khác chiếm**:
   - Mở CMD tại thư mục app và chạy:
     ```bat
     set MEDIVOICE_WEB_PORT=8770
     Run_MediVoice.bat
     ```
6. **Phần mềm diệt virus xóa / chặn file `.dll`, `.pyd` hoặc `python.exe`** (cài đặt báo lỗi `DLL load failed`, `Access is denied`):
   - Mở phần mềm diệt virus (Windows Security → Virus & threat protection → Protection history), khôi phục file bị chặn,
     thêm thư mục MediVoice vào **Exclusions**, rồi chạy lại `CAI_DAT.bat`.
7. **Máy không có Microsoft Edge**: app tự mở trình duyệt mặc định (Chrome / Firefox). Nếu không thấy cửa sổ nào,
   tự mở trình duyệt và vào `http://127.0.0.1:8765`. Cho phép trang dùng **Micro** khi trình duyệt hỏi.
8. **Đổi cặp ngôn ngữ**: vào **Cài đặt** → chọn **Việt ⇄ Anh / Trung / Hàn**. Lần đầu đổi cặp app nạp mô hình mới
   khoảng 10–40 giây (thanh trạng thái hiện "Đang nạp…"), các lần sau nhanh hơn.
9. **Đổi sang chế độ "Chính xác" tiếng Hàn bị chậm hoặc thiếu bộ nhớ**:
   - Đóng bớt các tab trình duyệt nặng (Chrome/YouTube) để còn trống ít nhất ~4 GB RAM; nếu máy thiếu RAM, hệ thống tự động quay về chế độ **Nhanh** (`NLLB-200 1.3B`) để không làm gián đoạn buổi khám.
