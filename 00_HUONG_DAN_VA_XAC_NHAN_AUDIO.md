# MediVoice Edge · Field Testing ngày 05/12/2026

## Xác nhận khả năng xuất âm thanh

MediVoice Edge hỗ trợ xuất riêng **Input Audio Log** và **Output Audio Log** ngay trên màn hình **Phiên dịch**. Với lượt nói vào mic, WAV đầu vào chứa tiếng mà bộ thu của thiết bị đã nhận. Khi ứng dụng đọc bản dịch, WAV đầu ra chứa tín hiệu từ bộ tổng hợp giọng nói. Hai file dùng chung mã lượt để BGK có thể nghe và đối chiếu. Gói cập nhật cũng bao gồm công cụ Eval của Vòng 3.

## Chạy bài kiểm tra trên màn hình Phiên dịch

1. Mở **Cài đặt** và chọn cặp ngôn ngữ. Vào **Phiên dịch → Từng câu**, chọn đúng chiều trên màn hình. Với ba cặp Việt–Anh, Việt–Trung và Việt–Hàn, chạy lần lượt hai chiều của từng cặp. Sử dụng số câu do BGK giao tại chỗ.
2. Bấm **nút tròn hình micro**, đọc một câu vào mic của thiết bị rồi dừng. Có thể giữ **Space** trong khi nói và thả ra khi hết câu. Chờ ứng dụng đọc xong bản dịch trước khi bắt đầu lượt tiếp theo để tiếng loa không lọt vào mic của lượt kế tiếp.
3. Sau câu thử đầu tiên, mở **Xuất âm thanh**. Tại dòng mang nhãn **Micro**, tải **WAV đầu vào** và **WAV tiếng dịch**, nghe mỗi file một lần. Nếu lượt hợp lệ mới hiển thị bản dịch chữ, dùng **Phát lại** để tạo giọng đọc. Khi giao diện yêu cầu đối chiếu, chỉ chọn **Tôi đã đối chiếu · phát** sau khi đã thực hiện bước đó. Lượt bị chặn phát vẫn có thể có tiếng mic và được ghi trạng thái tương ứng.
4. Cuối mỗi chiều, mở **Xuất âm thanh**, chọn kiểu gói rồi bấm **Tải ZIP**. Tên gói chứa ngày giờ Việt Nam và kiểu xuất. Chọn **Xuất CSV / JSON** nếu cần lưu văn bản của phiên. Xuất văn bản trước khi bấm **Phiên mới**. Khi bắt đầu chiều tiếp theo, bấm **Phiên mới** rồi chọn lại chiều dịch. Các ZIP của các chiều có thể có cùng mã `TURN_0001`, nên giữ chúng trong thư mục riêng.
5. Để lấy lại âm thanh đã lưu, mở **Xuất âm thanh → Phiên âm thanh** và chọn thời điểm phiên cần tải. Tệp được tải về thiết bị đang mở trình duyệt. Nếu dùng màn HDMI và muốn lưu trực tiếp trên laptop, mở cùng giao diện RB3 qua đường hầm SSH ở mục dưới.

**Chọn Từng câu** cho danh sách các câu độc lập. Cách này giữ một câu đề và hai file đối chiếu trong cùng một lượt. **Đoạn dài** phù hợp khi BGK yêu cầu đọc liền mạch và muốn đánh giá cả khả năng tự tách câu.

## Xuất cả cuộc hội thoại, từng câu hoặc cả hai

Trong **Phiên dịch → Hội thoại** hoặc **Đoạn dài**, kết thúc ghi và chờ ứng dụng đọc xong. Bấm **Xuất âm thanh**, chọn phiên theo ngày giờ Việt Nam (GMT+7). Ở **Phạm vi**, chọn cả phiên hoặc lần ghi cần xuất. Mỗi lần ghi mới có nhãn chế độ và thời điểm. Các phiên cũ vẫn xuất được theo phiên.

| Nội dung gói ZIP | File nhận được |
|---|---|
| **Từng câu** | WAV đầu vào và WAV tiếng dịch theo từng lượt. Tên file có thời gian, chiều dịch và mã lượt để đối chiếu. |
| **Cả chuỗi** | Một WAV ghép các đoạn đầu vào và một WAV ghép các đoạn tiếng dịch, theo đúng thứ tự và theo nguồn có dữ liệu. |
| **Cả chuỗi và từng câu** | Cả WAV từng lượt và WAV cả chuỗi trong cùng ZIP. |

Chuỗi ghép chèn khoảng nghỉ 0,25 giây giữa hai đoạn liên tiếp của cùng nguồn. Để xem thời điểm ghi của từng lượt, tra `manifest.csv`. Với lượt gõ chữ hoặc bị chặn phát, nguồn thiếu để trống. Chọn **Kèm bản chép lời và bản dịch (CSV)** nếu cần văn bản, sau đó bấm **Tải ZIP**. Các liên kết bên cạnh từng lượt cho phép tải riêng một WAV.

Trong gói mới, `sequence/` chứa WAV cả chuỗi. Khi xuất từng câu, `input_audio/` chứa tiếng đầu vào và `output_audio/` chứa tiếng dịch. Đối với các gói đã tải trước bản cập nhật, bảng đối chiếu là `audio_index.csv`.

## Mở WAV ngay trên Ubuntu của RB3

Mở **Files** trên màn HDMI, nhấn **Ctrl+L**, nhập `/home/ubuntu/medivoice/WAV_Phien_Dich` rồi nhấn **Enter**. Mỗi lượt ghi mới lưu tiếng mic và tiếng dịch vào thư mục của chế độ đang dùng, khi từng nguồn đã có WAV.

| Chế độ Phiên dịch | Thư mục trên bo |
|---|---|
| Từng câu | `/home/ubuntu/medivoice/WAV_Phien_Dich/01_Tung_cau` |
| Hội thoại | `/home/ubuntu/medivoice/WAV_Phien_Dich/02_Hoi_thoai` |
| Đoạn dài | `/home/ubuntu/medivoice/WAV_Phien_Dich/03_Doan_dai` |

Để lưu theo bài thi, mở **Phiên dịch → Xuất âm thanh**, chọn phiên, phạm vi và kiểu xuất, rồi bấm **Lưu WAV trên RB3**. Ứng dụng hiện đường dẫn thư mục con vừa lưu. Dùng **Cả chuỗi và từng câu** để lấy cả hai WAV ghép cùng các WAV từng lượt. Tiếng đầu vào và tiếng dịch nằm ở các tệp riêng. Với lượt cũ chưa ghi chế độ, chỉ đánh dấu tùy chọn đưa vào thư mục đang chọn khi bạn biết lượt đó thuộc bài thi nào.

## Thi khi laptop tắt Wi-Fi và lấy kết quả sau buổi thi

Trên bo của đội, web và các mô hình chạy ngay trên RB3. Màn HDMI mở `http://127.0.0.1:8765/#/dich`. Mic và loa cắm vào bo. Máy ghi từng lượt xuống `/home/ubuntu/medivoice/logs/translation_audio/`. Bạn có thể tắt Wi-Fi laptop trước khi bắt đầu và thao tác suốt buổi bằng chuột, màn HDMI của bo. Duy trì nguồn điện của RB3 cho tới khi câu cuối đã đọc xong và bộ đếm WAV đã cập nhật.

- **Lấy log bằng cáp khi laptop vẫn tắt Wi-Fi.** Giữ dây Prolific nối RB3 với laptop của đội. Khi kết thúc, đóng PuTTY nếu đang mở COM3 rồi chạy `Lay_log_RB3.bat` trên laptop. Chọn **1** cho từng câu, **2** cho cả chuỗi, hoặc nhấn **Enter** để lấy cả hai. Công cụ lưu các phiên mới hoặc đã thay đổi vào `D:\QBao projects\Onevoice\Field_Testing_Logs` và mở thư mục đó. Nếu cổng UART đang ở màn đăng nhập, mở PuTTY COM3 tại 115200, 8N1, đăng nhập `ubuntu` trên bo, để dấu nhắc trống rồi đóng PuTTY để nhường cổng cho công cụ.
- **Lấy nhanh nhiều WAV sau buổi thi.** Khi laptop và bo lại cùng mạng nội bộ, chạy `Lay_log_RB3_qua_mang.bat` trên laptop của đội. Công cụ chuyển dữ liệu qua SSH vào cùng thư mục. Các phiên được ghi trên bo từ lúc thi có thể lấy sau. Với cáp COM3 ở 115200 baud, một phiên lớn có thể mất nhiều phút để chuyển; thời gian thu và dịch trong buổi thi độc lập với việc tải sau đó.
- **Chép ra USB ngay tại bo.** Cắm USB lưu trữ vào RB3, chạy `lsblk -o NAME,SIZE,LABEL,MOUNTPOINTS` để xem điểm gắn USB. Chạy hai lệnh dưới trong terminal trên RB3. Thay `/media/ubuntu/TEN_USB` bằng đúng điểm gắn vừa thấy. Cắm USB sang laptop, mở các ZIP theo mã phiên.

```bash
cd /home/ubuntu/medivoice
python3 scripts/field_testing/export_translation_offline.py list
python3 scripts/field_testing/export_translation_offline.py export --all --layout both --dest '/media/ubuntu/TEN_USB'
```

Sau khi lấy log về laptop, mở ZIP, tìm mã lượt trong `manifest.csv` rồi nghe hai WAV đầu vào và tiếng dịch cùng mã. Chọn phiên đúng giờ thi để gửi cho BGK. Việc nhận ZIP về laptop không xóa bản ghi trên bo.

## Cài bản cập nhật

Chọn ZIP theo hệ điều hành. Đây là gói cập nhật cho bộ cài Vòng 3 đã có mô hình. Với RB3 mới, chuẩn bị bộ nền theo `RB3_Cai_moi/RB3_CAI_MOI.md` ở thư mục bàn giao Field Testing, sau đó áp dụng ZIP RB3 cuối cùng. Tệp `SHA256SUMS.txt` đặt cạnh hai ZIP cho phép đối chiếu khi tải xuống.

### RB3 đã cài MediVoice

Lưu `MediVoice_Eval_RB3_PhienDich_Audio_2026-12-05.zip` trong thư mục Downloads của laptop Windows. Kết thúc và xuất phiên đang thử trước khi khởi động lại ứng dụng. Trên laptop nối cùng mạng với bo của đội, mở PowerShell và chạy từng dòng sau. Tài khoản trên bo viết thường là `ubuntu`.

```powershell
$Patch = Join-Path "$env:USERPROFILE\Downloads" 'MediVoice_Eval_RB3_PhienDich_Audio_2026-12-05.zip'
Get-FileHash -Algorithm SHA256 -LiteralPath $Patch
scp.exe "$Patch" 'ubuntu@172.25.196.161:/home/ubuntu/'
ssh.exe -t ubuntu@172.25.196.161
```

Nếu dùng bo khác, thay địa chỉ `172.25.196.161` bằng IP thực của bo đó. Trong Bash của RB3, kiểm tra bộ nền, kiểm tra ZIP và giải nén trực tiếp vào thư mục ứng dụng.

```bash
cd /home/ubuntu/medivoice && test -x .venv/bin/python && test -f board/run_web.sh && python3 -m zipfile -t /home/ubuntu/MediVoice_Eval_RB3_PhienDich_Audio_2026-12-05.zip && python3 -m zipfile -e /home/ubuntu/MediVoice_Eval_RB3_PhienDich_Audio_2026-12-05.zip .
```

Nếu app đang mở từ terminal, dừng launcher cũ bằng Ctrl+C trong terminal đó. Với một terminal trên **màn hình HDMI**, chạy lệnh sau để mở backend rồi truy cập `http://127.0.0.1:8765/` bằng trình duyệt trên bo. Máy đã có dịch vụ `medivoice-web` chạy sẵn cần khởi động lại dịch vụ đang quản lý app trước khi mở lại trang.

```bash
cd /home/ubuntu/medivoice && bash board/run_web.sh
```

Để điều khiển cùng app và tải ZIP xuống **laptop**, mở thêm cửa sổ PowerShell chạy lệnh dưới, giữ cửa sổ mở rồi truy cập `http://127.0.0.1:8770/`. Nếu đường hầm trên laptop đã mở, dùng ngay địa chỉ này.

```powershell
ssh.exe -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8770:127.0.0.1:8765 ubuntu@172.25.196.161
```

### Máy Windows đã cài MediVoice

Đóng app sau khi xuất phiên. Lưu ZIP Windows vào Downloads. Trên laptop của đội, chạy trong PowerShell như sau. Với máy khác, đặt `$App` bằng thư mục chứa `Run_MediVoice.bat` của bộ cài Vòng 3.

```powershell
$App = 'D:\QBao projects\medivoice-edge-submission'
$Patch = Join-Path "$env:USERPROFILE\Downloads" 'MediVoice_Eval_Windows_PhienDich_Audio_2026-12-05.zip'
if (!(Test-Path -LiteralPath (Join-Path $App 'Run_MediVoice.bat'))) { throw 'Kiểm tra lại thư mục MediVoice' }
Get-FileHash -Algorithm SHA256 -LiteralPath $Patch
Expand-Archive -LiteralPath $Patch -DestinationPath $App -Force
& (Join-Path $App 'Run_MediVoice.bat')
```

**Đầu mối kỹ thuật** — Trịnh Quốc Bảo · 0372971575 · bao.trinh271207@hcmut.edu.vn
