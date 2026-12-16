# Kiểm chứng đo mạch bằng camera (Trạm Xa)

Mục tiêu: biết camera của app đo mạch sai bao nhiêu lần/phút so với một máy đo thật, và
ngưỡng chất lượng (0,35 / 0,6) có chặn được các lần đo sai hay không.

Công cụ: `scripts/rppg_validate.py`. Script chạy **đúng thuật toán của app**:
`src/health/rppg.py` là bản Python của `web/src/health/rppg.ts`, và `tests/test_rppg.py`
kiểm tra hai bản cho cùng kết quả (chạy bản TypeScript thật qua Node.js). Script không
đụng vào app, nên có thể chạy lúc app đang mở. Chỉ cần đóng màn hình đo mạch của app để
camera rảnh.

## Cần chuẩn bị

- **Máy kẹp ngón tay (SpO2)**: tốt nhất, vì đo cùng lúc với camera. Nếu không có thì
  dùng máy đo huyết áp (máy hiện số mạch), bấm đo ngay khi bắt đầu ghi.
- Ngồi nghỉ khoảng 1 phút trước mỗi lần đo.

## Ghi một lần đo (take)

```powershell
.venv\Scripts\python.exe scripts\rppg_validate.py record --person bao --light phong --activity nghi
```

1. Cửa sổ camera hiện khung oval và ô xanh (đúng vùng app lấy màu da). Đưa mặt vào oval.
2. Bấm **SPACE**. Giữ yên mặt 30 giây, không nói chuyện.
3. Đọc số mạch trên máy đo **lúc bắt đầu và lúc kết thúc**, rồi gõ vào cửa sổ lệnh, ví
   dụ `72 75`. Script lấy trung bình hai số. Gõ Enter trống để bỏ take đó.
4. Sau khi nhập xong, script mới in số đo của camera. Như vậy số camera không ảnh hưởng
   đến lúc bạn đọc máy đo.
5. Bấm SPACE để đo tiếp, Q để thoát.

Có thể ghi bằng điện thoại rồi nhập file vào:

```powershell
.venv\Scripts\python.exe scripts\rppg_validate.py import-video D:\clip.mp4 --ref 72 75 --person lan
```

## Nên đo những gì (khoảng 15-20 take)

| Nhóm | Số take | Gợi ý |
|---|---|---|
| Phòng đủ sáng, ngồi nghỉ | 6 | 2-3 người khác nhau, có người đeo kính |
| Ánh sáng yếu hoặc ngược sáng | 4 | `--light toi`, `--light nguoc_sang` |
| Mạch cao | 4 | Đi cầu thang hoặc nhảy tại chỗ 1 phút, `--activity sau_van_dong` |
| Không chuẩn | 3 | Mặt lệch khỏi oval, hơi cử động, nói chuyện (`--note ...`) |

Nhóm "không chuẩn" dùng để xem ngưỡng chất lượng có chặn được kết quả sai hay không.

## Xem kết quả

```powershell
.venv\Scripts\python.exe scripts\rppg_validate.py eval
```

Kết quả nằm ở `data/rppg_validation/report.md`, gồm:

- **app**: giống hệt app (ô cố định, 20 giây). Đây là con số để báo cáo.
- **app_30s**: cùng ô, cả 30 giây. Dùng để xem đo lâu hơn có chính xác hơn không.
- **skin**: chỉ lấy điểm ảnh màu da trong oval. Dùng để xem có nên sửa cách lấy vùng da
  trong app hay không.
- **Ngưỡng chất lượng**: sai số của các take được phép lưu và các take bị chặn, cùng số
  take được phép lưu mà lệch quá 10 lần/phút. Số này nên bằng 0.

Mốc tham khảo: thiết bị đo mạch thường được chấp nhận nếu sai trong khoảng ±5 lần/phút
hoặc ±10% (tùy tiêu chuẩn). Nếu MAE của biến thể "app" trên 5, hoặc có take lệch nhiều mà
vẫn được lưu, thì cần sửa trước khi giới thiệu tính năng này là "đo mạch".

## Dữ liệu cá nhân

Mỗi take lưu video khuôn mặt và số mạch trong `data/rppg_validation/<thời điểm>_<người>/`.
Thư mục này đã được thêm vào `.gitignore` và không bao giờ được tải lên. Xóa thư mục của
một take để bỏ take đó. Tham số `--person` chỉ là nhãn, không cần dùng tên thật.
