# Chạy MediVoice Edge (web app) trên bo RB3 Gen 2

App web, mô hình, mic và loa chạy trên bo; laptop chỉ mở giao diện qua đường hầm SSH trên cáp USB-C.
Sổ tay đầy đủ có hình đầu cắm: artifact "Sổ tay kết nối RB3 Gen 2".

## Trên laptop (có mạng, một lần)

```powershell
.venv\Scripts\python.exe board\build_board_bundle.py --download   # thư viện aarch64 + Python portable vào ..\_tmp\board_wheels
.venv\Scripts\python.exe board\build_board_bundle.py --dry-run    # xem các phần và dung lượng
.venv\Scripts\python.exe board\build_board_bundle.py --out E:\    # ghi thẳng ra USB FAT32 (mỗi phần < 3,8 GB)
```

USB nhận: `MediVoiceEdge_<ngày>_<commit>_linux_aarch64_part1.tar`, `part2.tar`, `SHA256SUMS`,
`usb_net.sh`, `DOC_TRUOC.txt` (các lệnh trên bo, theo thứ tự).

## Trên bo (tài khoản ubuntu)

| Bước | Lệnh |
|---|---|
| Giải nén từ USB | xem `DOC_TRUOC.txt`; tạo lối tắt `~/medivoice` |
| Cài | `bash board/setup_board.sh` (`--skip-tts` bỏ giọng VieNeu, bớt 1,5 GB RAM) |
| Thử mic + loa | `.venv/bin/python board/shims/sounddevice.py --selftest` |
| Thử toàn tuyến, không mic | `bash board/smoke_board.sh` (`--pairs` thêm Trung, Hàn) |
| Mạng USB-C | `sudo bash ~/usb_net.sh` (mất khi khởi động lại) |
| Chạy app | laptop bấm đúp `Run_MediVoice_Board.bat`, hoặc trên bo `bash board/run_web.sh` |
| Dọn bo khi trả | `bash board/cleanup_board.sh` |

## Các file

- `build_board_bundle.py`: dựng gói, không chép tạm ra ổ laptop. `check_wheelhouse.py`: kiểm tra đủ thư viện cho Linux aarch64.
- `models_board.txt`: mô hình đưa lên bo (bỏ Rosetta-4B: chế độ tiếng Hàn "Chính xác" cần 4,9 GB RAM).
- `_env.sh`: ghim 4 nhân lớn, MT 2 luồng (đo trên bo 12/11), thời gian chờ dài hơn, một cặp ngôn ngữ một lúc, chọn đường âm thanh.
- `shims/sounddevice.py`: thay PortAudio bằng `pw-record`/`pw-play` (hoặc `parecord`/`pacat`, `arecord`/`aplay`).
  Chọn thiết bị bằng `MEDIVOICE_MIC` / `MEDIVOICE_SPEAKER`; `MEDIVOICE_AUDIO=portaudio` dùng PortAudio nếu bo có.
- `run_web.sh`, `smoke_board.sh`, `setup_board.sh`, `usb_net.sh`, `cleanup_board.sh`, `device_report.py`, `pin_cores.sh`.
- Ở gốc repo: `Run_MediVoice_Board.bat`, `requirements-board.txt`, `requirements-board.lock.txt`.

Đã kiểm trên laptop (03/12/2026): đủ thư viện aarch64 (79 + 82 gói), test bộ thay thế âm thanh, bộ ghi âm của
app chạy qua nó, cú pháp các script, cấu trúc tar. **Chưa chạy trên bo** và chưa chạy trong Linux aarch64 nào.
