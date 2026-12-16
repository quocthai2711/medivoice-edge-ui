# MediVoice Edge – bản dành cho Thái (chỉnh UI/UX)

Mục tiêu: chỉnh giao diện và trải nghiệm trên **laptop, iPad, điện thoại (iOS và Android)** rồi gửi lại cho nhóm.

## Repo này có gì, không có gì

- Mã nguồn ngày 16/12/2026 (nhánh `ui/thai` của repo riêng của nhóm), không kèm lịch sử, **không có phần quay video kí hiệu**.
- **Không có** (cần thì xin nhóm gửi riêng):
  - model AI (nhận giọng nói, dịch, đọc, kí hiệu; vài GB);
  - dữ liệu thi của Ban tổ chức và tài liệu nộp thi (`data/phase3_sample/`, `docs/submission/`; vài liên kết trong `README.md` trỏ tới đó nên sẽ không mở được);
  - trang hướng dẫn kí hiệu `web/public/huong-dan-ki-hieu.html` (chứa khung xương người kí thật từ các bộ dữ liệu nghiên cứu, không được đăng công khai).

## Một giao diện cho mọi thiết bị

Toàn bộ giao diện là một web app (React + Vite) trong `web/`, chạy giống nhau ở mọi nơi:

| Thiết bị | Cách chạy giao diện |
| --- | --- |
| Laptop Windows | cửa sổ Microsoft Edge (`Run_MediVoice.bat`) |
| Máy tính bảng / điện thoại Android | WebView trong app `android/` (bản build `pnpm build:android` → `web/dist-android`) |
| iPad / iPhone | WKWebView trong bản iOS (thư mục riêng của nhóm, dùng cùng bản build `web/dist`) |

Sửa trong `web/src` là đổi cho tất cả. Chỗ hay sửa:

- `web/src/screens/`: từng màn hình (Phiên dịch, Hội thoại, Đoạn dài, Sức khỏe, Học, Người Điếc + Tập kí, Cài đặt).
- `web/src/styles/`: `base.css` (màu, chữ, nút), `responsive.css` (theo cỡ màn hình), `board.css` (màn 7" và 24"); `web/src/sign/sign.css` (màn Người Điếc).
- `web/src/i18n-dict.ts`: giao diện có 4 ngôn ngữ (Việt, Anh, Trung, Hàn). Thêm chữ tiếng Việt mới thì thêm một dòng ở đây.
- `DESIGN.md`, `PRODUCT.md`: hướng thiết kế và sản phẩm.
- Cỡ màn cố định để thử: thêm `?display=panel` (màn 7", 1280×720) hoặc `?display=board` (màn 24") vào địa chỉ.

## Chạy thử

Cần **Node.js 22+** với **pnpm**, và **Python 3.12**.

1. Server giả lập (không cần model, câu nói và bản dịch là dữ liệu mẫu), ở thư mục gốc của repo:

   ```bat
   python -m venv .venv
   .venv\Scripts\pip install -r requirements-ui.txt
   .venv\Scripts\python -m src.web --fake --port 8765
   ```

   (macOS: `python3 -m venv .venv`, rồi `.venv/bin/pip …` và `.venv/bin/python …`.)

2. Giao diện, tự tải lại khi sửa (cửa sổ dòng lệnh thứ hai):

   ```bat
   cd web
   pnpm install
   pnpm dev
   ```

   Mở `http://localhost:5178`. `pnpm dev` tự chuyển các lệnh `/api` sang server ở cổng 8765.

3. Thử trên iPad / điện thoại thật cùng Wi‑Fi: chạy `pnpm dev --host`, rồi trên máy kia mở `http://<IP của laptop>:5178`.
   Trên điện thoại, trình duyệt chỉ cho dùng camera và micro qua HTTPS hoặc trong app, nên phần camera (màn Người Điếc) thử trên laptop.

4. Trước khi gửi: `pnpm build` (có kiểm tra kiểu TypeScript) và `node --test web/tests/*.test.ts`.

Màn Người Điếc khi không có model sẽ hiện "Chưa có model nhận VSL trên máy này"; Tập kí khi không có trang hướng dẫn sẽ hiện
"Không tải được hướng dẫn". Muốn thử đủ thì xin nhóm: `web/public/huong-dan-ki-hieu.html` và các thư mục `models/mediapipe`,
`models/ort`, `models/sign` (đặt đúng chỗ trong repo; chúng đã nằm trong `.gitignore`).

## Gửi lại cho nhóm

- Fork repo này (hoặc xin quyền ghi), làm trên nhánh tên `ui/<việc>` và mở **Pull Request** vào `main`.
- Mỗi Pull Request một nhóm thay đổi, kèm ảnh chụp **trước / sau** ở ba cỡ: laptop 1366×768, iPad dọc 1024×1366, điện thoại 390×844.
- Không cần build lại `web/dist`: nhóm build khi gộp vào bản chính.
