# Giao tiếp với người Điếc (camera kí hiệu VSL · ASL)

Màn hình **Người Điếc** (thanh bên trái, `#/ki-hieu`) là một màn hình dùng chung giữa người bệnh Điếc
và bác sĩ. Thiết kế lại ngày 13/12/2026 theo nhu cầu thật của người Điếc khi đi khám:

- **Lời bác sĩ thành chữ to** ngay khi nói (micro) hoặc gõ, dịch sang ngôn ngữ người bệnh đọc; không bắt
  người bệnh đọc khẩu hình. Từ chính của câu được tách thành thẻ ngắn để người đọc chữ chưa tốt vẫn bắt
  được ý.
- **Người bệnh kí trước camera** (model VSL hoặc ASL đã huấn luyện) hoặc **gõ chữ**; câu kí hiện thành
  chữ, người bệnh xem lại, sửa kí hiệu sai bằng gợi ý, rồi gửi; máy đọc to cho bác sĩ bằng tiếng Việt,
  Anh, Trung hoặc Hàn.
- **"Bạn đã hiểu chưa?"** dưới lời bác sĩ mới nhất (Đã hiểu / Chưa hiểu) — kiểm tra hiểu lại.
- **Thẻ cách dùng thuốc**: bác sĩ chọn số viên, buổi (sáng/trưa/chiều/tối, có hình), trước/sau ăn, số ngày;
  thẻ hiện bằng chữ người bệnh đọc (và tiếng của bác sĩ) — hiểu sai cách dùng thuốc là vấn đề người Điếc
  Việt Nam hay gặp nhất khi đi khám.
- **Không dựa vào âm thanh**: tin mới của bác sĩ được làm nổi bật bằng viền sáng.

Đã bỏ theo góp ý: phần dạy mẫu, đo độ chính xác, chạy thử mô phỏng, chọn tay thuận / chế độ kí (model tự
nhận tay thuận), 8 ô trả lời nhanh và bản đồ chỗ đau (người bệnh chỉ trực tiếp được).

Nguồn tìm hiểu: [VnExpress — Người điếc đi viện](https://vnexpress.net/nguoi-diec-di-vien-3987999.html)
(khoảng 1,3 triệu người Điếc, rất ít phiên dịch viên; không hiểu cách dùng thuốc; lỡ lượt vì bị gọi tên),
[tổng quan về cách bác sĩ giao tiếp với người Điếc](https://apps.asha.org/EvidenceMaps/Articles/ArticleSummary/5c158713-f4a7-ed11-8143-005056834e2b)
(ưu tiên phiên dịch viên, rồi chữ viết; đọc khẩu hình kém tin cậy),
[trải nghiệm người dùng ngôn ngữ kí hiệu ở cơ sở y tế](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11864532/),
[thiết kế cho người Điếc](https://smashingmagazine.com/2025/12/how-design-for-with-deaf-people) (mọi
thông báo âm thanh phải có dạng hình). App là trợ giúp, **không thay thế phiên dịch viên kí hiệu**.

## Model huấn luyện từ dữ liệu thật (13/12/2026)

App chạy một **model đã huấn luyện** cho VSL và ASL khi có
`models/sign/<gói>.onnx` (+ `<gói>.json`: nhãn, nhiệt độ xác suất, ngưỡng "không chắc", số đo).

| Bộ dữ liệu | Nội dung | Giấy phép | Dùng cho |
|---|---|---|---|
| [VieSign-10K](https://zenodo.org/records/23610105) | 10.515 video VSL, 3.659 kí hiệu; bộ chia khác người kí SI447 (447 kí hiệu, 25/13/12 người kí train/val/test) | CC BY 4.0 | VSL — số đo chính trên người kí chưa từng thấy |
| [VSL 102 lớp (SSTCN)](https://github.com/ThanhHai151/SIGN_LANGUAGE/releases/tag/sstcn-dataset-v1) | 47.643 chuỗi khung xương MediaPipe Holistic: chữ cái có dấu, số 1–10, thời gian, gia đình, nghề, sinh hoạt (Bác sĩ, Y tá, Ăn, Uống, Ngủ, Mệt…) | nguồn không ghi; chỉ dùng nghiên cứu | VSL — thêm chữ cái, số, từ thường ngày |
| [WLASL](https://huggingface.co/datasets/Voxel51/WLASL) (+ `WLASL_v0.3.json`) | ~11.900 video ASL, 2.000 kí hiệu | C-UDA, phi thương mại | ASL |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (khung xương MediaPipe Holistic: [SorensenAI/asl-citizen-poses](https://huggingface.co/datasets/SorensenAI/asl-citizen-poses); bộ chia gốc: [mage0001/ASLCitizen-3D](https://huggingface.co/datasets/mage0001/ASLCitizen-3D) `samples.csv`) | 83.399 video ASL, 2.731 kí hiệu, 52 người kí Điếc/khiếm thính; train/val/test **khác người kí** | Microsoft Research, nghiên cứu phi thương mại | ASL — model đang cài (bộ từ cốt lõi) |
| [VSL ISLR 100 từ](https://huggingface.co/datasets/Ytyx1994/vsl-islr-data) (PTIT AI Challenge) | 3.871 video VSL, 100 từ giao tiếp; chia theo nhóm video trùng | CC BY 4.0 (theo người đăng) | VSL — thêm từ giao tiếp thường ngày |

Quy trình (công cụ ở `scripts/sign/`, venv riêng có mediapipe 1.2.3 — cùng phiên bản với trình duyệt):

1. `extract_landmarks.py`: video → toạ độ tay + dáng người bằng đúng model của app (mỗi khung thứ hai,
   dáng người cách khung như trình duyệt).
2. `convert_vsl102.py` (bộ khung xương, đọc .npy bằng bộ giải mã chỉ cho phép mảng numpy),
   `make_index.py` (VieSign theo cột `split_signer_independent`, WLASL theo `WLASL_v0.3.json`),
   `combine_index.py` (gộp nhãn trùng giữa các bộ).
3. `train.py`: đầu vào 32 bước × 160 số (`features.py`, bản TS `web/src/sign/modelInput.ts`,
   kiểm thử khớp `web/tests/sign_parity.test.ts`); mạng tích chập thời gian + 2 tầng transformer;
   tăng cường xoay/co giãn/dịch, co giãn và cắt thời gian, rơi khung, mất tay, nhiễu, mixup;
   đo riêng từng nguồn (cả trong phạm vi lớp của chính bộ đó), hiệu chỉnh nhiệt độ và ngưỡng trên tập
   kiểm định, xuất ONNX vào `models/sign/`.
   Có GPU thì `--device cuda --workers <số CPU>` (tăng cường chạy song song); model lớn `--d 256 --blocks 6 --layers 3`.
   `convert_aslcitizen.py` (ASL Citizen từ khung xương có sẵn, `--core` để chỉ lấy bộ từ cốt lõi),
   `make_ptit_index.py` (VSL 100 từ), `ensemble.py --tta` (gộp model, đo kèm TTA như app),
   `benchmark.py` (so nhiều model trên cùng tập kiểm tra).
4. Trình duyệt chạy ONNX bằng onnxruntime-web (wasm CPU, phục vụ ngoại tuyến từ `models/ort/`); câu kí liền
   được tách bằng cách chấm mọi đoạn ứng viên trong một lần chạy model rồi Viterbi + ngữ cảnh.

### Kết quả đo (13/12/2026)

Hai model đang cài, đo trên tập kiểm tra chưa dùng khi huấn luyện, có TTA như app (clip + bản cắt 8% đầu/cuối):

| Gói | Bài kiểm tra | Đúng ngay | Trong 5 gợi ý |
|---|---|---|---|
| **ASL** — ASL Citizen, bộ từ cốt lõi 316 kí hiệu, ensemble 3 model (GPU Colab) | 4.907 clip của **người kí chưa từng gặp** (bộ chia gốc) | **90,3%** | 98,2% |
| **VSL** — ensemble 5 model, 1.084 kí hiệu | **toàn bộ** 2.813 clip kiểm tra, chọn trong cả 1.084 kí hiệu | **85,1%** | 93,3% |
| ″ | VieSign SI447: **12 người kí chưa từng gặp**, chọn trong 447 kí hiệu của bộ | 66,2% | 85,2% |
| ″ | VSL ISLR 100 từ, chọn trong 99 từ | 88,9% | 96,5% |
| ″ | VSL 102 lớp (tách theo video, không rõ người kí) | 99,2% | 100% |

Số ASL không có TTA (dữ liệu kiểm tra nằm trên Colab). Bộ từ ASL cốt lõi được chọn **trước khi** huấn luyện:
300 từ thông dụng nhất của WLASL có trong ASL Citizen, cộng các từ y tế của app (doctor, pain, medicine,
hospital, dizzy, pregnant…). Ngoài bộ từ này, người bệnh đánh vần hoặc gõ chữ.

**Benchmark VSL** (`scripts/sign/benchmark.py`, cùng tập kiểm tra, có TTA; chỉ số theo giao thức VieSign-SI447:
top-1/5/10 và macro-F1 trên 447 lớp):

| Mô hình | VieSign top-1 | top-5 | top-10 | macro-F1 | Toàn bộ, chọn trong cả từ điển |
|---|---|---|---|---|---|
| Đối chứng: so mẫu DTW (không học) | 25,9% | 43,2% | | | |
| Chỉ học VieSign (447 lớp) | 41,5% | 62,7% | 72,4% | 0,326 | |
| v1: VieSign + VSL102 (523 lớp) | 43,7% | 66,6% | 75,0% | 0,339 | 74,1%* |
| Ensemble 2, đúng giao thức VieSign (chỉ người kí tập học) | 48,0% | 71,4% | 78,0% | 0,375 | 73,4%* |
| + người kí tập kiểm định | 59,0% | 81,1% | 86,9% | 0,500 | 78,2%* |
| + VSL ISLR 100 từ, 1 model | 60,0% | 80,6% | 86,1% | 0,503 | 82,8% |
| Học trước cùng WLASL rồi tinh chỉnh, 1 model | 60,4% | 82,5% | 87,0% | 0,501 | 83,3% |
| Ensemble 3 | 65,4% | 84,8% | 89,3% | 0,551 | 85,0% |
| **Ensemble 5 (đang cài)** | **66,2%** | **85,2%** | **90,1%** | **0,564** | **85,1%** |

\* chưa có bộ 100 từ nên chỉ đo trên phần kiểm tra trùng từ vựng của model. Từ dòng "+ người kí tập kiểm định"
trở xuống, model học cả 13 người kí của tập kiểm định VieSign (12 người kí kiểm tra vẫn chưa từng gặp); dòng
"đúng giao thức" là số so được với các công bố dùng VieSign-SI447. VieSign-SI447 chưa có kết quả công bố để so.

**So với công bố khác (ASL Citizen):** bài gốc ([Desai et al. 2023](https://arxiv.org/pdf/2304.05934)) báo
I3D (video) 63,1% và ST-GCN (khung xương) 59,5% top-1 trên **toàn bộ 2.731 kí hiệu**. Số 90,3% của app là trên
316 kí hiệu nên **không so trực tiếp được**; lần chạy đủ 2.731 kí hiệu trên Colab bị gián đoạn (máy Colab bị thu
hồi giữa chừng) và chưa có số.

Trong trình duyệt, model VSL ~21 ms và ASL ~43 ms mỗi lần nhận (đo native 1 luồng, TTA 3 biến thể; wasm chậm
hơn vài lần). Kết quả trình duyệt trùng khớp với Python trên clip thật (`web/tests/fixtures/viesign_test_clips.json`).
Ngưỡng "không chắc" chọn sao cho câu trả lời được chấp nhận đúng ≥ 85% trên tập kiểm định.

**Tiếng Hàn:** chỉ tìm được từ điển kí hiệu (mỗi từ 1 mẫu, 3.593 từ). Model học từ đó chỉ đúng 1,8% trên
từ của người kí khác, nên **không cài** — KSL vẫn dùng chữ cái/đếm số và mẫu tự dạy. Dữ liệu KSL lớn
(AI-Hub) yêu cầu đăng kí tại Hàn Quốc. **Tiếng Trung:** các bộ CSL (SLR500, CSL-Daily) phải xin cấp quyền
qua biểu mẫu, chưa có. 

### Kí liền nhiều kí hiệu (14/12/2026)

Lỗi gặp khi thử thật: dịch xong một kí hiệu, hạ tay xuống thì app lại ra thêm một chữ. Đo bằng
`web/tests/stream_bench.ts`: lấy clip thật của người kí **chưa gặp**, ghép 3 clip của cùng một người thành
một câu, cho chạy qua đúng bộ cắt, model và cách xử lý câu của app, rồi so với đáp án bằng khoảng cách sửa
(thay / thiếu / **thừa**). Có ba kiểu chuyển giữa các kí hiệu: *rest* (hạ tay như video gốc), *hold* (giữ yên
~0,7 s rồi mới hạ) và *fluent* (không hạ tay, chuyển thẳng sang kí hiệu sau).

Nguyên nhân:
- Nhiều người để tay nghỉ ngang bụng, cao hơn vạch nghỉ, nên đoạn đó bị coi là đang kí. Model hay gán đoạn này
  thành "Quét nhà" hoặc "Lau nhà".
- Sau khi giữ yên, động tác hạ tay bị coi là một kí hiệu mới.
- App tự chia lại mọi kí hiệu dài hơn 1,7 s, nên một kí hiệu chậm bị tách thành 2–3 chữ.

Đã sửa ba chỗ:
- `segmenter.ts`: lòng bàn tay phải lên cao hơn vạch giơ tay (`raiseY` 1,1 bề rộng vai dưới vai) thì mới tính
  là kí; kí hiệu ở bụng như BỤNG (~0,9) vẫn lọt qua. Sau một lần giữ yên, đoạn ngắn chủ yếu đi xuống thì bỏ.
- `stream.ts`: khi câu kết thúc (hạ tay ~1,5 s), cả câu được quyết lại một lần. Hai kí hiệu nối nhau bằng một
  lần giữ yên được thử gộp (kí hiệu ghép như RAU + CẢI), kí hiệu dài được thử cắt ở chỗ tay chậm lại, đoạn chuyển
  tay thì được bỏ. Model chấm mọi phương án trong một lần chạy, rồi chọn chuỗi có tổng (−log p + 1,0) nhỏ nhất.
  Chữ người dùng đã sửa tay thì không bị đổi.
- Bỏ việc tự chia lại một kí hiệu dài mà không qua chấm điểm.

| Bộ dữ liệu (người kí chưa gặp) | Kiểu chuyển | Thừa trước → sau | Lỗi tổng (WER) trước → sau |
|---|---|---|---|
| VieSign, 5 người, 50 câu × 3 | rest | 54,0% → 12,7% | 96,7% → 56,0% |
| | hold | 68,0% → 15,3% | 112,7% → 60,7% |
| | fluent | 12,0% → 2,7% | 78,0% → 60,7% |
| VSL ISLR-100, 50 câu × 3 | rest | 1,3% → 1,3% | 40,7% → 40,7% |
| | hold | 5,3% → 2,7% | 40,7% → 32,7% |
| | fluent | 0,7% → 0,7% | 48,7% → 48,0% |

Tỉ lệ kí hiệu nhận đúng gần như giữ nguyên, vì phần lớn lỗi còn lại là model nhận nhầm từ. Trên VieSign, model
chỉ đúng 61% khi nhận từng clip riêng lẻ. Clip VSL ISLR-100 được cắt sát nên tay luôn ở trong khung; kiểu *rest*
của bộ này thực chất giống kí liền. Cắt kí hiệu dài mạnh tay hơn (từ 1,4 s, 3 điểm cắt) giúp kiểu kí liền của
bộ này lên đúng 61–75%, nhưng làm kí hiệu chậm của VieSign thừa thêm 20–25%, nên **không bật**. Đây là dữ liệu
ghép từ clip, chưa phải câu kí tự nhiên của người thật.

## Bộ kí hiệu cơ bản (14/12/2026)

Bộ đầy đủ (VSL 1.084 kí hiệu, ensemble 5 model, 34 MB; ASL 316 kí hiệu, ensemble 3 model, 41 MB) nhiều hơn mức
cần ở quầy khám và nặng. Bộ cơ bản chỉ giữ **8 nhóm**: chữ cái, số đếm, chào hỏi, giao tiếp đơn giản, gia đình,
sinh hoạt hằng ngày, bệnh viện, cảm xúc; **mỗi ngôn ngữ một model nhỏ** (d = 128, 3 khối tích chập, 2 tầng
transformer; từ 15/12 mỗi ngôn ngữ cài ensemble 2 model nhỏ như vậy, xem "Động tác thêm"). Bộ đầy đủ vẫn ở nguyên `models/sign/vsl|asl.*`; màn hình Người Điếc có nút
**Bộ kí hiệu: Cơ bản / Đầy đủ** (mặc định Cơ bản, nhớ lựa chọn) và liên kết **Hướng dẫn động tác**.
*Từ 16/12/2026 app chỉ còn bản đơn giản (xem "Chỉ còn bản đơn giản" bên dưới); bảng số đo ở đây giữ lại để tham khảo.*

- Danh sách từ: `scripts/sign/basic/vocab.json` (nhãn app hiện ra, nhóm, nghĩa Việt/Anh, các nhãn dữ liệu được gộp).
  Từ có quá ít clip để học (VSL: Đau 3, Thuốc 5, Lo lắng 4, Thương 5, Không hiểu 7, Đúng 6, Thích 7, Khám bệnh 6;
  Sai bỏ cùng Đúng) được đánh dấu `skip`: không vào model, vẫn hiện trong hướng dẫn ở mục "chưa nhận được".
- VSL: `build_vsl_index.py` lọc `vsl_all.jsonl` (VSL102 tối đa 200 clip mỗi kí hiệu, VSL ISLR-100, VieSign) → huấn
  luyện bằng `train.py` trên CPU laptop (~25 phút).
- ASL: `colab_asl.py` chạy trên Colab GPU: tải đúng 130 từ của ASL Citizen (`convert_aslcitizen.py --core`, nay ghi
  thêm số biến thể của kí hiệu), chữ cái A–Z từ ASLNow (`aslnow_letters.py`: ảnh bàn tay thật của bộ ASLNow đặt lên
  thân người thật thành clip giữ tay; J, Z vẽ chuyển động mô phỏng; tay trái/phải xác định bằng phía gập ngón, kiểm
  trên dữ liệu thật: 97% tay phải và 4% tay trái cho dấu dương), số 5 và 10 từ WLASL.
- Hướng dẫn: `guide_clips.py` chọn clip điển hình của từng kí hiệu và đo mô tả (hình tay, vị trí, chuyển động),
  `eval_basic.py` đo độ chính xác từng kí hiệu / nhóm, `make_guide.py` ghép thành
  `docs/sign_basic/HUONG_DAN_KI_HIEU_CO_BAN.html` (bản sao `web/public/huong-dan-ki-hieu.html` cho app).

Số đo (14/12/2026), đọc như app (clip + 2 bản cắt đầu/cuối), trên clip thử chưa dùng khi học:

| Model | Kí hiệu | Kích thước · thời gian mỗi kí hiệu (CPU 1 luồng) | Toàn bộ | Người kí chưa gặp |
|---|---|---|---|---|
| **VSL cơ bản** (học thêm từ model đầy đủ, xem dưới) | 133 | 2,2 MB · 2,1 ms | **96,4%** (1.663 clip) | **80,0%** (VieSign, 75 clip) |
| ↳ cùng model, không học thêm từ model đầy đủ | 133 | 2,2 MB | 95,7% | 64,0% |
| VSL đầy đủ (cũ) đọc cùng clip, chọn trong 1.084 từ | 1.084 | 33,9 MB · 22,4 ms | 95,5% | 60,0% |
| VSL đầy đủ (cũ) đọc cùng clip, chỉ chọn trong 133 từ cơ bản | — | 33,9 MB | 96,7% | 78,7% |
| **ASL cơ bản** (15/12: ensemble 2 model, 4 kí hiệu có động tác thêm, xem dưới) | 157 | 4,6 MB · 4,1 ms | **93,6%** (2.087 clip) | **93,2%** (ASL Citizen, 1.870 clip, 129 từ) |
| ↳ model cũ 14/12 (1 model, Colab) | 157 | 2,3 MB · 2,9 ms | 90,7% | 90,0% |

- VSL theo nguồn: VSL102 98,9% (tách theo video, không rõ người kí), VSL ISLR-100 88,9%. Theo nhóm: gia đình 100%,
  cảm xúc 99%, chữ cái 98%, sinh hoạt 97,3%, chào hỏi 96,6%, số 93,7%, giao tiếp 91,5%, bệnh viện 88,8% (Ho, Sốt, Cảm cúm,
  Cấp cứu chỉ có 3–4 clip thử). Lỗi hay gặp nhất: **số 2 ↔ chữ V** (cùng một hình tay; 9 lần), Q ↔ N.
- ASL theo nhóm (model cũ 14/12 → model cài 15/12): chữ cái 97,2% → 97,7% (đo trên ảnh ASLNow chưa dùng khi học,
  **không** tách theo người: chỉ đo hình tay), số 97,4% → 98,2%, chào hỏi 92,9% → 92,4%, cảm xúc 92,9% → 95,2%, sinh
  hoạt 91,7% → 95,9%, giao tiếp 89,9% → 90,2%, bệnh viện 84,5% → 92,6%, gia đình 84,8% → 88,5%. Model cũ hay nhầm
  pain ↔ hurt (trong ASL đây là **cùng một kí hiệu**), mother ↔ fine, now ↔ today, vomit ↔ hate: nay tách bằng động
  tác thêm (xem dưới). Số 5 và 10 chỉ có 5 clip WLASL mỗi số.
- Dữ liệu ASL dựng lại được trên laptop (15/12): 4.646 tệp pose ASL Citizen (3,44 GB, tải từng tệp để tránh giới hạn
  của Hugging Face, đổi xong thì xoá) → `D:\QBao projects\_datasets\aslc_basic\` (~130 MB: shard npz, chữ cái
  ASLNow, `asl_basic.jsonl` 8.527 clip); số clip mỗi kí hiệu trùng khớp bộ Colab, model cũ đọc lại ra đúng 90,7%.
  Các script dùng lúc đó ở `D:\QBao projects\_datasets\runs\asl_basic_dau\scripts\`. Học trên CPU: 3 lần học song
  song, `--threads 2` mỗi lần (~50 giây/epoch, ~100 phút cho 120 epoch; để mặc định thì các lần học tranh luồng và đứng).
- **Học thêm từ model đầy đủ (chưng cất)**: `train.py --teacher models/sign/vsl.onnx --teacher-map <nhãn cũ → nhãn cơ
  bản> --kd 0.5 --kd-t 2`. Model đầy đủ (ensemble 5) trả lời trước cho mọi clip học, chỉ giữ các nhãn thuộc bộ cơ bản;
  model nhỏ học cả nhãn đúng lẫn câu trả lời mềm đó. Người kí chưa gặp tăng 64,0% → 80,0%, ngang model đầy đủ khi
  giới hạn trong 133 từ (78,7%), mà vẫn nhẹ 15 lần, nhanh 10 lần. Bản không chưng cất được giữ ở
  `D:\QBao projects\_datasets\runs\vsl_basic\backup_nokd\`.
- Cỡ mẫu nhỏ: 75 clip VieSign là ít (±10 điểm), số ASL "chữ cái" không tách theo người kí. Chưa đo trên người thật
  trước camera của app.

## Động tác thêm cho bản đơn giản (15/12/2026, chỉ để trình diễn)

Bản đơn giản VSL có 6 kí hiệu, ASL có 4 kí hiệu được thêm một cử chỉ nhỏ để máy tách khỏi kí hiệu nó hay nhầm. Cử
chỉ này **không có trong VSL/ASL thật**; hướng dẫn và màn Kí hiệu đều ghi rõ.

| Kí hiệu | Động tác thêm | Tách khỏi |
|---|---|---|
| V, L, S, Q | Lắc tay: giữ hình tay, lắc nhẹ qua lại 2–3 lần | 2, 7, 6, N (cùng hoặc gần cùng hình tay) |
| Xúc động | Chạm ngực: kí xong áp lòng bàn tay lên giữa ngực | Mời vào |
| Nghe | Giơ tay kia: tay kia xòe, giơ ngang vai, giữ yên | Đầu, Thức dậy, Nói |

- Cách làm: `scripts/sign/marks.py` thêm động tác vào chính khung xương (tay xòe / tay áp ngực lấy từ tay thật của
  kí hiệu B, 5), nên mọi bước sau (học, đo, hình hướng dẫn) thấy đúng như camera. `train.py --marks`,
  `ensemble.py --marks`, `basic/eval_basic.py --marks`, `basic/guide_clips.py --marks`; danh sách ở `basic/marks.json`.
  Có thêm kiểu `hai_lan` (làm 2 lần liền), hiện không dùng.
- Model cài: ensemble 2 model (2 hạt giống), 4,5 MB, ~4 ms mỗi kí hiệu. Đọc như app (clip + 2 bản cắt), kí hiệu có
  động tác thêm đo trên clip thử **được máy thêm động tác** (cùng cách như khi học, không phải người thật):
  toàn bộ 96,4% → **97,4%** (1.663 clip), VSL102 98,9% → 99,8%, PTIT 88,9% → 90,8%, nhóm số 93,7% → 100%,
  giao tiếp 91,5% → 96,1%; số 2 40% → 100%, V 86% → 100%, Nghe 63% → 100%. VieSign (người kí chưa gặp, 75 clip)
  80,0% → 76,0%.
- VieSign dao động ±5 điểm giữa các lần học kể cả khi không thêm động tác (cùng công thức cũ, hạt giống khác: 69,3%
  không TTA, so với 78,7% của model cũ); các lỗi Ho → Sốt, Cảm cúm → Băn khoăn, Buổi tối → Chạy có ở cả bản không
  thêm động tác. Clip VieSign của các từ y tế ít (8–15 clip học) và tay hay bị bắt hụt.
- Đã thử rồi bỏ: thêm động tác cho chính các từ yếu (Sốt, Ho, Cảm cúm, Cấp cứu…) hoặc cho từ mạnh hay hút chúng
  (Biết, Vợ, Nghỉ ngơi…): các từ yếu cùng một động tác lại nhầm nhau, VieSign không lên. "Chậm lại làm 2 lần" kéo
  "Xin lỗi" (kí hiệu có lặp) nên bỏ. Các lần chạy: `D:\QBao projects\_datasets\runs\vsl_basic_dau\v1..v4`,
  `vsl_basic_v5s0|1`, `vsl_basic_final` (ensemble cài); model cũ ở `runs\vsl_basic\backup_before_marks\`.
- Quên động tác thêm thì máy đọc thành kí hiệu kia (V → 2, S → 6, Nghe → Khóc/Thức dậy); Q, L, Xúc động vẫn thường
  đúng (`without_mark` trong eval_vsl.json).

### ASL (15/12/2026)

| Kí hiệu | Động tác thêm | Tách khỏi |
|---|---|---|
| hurt | Chạm ngực | pain (trong ASL là cùng một kí hiệu) |
| hate | Chạm ngực | vomit |
| now | Lắc tay | today |
| fine | Giơ tay kia (fine kí một tay) | mother |

- Chọn cặp: đo mức nhầm "mềm" của model cũ (xác suất trung bình máy dành cho kí hiệu kia, cộng hai chiều) trên clip
  kiểm định và clip thử. Bốn cặp nhầm đều ở cả hai: hurt ↔ pain 1,14 / 0,70 (10 lỗi trên clip thử), hate ↔ vomit
  0,68 / 0,54, now ↔ today 0,64 / 0,45, stand ↔ weak 0,56 / 0,21. Đánh dấu kí hiệu mạnh hơn trong cặp; hurt và hate
  dùng chung Chạm ngực vì chúng không nhầm nhau. Hầu hết kí hiệu ASL Citizen chỉ có 13–17 clip học.
- **stand** (Lắc tay, để tách weak) đã học thử rồi bỏ khỏi danh sách: model đọc đúng stand 24/24 cả khi không lắc,
  còn weak vẫn nhầm sang stand/slow (2 lỗi mỗi loại). Bỏ khỏi danh sách thì số đo không đổi chút nào.
- Đo như app, kí hiệu có động tác thêm đo trên clip thử được máy thêm động tác:

| Model | Toàn bộ (2.087) | ASL Citizen (1.870) | Chữ cái (213) | hurt | pain | hate | vomit | now | today | fine | mother |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Model cũ (1 model, Colab) | 90,7% | 90,0% | 97,2% | 58% | 64% | 82% | 55% | 75% | 91% | 96% | 80% |
| Không động tác thêm, hạt giống 1 | 92,7% | 92,0% | 99,1% | 67% | 57% | 82% | 55% | 92% | 82% | 96% | 73% |
| Có động tác thêm, hạt giống 0 | 92,1% | 91,5% | 97,7% | 100% | 93% | 100% | 91% | 100% | 100% | 100% | 93% |
| Có động tác thêm, hạt giống 1 | 92,7% | 92,3% | 97,2% | 100% | 86% | 100% | 82% | 92% | 100% | 100% | 100% |
| **Cài: ensemble 2 hạt giống có động tác thêm** | **93,6%** | **93,2%** | 97,7% | 100% | 93% | 100% | 91% | 100% | 100% | 100% | 93% |

- Đọc cho đúng: một lần học mới không động tác thêm đã cao hơn model cũ 2 điểm (hạt giống khác, học trên CPU thay
  cho GPU), nên phần lớn mức tăng toàn bộ so với model cũ đến từ hạt giống và ensemble. Động tác thêm sửa đúng 4 cặp
  nhắm tới mà không kéo phần còn lại xuống quá mức dao động giữa các hạt giống (~1 điểm ở đây). Mức nhầm mềm trên
  clip thử: hate ↔ vomit 0,54 → 0,14; hurt ↔ pain, now ↔ today, fine ↔ mother ra khỏi 12 cặp đầu.
- Quên động tác thêm thì máy đọc thành kí hiệu kia: hurt → pain 12/12, hate → vomit 10/11, now → today 8/12,
  fine → water/C/mother (`without_mark` trong eval_asl.json).
- Còn nhầm: brother → sister (4), want → wait (3), weak → stand/slow, husband → stop, cry → bored; chưa đánh dấu vì
  đều là kí hiệu ít clip (bài học từ VSL: đánh dấu kí hiệu yếu thì chúng nhầm nhau).
- Lần chạy: `D:\QBao projects\_datasets\runs\asl_basic_dau\` (`marks_v1.json` có stand, `marks_v1b.json` = danh sách
  cài; `v1s0`, `v1s1`, `plain_s1`, `ens_v1`, `ens_v1b`), model cài và hướng dẫn ở `runs\asl_basic_final\`, model cũ ở
  `runs\asl_basic\backup_before_marks\`. Model 4,6 MB, T = 0,6, kiểm định 95,2%.
- Hướng dẫn bản đầy đủ ASL mượn clip ASL Citizen của bản đơn giản khi trùng nhãn; `make_guide.full_pack` nay không
  mượn clip của kí hiệu có động tác thêm (clip đó vẽ cả động tác mà model đầy đủ không học), nên fine và now ở bản đầy
  đủ dùng clip riêng của bản đầy đủ.
- Máy tính bảng: APK chỉ mang trang web; model kí hiệu chép riêng bằng `android\push_models.ps1`.

Hướng dẫn (cùng ngày): mỗi kí hiệu có hai hình đứng yên **① Bắt đầu / ② Kết thúc** (khung yên nhất ở đầu và cuối
quãng tay giơ lên, có vòng phóng to bàn tay), đường chấm có mũi tên là đường đi của tay, các bước đánh số
(`guide_clips.steps()`: hình tay và vị trí ở hai khung đó, chuyển động trên cả quãng; bộ chưa đo lại thì
`make_guide.with_steps` đổi mô tả cũ thành bước), ô "Cách tập", mặc định Soi gương. Nhãn % đổi thành
"máy nhận đúng N% · n video": đó là máy đọc đúng video người kí trong dữ liệu, không nói kí hiệu đó dễ học.

Nhiều người trong hình: xem `docs/NGON_NGU_KI_HIEU_DONG_NGUOI.md`.

## Chỉ còn bản đơn giản (16/12/2026)

Theo yêu cầu "xóa hoàn toàn bản đầy đủ, giữ cố định bản đơn giản": app (laptop, `dist-android`, bản quay,
iOS kit) chỉ dùng `vsl_basic` / `asl_basic`, không còn nút chọn bộ.
- `web/src/sign/models.ts`: `signModelId(pack)` = `<pack>_basic`; màn Kí hiệu bỏ ô "Bộ kí hiệu" và việc nạp sẵn bản
  kia; Cài đặt chỉ hiện thẻ "Bản đơn giản" (trạng thái, số kí hiệu); Tập kí và bản quay dùng bộ đơn giản.
- Máy chủ: `MODEL_PACKS = ("vsl_basic", "asl_basic")` (`src/web/sign_routes.py`, Android `Sign.kt`, iOS
  `SignRoutes.swift`); một file model đầy đủ còn trên máy cũng không được phục vụ. `android/push_models.ps1` thôi
  đẩy `vsl.onnx` / `asl.onnx`.
- Trang hướng dẫn trong app chỉ còn hai bộ đơn giản (`make_guide.write_site` không có `--guide-*-full` thì không có nút
  Bản đầy đủ và thư mục dữ liệu); đường dẫn cũ `#vsl-full` mở `#vsl`. Artifact đã đăng (có bản đầy đủ) không đổi.
- Model đầy đủ (`vsl.*`, `asl.*`) và hình hướng dẫn bản đầy đủ không bị xóa mà cất ở
  `D:\QBao projects\_datasets\runs\sign_full_archive_2026-12-16\` (có `DOC_TRUOC.txt` cách khôi phục). VSL đầy đủ
  còn một bản giống hệt ở `_datasets\runs\vsl_all5_ens\model.onnx`; ASL đầy đủ chỉ còn bản trong thư mục cất.
- Công cụ đo (`stream_bench.ts`) mặc định đọc `vsl_basic.onnx`; muốn đo bản đầy đủ thì truyền `--model` tới file đã cất.

## Tập kí (15/12/2026)

Màn Kí hiệu có hai chế độ: **Giao tiếp** (như trên) và **Tập kí**, để tập mà không phải đổi qua lại giữa
trang hướng dẫn và camera. Chọn một kí hiệu của bộ đơn giản (VSL/ASL; nút ‹ › và ô chọn,
nhớ kí hiệu đang tập theo từng model; ô "Chỉ các kí hiệu có động tác thêm"). Bên phải camera: hình động,
hai hình ① Bắt đầu / ② Kết thúc, các bước đánh số và động tác thêm, đúng như trang hướng dẫn (Soi gương /
Chậm ½ dùng chung lựa chọn với trang đó). Kí xong hạ tay: dưới camera hiện ba cách đọc đầu của máy (có %),
"Đúng rồi" khi cách đọc đầu là kí hiệu đang tập, nếu không thì "Máy đọc thành X" (kèm X đứng thứ mấy, nút Xem
để mở hình của X) và số lần máy đọc đúng kí hiệu này. Đó là cách máy đọc, không phải chấm điểm cách kí.

- Một lần kí là một kí hiệu: nếu có chỗ dừng giữa chừng làm bộ tách cắt thành nhiều đoạn, máy đọc lại cả
  quãng (từ đầu đoạn đầu tới cuối đoạn cuối) như một clip (clip VieSign "mổ": hai đoạn đọc thành "Thác",
  cả quãng đọc đúng "Mổ" 81%).
- Dữ liệu lấy thẳng từ trang hướng dẫn (`web/src/sign/guideData.ts` đọc khối `const DATA` của
  `huong-dan-ki-hieu.html`), chỉ các kí hiệu model đang nạp có.
- Mã vẽ dùng chung: `web/src/sign/guideDraw.js` (giải mã clip, vẽ khung xương, khung theo thời gian, các
  bước); `make_guide.py` dán tệp này vào trang hướng dẫn ở chỗ `/*__GUIDE_DRAW__*/`. Sửa hình vẽ thì sửa tệp
  này rồi chạy lại `make_guide.py`.
- Màn hình: `web/src/screens/SignPractice.tsx`; phán đoán: `web/src/sign/practice.ts`
  (kiểm thử `web/tests/practice.test.ts`).

## Tệp

- Màn hình: `web/src/screens/Sign.tsx`, `web/src/sign/sign.css`; thẻ thuốc và câu "đã hiểu":
  `web/src/sign/deafkit.ts`; model trong trình duyệt: `web/src/sign/neural.ts` (TTA 3 biến thể),
  `modelInput.ts`, `engine.ts` (MediaPipe), `live.ts`, `segmenter.ts`, `stream.ts` (quyết lại cả câu), `decoder.ts`.
- Máy chủ: `src/web/sign_routes.py` phục vụ MediaPipe (`models/mediapipe/`), ONNX Runtime (`models/ort/`)
  và model (`models/sign/<gói>.onnx|json`, tải kèm `?v=<sha>`).
- Huấn luyện: `scripts/sign/` (xem trên); dữ liệu và các lần chạy ở `D:\QBao projects\_datasets\`.
- Kiểm thử: `node --test web/tests/sign.test.ts web/tests/sign_parity.test.ts web/tests/deafkit.test.ts web/tests/target.test.ts web/tests/practice.test.ts`;
  nhiều người trong hình: `node web/tests/crowd_bench.ts --clips <clip>.json --model models/sign/vsl_basic.onnx`; câu kí liền: `node web/tests/stream_bench.ts --clips <clip>.json` (xuất clip bằng `scripts/sign/export_frames.py`),
  `pytest tests/test_sign_routes.py tests/test_sign_training.py`.
