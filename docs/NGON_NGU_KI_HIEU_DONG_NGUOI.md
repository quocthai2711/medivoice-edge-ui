# Camera kí hiệu khi có nhiều người trong hình

Ở phòng khám, sảnh chờ hay buồng bệnh, camera thường thấy cả người nhà, y tá, người đi ngang. Tài liệu này
ghi lại vấn đề, cách app xử lý từ 14/12/2026, số đo và các hướng nghiên cứu tiếp theo.

## Vấn đề trước đây

Bộ nhận diện chỉ lấy **một dáng người** (`numPoses: 1`) và **hai bàn tay bất kỳ** (`numHands: 2`) trong hình:

- MediaPipe chọn một người, không nhất thiết là người đang kí, và có thể nhảy sang người khác giữa chừng. Khung
  toạ độ (vai, ngực) mà model dùng để đo vị trí tay vì thế cũng nhảy theo.
- Hai bàn tay "chắc nhất" trong hình có thể là tay người nhà đang vẫy hay tay y tá đang cầm hồ sơ. Model nhận
  được một tay của người bệnh ghép với một tay của người khác, nên ra từ sai hoặc ra thêm từ.
- Không có cách nào cho người dùng chỉ "người này là người kí".

## Cách app xử lý (đã làm, 14/12/2026)

`web/src/sign/target.ts` (logic thuần, kiểm thử bằng Node) đứng giữa MediaPipe và model:

1. **Tìm mọi người và mọi bàn tay**: `engine.ts` chạy dáng người với tối đa 3 người và bàn tay với tối đa 6 tay.
   Khi chỉ có một người, chi phí như cũ (model mốc tay chạy theo số tay thật sự thấy).
2. **Gán tay cho đúng người**: mỗi bàn tay thuộc về người có cổ tay (theo dáng người) gần nó nhất, trong
   0,85 bề rộng vai; khi cổ tay ra ngoài khung thì tính theo tầm với từ vai. Tay không gần ai thì bỏ. Mỗi người
   nhiều nhất một tay trái, một tay phải. Khi bộ nhận tay gọi cả hai tay là "phải", cổ tay của dáng người quyết định.
3. **Chọn người kí**: người lớn trong hình (gần camera), ở giữa, nhìn thẳng (mũi nằm giữa hai mắt), đang giơ tay.
4. **Bám người đó**: từ khung sau, người được bám là người có vai gần vị trí cũ nhất. Người khác chỉ thay chỗ khi
   rõ ràng giống người kí hơn (điểm cao hơn 1,4 lần) **liên tục 0,9 giây** và người đang bám **không giơ tay kí**.
   Người được bám rời khỏi hình 1,2 giây thì chọn lại. Khi đổi người, đoạn kí đang dở bị bỏ để không ghép hai người.
5. **Chạm để chọn**: khi có từ 2 người, ô camera hiện "N người trong hình · đang theo …"; chạm vào người kí để khoá
   vào người đó (khoá giữ đến khi họ rời hình 2,5 giây hoặc bấm "Tự chọn lại"). Người không được theo hiện mờ trên
   hình để biết máy đang bỏ qua ai.

Kiểm thử: `node --test web/tests/target.test.ts` (7 tình huống: một người; người đứng cạnh giơ tay; tay lạc; người to
hơn bước vào khi người kí đang kí; người kí rõ hơn thay chỗ sau ~0,9 s; chạm để khoá và tự nhả; không có dáng người).

## Số đo trên clip thật

`web/tests/crowd_bench.ts`, model VSL cơ bản, **532 clip thử thật** (VSL102, VSL ISLR-100, VieSign; chưa dùng khi
học). Mỗi clip được ghép thêm **một người thứ hai cũng đang kí** (một clip khác, kí hiệu khác, chạy cùng lúc), đặt
cạnh người kí; thứ tự người và độ tin cậy của bàn tay ngẫu nhiên từng khung như MediaPipe trả về.

| Cách đọc | Người bên cạnh nhỏ hơn (0,55–0,8×) | Người bên cạnh to bằng (0,9–1,1×) |
|---|---|---|
| Một mình trong hình (mức trần) | 90,2% | 90,2% |
| Cách cũ, MediaPipe lấy đúng dáng người kí | 44,4% | 43,4% |
| Cách cũ, MediaPipe lấy dáng người bên cạnh | 23,5% | 23,3% |
| **Cách mới (`target.ts`)** | **83,1%** | **78,6%** |
| ↳ khung hình đang bám đúng người kí | 95,4% | 87,7% |
| ↳ khung hình lọt tay người bên cạnh | 5,0% | 11,8% |
| ↳ khung hình mất tay của người kí | 3,7% | 10,1% |

(Số trên dùng model VSL cơ bản đã chưng cất. Với bản chưa chưng cất: một mình 88,0%, cách cũ 43,4% / 22,9%, cách mới
80,6% / 77,3%.) Bản đầu của `target.ts` (gán tay theo tầm với từ vai cả khi đã thấy cổ tay, chọn người ngay khung đầu)
chỉ được 78,4% / 70,7% với model chưa chưng cất và lọt tay người khác ở 11,5% / 20,8% khung hình; bản hiện tại chỉ dùng tầm với khi cổ tay không thấy,
giữ mã từng người và chọn sau 0,5 giây nhìn. Phần còn thua so với kí một mình chủ yếu là khi hai người to bằng nhau
cùng kí: máy không biết ai là người bệnh, nên cần chạm để chọn.

## Hướng nghiên cứu tiếp

Xếp theo lợi ích so với công sức, cho app chạy trên laptop / máy tính bảng / RB3.

| Hướng | Làm gì | Lợi ích | Công sức |
|---|---|---|---|
| **Nhận biết "đang kí" bằng học máy** | Thay điểm "đang giơ tay" bằng một mạng nhỏ đọc chuyển động mốc khung xương của từng người, như mô hình phát hiện ngôn ngữ kí hiệu thời gian thực của Google ([Moryossef và cộng sự, 2020](https://arxiv.org/abs/2008.04637): luồng quang học của mốc xương + mạng hồi quy, đúng tới 91%, dưới 4 ms). Dữ liệu dương: các clip kí sẵn có; dữ liệu âm: đoạn nghỉ tay, người đứng nói chuyện, cầm đồ vật. | Phân biệt người đang kí với người chỉ giơ tay (vẫy, gãi đầu, cầm điện thoại) | Vừa |
| **Bám người có mã số (tracking)** | Gán mã cho từng người và dự đoán vị trí khi bị che khuất một lúc, kiểu ByteTrack ([Zhang và cộng sự, 2022](https://arxiv.org/abs/2110.06864)): ghép trước các phát hiện chắc, rồi ghép tiếp phát hiện yếu cho người bị che. | Không mất người kí khi có ai đi ngang trước camera | Vừa |
| **Cắt vùng quanh người kí rồi mới tìm tay** | Sau khi chọn người kí, đưa cho bộ mốc tay một vùng ảnh quanh người đó (phóng to) thay vì cả khung hình. | Tay người khác không bao giờ lọt vào; người kí ở xa vẫn đủ điểm ảnh cho ngón tay | Vừa |
| **Nhiều người kí cùng lúc** | Mỗi người được bám có bộ cắt kí hiệu và hàng đợi model riêng; màn hình hiện mỗi người một dòng chữ. Bài toán "ai kí lúc nào" (signer diarisation) đã có khung làm sẵn: bám nhiều người + phát hiện người đang kí + nhận lại người ([Albanie và cộng sự, ICASSP 2021](https://discovery.ucl.ac.uk/10135499/1/albanie2021icassp.pdf)). | Hai người Điếc (bệnh nhân và người nhà) cùng trao đổi với bác sĩ | Lớn: chi phí model nhân theo số người |
| **Đo khoảng cách bằng hai camera** | Bộ kit RB3 có hai camera: ước lượng độ sâu, chỉ nhận người trong khoảng 0,5–1,5 m trước máy. | Loại hẳn người ở phía sau | Lớn (hiệu chỉnh stereo) |
| **Bố trí tại chỗ** | Đặt máy sao cho chỉ người bệnh ngồi trong khung; ống kính góc hẹp; đánh dấu "vùng kí" trước máy. | Rẻ nhất, hiệu quả nhất | Nhỏ |
| **Bộ đo thật với nhiều người** | Quay (có đồng ý) vài chục câu kí ở phòng chờ thật; dùng thêm Auslan-Daily ([NeurIPS 2023](https://proceedings.nips.cc/paper_files/paper/2023/file/feb34ce77fc8b94c85d12e608b23ce67-Paper-Datasets_and_Benchmarks.pdf)), bộ dữ liệu nhiều người có đánh dấu vị trí người kí. Bộ LSA-T chọn người kí là người có tay chuyển động nhiều nhất ([LSA-T](https://arxiv.org/pdf/2211.15481)); đây là mốc so sánh đơn giản. | Biết số thật thay vì số ghép từ clip | Vừa |

Đề xuất thứ tự: bố trí tại chỗ (ngay) → cắt vùng quanh người kí → nhận biết "đang kí" bằng học máy → bộ đo thật.
Nhiều người kí cùng lúc chỉ nên làm khi có nhu cầu thật từ người dùng, vì chi phí tính toán tăng theo số người.

## Giới hạn hiện tại

- Bài đo ghép người thứ hai từ một clip khác: chuyển động là thật, nhưng không có cảnh hai người che nhau, tay chồng
  lên nhau, hay MediaPipe bỏ sót người ở xa. Cần quay video đông người thật để có số chắc chắn.
- Hai người đứng sát nhau, tay đan chéo: tay có thể bị gán nhầm người trong lúc chéo nhau.
- Người kí quay lưng hoặc nghiêng hẳn: điểm "nhìn thẳng" giảm, có thể bị coi là người đứng ngoài.
