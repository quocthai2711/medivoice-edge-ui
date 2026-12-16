// Vivi, the MediVoice mascot: one round mint "voice drop" wearing the interpreter's cobalt
// headset (a medical cross on the right cup, a boom mic on the left). Design rules, kept on
// purpose (whole set: open the app with ?mascot=gallery):
//   * the body is a plain circle; the eyes carry most of the expression;
//   * the hand and the feet appear only when a pose needs them (one hand, two feet);
//   * cobalt = the headset (the brand), mint = Vivi, coral/red only for alerts, as in the app;
//   * Vivi never claims what the app did not do: "done" only after a real finished turn.
//
// Each pose = a face (eyes + mouth), optional effects, and a CSS motion (mascot.css, the
// selector is .mv[data-pose="<id>"]).

export type Eyes = "open" | "happy" | "closed" | "squeeze" | "wide" | "up" | "scan";
export type Mouth = "smile" | "small" | "open" | "talk" | "o" | "flat" | "wave";
export type Fx =
  | "hi"
  | "wavesIn"
  | "dots"
  | "note"
  | "glyphs"
  | "arcsOut"
  | "check"
  | "confetti"
  | "heart"
  | "question"
  | "sweat"
  | "stop"
  | "siren"
  | "zzz"
  | "sparkle"
  | "ring"
  | "music"
  | "blush"
  | "stars"
  | "levels"
  | "speed";

interface PoseSpec {
  id: string;
  label: string; // Vietnamese name (gallery, booth sheet)
  when: string; // when the app shows it
  eyes: Eyes;
  mouth: Mouth;
  fx: readonly Fx[];
  hand: boolean; // show the hand
  loop: boolean; // false = plays once (the director holds it for `ms`)
  ms?: number;
}

export const POSES = [
  { id: "idle", label: "Đứng chờ", when: "Không có ai nói, app sẵn sàng", eyes: "open", mouth: "smile", fx: [], hand: false, loop: true },
  { id: "walk", label: "Đi dạo", when: "Di chuyển trên thanh", eyes: "open", mouth: "smile", fx: [], hand: false, loop: true },
  { id: "run", label: "Chạy gấp", when: "Có câu cấp cứu, chạy ra giữa", eyes: "wide", mouth: "o", fx: ["speed"], hand: false, loop: true },
  { id: "wave", label: "Vẫy chào", when: "Mở app, bắt đầu phiên mới", eyes: "happy", mouth: "open", fx: ["hi"], hand: true, loop: false, ms: 2200 },
  { id: "look", label: "Nhìn quanh", when: "Rảnh, đang đợi người nói", eyes: "open", mouth: "small", fx: [], hand: false, loop: false, ms: 2600 },
  { id: "listen", label: "Lắng nghe", when: "Micro đang mở, chưa có tiếng", eyes: "open", mouth: "small", fx: ["wavesIn"], hand: true, loop: true },
  { id: "nod", label: "Gật gù nghe", when: "Có người đang nói", eyes: "happy", mouth: "smile", fx: ["wavesIn"], hand: false, loop: true },
  { id: "think", label: "Chờ xử lý", when: "Câu đã tách, đang xếp hàng dịch", eyes: "up", mouth: "o", fx: ["dots"], hand: true, loop: true },
  { id: "transcribe", label: "Chép lời", when: "Đang nhận dạng giọng nói (ASR)", eyes: "scan", mouth: "flat", fx: ["note"], hand: true, loop: true },
  { id: "translate", label: "Đang dịch", when: "Đang dịch và kiểm tra an toàn (MT)", eyes: "open", mouth: "small", fx: ["glyphs"], hand: false, loop: true },
  { id: "speak", label: "Đang đọc", when: "Loa đang phát bản dịch (TTS)", eyes: "open", mouth: "talk", fx: ["arcsOut"], hand: true, loop: true },
  { id: "done", label: "Xong câu", when: "Một câu dịch xong và đã qua kiểm tra", eyes: "happy", mouth: "smile", fx: ["check"], hand: false, loop: false, ms: 1700 },
  { id: "celebrate", label: "Ăn mừng", when: "Mỗi 10 câu dịch xong", eyes: "happy", mouth: "open", fx: ["confetti"], hand: true, loop: false, ms: 2200 },
  { id: "heart", label: "Cảm ơn", when: "Câu cảm ơn được dịch", eyes: "happy", mouth: "smile", fx: ["heart"], hand: false, loop: false, ms: 2000 },
  { id: "confused", label: "Chưa chắc", when: "Bản dịch có cảnh báo, cần đối chiếu", eyes: "open", mouth: "wave", fx: ["question"], hand: false, loop: false, ms: 1900 },
  { id: "error", label: "Lỗi", when: "Không dịch được câu này", eyes: "squeeze", mouth: "wave", fx: ["sweat"], hand: false, loop: false, ms: 2000 },
  { id: "blocked", label: "Đã chặn", when: "Bản dịch bị chặn, không phát", eyes: "open", mouth: "flat", fx: ["stop"], hand: true, loop: false, ms: 2400 },
  { id: "alert", label: "Cấp cứu", when: "Câu có triệu chứng nguy hiểm", eyes: "wide", mouth: "o", fx: ["siren"], hand: true, loop: true },
  { id: "sleep", label: "Ngủ gật", when: "Không ai dùng hơn 1 phút", eyes: "closed", mouth: "small", fx: ["zzz"], hand: false, loop: true },
  { id: "wake", label: "Thức dậy", when: "Có người quay lại", eyes: "wide", mouth: "o", fx: ["sparkle"], hand: true, loop: false, ms: 1300 },
  { id: "loading", label: "Nạp model", when: "Đang nạp ASR / MT / TTS", eyes: "up", mouth: "small", fx: ["ring"], hand: false, loop: true },
  { id: "peek", label: "Ló đầu", when: "Xuất hiện trên thanh", eyes: "open", mouth: "small", fx: [], hand: false, loop: false, ms: 2400 },
  { id: "dance", label: "Nhún nhảy", when: "Rảnh lâu, vui vẻ", eyes: "happy", mouth: "open", fx: ["music"], hand: true, loop: false, ms: 2600 },
  { id: "bow", label: "Cúi chào", when: "Kết thúc phiên, tạm biệt", eyes: "happy", mouth: "smile", fx: [], hand: false, loop: false, ms: 2000 },
  { id: "shy", label: "Ngại ngùng", when: "Được khen, hoặc rảnh", eyes: "closed", mouth: "smile", fx: ["blush"], hand: true, loop: false, ms: 2200 },
  { id: "cheer", label: "Cổ vũ", when: "Bắt đầu nghe hội thoại", eyes: "happy", mouth: "open", fx: ["stars"], hand: true, loop: false, ms: 1800 },
  { id: "miccheck", label: "Thử micro", when: "Micro mở mà tiếng quá nhỏ", eyes: "open", mouth: "o", fx: ["levels"], hand: true, loop: true },
  // Played when someone touches or drags Vivi (play.ts); never while the app is busy.
  { id: "giggle", label: "Cười khúc khích", when: "Được chạm vào", eyes: "closed", mouth: "open", fx: ["blush"], hand: true, loop: false, ms: 1300 },
  { id: "spin", label: "Xoay vòng", when: "Được chạm vào", eyes: "happy", mouth: "open", fx: ["sparkle"], hand: false, loop: false, ms: 1100 },
  { id: "boing", label: "Nảy tưng tưng", when: "Được chạm vào", eyes: "wide", mouth: "o", fx: [], hand: false, loop: false, ms: 1100 },
  { id: "dizzy", label: "Chóng mặt", when: "Bị chạm liên tục", eyes: "squeeze", mouth: "wave", fx: ["stars"], hand: false, loop: false, ms: 2200 },
  { id: "held", label: "Được nhấc lên", when: "Đang bị kéo đi", eyes: "wide", mouth: "o", fx: [], hand: true, loop: true },
  { id: "land", label: "Tiếp đất", when: "Vừa được thả xuống", eyes: "happy", mouth: "smile", fx: [], hand: false, loop: false, ms: 800 },
] as const satisfies readonly PoseSpec[];

export type PoseId = (typeof POSES)[number]["id"];
export type PoseDef = PoseSpec & { id: PoseId };

export const POSE = Object.fromEntries(POSES.map((p) => [p.id, p])) as unknown as Record<PoseId, PoseDef>;
