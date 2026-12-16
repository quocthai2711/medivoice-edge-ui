// Sign languages ("packs"), the shared medical concept list and curated phrases.
//
// A concept is a meaning (TOI = "I/me", DAU = "pain"); every pack labels it with its own gloss.
// How a sign is FORMED is not written here: it comes from examples a signer teaches on this
// machine (there is no public, licensed model of Vietnamese, Chinese or Korean Sign Language).
// Phrases map a gloss sequence to checked sentences in Vietnamese, English, Chinese and Korean,
// so the most common bedside statements come out right in every language without machine
// translation; anything else is composed word by word and handed to the translation pipeline.

import { ASL_RULES } from "./handshape.ts";

export type Lang = "vi" | "en" | "zh" | "ko";
export const LANGS: Lang[] = ["vi", "en", "zh", "ko"];

export type Category = "person" | "body" | "symptom" | "care" | "time" | "amount" | "reply" | "question" | "feeling";

export interface Concept {
  id: string;
  cat: Category;
  /** Word or short phrase per spoken language. */
  m: Record<Lang, string>;
  /** Mentioning it is a red flag (shown red, phrase marked urgent). */
  urgent?: boolean;
}

export interface Pack {
  id: string;
  name: string;
  short: string;
  /** Spoken language that this sign language's users usually read. */
  spoken: Lang;
  /** Built-in letter rules (null: letters must be taught). */
  letterRules: typeof ASL_RULES | null;
  /** Letters offered in the teach screen (static ones first). */
  letters: string[];
  note: string;
}

const LATIN = "ABCDEFGHIKLMNOPQRSTUVWXY".split("");

export const PACKS: Pack[] = [
  {
    id: "vsl",
    name: "Ngôn ngữ kí hiệu Việt Nam",
    short: "VSL",
    spoken: "vi",
    letterRules: ASL_RULES,
    letters: [...LATIN, "J", "Z", "Ă", "Â", "Đ", "Ê", "Ô", "Ơ", "Ư"],
    note: "Bảng chữ cái ngón tay VSL dựa trên bảng chữ cái một tay kiểu ASL; chữ có dấu (Ă Â Đ Ê Ô Ơ Ư) và các chữ cần chuyển động (J, Z) phải dạy mẫu. Từ ngữ cần người kí dạy mẫu trên máy này.",
  },
  {
    id: "asl",
    name: "American Sign Language",
    short: "ASL",
    spoken: "en",
    letterRules: ASL_RULES,
    letters: [...LATIN, "J", "Z"],
    note: "Chữ cái tĩnh có sẵn quy tắc; J, Z và mọi từ ngữ cần dạy mẫu.",
  },
  {
    id: "csl",
    name: "Ngôn ngữ kí hiệu Trung Quốc (中国手语)",
    short: "CSL",
    spoken: "zh",
    letterRules: null,
    letters: [...LATIN, "ZH", "CH", "SH", "NG"],
    note: "Chữ cái ngón tay CSL (theo pinyin) khác ASL nên chưa có quy tắc sẵn: dạy mẫu từng chữ.",
  },
  {
    id: "ksl",
    name: "Ngôn ngữ kí hiệu Hàn Quốc (한국수어)",
    short: "KSL",
    spoken: "ko",
    letterRules: null,
    letters: "ㄱ ㄴ ㄷ ㄹ ㅁ ㅂ ㅅ ㅇ ㅈ ㅊ ㅋ ㅌ ㅍ ㅎ ㅏ ㅑ ㅓ ㅕ ㅗ ㅛ ㅜ ㅠ ㅡ ㅣ".split(" "),
    note: "Chữ cái ngón tay KSL là các chữ cái Hangul (자모): dạy mẫu từng chữ.",
  },
];

export function packById(id: string): Pack {
  return PACKS.find((p) => p.id === id) ?? PACKS[0];
}

const c = (id: string, cat: Category, vi: string, en: string, zh: string, ko: string, urgent = false): Concept => ({
  id,
  cat,
  m: { vi, en, zh, ko },
  ...(urgent ? { urgent } : {}),
});

export const CONCEPTS: Concept[] = [
  // người
  c("TOI", "person", "tôi", "I", "我", "저"),
  c("BAN", "person", "bạn", "you", "你", "당신"),
  c("BAC_SI", "person", "bác sĩ", "doctor", "医生", "의사"),
  c("Y_TA", "person", "y tá", "nurse", "护士", "간호사"),
  c("GIA_DINH", "person", "gia đình", "family", "家人", "가족"),
  c("CON", "person", "con", "child", "孩子", "아이"),
  c("DIEC", "person", "người Điếc", "Deaf", "聋人", "농인"),
  c("PHIEN_DICH", "person", "phiên dịch kí hiệu", "sign language interpreter", "手语翻译", "수어 통역사"),
  // cơ thể
  c("DAU_HEAD", "body", "đầu", "head", "头", "머리"),
  c("BUNG", "body", "bụng", "stomach", "肚子", "배"),
  c("NGUC", "body", "ngực", "chest", "胸口", "가슴"),
  c("HONG", "body", "họng", "throat", "喉咙", "목"),
  c("RANG", "body", "răng", "tooth", "牙", "이"),
  c("MAT", "body", "mắt", "eye", "眼睛", "눈"),
  c("TAI", "body", "tai", "ear", "耳朵", "귀"),
  c("LUNG", "body", "lưng", "back", "背", "등"),
  c("TAY", "body", "tay", "hand", "手", "손"),
  c("CHAN", "body", "chân", "leg", "腿", "다리"),
  c("TIM", "body", "tim", "heart", "心脏", "심장"),
  // triệu chứng
  c("DAU", "symptom", "đau", "pain", "疼", "아파요"),
  c("SOT", "symptom", "sốt", "fever", "发烧", "열"),
  c("HO", "symptom", "ho", "cough", "咳嗽", "기침"),
  c("KHO_THO", "symptom", "khó thở", "difficulty breathing", "呼吸困难", "숨쉬기 힘듦", true),
  c("CHONG_MAT", "symptom", "chóng mặt", "dizzy", "头晕", "어지러움"),
  c("BUON_NON", "symptom", "buồn nôn", "nausea", "恶心", "메스꺼움"),
  c("NON", "symptom", "nôn", "vomiting", "呕吐", "구토"),
  c("TIEU_CHAY", "symptom", "tiêu chảy", "diarrhea", "腹泻", "설사"),
  c("MET", "symptom", "mệt", "tired", "累", "피곤함"),
  c("CHAY_MAU", "symptom", "chảy máu", "bleeding", "出血", "출혈", true),
  c("NGUA", "symptom", "ngứa", "itchy", "痒", "가려움"),
  c("SUNG", "symptom", "sưng", "swelling", "肿", "부기"),
  c("DI_UNG", "symptom", "dị ứng", "allergy", "过敏", "알레르기"),
  c("NGAT", "symptom", "ngất", "fainting", "晕倒", "기절", true),
  c("CO_GIAT", "symptom", "co giật", "seizure", "抽搐", "경련", true),
  c("LANH", "symptom", "lạnh", "cold", "冷", "추움"),
  c("MANG_THAI", "symptom", "mang thai", "pregnant", "怀孕", "임신"),
  // chăm sóc
  c("THUOC", "care", "thuốc", "medicine", "药", "약"),
  c("TIEM", "care", "tiêm", "injection", "打针", "주사"),
  c("XET_NGHIEM", "care", "xét nghiệm", "test", "检查", "검사"),
  c("NUOC", "care", "nước", "water", "水", "물"),
  c("AN", "care", "ăn", "eat", "吃", "먹다"),
  c("UONG", "care", "uống", "drink", "喝", "마시다"),
  c("NGU", "care", "ngủ", "sleep", "睡觉", "자다"),
  c("VE_SINH", "care", "nhà vệ sinh", "toilet", "厕所", "화장실"),
  c("BENH_VIEN", "care", "bệnh viện", "hospital", "医院", "병원"),
  c("CAP_CUU", "care", "cấp cứu", "emergency", "急救", "응급", true),
  c("GIUP", "care", "giúp", "help", "帮助", "도움"),
  c("MUON", "care", "muốn", "want", "想", "원하다"),
  c("CAN", "care", "cần", "need", "需要", "필요하다"),
  // thời gian
  c("HOM_NAY", "time", "hôm nay", "today", "今天", "오늘"),
  c("HOM_QUA", "time", "hôm qua", "yesterday", "昨天", "어제"),
  c("NGAY_MAI", "time", "ngày mai", "tomorrow", "明天", "내일"),
  c("SANG", "time", "buổi sáng", "morning", "早上", "아침"),
  c("DEM", "time", "ban đêm", "night", "晚上", "밤"),
  c("NGAY", "time", "ngày", "day", "天", "일"),
  c("TUAN", "time", "tuần", "week", "星期", "주"),
  // mức độ
  c("NHIEU", "amount", "nhiều", "a lot", "很多", "많이"),
  c("IT", "amount", "ít", "a little", "一点", "조금"),
  c("RAT", "amount", "rất", "very", "很", "아주"),
  c("DO_HON", "amount", "đỡ hơn", "better", "好些", "나아짐"),
  c("NANG_HON", "amount", "nặng hơn", "worse", "更严重", "더 심해짐"),
  // trả lời
  c("CO", "reply", "có", "yes", "是", "네"),
  c("KHONG", "reply", "không", "no", "不", "아니요"),
  c("CAM_ON", "reply", "cảm ơn", "thank you", "谢谢", "감사합니다"),
  c("XIN_LOI", "reply", "xin lỗi", "sorry", "对不起", "죄송합니다"),
  c("XIN_CHAO", "reply", "xin chào", "hello", "你好", "안녕하세요"),
  c("HIEU", "reply", "hiểu", "understand", "明白", "이해하다"),
  c("LAP_LAI", "reply", "nhắc lại", "repeat", "重复", "다시"),
  c("CHAM", "reply", "chậm", "slowly", "慢", "천천히"),
  c("VIET", "reply", "viết", "write", "写", "쓰다"),
  // câu hỏi
  c("GI", "question", "gì", "what", "什么", "무엇"),
  c("O_DAU", "question", "ở đâu", "where", "哪里", "어디"),
  c("KHI_NAO", "question", "khi nào", "when", "什么时候", "언제"),
  c("BAO_LAU", "question", "bao lâu", "how long", "多久", "얼마나"),
  c("TAI_SAO", "question", "tại sao", "why", "为什么", "왜"),
  // cảm xúc
  c("SO", "feeling", "sợ", "afraid", "害怕", "무서움"),
  c("TOT", "feeling", "tốt", "good", "好", "좋음"),
];

export const CONCEPT: Record<string, Concept> = Object.fromEntries(CONCEPTS.map((x) => [x.id, x]));

export const CATEGORY_NAME: Record<Category, string> = {
  person: "Người",
  body: "Cơ thể",
  symptom: "Triệu chứng",
  care: "Chăm sóc",
  time: "Thời gian",
  amount: "Mức độ",
  reply: "Trả lời",
  question: "Câu hỏi",
  feeling: "Cảm xúc",
};

/** ASL-style glosses where the English gloss differs from the plain word. */
const ASL_GLOSS: Record<string, string> = { TOI: "ME", DAU: "HURT", BAC_SI: "DOCTOR", CAM_ON: "THANK-YOU", KHO_THO: "BREATHE-HARD", CAP_CUU: "EMERGENCY", DIEC: "DEAF" };

/** The label of a concept in a pack: the gloss its signers would write. */
export function gloss(pack: Pack, id: string): string {
  // a free gloss from a trained model's vocabulary ("g:<word>"): the dataset's own word
  if (id.startsWith("g:")) return pack.spoken === "vi" || pack.id === "asl" ? id.slice(2).toLocaleUpperCase("vi") : id.slice(2);
  const k = CONCEPT[id];
  if (!k) return id;
  if (pack.id === "asl") return ASL_GLOSS[id] ?? k.m.en.toUpperCase().replace(/ /g, "-");
  return pack.spoken === "vi" ? k.m.vi.toUpperCase() : k.m[pack.spoken];
}

export interface Phrase {
  /** Accepted gloss orders (concept ids). The subject TOI may be left out by the signer. */
  forms: string[][];
  s: Record<Lang, string>;
  urgent?: boolean;
}

const ph = (forms: string[][], vi: string, en: string, zh: string, ko: string, urgent = false): Phrase => ({
  forms,
  s: { vi, en, zh, ko },
  ...(urgent ? { urgent } : {}),
});

/** Patient-side statements a Deaf patient most often needs at a clinic. */
export const PHRASES: Phrase[] = [
  ph([["TOI", "DAU", "DAU_HEAD"], ["DAU_HEAD", "DAU"]], "Tôi bị đau đầu.", "I have a headache.", "我头疼。", "머리가 아파요."),
  ph([["TOI", "DAU", "BUNG"], ["BUNG", "DAU"]], "Tôi bị đau bụng.", "I have a stomachache.", "我肚子疼。", "배가 아파요."),
  ph([["TOI", "DAU", "NGUC"], ["NGUC", "DAU"]], "Tôi bị đau ngực.", "I have chest pain.", "我胸口疼。", "가슴이 아파요.", true),
  ph([["TOI", "DAU", "HONG"], ["HONG", "DAU"]], "Tôi bị đau họng.", "I have a sore throat.", "我喉咙疼。", "목이 아파요."),
  ph([["TOI", "DAU", "RANG"], ["RANG", "DAU"]], "Tôi bị đau răng.", "I have a toothache.", "我牙疼。", "이가 아파요."),
  ph([["TOI", "DAU", "LUNG"], ["LUNG", "DAU"]], "Tôi bị đau lưng.", "I have back pain.", "我背疼。", "등이 아파요."),
  ph([["TOI", "DAU", "MAT"], ["MAT", "DAU"]], "Tôi bị đau mắt.", "My eyes hurt.", "我眼睛疼。", "눈이 아파요."),
  ph([["TOI", "DAU", "TAI"], ["TAI", "DAU"]], "Tôi bị đau tai.", "I have an earache.", "我耳朵疼。", "귀가 아파요."),
  ph([["TOI", "DAU", "CHAN"], ["CHAN", "DAU"]], "Tôi bị đau chân.", "My leg hurts.", "我腿疼。", "다리가 아파요."),
  ph([["TOI", "DAU", "TAY"], ["TAY", "DAU"]], "Tôi bị đau tay.", "My hand hurts.", "我手疼。", "손이 아파요."),
  ph([["TOI", "DAU", "TIM"], ["TIM", "DAU"]], "Tôi bị đau tim.", "My heart hurts.", "我心脏疼。", "심장이 아파요.", true),
  ph([["TOI", "SOT"]], "Tôi bị sốt.", "I have a fever.", "我发烧了。", "열이 나요."),
  ph([["TOI", "HO"]], "Tôi bị ho.", "I have a cough.", "我咳嗽。", "기침이 나요."),
  ph([["TOI", "KHO_THO"]], "Tôi bị khó thở.", "I have difficulty breathing.", "我呼吸困难。", "숨쉬기가 힘들어요.", true),
  ph([["TOI", "CHONG_MAT"]], "Tôi bị chóng mặt.", "I feel dizzy.", "我头晕。", "어지러워요."),
  ph([["TOI", "BUON_NON"]], "Tôi buồn nôn.", "I feel nauseous.", "我恶心。", "메스꺼워요."),
  ph([["TOI", "NON"]], "Tôi bị nôn.", "I have been vomiting.", "我呕吐了。", "토했어요."),
  ph([["TOI", "TIEU_CHAY"]], "Tôi bị tiêu chảy.", "I have diarrhea.", "我腹泻。", "설사를 해요."),
  ph([["TOI", "MET"]], "Tôi thấy mệt.", "I feel tired.", "我觉得很累。", "피곤해요."),
  ph([["TOI", "CHAY_MAU"]], "Tôi bị chảy máu.", "I am bleeding.", "我在出血。", "피가 나요.", true),
  ph([["TOI", "NGUA"]], "Tôi bị ngứa.", "I feel itchy.", "我觉得痒。", "가려워요."),
  ph([["TOI", "SUNG"]], "Tôi bị sưng.", "I have swelling.", "我肿了。", "부었어요."),
  ph([["TOI", "DI_UNG", "THUOC"], ["THUOC", "DI_UNG"]], "Tôi bị dị ứng thuốc.", "I am allergic to medicine.", "我对药物过敏。", "저는 약 알레르기가 있어요."),
  ph([["TOI", "DI_UNG"]], "Tôi bị dị ứng.", "I have an allergy.", "我过敏。", "알레르기가 있어요."),
  ph([["TOI", "NGAT"]], "Tôi bị ngất.", "I fainted.", "我晕倒了。", "기절했어요.", true),
  ph([["TOI", "CO_GIAT"]], "Tôi bị co giật.", "I had a seizure.", "我抽搐了。", "경련이 있었어요.", true),
  ph([["TOI", "MANG_THAI"]], "Tôi đang mang thai.", "I am pregnant.", "我怀孕了。", "임신 중이에요."),
  ph([["TOI", "LANH"]], "Tôi thấy lạnh.", "I feel cold.", "我觉得冷。", "추워요."),
  ph([["TOI", "SO"]], "Tôi sợ.", "I am scared.", "我很害怕。", "무서워요."),
  ph([["TOI", "DO_HON"]], "Tôi thấy đỡ hơn.", "I feel better.", "我感觉好些了。", "좀 나아졌어요."),
  ph([["TOI", "NANG_HON"]], "Tôi thấy nặng hơn.", "I feel worse.", "我感觉更严重了。", "더 심해졌어요."),
  ph([["TOI", "UONG", "THUOC"], ["THUOC", "UONG"]], "Tôi đã uống thuốc.", "I have taken medicine.", "我吃过药了。", "약을 먹었어요."),
  ph([["TOI", "KHONG", "AN"], ["AN", "KHONG"]], "Tôi không ăn được.", "I cannot eat.", "我吃不下。", "먹을 수가 없어요."),
  ph([["TOI", "KHONG", "NGU"], ["NGU", "KHONG"]], "Tôi không ngủ được.", "I cannot sleep.", "我睡不着。", "잠을 못 자요."),
  ph([["TOI", "MUON", "UONG", "NUOC"], ["NUOC", "UONG", "MUON"], ["MUON", "NUOC"]], "Tôi muốn uống nước.", "I want to drink water.", "我想喝水。", "물을 마시고 싶어요."),
  ph([["TOI", "MUON", "VE_SINH"], ["VE_SINH", "MUON"]], "Tôi muốn đi vệ sinh.", "I want to go to the toilet.", "我想上厕所。", "화장실에 가고 싶어요."),
  ph([["TOI", "CAN", "GIUP"], ["GIUP", "TOI"], ["GIUP"]], "Xin hãy giúp tôi.", "Please help me.", "请帮帮我。", "도와주세요."),
  ph([["CAP_CUU"]], "Cấp cứu!", "Emergency!", "急救！", "응급 상황이에요!", true),
  ph([["TOI", "KHONG", "HIEU"], ["HIEU", "KHONG"]], "Tôi không hiểu.", "I don't understand.", "我不明白。", "이해하지 못했어요."),
  ph([["TOI", "HIEU"]], "Tôi hiểu.", "I understand.", "我明白了。", "이해했어요."),
  ph([["LAP_LAI"]], "Xin nhắc lại.", "Please repeat that.", "请再说一遍。", "다시 말씀해 주세요."),
  ph([["CHAM"]], "Xin làm chậm lại.", "Please slow down.", "请慢一点。", "천천히 해 주세요."),
  ph([["VIET"]], "Xin viết ra giấy giúp tôi.", "Please write it down for me.", "请写下来。", "글로 써 주세요."),
  ph([["TOI", "DIEC"]], "Tôi là người Điếc.", "I am Deaf.", "我是聋人。", "저는 농인이에요."),
  ph([["TOI", "CAN", "PHIEN_DICH"], ["PHIEN_DICH", "CAN"]], "Tôi cần phiên dịch viên ngôn ngữ kí hiệu.", "I need a sign language interpreter.", "我需要手语翻译。", "수어 통역사가 필요해요."),
  ph([["CAM_ON"]], "Cảm ơn.", "Thank you.", "谢谢。", "감사합니다."),
  ph([["XIN_CHAO"]], "Xin chào.", "Hello.", "你好。", "안녕하세요."),
  ph([["XIN_LOI"]], "Xin lỗi.", "Sorry.", "对不起。", "죄송합니다."),
  ph([["CO"]], "Có.", "Yes.", "是的。", "네."),
  ph([["KHONG"]], "Không.", "No.", "不是。", "아니요."),
];

/** Time words that may open a phrase ("HÔM QUA TÔI SỐT"). */
export const TIME_PREFIX: Record<string, Record<Lang, string>> = {
  HOM_NAY: { vi: "Hôm nay, ", en: "Today, ", zh: "今天", ko: "오늘 " },
  HOM_QUA: { vi: "Hôm qua, ", en: "Yesterday, ", zh: "昨天", ko: "어제 " },
  NGAY_MAI: { vi: "Ngày mai, ", en: "Tomorrow, ", zh: "明天", ko: "내일 " },
  SANG: { vi: "Buổi sáng, ", en: "In the morning, ", zh: "早上", ko: "아침에 " },
  DEM: { vi: "Ban đêm, ", en: "At night, ", zh: "晚上", ko: "밤에 " },
};

/** "for N days / weeks" after a phrase (number from finger counting). */
export function durationSuffix(n: number, unitId: "NGAY" | "TUAN", lang: Lang): string {
  const day = unitId === "NGAY";
  switch (lang) {
    case "vi":
      return ` (đã ${n} ${day ? "ngày" : "tuần"})`;
    case "en":
      return ` (for ${n} ${day ? (n === 1 ? "day" : "days") : n === 1 ? "week" : "weeks"})`;
    case "zh":
      return `（${n}${day ? "天" : "个星期"}了）`;
    case "ko":
      return ` (${n}${day ? "일" : "주"}째)`;
  }
}

export function painLevel(n: number, lang: Lang): string {
  switch (lang) {
    case "vi":
      return `Mức đau của tôi: ${n} trên 10.`;
    case "en":
      return `My pain level is ${n} out of 10.`;
    case "zh":
      return `我的疼痛程度是${n}分（满分10分）。`;
    case "ko":
      return `통증 정도는 10점 중 ${n}점이에요.`;
  }
}
