// Exercise instructions. The app speaks Vietnamese; a learner OF Vietnamese (a foreign patient)
// also gets each instruction in the language they chose for meanings, as a small second line.
import type { Lang } from "./types";

type Row = { vi: string; en: string; zh: string; ko: string };

const T = {
  listen_meaning: { vi: "Nghe rồi chọn nghĩa đúng", en: "Listen, then pick the meaning", zh: "听一听，选出正确的意思", ko: "듣고 알맞은 뜻을 고르세요" },
  listen_text: { vi: "Nghe rồi chọn câu vừa nghe", en: "Listen, then pick what you heard", zh: "听一听，选出听到的句子", ko: "듣고 들은 문장을 고르세요" },
  text_meaning: { vi: "Câu này nghĩa là gì?", en: "What does this mean?", zh: "这句话是什么意思？", ko: "이 문장은 무슨 뜻인가요?" },
  meaning_pick: { vi: "Chọn câu có nghĩa này", en: "Pick the sentence with this meaning", zh: "选出表达这个意思的句子", ko: "이 뜻에 맞는 문장을 고르세요" },
  order: { vi: "Xếp các ô thành câu", en: "Put the tiles in order", zh: "把词语排成句子", ko: "낱말을 순서대로 놓으세요" },
  fill_choose: { vi: "Chọn từ điền vào chỗ trống", en: "Pick the missing word", zh: "选词填空", ko: "빈칸에 알맞은 말을 고르세요" },
  fill_type: { vi: "Gõ từ còn thiếu", en: "Type the missing word", zh: "输入缺少的词", ko: "빈칸에 들어갈 말을 입력하세요" },
  dictation: { vi: "Nghe rồi gõ lại câu", en: "Listen, then type the sentence", zh: "听写：输入听到的句子", ko: "듣고 문장을 받아쓰세요" },
  match: { vi: "Ghép mỗi câu với nghĩa của nó", en: "Match each phrase with its meaning", zh: "把句子和意思配对", ko: "문장과 뜻을 짝지으세요" },
  speak: { vi: "Nói câu này", en: "Say this sentence", zh: "请说这句话", ko: "이 문장을 말해 보세요" },
  speak_hidden: { vi: "Nói câu có nghĩa này", en: "Say the sentence that means this", zh: "请说出表达这个意思的句子", ko: "이 뜻의 문장을 말해 보세요" },
  card: { vi: "Câu mới", en: "New phrase", zh: "新句子", ko: "새 문장" },
  card_word: { vi: "Từ mới", en: "New word", zh: "新词", ko: "새 단어" },
  card_again: { vi: "Xem lại", en: "Look again", zh: "再看一遍", ko: "다시 보기" },
  line: { vi: "Lượt lời của người kia", en: "The other person speaks", zh: "对方说", ko: "상대방의 말" },
} satisfies Record<string, Row>;

export type GlossKey = keyof typeof T;

/** Vietnamese instruction and, for a learner of Vietnamese, the same in `own`. */
export function gloss(key: GlossKey, lang: Lang, own: Lang): { vi: string; own: string | null; ownLang: Lang } {
  const row: Row = T[key];
  return { vi: row.vi, own: lang === "vi" && own !== "vi" ? row[own] : null, ownLang: own };
}
