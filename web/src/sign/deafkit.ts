// What a Deaf patient and a doctor need at the counter beyond recognising signs (research
// summary in docs/NGON_NGU_KI_HIEU.md): a medication card the patient can read at home and an
// "understood?" check.
// Everything here is curated text in the four spoken languages — no machine translation.

import type { Lang } from "./lexicon.ts";

export interface QuickReply {
  id: string;
  /** Concept sequence of the curated phrase (compose / findPhrase). */
  concepts: string[];
  /** Short label on the button (Vietnamese UI). */
  label: string;
  tone?: "yes" | "no" | "urgent";
}

/** The "understood?" check under the doctor's latest message. */
export const UNDERSTOOD: QuickReply = { id: "understood", concepts: ["TOI", "HIEU"], label: "Đã hiểu" };
export const UNCLEAR: QuickReply = { id: "unclear", concepts: ["TOI", "KHONG", "HIEU"], label: "Chưa hiểu" };

// ------------------------------------------------------------------ medication card

export type DoseTime = "morning" | "noon" | "afternoon" | "evening";
export interface MedCard {
  name: string;
  /** Tablets per dose (0.5, 1, 2, 3). */
  amount: number;
  times: DoseTime[];
  meal: "before" | "after" | "any";
  days: number;
}

export const TIME_WORD: Record<DoseTime, Record<Lang, string>> = {
  morning: { vi: "sáng", en: "morning", zh: "早上", ko: "아침" },
  noon: { vi: "trưa", en: "noon", zh: "中午", ko: "점심" },
  afternoon: { vi: "chiều", en: "afternoon", zh: "下午", ko: "오후" },
  evening: { vi: "tối", en: "evening", zh: "晚上", ko: "저녁" },
};

function amountWord(n: number, lang: Lang): string {
  const half = n === 0.5;
  switch (lang) {
    case "vi":
      return half ? "nửa viên" : `${n} viên`;
    case "en":
      return half ? "half a tablet" : `${n} tablet${n === 1 ? "" : "s"}`;
    case "zh":
      return half ? "半片" : `${n}片`;
    case "ko":
      return half ? "반 정" : `${n}정`;
  }
}

/** The card's lines in one language: what, how much, when, with food, how long. */
export function medLines(card: MedCard, lang: Lang): { dose: string; when: string; meal: string; days: string } {
  const times = card.times.map((t) => TIME_WORD[t][lang]);
  const n = card.times.length;
  const join = lang === "zh" ? "、" : ", ";
  const when = {
    vi: `Ngày ${n} lần: ${times.join(join)}`,
    en: `${n} time${n === 1 ? "" : "s"} a day: ${times.join(join)}`,
    zh: `每天${n}次：${times.join(join)}`,
    ko: `하루 ${n}번: ${times.join(join)}`,
  }[lang];
  const dose = { vi: `Mỗi lần ${amountWord(card.amount, lang)}`, en: `Each time ${amountWord(card.amount, lang)}`, zh: `每次${amountWord(card.amount, lang)}`, ko: `한 번에 ${amountWord(card.amount, lang)}` }[lang];
  const meal = {
    before: { vi: "Uống trước khi ăn", en: "Before meals", zh: "饭前服用", ko: "식사 전에" },
    after: { vi: "Uống sau khi ăn", en: "After meals", zh: "饭后服用", ko: "식사 후에" },
    any: { vi: "Lúc nào cũng được", en: "With or without food", zh: "饭前饭后均可", ko: "식사와 관계없이" },
  }[card.meal][lang];
  const days = { vi: `Trong ${card.days} ngày`, en: `For ${card.days} day${card.days === 1 ? "" : "s"}`, zh: `共${card.days}天`, ko: `${card.days}일 동안` }[lang];
  return { dose, when, meal, days };
}

/** Total tablets for the whole course (for the "check your box" line). */
export function medTotal(card: MedCard): number {
  return card.amount * card.times.length * card.days;
}
