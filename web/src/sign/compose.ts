// Signed tokens → a sentence in a spoken language.
//
// Curated phrases first (checked sentences in all four languages, with an optional opening time
// word and a trailing "N days / weeks"); otherwise the words are joined in signing order and the
// translation pipeline (MT) smooths the grammar into the other language.

import { CONCEPT, type Lang, PHRASES, type Phrase, TIME_PREFIX, durationSuffix, painLevel } from "./lexicon.ts";
import type { Candidate } from "./types.ts";

export type Token =
  | { kind: "sign"; concept: string; alts: Candidate[]; uncertain: boolean }
  | { kind: "word"; text: string }
  | { kind: "number"; n: number }
  | { kind: "pain"; n: number };

export interface Composed {
  text: string;
  /** "phrase": a curated sentence; "words": joined word by word. */
  method: "phrase" | "words" | "empty";
  urgent: boolean;
  phrase: Phrase | null;
}

const QUESTION = new Set(["GI", "O_DAU", "KHI_NAO", "BAO_LAU", "TAI_SAO"]);

function sameSeq(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i]);
}

export function findPhrase(core: string[]): Phrase | null {
  if (!core.length) return null;
  for (const p of PHRASES) {
    for (const f of p.forms) {
      if (sameSeq(f, core)) return p;
      // the subject is often left out ("ĐAU ĐẦU" = "Tôi bị đau đầu")
      if (f[0] === "TOI" && sameSeq(f.slice(1), core)) return p;
      if (core[0] === "TOI" && f[0] !== "TOI" && sameSeq(f, core.slice(1))) return p;
    }
  }
  return null;
}

function lowerFirst(s: string, lang: Lang): string {
  if (lang === "en" && /^I\b/.test(s)) return s;
  if (lang !== "vi" && lang !== "en") return s;
  return s.charAt(0).toLocaleLowerCase("vi") + s.slice(1);
}

function word(t: Token, lang: Lang): string {
  switch (t.kind) {
    case "sign":
      return CONCEPT[t.concept]?.m[lang] ?? (t.concept.startsWith("g:") ? t.concept.slice(2) : t.concept);
    case "word":
      return t.text;
    case "number":
      return String(t.n);
    case "pain":
      return painLevel(t.n, lang);
  }
}

function joinWords(words: string[], lang: Lang): string {
  if (lang === "zh") return words.join("");
  return words.join(" ");
}

function finish(s: string, lang: Lang, question: boolean): string {
  let out = s.trim();
  if (!out) return out;
  if (lang === "vi" || lang === "en") out = out.charAt(0).toLocaleUpperCase("vi") + out.slice(1);
  if (/[.!?。！？]$/.test(out)) return out;
  if (lang === "zh") return out + (question ? "？" : "。");
  return out + (question ? "?" : ".");
}

export function compose(tokens: Token[], lang: Lang): Composed {
  const toks = tokens.filter((t) => !(t.kind === "sign" && !t.concept));
  if (!toks.length) return { text: "", method: "empty", urgent: false, phrase: null };
  const urgentWord = toks.some((t) => t.kind === "sign" && CONCEPT[t.concept]?.urgent);
  // A lone pain-scale answer.
  if (toks.length === 1 && toks[0].kind === "pain") {
    return { text: painLevel(toks[0].n, lang), method: "phrase", urgent: toks[0].n >= 8, phrase: null };
  }
  let body = toks;
  let prefix = "";
  const first = body[0];
  if (first.kind === "sign" && TIME_PREFIX[first.concept] && body.length > 1) {
    prefix = TIME_PREFIX[first.concept][lang];
    body = body.slice(1);
  }
  let suffix = "";
  const n = body.length;
  if (n >= 3) {
    const a = body[n - 2];
    const b = body[n - 1];
    if (a.kind === "number" && b.kind === "sign" && (b.concept === "NGAY" || b.concept === "TUAN")) {
      suffix = durationSuffix(a.n, b.concept, lang);
      body = body.slice(0, n - 2);
    }
  }
  if (body.every((t) => t.kind === "sign")) {
    const core = body.map((t) => (t as { concept: string }).concept);
    const p = findPhrase(core);
    if (p) {
      let s = p.s[lang];
      if (prefix) s = prefix + lowerFirst(s, lang);
      if (suffix) s = s.replace(/[.。]$/, "") + suffix + (lang === "zh" ? "。" : ".");
      return { text: s, method: "phrase", urgent: !!p.urgent || urgentWord, phrase: p };
    }
  }
  const words = spellRuns(toks, lang);
  const question = toks.some((t) => t.kind === "sign" && QUESTION.has(t.concept));
  return { text: finish(joinWords(words, lang), lang, question), method: "words", urgent: urgentWord, phrase: null };
}

/** A recognised fingerspelled letter (the basic sets' models output "A", "Ă", "Đ" … as words). */
function letterOf(t: Token): string | null {
  if (t.kind !== "sign" || !t.concept.startsWith("g:")) return null;
  const s = t.concept.slice(2);
  return /^\p{Lu}$/u.test(s) ? s : null;
}

/** Words of the tokens, a run of two or more spelled letters joined into one word (a name). */
function spellRuns(toks: Token[], lang: Lang): string[] {
  const out: string[] = [];
  let run: string[] = [];
  const end = () => {
    if (run.length >= 2) out.push(spell(run));
    else out.push(...run);
    run = [];
  };
  for (const t of toks) {
    const l = letterOf(t);
    if (l) {
      run.push(l);
      continue;
    }
    end();
    out.push(word(t, lang));
  }
  end();
  return out;
}

/** Fingerspelled letters → one word (Vietnamese letters with marks stay as taught). */
export function spell(letters: string[]): string {
  const s = letters.join("");
  return s.charAt(0) + s.slice(1).toLocaleLowerCase("vi");
}
