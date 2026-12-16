// Every exercise kind of the contract, as the learner sees it before and after the server's
// verdict. An exercise reports the answer it is ready to send (`setDraft`); the player sends
// it, and the graded answer (`fb`) comes back in to mark the controls.
import { createContext, useContext, useEffect, useRef, useState, type MutableRefObject, type ReactNode } from "react";
import { Check, CircleX, Mic } from "lucide-react";
import { subscribeMeter } from "../live";
import { Dots } from "../ui";
import { HearButton, LANG_NAME, SPEAKER, isCjk, tx, type Answer, type CardEx, type Choice, type DictationEx, type Exercise, type FillEx, type Lang, type LineEx, type MatchEx, type OrderEx, type PickEx, type SpeakEx } from "./common";
import { gloss, type GlossKey } from "./gloss";

export type Draft = Record<string, unknown>;
/** A key the current exercise may use (digits, letters, Backspace). True when it did. */
export type KeyFn = (e: KeyboardEvent) => boolean;

export interface PlayerApi {
  sid: string;
  lang: Lang;
  ownLang: Lang;
  /** Play the exercise's sound (or one part of a match). */
  hear: (ex: Exercise, slow?: boolean, part?: string) => void;
  /** Why sound is off right now ("" = it can play). */
  noSound: string;
  /** Speaking: the microphone call is in flight; `phase` comes from the live state. */
  listening: boolean;
  phase: string;
  /** Why the microphone cannot be used right now ("" = it can). */
  noMic: string;
  say: () => void;
}
export const PlayerCtx = createContext<PlayerApi | null>(null);
function usePlayer(): PlayerApi {
  const p = useContext(PlayerCtx);
  if (!p) throw new Error("exercise outside the player");
  return p;
}

export interface KindProps<E extends Exercise = Exercise> {
  ex: E;
  fb: Answer | null;
  /** The answer is being checked or was checked: controls no longer change. */
  locked: boolean;
  setDraft: (d: Draft | null) => void;
  keyRef: MutableRefObject<KeyFn | null>;
}

const hearKey = (ex: Exercise, slow = false, part = "") => `x:${ex.id}${part ? `:${part}` : ""}${slow ? ":slow" : ""}`;

function digitOf(e: KeyboardEvent): number {
  if (e.ctrlKey || e.altKey || e.metaKey) return 0;
  if (e.key >= "1" && e.key <= "9") return Number(e.key);
  return e.key === "0" ? 10 : 0;
}

function useKeys(keyRef: MutableRefObject<KeyFn | null>, fn: KeyFn): void {
  useEffect(() => {
    keyRef.current = fn;
    return () => {
      if (keyRef.current === fn) keyRef.current = null;
    };
  });
}

// ------------------------------------------------------------------ shared pieces
function Ask({ k, ex, children }: { k: GlossKey; ex: Exercise; children?: ReactNode }) {
  const { ownLang } = usePlayer();
  const g = gloss(k, ex.lang, ownLang);
  return (
    <div className="lx-ask">
      <h2>
        {g.vi}
        {children}
      </h2>
      {g.own && <p lang={g.ownLang} className={tx(g.ownLang)}>{g.own}</p>}
    </div>
  );
}

export function Target({ text, lang, roman, size = "" }: { text: string; lang: Lang; roman?: string; size?: "" | "md" | "sm" }) {
  return (
    <div className={`lx-target-wrap ${size}`}>
      <p className={tx(lang, "lx-target")} lang={lang}>
        {text}
      </p>
      {roman ? (
        <p className="lx-roman" lang={`${lang}-Latn`}>
          {roman}
        </p>
      ) : null}
    </div>
  );
}

function ExHear({ ex, size = "", only }: { ex: Exercise; size?: "" | "lg"; only?: "normal" }) {
  const { hear, noSound } = usePlayer();
  if (!ex.audio && !ex.done) return null;
  return (
    <span className="lx-hear-pair" title={noSound || undefined}>
      <HearButton k={hearKey(ex)} onPlay={() => hear(ex)} disabled={!!noSound} size={size} />
      {only !== "normal" && <HearButton k={hearKey(ex, true)} slow onPlay={() => hear(ex, true)} disabled={!!noSound} size={size} />}
    </span>
  );
}

function Mark({ state }: { state: "right" | "wrong" | "" }) {
  if (state === "right") {
    return (
      <span className="lx-mark right">
        <Check size={18} aria-hidden />
        <span className="visually-hidden">đáp án đúng</span>
      </span>
    );
  }
  if (state === "wrong") {
    return (
      <span className="lx-mark wrong">
        <CircleX size={18} aria-hidden />
        <span className="visually-hidden">bạn chọn, chưa đúng</span>
      </span>
    );
  }
  return null;
}

function Options({
  choices,
  lang,
  chosen,
  right,
  locked,
  onPick,
  compact,
}: {
  choices: Choice[];
  lang: Lang;
  chosen: string | null;
  /** The right id once graded. */
  right: string | undefined;
  locked: boolean;
  onPick: (id: string) => void;
  compact?: boolean;
}) {
  const long = choices.some((c) => c.text.length > (isCjk(c.lang ?? lang) ? 14 : 34));
  return (
    <div className={`lx-opts${compact ? " compact" : ""}${long ? " one" : ""}`} role="group" aria-label="Các lựa chọn">
      {choices.map((c, i) => {
        const cl = c.lang ?? lang;
        const state = right ? (c.id === right ? "right" : c.id === chosen ? "wrong" : "dim") : "";
        return (
          <button
            key={c.id}
            type="button"
            data-lx="opt"
            className={`lx-opt ${state}`}
            aria-pressed={chosen === c.id}
            aria-disabled={locked || undefined}
            onClick={() => !locked && onPick(c.id)}
          >
            <span className="lx-opt-n num" aria-hidden>
              {i + 1}
            </span>
            <span className="lx-opt-text">
              <span lang={cl} className={tx(cl)}>
                {c.text}
              </span>
              {c.roman && <small lang={`${cl}-Latn`}>{c.roman}</small>}
            </span>
            <Mark state={state === "right" ? "right" : state === "wrong" ? "wrong" : ""} />
          </button>
        );
      })}
    </div>
  );
}

// ------------------------------------------------------------------ card, line
export function Card({ ex }: KindProps<CardEx>) {
  const word = ex.item.type === "word";
  return (
    <div className="lx-ex lx-ex-card">
      <Ask k={ex.item.new ? (word ? "card_word" : "card") : "card_again"} ex={ex} />
      <Target text={ex.text} lang={ex.lang} roman={ex.roman} />
      <p className={tx(ex.meaning_lang, "lx-meaning")} lang={ex.meaning_lang}>
        {ex.meaning}
      </p>
      {ex.speaker && ex.speaker !== "both" && <p className="lx-who">{SPEAKER[ex.speaker]} nói câu này</p>}
      <ExHear ex={ex} size="lg" />
    </div>
  );
}

export function Line({ ex }: KindProps<LineEx>) {
  return (
    <div className="lx-ex lx-ex-card">
      <Ask k="line" ex={ex}>
        {ex.speaker && ex.speaker !== "both" ? <span className="lx-ask-who"> · {SPEAKER[ex.speaker]}</span> : null}
      </Ask>
      <Target text={ex.text} lang={ex.lang} roman={ex.roman} />
      <p className={tx(ex.meaning_lang, "lx-meaning")} lang={ex.meaning_lang}>
        {ex.meaning}
      </p>
      <ExHear ex={ex} size="lg" />
    </div>
  );
}

// ------------------------------------------------------------------ the four pick kinds
export function Pick({ ex, fb, locked, setDraft, keyRef }: KindProps<PickEx>) {
  const [chosen, setChosen] = useState<string | null>(null);
  const pick = (id: string) => {
    if (locked) return;
    setChosen(id);
    setDraft({ choice: id });
  };
  useKeys(keyRef, (e) => {
    const n = digitOf(e);
    if (!n || n > ex.choices.length || locked) return false;
    pick(ex.choices[n - 1].id);
    return true;
  });
  const listening = ex.kind === "listen_meaning" || ex.kind === "listen_text";
  return (
    <div className="lx-ex">
      <Ask k={ex.kind} ex={ex} />
      {listening ? (
        <div className="lx-listen">
          <ExHear ex={ex} size="lg" />
        </div>
      ) : ex.prompt ? (
        ex.kind === "text_meaning" ? (
          <div className="lx-prompt-row">
            <Target text={ex.prompt.text} lang={ex.prompt.lang} roman={ex.prompt.roman} />
            <ExHear ex={ex} />
          </div>
        ) : (
          <p className={tx(ex.prompt.lang, "lx-prompt")} lang={ex.prompt.lang}>
            {ex.prompt.text}
          </p>
        )
      ) : null}
      <Options choices={ex.choices} lang={ex.lang} chosen={fb?.detail?.chosen ?? chosen} right={fb?.detail?.choice} locked={locked} onPick={pick} />
    </div>
  );
}

// ------------------------------------------------------------------ order
export function Order({ ex, fb, locked, setDraft, keyRef }: KindProps<OrderEx>) {
  const [placed, setPlaced] = useState<string[]>([]);
  const byId = Object.fromEntries(ex.tiles.map((t) => [t.id, t]));
  const apply = (next: string[]) => {
    setPlaced(next);
    setDraft(next.length === ex.tiles.length ? { order: next } : null);
  };
  const add = (id: string) => !locked && !placed.includes(id) && apply([...placed, id]);
  const remove = (id: string) => !locked && apply(placed.filter((x) => x !== id));
  useKeys(keyRef, (e) => {
    if (locked) return false;
    if (e.key === "Backspace" && placed.length) {
      apply(placed.slice(0, -1));
      return true;
    }
    const n = digitOf(e);
    if (!n || n > ex.tiles.length) return false;
    const id = ex.tiles[n - 1].id;
    if (placed.includes(id)) remove(id);
    else add(id);
    return true;
  });
  const okOf = Object.fromEntries((fb?.detail?.tiles ?? []).map((t) => [t.id, t.ok]));
  const cjk = isCjk(ex.lang);
  return (
    <div className="lx-ex">
      <Ask k="order" ex={ex} />
      <p className={tx(ex.prompt.lang, "lx-prompt")} lang={ex.prompt.lang}>
        {ex.prompt.text}
      </p>
      <div className={`lx-answer-line${cjk ? " cjk" : ""}`} aria-label="Câu của bạn" role="group">
        {placed.length === 0 && <span className="lx-answer-hint">Bấm các ô bên dưới theo thứ tự của câu</span>}
        {placed.map((id) => (
          <button
            key={id}
            type="button"
            data-lx="opt"
            className={`lx-tile placed${fb ? (okOf[id] ? " ok" : " miss") : ""}`}
            onClick={() => remove(id)}
            aria-disabled={locked || undefined}
            aria-label={`${byId[id].text}${fb ? (okOf[id] ? ", đúng chỗ" : ", chưa đúng chỗ") : ", bấm để gỡ"}`}
          >
            <span className="lx-tile-text">
              <span lang={ex.lang}>{byId[id].text}</span>
              {byId[id].roman && <small lang={`${ex.lang}-Latn`}>{byId[id].roman}</small>}
            </span>
          </button>
        ))}
      </div>
      <div className={`lx-bank${cjk ? " cjk" : ""}`} role="group" aria-label="Các ô để xếp">
        {ex.tiles.map((t, i) => {
          const used = placed.includes(t.id);
          return (
            <button
              key={t.id}
              type="button"
              data-lx="opt"
              className={`lx-tile${used ? " used" : ""}`}
              onClick={() => add(t.id)}
              disabled={used}
              aria-disabled={locked || undefined}
              aria-hidden={used || undefined}
            >
              {i < 10 && (
                <span className="lx-opt-n num" aria-hidden>
                  {(i + 1) % 10}
                </span>
              )}
              <span className="lx-tile-text">
                <span lang={ex.lang}>{t.text}</span>
                {t.roman && <small lang={`${ex.lang}-Latn`}>{t.roman}</small>}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ fill
function typingNote(lang: Lang, accepts: readonly string[] | undefined): string {
  const roman = !!accepts?.includes("roman");
  if (lang === "zh") return roman ? "Gõ chữ Hán hoặc pinyin: «nǐ hǎo» hay «ni3 hao3». Pinyin không ghi thanh được tính là gần đúng." : "Gõ bằng chữ Hán.";
  if (lang === "ko") return roman ? "Gõ Hangul, hoặc phiên âm Latinh như «annyeonghaseyo»." : "Gõ bằng Hangul.";
  if (lang === "vi") return "Gõ đủ dấu: thiếu hoặc sai dấu thanh được tính là gần đúng. Missing tone marks count as nearly right.";
  return "Chữ hoa, chữ thường và dấu câu không tính.";
}

function TypeBox({
  value,
  onChange,
  lang,
  locked,
  label,
  inline,
  chars,
}: {
  value: string;
  onChange: (v: string) => void;
  lang: Lang;
  locked: boolean;
  label: string;
  inline?: boolean;
  chars?: number;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    ref.current?.focus({ preventScroll: true });
  }, []);
  return (
    <input
      ref={ref}
      type="text"
      className={inline ? "lx-blank-input" : "lx-type"}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      readOnly={locked}
      aria-label={label}
      lang={lang}
      size={inline ? Math.max(5, (chars ?? 4) * (isCjk(lang) ? 3 : 1) + 2) : undefined}
      maxLength={400}
      spellCheck={false}
      autoComplete="off"
      autoCapitalize="off"
      autoCorrect="off"
    />
  );
}

export function Fill({ ex, fb, locked, setDraft, keyRef }: KindProps<FillEx>) {
  const [chosen, setChosen] = useState<string | null>(null);
  const [text, setText] = useState("");
  const choose = ex.mode === "choose";
  const pick = (id: string) => {
    if (locked) return;
    setChosen(id);
    setDraft({ choice: id });
  };
  useKeys(keyRef, (e) => {
    if (!choose || locked) return false;
    const n = digitOf(e);
    if (!n || n > (ex.choices?.length ?? 0)) return false;
    pick(ex.choices![n - 1].id);
    return true;
  });
  const rightId = fb?.detail?.choice;
  const rightText = choose ? ex.choices?.find((c) => c.id === rightId)?.text : fb?.detail?.answer;
  const mine = choose ? ex.choices?.find((c) => c.id === (fb?.detail?.chosen ?? chosen))?.text : text;
  const good = !!fb && (fb.verdict === "correct" || (choose && rightId === (fb.detail?.chosen ?? chosen)));
  return (
    <div className="lx-ex">
      <Ask k={choose ? "fill_choose" : "fill_type"} ex={ex} />
      <p className={tx(ex.prompt.lang, "lx-prompt")} lang={ex.prompt.lang}>
        {ex.prompt.text}
      </p>
      <p className={tx(ex.lang, "lx-sentence")} lang={ex.lang}>
        {ex.before}
        {fb ? (
          <span className="lx-blank done">
            {!good && mine ? <s className="lx-blank-mine">{mine}</s> : null}
            <b className={good ? "ok" : "fix"}>{rightText ?? mine}</b>
          </span>
        ) : choose ? (
          <span className={`lx-blank${mine ? " filled" : ""}`} style={{ minWidth: `${Math.max(3, ex.blank.chars) * (isCjk(ex.lang) ? 1.1 : 0.62)}em` }}>
            {mine ?? " "}
          </span>
        ) : (
          <TypeBox
            inline
            chars={ex.blank.chars}
            value={text}
            onChange={(v) => {
              setText(v);
              setDraft(v.trim() ? { text: v } : null);
            }}
            lang={ex.lang}
            locked={locked}
            label="Từ còn thiếu"
          />
        )}
        {ex.after}
      </p>
      {ex.hint && (
        <p className="lx-hint-line">
          Từ cần điền nghĩa là{" "}
          <strong lang={ex.hint.lang} className={tx(ex.hint.lang)}>
            {ex.hint.text}
          </strong>
        </p>
      )}
      {choose ? (
        <Options choices={ex.choices ?? []} lang={ex.lang} chosen={fb?.detail?.chosen ?? chosen} right={rightId} locked={locked} onPick={pick} compact />
      ) : (
        <p className="lx-type-note">{typingNote(ex.lang, ex.accepts)}</p>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ dictation
export function Dictation({ ex, locked, setDraft }: KindProps<DictationEx>) {
  const [text, setText] = useState("");
  return (
    <div className="lx-ex">
      <Ask k="dictation" ex={ex} />
      <div className="lx-listen">
        <ExHear ex={ex} size="lg" />
        <span className="lx-muted num">
          Câu có {ex.units} từ
        </span>
      </div>
      <TypeBox
        value={text}
        onChange={(v) => {
          setText(v);
          setDraft(v.trim() ? { text: v } : null);
        }}
        lang={ex.lang}
        locked={locked}
        label={`Gõ lại câu ${LANG_NAME[ex.lang]} vừa nghe`}
      />
      <p className="lx-type-note">{typingNote(ex.lang, ex.accepts)}</p>
      <p className="lx-hint-line">
        Nghĩa của câu:{" "}
        <span lang={ex.meaning.lang} className={tx(ex.meaning.lang)}>
          {ex.meaning.text}
        </span>
      </p>
    </div>
  );
}

// ------------------------------------------------------------------ match
const LETTERS = "abcdefghij";

export function Match({ ex, fb, locked, setDraft, keyRef }: KindProps<MatchEx>) {
  const { hear, noSound } = usePlayer();
  const [pairs, setPairs] = useState<Record<string, string>>({});
  const [sel, setSel] = useState<string | null>(null);
  const apply = (next: Record<string, string>) => {
    setPairs(next);
    setDraft(Object.keys(next).length === ex.left.length ? { pairs: Object.entries(next) } : null);
  };
  const onLeft = (id: string) => {
    if (locked) return;
    if (pairs[id]) {
      const { [id]: _gone, ...rest } = pairs;
      apply(rest);
    }
    // Picking a sentence always selects it (the next free one is pre-selected after a pair,
    // and a learner who clicks it anyway must not lose the selection).
    setSel(id);
  };
  const onRight = (id: string) => {
    if (locked) return;
    const holder = Object.keys(pairs).find((l) => pairs[l] === id);
    if (!sel) {
      if (holder) {
        const { [holder]: _gone, ...rest } = pairs;
        apply(rest);
        setSel(holder);
      }
      return;
    }
    const next = { ...pairs };
    if (holder) delete next[holder];
    next[sel] = id;
    apply(next);
    setSel(ex.left.find((l) => !next[l.id])?.id ?? null);
  };
  useKeys(keyRef, (e) => {
    if (locked || e.ctrlKey || e.altKey || e.metaKey) return false;
    const n = digitOf(e);
    if (n && n <= ex.left.length) {
      onLeft(ex.left[n - 1].id);
      return true;
    }
    const k = LETTERS.indexOf(e.key.toLowerCase());
    if (e.key.length === 1 && k >= 0 && k < ex.right.length) {
      onRight(ex.right[k].id);
      return true;
    }
    return false;
  });
  const graded = Object.fromEntries((fb?.detail?.pairs ?? []).map((p) => [p.left, p.ok]));
  const tagOf = (leftId: string) => ex.left.findIndex((l) => l.id === leftId) + 1;
  return (
    <div className="lx-ex">
      <Ask k="match" ex={ex} />
      <div className="lx-match">
        <ul aria-label={`Câu ${LANG_NAME[ex.lang]}`}>
          {ex.left.map((l, i) => {
            const state = fb ? (graded[l.id] ? " ok" : " miss") : sel === l.id ? " sel" : pairs[l.id] ? " paired" : "";
            return (
              <li key={l.id} className={`lx-match-item${state}`}>
                <button type="button" data-lx="opt" className="lx-match-pick" onClick={() => onLeft(l.id)} aria-pressed={sel === l.id} aria-disabled={locked || undefined}>
                  <span className="lx-opt-n num" aria-hidden>
                    {i + 1}
                  </span>
                  <span className="lx-opt-text">
                    <span lang={l.lang} className={tx(l.lang)}>
                      {l.text}
                    </span>
                    {l.roman && <small lang={`${l.lang}-Latn`}>{l.roman}</small>}
                  </span>
                  {fb && <Mark state={graded[l.id] ? "right" : "wrong"} />}
                </button>
                {ex.audio && <HearButton k={hearKey(ex, false, l.id)} onPlay={() => hear(ex, false, l.id)} disabled={!!noSound} size="sm" iconOnly label={`Nghe câu ${i + 1}`} />}
              </li>
            );
          })}
        </ul>
        <ul aria-label="Nghĩa">
          {ex.right.map((r, i) => {
            const holder = Object.keys(pairs).find((l) => pairs[l] === r.id);
            const state = fb ? (holder && graded[holder] ? " ok" : " miss") : holder ? " paired" : "";
            return (
              <li key={r.id} className={`lx-match-item${state}`}>
                <button type="button" data-lx="opt" className="lx-match-pick" onClick={() => onRight(r.id)} aria-disabled={locked || undefined}>
                  <span className="lx-opt-n" aria-hidden>
                    {LETTERS[i]}
                  </span>
                  <span className="lx-opt-text">
                    <span lang={r.lang} className={tx(r.lang)}>
                      {r.text}
                    </span>
                  </span>
                  <span className={`lx-pair-tag num${holder ? "" : " none"}`}>
                    {holder ? (
                      <>
                        <span className="visually-hidden">ghép với câu </span>
                        {tagOf(holder)}
                      </>
                    ) : null}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </div>
      {!fb && <p className="lx-type-note">Chọn một câu bên trái rồi chọn nghĩa của nó bên phải. Bấm lại để gỡ một cặp.</p>}
    </div>
  );
}

// ------------------------------------------------------------------ speak
export function MicButton({ live, disabled, quiet, onClick, label }: { live: boolean; disabled: boolean; quiet: boolean; onClick: () => void; label: string }) {
  const ref = useRef<HTMLButtonElement>(null);
  // The live level arrives ~12 times a second: write it to a CSS variable, no render.
  useEffect(() => {
    if (!live) return;
    const el = ref.current;
    const off = subscribeMeter((m) => el?.style.setProperty("--lvl", String(Math.min(1, m.practice_level * 4))));
    return () => {
      off();
      el?.style.setProperty("--lvl", "0");
    };
  }, [live]);
  return (
    <button ref={ref} type="button" className={`lx-mic${live ? " on" : ""}${quiet && !live ? " quiet" : ""}`} onClick={onClick} disabled={disabled || live} aria-label={label}>
      <Mic size={34} aria-hidden />
      <span className="lx-mic-ring" aria-hidden />
    </button>
  );
}

export function Speak({ ex, fb }: KindProps<SpeakEx>) {
  const { listening, phase, noMic, say, ownLang } = usePlayer();
  const hidden = ex.reveal === "meaning" && !ex.text;
  const shownText = ex.text ?? fb?.solution?.text ?? null;
  const tried = !!fb && fb.ok;
  const label = listening ? (phase === "transcribing" ? "Đang chấm" : "Đang nghe, nói to cả câu") : noMic ? "Chưa nói được lúc này" : tried ? "Nói lại" : "Bấm rồi nói cả câu";
  return (
    <div className="lx-ex lx-ex-speak">
      <Ask k={hidden ? "speak_hidden" : "speak"} ex={ex}>
        {ex.turn !== undefined && ex.speaker && ex.speaker !== "both" ? <span className="lx-ask-who"> · lượt của bạn, vai {SPEAKER[ex.speaker].toLowerCase()}</span> : null}
      </Ask>
      <p className={tx(ex.prompt.lang, "lx-prompt")} lang={ex.prompt.lang}>
        {ex.prompt.text}
      </p>
      {shownText ? (
        <Target text={shownText} lang={ex.lang} roman={ex.roman || fb?.solution?.roman} />
      ) : (
        <p className="lx-hidden-text">Câu {LANG_NAME[ex.lang]} được giấu. Nói theo nghĩa; cần gợi ý thì nghe mẫu.</p>
      )}
      <div className="lx-speak-row">
        <MicButton live={listening} disabled={!!noMic} quiet={tried} onClick={say} label={label} />
        <div className="lx-speak-label" aria-live="polite">
          <strong>
            {label}
            {listening && <Dots />}
          </strong>
          {!listening && !tried && !noMic && (
            <small>
              Máy tự dừng khi bạn nói xong.
              {ex.lang === "vi" && ownLang === "en" ? <span lang="en"> It stops by itself when you finish.</span> : null}
            </small>
          )}
          {noMic && !listening && <small>{noMic}</small>}
        </div>
        <ExHear ex={ex} />
      </div>
    </div>
  );
}

export function ExerciseView(props: KindProps): ReactNode {
  const { ex } = props;
  switch (ex.kind) {
    case "card":
      return <Card {...(props as KindProps<CardEx>)} />;
    case "line":
      return <Line {...(props as KindProps<LineEx>)} />;
    case "listen_meaning":
    case "listen_text":
    case "text_meaning":
    case "meaning_pick":
      return <Pick {...(props as KindProps<PickEx>)} />;
    case "order":
      return <Order {...(props as KindProps<OrderEx>)} />;
    case "fill":
      return <Fill {...(props as KindProps<FillEx>)} />;
    case "dictation":
      return <Dictation {...(props as KindProps<DictationEx>)} />;
    case "match":
      return <Match {...(props as KindProps<MatchEx>)} />;
    case "speak":
      return <Speak {...(props as KindProps<SpeakEx>)} />;
  }
}
