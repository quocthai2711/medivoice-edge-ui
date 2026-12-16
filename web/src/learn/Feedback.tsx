// What the server said about an answer, as something to learn from: verdict, the solution with
// romanisation and meaning, per-unit marks, tone and tone-mark slips, pace, and the learner's
// own attempt to listen back to.
import { CircleCheck, CircleDot, CircleX, Gauge, Play, Target as TargetIcon, TrendingUp } from "lucide-react";
import { playAttempt } from "./api";
import { HearButton, Stars, Wave, isCjk, tellPlay, tx, type Answer, type AttemptInfo, type Exercise, type Lang, type MatchEx, type Solution, type Token } from "./common";
import { achievementIcon } from "./icons";
import { usePlaying } from "./api";

export function scoreWord(score: number): string {
  return score >= 85 ? "Rất tốt" : score >= 65 ? "Khá" : score >= 40 ? "Gần được" : "Thử lại";
}

const TONE: Record<number, string> = { 0: "thanh nhẹ", 1: "thanh 1 (cao, ngang)", 2: "thanh 2 (đi lên)", 3: "thanh 3 (xuống rồi lên)", 4: "thanh 4 (đi xuống)" };

function tokenTitle(t: Token, spoken: boolean): string {
  const who = spoken ? "App nghe" : "Bạn gõ";
  if (t.tone) {
    return t.tone.got < 0
      ? `Đúng âm «${t.tone.syllable}», chưa ghi thanh: cần ${TONE[t.tone.want] ?? "đúng thanh"}`
      : `Đúng âm «${t.tone.syllable}», khác thanh: cần ${TONE[t.tone.want] ?? ""}, ${who.toLowerCase()} thành ${TONE[t.tone.got] ?? ""}`;
  }
  if (t.s === "ok") return spoken ? "App nghe đúng" : "Đúng";
  if (t.s === "near") return t.heard ? `Gần đúng, ${who.toLowerCase()} thành «${t.heard}»` : "Gần đúng";
  return t.heard ? `${who} thành «${t.heard}»` : spoken ? "App chưa nghe ra" : "Còn thiếu";
}

/** The expected text unit by unit: heard / typed right (green), near (dotted amber outline),
 *  missed (amber, wavy underline). Mandarin units carry their pinyin and the tone that slipped. */
export function Tokens({ tokens, lang, spoken }: { tokens: Token[]; lang: Lang; spoken: boolean }) {
  const cjk = isCjk(lang);
  return (
    <p className={`lx-toks${cjk ? " cjk" : ""}`} lang={lang}>
      {tokens.map((t, i) => (
        <span key={i} className={`lx-tk ${t.s}${t.sp && cjk ? " gap" : ""}`} title={tokenTitle(t, spoken)}>
          <b>{t.t}</b>
          {t.r && <small lang={`${lang}-Latn`}>{t.r}</small>}
          {t.tone && (
            <em lang="vi">
              thanh {t.tone.want}
              {t.tone.got >= 0 ? ` ≠ ${t.tone.got}` : ""}
            </em>
          )}
          <span className="visually-hidden" lang="vi">
            : {tokenTitle(t, spoken)}.
          </span>
        </span>
      ))}
    </p>
  );
}

function Envelope({ values }: { values: number[] }) {
  const w = 3;
  const gap = 1.5;
  const h = 26;
  return (
    <svg className="lx-env" width={values.length * (w + gap)} height={h} viewBox={`0 0 ${values.length * (w + gap)} ${h}`} aria-hidden>
      {values.map((v, i) => {
        const bh = Math.max(2, v * h);
        return <rect key={i} x={i * (w + gap)} y={(h - bh) / 2} width={w} height={bh} rx={1.5} />;
      })}
    </svg>
  );
}

function AttemptPlayback({ attempt, k }: { attempt: AttemptInfo; k: string }) {
  const playing = usePlaying();
  const mine = playing === k;
  return (
    <button type="button" className={`btn btn-quiet lx-attempt${mine ? " is-playing" : ""}`} onClick={() => void playAttempt(k).then(tellPlay)} disabled={playing !== null && !mine} aria-busy={mine}>
      {mine ? <Wave /> : <Play size={16} aria-hidden />}
      <span>Nghe lại lần nói của tôi</span>
      {attempt.envelope && <Envelope values={attempt.envelope} />}
      {attempt.seconds ? <span className="lx-muted num">{attempt.seconds.toFixed(1).replace(".", ",")} giây</span> : null}
    </button>
  );
}

function SolutionBlock({ ex, sol, onHear, hearKey, noSound }: { ex: Exercise; sol: Solution; onHear: (slow: boolean) => void; hearKey: string; noSound: string }) {
  if (!sol.text) return null;
  return (
    <div className="lx-sol">
      <div className="lx-sol-text">
        <p className={tx(ex.lang, "lx-sol-target")} lang={ex.lang}>
          {sol.text}
        </p>
        {sol.roman ? (
          <p className="lx-roman" lang={`${ex.lang}-Latn`}>
            {sol.roman}
          </p>
        ) : null}
        {sol.meaning ? (
          <p className={tx(sol.meaning_lang, "lx-sol-meaning")} lang={sol.meaning_lang}>
            {sol.meaning}
          </p>
        ) : null}
        {sol.also && sol.also.length > 0 && (
          <p className="lx-sol-also">
            Cũng đúng:{" "}
            {sol.also.map((a, i) => (
              <span key={a.ref}>
                {i > 0 && ", "}
                <span lang={ex.lang} className={tx(ex.lang)}>
                  {a.text}
                </span>
                {a.roman ? ` (${a.roman})` : ""}
              </span>
            ))}
          </p>
        )}
      </div>
      {sol.audio && (
        <span className="lx-hear-pair" title={noSound || undefined}>
          <HearButton k={hearKey} onPlay={() => onHear(false)} disabled={!!noSound} size="sm" />
          <HearButton k={`${hearKey}:slow`} slow onPlay={() => onHear(true)} disabled={!!noSound} size="sm" />
        </span>
      )}
    </div>
  );
}

export function Feedback({
  ex,
  fb,
  redo,
  noSound,
  onHear,
}: {
  ex: Exercise;
  fb: Answer;
  /** This exercise comes back once at the end of the session. */
  redo: boolean;
  noSound: string;
  onHear: (slow: boolean) => void;
}) {
  const d = fb.detail ?? {};
  const spoken = ex.kind === "speak";
  const score = fb.score ?? 0;
  const tone = spoken ? (score >= 85 ? "ok" : "near") : fb.verdict === "correct" ? "ok" : fb.verdict === "near" ? "near" : "wrong";
  const title = spoken ? scoreWord(score) : fb.verdict === "correct" ? "Đúng rồi" : fb.verdict === "near" ? "Gần đúng" : "Chưa đúng";
  const Icon = tone === "ok" ? CircleCheck : tone === "near" ? CircleDot : CircleX;
  const typed = d.typed !== undefined;
  const solKey = `x:${ex.id}:sol`;
  const showSolution = ex.kind !== "match" && !(spoken && (ex as { reveal?: string }).reveal === "full");
  const wrongPairs = ex.kind === "match" ? (d.pairs ?? []).filter((p) => !p.ok) : [];
  const rightOf = Object.fromEntries(fb.solution?.pairs ?? []);

  return (
    <section className={`lx-fb ${tone}`} role="status" aria-live="polite" aria-label="Kết quả">
      <div className="lx-fb-head">
        <Icon size={24} aria-hidden />
        <strong>{title}</strong>
        {spoken && (
          <span className="lx-fb-score">
            <Stars n={fb.stars ?? 0} size={20} />
            <span className="num">
              {score}
              <small>/100</small>
            </span>
          </span>
        )}
        {!spoken && ex.kind === "dictation" && <span className="lx-fb-score num">{score}/100</span>}
        {ex.kind === "match" && d.total ? (
          <span className="lx-fb-score num">
            {d.right}/{d.total} cặp
          </span>
        ) : null}
        <span className="lx-fb-chips">
          {fb.xp_gained ? <span className="chip chip-info num">+{fb.xp_gained} XP</span> : null}
          {fb.counted === false && !spoken ? <span className="chip">Làm lại · không tính điểm</span> : null}
          {fb.simulated && (spoken || fb.attempt) ? <span className="chip chip-warn">giả lập</span> : null}
          {fb.goal_reached ? (
            <span className="chip chip-ok">
              <TargetIcon size={14} aria-hidden /> Đạt mục tiêu hôm nay
            </span>
          ) : null}
          {fb.level_up ? (
            <span className="chip chip-ok">
              <TrendingUp size={14} aria-hidden /> Lên cấp {fb.level_up.level}
            </span>
          ) : null}
          {(fb.new_achievements ?? []).map((a) => {
            const A = achievementIcon(a.icon);
            return (
              <span key={a.id} className="chip chip-ok">
                <A size={14} aria-hidden /> {a.title_vi}
              </span>
            );
          })}
        </span>
      </div>

      <div className="lx-fb-body">
        {d.tokens && d.tokens.length > 0 && <Tokens tokens={d.tokens} lang={ex.lang} spoken={spoken} />}
        {d.hint && <p className="lx-fb-hint">{d.hint}</p>}
        {spoken && d.heard !== undefined && (
          <p className="lx-fb-heard">
            App nghe được:{" "}
            <q lang={ex.lang} className={tx(ex.lang)}>
              {d.heard}
            </q>
            {ex.lang === "vi" && d.score_loose !== undefined && d.score_loose !== fb.score && <span className="num"> · nếu không tính dấu: {d.score_loose}/100</span>}
            {d.wrong_lang && <span> · nghe giống một ngôn ngữ khác</span>}
          </p>
        )}
        {typed && !spoken && d.typed && fb.verdict !== "correct" && (
          <p className="lx-fb-heard">
            Bạn gõ:{" "}
            <q lang={ex.lang} className={tx(ex.lang)}>
              {d.typed}
            </q>
            {d.input_mode === "roman" ? " (phiên âm Latinh)" : ""}
            {ex.lang === "vi" && d.score_loose !== undefined && d.score_loose !== fb.score && <span className="num"> · nếu không tính dấu: {d.score_loose}/100</span>}
          </p>
        )}
        {d.accepted_as && (
          <p className="lx-fb-heard">
            Được tính là: <span lang={ex.lang} className={tx(ex.lang)}>{d.accepted_as}</span>
          </p>
        )}
        {wrongPairs.length > 0 && (
          <ul className="lx-fb-pairs">
            {wrongPairs.map((p) => {
              const m = ex as MatchEx;
              const l = m.left.find((x) => x.id === p.left);
              const r = m.right.find((x) => x.id === rightOf[p.left]);
              if (!l || !r) return null;
              return (
                <li key={p.left}>
                  <span lang={l.lang} className={tx(l.lang)}>
                    {l.text}
                  </span>
                  <span aria-hidden> = </span>
                  <span className="visually-hidden"> nghĩa là </span>
                  <span lang={r.lang} className={tx(r.lang)}>
                    {r.text}
                  </span>
                </li>
              );
            })}
          </ul>
        )}
        {showSolution && fb.solution && <SolutionBlock ex={ex} sol={fb.solution} onHear={onHear} hearKey={solKey} noSound={noSound} />}
        {spoken && (
          <div className="lx-fb-speak">
            {fb.pace?.hint ? (
              <p className="lx-fb-pace">
                <Gauge size={16} aria-hidden />
                <span>
                  {fb.pace.hint}
                  {fb.pace.simulated ? " (số giả lập)" : ""}
                </span>
              </p>
            ) : null}
            {fb.attempt?.available ? <AttemptPlayback attempt={fb.attempt} k={`x:${ex.id}:mine`} /> : null}
          </div>
        )}
        {spoken && <p className="lx-honest">Điểm nói là mức khớp giữa câu mẫu và chữ mà bộ nhận dạng giọng nói trên máy nghe ra, không phải chấm phát âm.</p>}
        {redo && <p className="lx-fb-redo">Câu này sẽ được hỏi lại ở cuối buổi. Lần làm lại không tính thêm điểm.</p>}
      </div>
    </section>
  );
}
