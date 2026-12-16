// The end of a session: what the server recorded (score, stars, XP, what was unlocked), what
// was missed and a way to practise exactly that, and the one next step.
import { useEffect, useState, type ReactNode } from "react";
import { ArrowRight, Check, RotateCcw, Target, TrendingUp } from "lucide-react";
import { toast } from "../ui";
import { errText, lpost } from "./api";
import { LANG_NAME, SPEAKER, Stars, tx, type Finish, type Level, type ReviewRow, type Role, type Session, type SessionRequest } from "./common";
import { achievementIcon } from "./icons";
import { useLearn } from "./context";

const MODE_DONE: Record<string, string> = {
  review: "Xong lượt ôn",
  quiz: "Xong bài kiểm tra nhanh",
  vocab: "Xong lượt từ vựng",
  my: "Xong lượt câu của tôi",
  practice: "Xong lượt luyện tập",
  placement: "Xong kiểm tra đầu vào",
};

function rowState(r: ReviewRow): string {
  if (r.verdict === "skipped" || (r.verdict === null && r.tries === 0)) return "Bỏ qua";
  if (r.kind === "speak") return `Nói ${r.score ?? 0}/100`;
  if (r.kind === "match") return `Ghép đúng ${Math.round(r.credit * 100)}%`;
  return r.verdict === "near" ? "Gần đúng" : "Chưa đúng";
}

export function FinishView({
  result,
  session,
  request,
  events,
  onExit,
  onAgain,
}: {
  result: Finish;
  session: Session;
  request: SessionRequest;
  /** Goal and level events that happened on answers during the session. */
  events: { goal: boolean; level: Level | null };
  onExit: () => void;
  onAgain: () => void;
}) {
  const { lang, overview, start, go } = useLearn();
  const [accepting, setAccepting] = useState(false);
  const mode = result.mode;
  const missed = result.review.filter((r) => r.credit < 1);
  const weak = result.weak_refs.slice(0, 30);
  const goal = events.goal || result.goal_reached;
  const levelUp = result.level_up ?? events.level;
  const next = overview && overview.lang === lang ? overview.continue : null;
  const lessonId = mode === "lesson" ? String(result.params.lesson_id ?? "") : "";
  const passed = result.passed;

  // Focus lands on the result so Enter / Space reach the next step at once.
  useEffect(() => {
    document.querySelector<HTMLElement>(".lx-finish-actions .btn-primary")?.focus({ preventScroll: true });
  }, [next?.lesson_id]);

  let heading = MODE_DONE[mode] ?? "Xong buổi học";
  let line: ReactNode = null;
  if (mode === "lesson") {
    heading = passed ? (result.perfect ? `Xong bài «${result.title_vi}», không sai câu nào` : `Xong bài «${result.title_vi}»`) : `Chưa qua bài «${result.title_vi}»`;
    line = passed
      ? result.unit_done
        ? "Bài này khép lại cả chương."
        : result.first_time
          ? "Bài học đã được ghi là xong. Các câu vừa học sẽ quay lại trong Ôn lại."
          : `Kết quả tốt nhất của bài: ${result.lesson?.best ?? result.pct}%.`
      : "Cần đúng từ 60% để bài được tính là xong. Luyện lại các câu chưa vững rồi học lại bài.";
  } else if (mode === "unit_test") {
    heading = passed ? "Qua bài kiểm tra chương" : "Chưa qua bài kiểm tra chương";
    line = passed
      ? result.tested_out?.length
        ? `Đạt từ 80%: ${result.tested_out.length} bài chưa học của chương được đánh dấu xong.`
        : "Đạt từ 80%. Chương này đã vững."
      : "Cần đúng từ 80%. Học thêm các bài của chương rồi kiểm tra lại.";
  } else if (mode === "roleplay" && result.dialogue) {
    heading = `Xong hội thoại, vai ${SPEAKER[result.dialogue.role].toLowerCase()}`;
    line = `Kết quả tốt nhất của vai này: ${result.dialogue.best}% sau ${result.dialogue.runs} lần.`;
  } else if (mode === "placement" && result.placement) {
    line = result.placement.message_vi;
  } else if (mode === "review") {
    line = overview && overview.due.count > 0 ? `Còn ${overview.due.count} mục đến hạn hôm nay.` : "Hôm nay không còn mục nào đến hạn.";
  }

  const acceptPlacement = async () => {
    const p = result.placement;
    if (!p?.lesson_id) return;
    setAccepting(true);
    try {
      await lpost("/api/learn/placement", { lang, lesson_id: p.lesson_index > 0 ? p.lesson_id : null });
      start({ mode: "lesson", lesson_id: p.lesson_id });
    } catch (e) {
      toast(errText(e));
      setAccepting(false);
    }
  };

  // One coloured next step; the rest are quiet.
  const actions: ReactNode[] = [];
  const practiseWeak =
    weak.length > 0 && mode !== "placement" ? (
      <button key="weak" type="button" className="btn btn-soft" onClick={() => start({ mode: "practice", refs: weak })}>
        <RotateCcw size={17} aria-hidden />
        Luyện lại {weak.length} mục chưa vững
      </button>
    ) : null;

  if (mode === "placement" && result.placement?.lesson_id) {
    const p = result.placement;
    actions.push(
      <button key="accept" type="button" className="btn btn-primary btn-lg" onClick={() => void acceptPlacement()} disabled={accepting}>
        {p.lesson_index > 0 ? `Nhận đề xuất: học từ bài ${p.lesson_index + 1}` : "Bắt đầu bài 1"}
        <ArrowRight size={18} aria-hidden />
      </button>,
    );
    if (p.lesson_index > 0) {
      actions.push(
        <button key="decline" type="button" className="btn btn-quiet" onClick={onExit}>
          Không, tôi học từ bài 1
        </button>,
      );
    }
  } else if (mode === "lesson" && !passed) {
    actions.push(
      weak.length > 0 ? (
        <button key="weak" type="button" className="btn btn-primary btn-lg" onClick={() => start({ mode: "practice", refs: weak })}>
          Luyện lại {weak.length} câu chưa vững
          <ArrowRight size={18} aria-hidden />
        </button>
      ) : (
        <button key="again" type="button" className="btn btn-primary btn-lg" onClick={onAgain}>
          Học lại bài này
          <ArrowRight size={18} aria-hidden />
        </button>
      ),
    );
    if (weak.length > 0) {
      actions.push(
        <button key="again" type="button" className="btn btn-quiet" onClick={onAgain}>
          Học lại bài này
        </button>,
      );
    }
  } else if ((mode === "lesson" || (mode === "unit_test" && passed)) && next && next.lesson_id !== lessonId) {
    actions.push(
      <button key="next" type="button" className="btn btn-primary btn-lg" onClick={() => start({ mode: "lesson", lesson_id: next.lesson_id })}>
        Bài tiếp: {next.lesson_vi}
        <ArrowRight size={18} aria-hidden />
      </button>,
    );
    if (practiseWeak) actions.push(practiseWeak);
  } else if (mode === "review" && overview && overview.due.count > 0) {
    actions.push(
      <button key="more" type="button" className="btn btn-primary btn-lg" onClick={() => start({ mode: "review", count: 10 })}>
        Ôn tiếp {Math.min(10, overview.due.count)} mục
        <ArrowRight size={18} aria-hidden />
      </button>,
    );
    if (practiseWeak) actions.push(practiseWeak);
  } else if (mode === "roleplay" && request.mode === "roleplay") {
    const other: Role = request.role === "staff" ? "patient" : "staff";
    actions.push(
      <button key="swap" type="button" className="btn btn-primary btn-lg" onClick={() => start({ ...request, role: other })}>
        Đổi vai: {SPEAKER[other].toLowerCase()}
        <ArrowRight size={18} aria-hidden />
      </button>,
      <button key="again" type="button" className="btn btn-quiet" onClick={onAgain}>
        Đóng vai này lần nữa
      </button>,
    );
    if (practiseWeak) actions.push(practiseWeak);
  } else {
    actions.push(
      <button key="done" type="button" className="btn btn-primary btn-lg" onClick={onExit}>
        Xong
        <Check size={18} aria-hidden />
      </button>,
    );
    if (practiseWeak) actions.push(practiseWeak);
    if (mode !== "lesson" && mode !== "placement") {
      actions.push(
        <button key="again" type="button" className="btn btn-quiet" onClick={onAgain}>
          Làm lượt nữa
        </button>,
      );
    }
  }
  const hasExit = actions.some((a) => (a as { key?: string }).key === "done" || (a as { key?: string }).key === "decline");

  return (
    <div className="lx-finish">
      <section className="lx-ticket lx-finish-ticket" aria-label="Kết quả buổi học">
        <div className="lx-stub">
          {mode === "placement" ? (
            <>
              <span className="lx-stub-t">Đã kiểm tra</span>
              <span className="lx-stub-n num">{result.placement?.checked_lessons.length ?? 0}</span>
              <span className="lx-stub-t">chặng</span>
            </>
          ) : (
            <>
              <span className="lx-stub-t">Đúng</span>
              <span className="lx-stub-n num">{result.pct}%</span>
            </>
          )}
        </div>
        <div className="lx-ticket-body">
          {mode === "lesson" && result.stars !== null && <Stars n={result.stars} size={30} label={`${result.stars} trên 3 sao`} />}
          <h2>{heading}</h2>
          {line && <p>{line}</p>}
          {mode !== "placement" && (
            <p className="lx-finish-facts num">
              <span>
                <strong>{result.correct}</strong>/{result.graded} câu đúng trọn
              </span>
              {result.skipped > 0 && <span>{result.skipped} câu bỏ qua</span>}
              <span>
                <strong>+{result.xp_total} XP</strong>
                {result.xp_bonus > 0 ? ` (${result.xp_answers} trả lời + ${result.xp_bonus} thưởng)` : ""}
              </span>
              {session.simulated && <span className="chip chip-warn">điểm nói là giả lập</span>}
            </p>
          )}
          {mode === "placement" && <p className="lx-muted">Bài kiểm tra đầu vào không ghi điểm và không tính XP.</p>}
        </div>
      </section>

      {(goal || levelUp || result.session_achievements.length > 0) && (
        <ul className="lx-finish-events" aria-label="Vừa đạt được">
          {goal && (
            <li>
              <span className="lx-ev-icon">
                <Target size={20} aria-hidden />
              </span>
              <span>
                <strong>Đạt mục tiêu hôm nay</strong>
                <small className="num">
                  {result.today.xp}/{result.today.goal_xp} XP · {result.today.streak} ngày học liên tiếp
                </small>
              </span>
            </li>
          )}
          {levelUp && (
            <li>
              <span className="lx-ev-icon">
                <TrendingUp size={20} aria-hidden />
              </span>
              <span>
                <strong>
                  Lên cấp {levelUp.level}: {levelUp.title_vi}
                </strong>
                <small className="num">{levelUp.next === null ? "Cấp cao nhất" : `Còn ${levelUp.to_next} XP đến cấp ${levelUp.level + 1}`}</small>
              </span>
            </li>
          )}
          {result.session_achievements.map((a) => {
            const A = achievementIcon(a.icon);
            return (
              <li key={a.id}>
                <span className="lx-ev-icon">
                  <A size={20} aria-hidden />
                </span>
                <span>
                  <strong>Thành tích mới: {a.title_vi}</strong>
                  <small>{a.desc_vi}</small>
                </span>
              </li>
            );
          })}
        </ul>
      )}

      <div className="lx-finish-actions">
        {actions}
        {!hasExit && (
          <button type="button" className="btn btn-ghost" onClick={mode === "roleplay" ? () => go("dialogues") : onExit}>
            {mode === "roleplay" ? "Về Hội thoại" : "Về Học câu"}
          </button>
        )}
      </div>

      {missed.length > 0 && mode !== "placement" && (
        <section className="panel lx-missed" aria-label="Cần xem lại">
          <h3>
            Cần xem lại <span className="lx-muted num">{missed.length} câu</span>
          </h3>
          <ul>
            {missed.map((r) => (
              <li key={r.id}>
                <span className={tx(lang, "lx-missed-text")} lang={lang}>
                  {r.text ?? "Bài ghép cặp"}
                </span>
                <span className="lx-missed-meaning" lang={session.meaning_lang}>
                  {r.meaning ?? ""}
                </span>
                <span className="chip chip-warn">{rowState(r)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
      {missed.length === 0 && mode !== "placement" && result.graded > 0 && (
        <p className="lx-muted lx-finish-clean">Không có câu nào cần xem lại trong buổi này ({LANG_NAME[lang]}).</p>
      )}
    </div>
  );
}
