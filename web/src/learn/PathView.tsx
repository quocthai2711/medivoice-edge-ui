// "Lộ trình": the units and their lessons with their real states, stars and mastery, the
// unit test, and what each lesson is for.
import { useState } from "react";
import { Check, ChevronDown, ClipboardCheck, Lock } from "lucide-react";
import { toast } from "../ui";
import { errText, lget, lpost } from "./api";
import { Bar, DraftNote, LANG_NAME, Note, Problem, Skeleton, Stars, shortDay, useLoad, type PathLesson, type PathUnit, type PathView as PathData } from "./common";
import { lessonIcon } from "./icons";
import { useLearn } from "./context";
import "./views.css";

const LEVEL_WORD = ["", "Dễ", "Vừa", "Khó"];

export function PathView() {
  const { lang, epoch, start, bump } = useLearn();
  const path = useLoad(() => lget<PathData>(`/api/learn/path?lang=${lang}`), `path:${lang}:${epoch}`);
  const [toggled, setToggled] = useState<Record<string, boolean>>({});

  if (!path.data) return path.error ? <Problem title="Chưa mở được lộ trình" message={path.error} onRetry={path.reload} /> : <Skeleton rows={7} label="Đang mở lộ trình…" />;
  const { units, totals } = path.data;
  const startLesson = totals.start_lesson ? units.flatMap((u) => u.lessons).find((l) => l.id === totals.start_lesson) : null;
  const currentUnit = totals.current_unit ?? units[0]?.id;
  const isOpen = (u: PathUnit) => toggled[u.id] ?? u.id === currentUnit;

  const clearStart = async () => {
    try {
      await lpost("/api/learn/placement", { lang, lesson_id: null });
      bump();
    } catch (e) {
      toast(errText(e));
    }
  };

  return (
    <div className="lx-path">
      <div className="lx-view-head">
        <div>
          <h2>Lộ trình {LANG_NAME[lang]}</h2>
          <p className="lx-muted num">
            {totals.lessons_done}/{totals.lessons_total} bài · {totals.units_done}/{totals.units_total} chương · {totals.stars}/{totals.stars_max} sao · độ
            vững {totals.mastery}%
          </p>
        </div>
        <button type="button" className="btn btn-quiet" onClick={() => start({ mode: "placement" })}>
          <ClipboardCheck size={17} aria-hidden />
          Kiểm tra đầu vào
        </button>
      </div>

      {startLesson && (
        <Note tone="info">
          Lộ trình bắt đầu từ bài {startLesson.index + 1} «{startLesson.vi}» theo kết quả kiểm tra đầu vào; các bài trước đó được để mở, không bắt buộc.{" "}
          <button type="button" className="lx-link inline" onClick={() => void clearStart()}>
            Học lại từ bài 1
          </button>
        </Note>
      )}

      <ol className="lx-units">
        {units.map((u) => {
          const open = isOpen(u);
          return (
            <li key={u.id} className={`lx-unit ${u.state}`}>
              <button type="button" className="lx-unit-head" aria-expanded={open} aria-controls={`unit-${u.id}`} onClick={() => setToggled((t) => ({ ...t, [u.id]: !open }))}>
                <span className="lx-stub">
                  <span className="lx-stub-t">Chương</span>
                  <span className="lx-stub-n num">{u.index + 1}</span>
                </span>
                <span className="lx-unit-text">
                  <strong>{u.vi}</strong>
                  <small>
                    {u.state === "done" ? (
                      <>
                        <Check size={14} aria-hidden /> Xong{u.done_day ? ` ngày ${shortDay(u.done_day)}` : ""}
                      </>
                    ) : u.state === "locked" ? (
                      <>
                        <Lock size={13} aria-hidden /> Chưa tới
                      </>
                    ) : (
                      "Đang học"
                    )}
                    <span className="num">
                      {" "}
                      · {u.lessons_done}/{u.lessons_total} bài · {u.stars}/{u.stars_max} sao
                    </span>
                  </small>
                </span>
                <span className="lx-unit-bar">
                  <Bar value={u.mastery} label={`Độ vững của chương ${u.vi}`} tone={u.state === "done" ? "ok" : ""} />
                  <small className="num">độ vững {u.mastery}%</small>
                </span>
                <ChevronDown size={18} aria-hidden className="lx-chev" />
              </button>
              {open && (
                <ol id={`unit-${u.id}`} className="lx-lessons">
                  {u.lessons.map((l) => (
                    <LessonRow key={l.id} lesson={l} onStart={() => start({ mode: "lesson", lesson_id: l.id })} />
                  ))}
                  <li className="lx-lesson test">
                    <span className="lx-node" aria-hidden>
                      <ClipboardCheck size={20} />
                    </span>
                    <span className="lx-lesson-text">
                      <span className="lx-lesson-title">Kiểm tra chương</span>
                      <span className="lx-lesson-use">Hai câu mỗi bài. Đạt từ 80% thì các bài chưa học của chương được tính là xong.</span>
                      {(u.test.best_pct > 0 || u.test.passed_day) && (
                        <span className="lx-lesson-meta num">
                          Tốt nhất {u.test.best_pct}%{u.test.passed_day ? ` · đã qua ngày ${shortDay(u.test.passed_day)}` : " · chưa qua"}
                        </span>
                      )}
                    </span>
                    <span className="lx-lesson-score" />
                    <button type="button" className="btn btn-quiet" onClick={() => start({ mode: "unit_test", unit_id: u.id })}>
                      Kiểm tra
                    </button>
                  </li>
                </ol>
              )}
            </li>
          );
        })}
      </ol>
      <DraftNote />
    </div>
  );
}

function LessonRow({ lesson: l, onStart }: { lesson: PathLesson; onStart: () => void }) {
  const Icon = lessonIcon(l.icon);
  const locked = l.state === "locked";
  const done = l.state === "done";
  const stateWord = done ? "đã xong" : l.current ? "bài tiếp theo" : locked ? "chưa tới" : l.skipped ? "bỏ qua khi xếp chỗ" : "mở";
  return (
    <li className={`lx-lesson ${l.state}${l.current ? " current" : ""}`}>
      <span className="lx-node" aria-hidden>
        {done ? <Check size={22} /> : locked ? <Lock size={18} /> : <Icon size={22} />}
      </span>
      <span className="lx-lesson-text">
        <span className="lx-lesson-title">
          <span className="lx-lesson-num num">Bài {l.index + 1}</span>
          {l.vi}
          <span className="visually-hidden"> ({stateWord})</span>
        </span>
        <span className="lx-lesson-use">{l.use_vi}</span>
        <span className="lx-lesson-meta num">
          {l.count} câu · {LEVEL_WORD[l.level] ?? "Vừa"}
          {l.skipped ? <span className="chip">Bỏ qua khi xếp chỗ</span> : null}
          {l.via === "test" ? <span className="chip">Qua bằng kiểm tra chương</span> : null}
          {l.due > 0 ? <span className="chip chip-warn">{l.due} câu đến hạn ôn</span> : null}
        </span>
      </span>
      <span className="lx-lesson-score">
        {(done || l.stars > 0) && <Stars n={l.stars} size={17} />}
        {l.seen > 0 && (
          <small className="num">
            độ vững {l.mastery}%{l.best_pct ? ` · tốt nhất ${l.best_pct}%` : ""}
          </small>
        )}
      </span>
      <button type="button" className={`btn ${l.current ? "btn-primary" : done ? "btn-quiet" : locked ? "btn-ghost" : "btn-soft"}`} onClick={onStart}>
        {l.current ? (l.seen > 0 ? "Học tiếp" : "Bắt đầu") : done ? "Học lại" : locked ? "Học trước" : "Học"}
      </button>
    </li>
  );
}
