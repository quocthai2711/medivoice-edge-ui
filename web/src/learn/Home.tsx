// "Hôm nay": who is learning what, today's goal, and the one next thing to do.
import { useState } from "react";
import {
  ArrowRight,
  BookMarked,
  BookOpen,
  Bookmark,
  Check,
  ChevronRight,
  ClipboardCheck,
  Flame,
  MessagesSquare,
  RotateCcw,
  Shuffle,
  Tags,
  AudioLines,
  type LucideIcon,
} from "lucide-react";
import { lget } from "./api";
import {
  Bar,
  LANG_NAME,
  Note,
  Problem,
  Skeleton,
  shortDay,
  store,
  stored,
  useLoad,
  weekday,
  type HistoryDay,
  type Overview,
  type PathLesson,
  type PathUnit,
  type PathView,
  type ReviewInfo,
} from "./common";
import { useLearn, type ViewId } from "./context";

const REVIEW_BATCH = 10;

export function Home() {
  const { lang, overview, overviewError, epoch, refresh, start, go, langStatus, hold } = useLearn();
  const path = useLoad(() => lget<PathView>(`/api/learn/path?lang=${lang}`), `path:${lang}:${epoch}`);
  const week = useLoad(() => lget<{ days: HistoryDay[]; today: unknown }>("/api/learn/history?days=7"), `week:${epoch}`);
  const review = useLoad(() => lget<ReviewInfo>(`/api/learn/review?lang=${lang}`), `review:${lang}:${epoch}`);

  if (!overview) {
    return overviewError ? (
      <Problem title="Chưa mở được bài học" message={overviewError} onRetry={refresh} />
    ) : (
      <Skeleton rows={6} label="Đang mở bài học…" />
    );
  }

  const lessons = path.data?.units.flatMap((u) => u.lessons) ?? [];
  const current = lessons.find((l) => l.id === overview.continue?.lesson_id) ?? null;
  const unit = path.data?.units.find((u) => u.id === overview.continue?.unit_id) ?? null;
  const due = overview.due.count;
  const seenAny = overview.phrases.seen + overview.words.seen > 0 || overview.my.total > 0;
  const reviewFirst = due > 0;
  const preparing = !!langStatus && !langStatus.speak && !langStatus.listen;

  return (
    <div className="lx-home">
      <div className="lx-home-main">
        {hold && <Note tone="info">{hold}</Note>}
        {preparing && (
          <Note tone="info">
            Giọng đọc và nhận dạng {LANG_NAME[lang]} {langStatus.note || "đang chuẩn bị"} trên máy này. Vẫn học được bằng chữ: đọc, chọn nghĩa, xếp
            câu, điền từ; bài nghe và bài nói sẽ có khi cặp ngôn ngữ này được cài.
          </Note>
        )}
        {langStatus && langStatus.listen && !langStatus.loaded && (
          <Note tone="info">Lần nói {LANG_NAME[lang]} đầu tiên, máy cần 10–30 giây để nạp bộ nhận dạng giọng nói.</Note>
        )}

        {reviewFirst ? (
          <ReviewTicket overview={overview} review={review.data} onStart={() => start({ mode: "review", count: REVIEW_BATCH })} />
        ) : overview.continue ? (
          <LessonTicket
            lesson={current}
            unit={unit}
            title={overview.continue.lesson_vi}
            isNew={overview.new_learner}
            onStart={() => start({ mode: "lesson", lesson_id: overview.continue!.lesson_id })}
          />
        ) : (
          <section className="lx-ticket" aria-label="Việc tiếp theo">
            <div className="lx-stub">
              <Check size={26} aria-hidden />
            </div>
            <div className="lx-ticket-body">
              <h2>Đã học hết lộ trình {LANG_NAME[lang]}</h2>
              <p>Giữ cho nhớ bằng một lượt kiểm tra nhanh, hoặc đóng vai một hội thoại.</p>
              <div className="lx-ticket-actions">
                <button type="button" className="btn btn-primary btn-lg" onClick={() => start({ mode: "quiz" })}>
                  Kiểm tra nhanh
                  <ArrowRight size={18} aria-hidden />
                </button>
              </div>
            </div>
          </section>
        )}

        {overview.placement.suggested && <PlacementOffer key={`${overview.profile.id}:${lang}`} overview={overview} onStart={() => start({ mode: "placement" })} />}

        <section className="panel lx-rows" aria-label="Cũng có thể làm hôm nay">
          <h2 className="lx-rows-title">Cũng có thể làm hôm nay</h2>
          <ul>
            {reviewFirst && overview.continue && (
              <ActionRow
                icon={BookOpen}
                title={`Học tiếp: ${overview.continue.lesson_vi}`}
                line={current ? `Bài ${current.index + 1} · ${current.count} câu${unit ? ` · chương ${unit.vi}` : ""}` : "Bài kế tiếp trên lộ trình"}
                action="Học bài này"
                onAction={() => start({ mode: "lesson", lesson_id: overview.continue!.lesson_id })}
              />
            )}
            {!reviewFirst && (
              <ActionRow
                icon={RotateCcw}
                title="Ôn lại"
                line={
                  seenAny
                    ? "Hôm nay chưa có mục nào đến hạn. Ôn sớm 10 mục đã học lâu nhất nếu muốn."
                    : "Sau bài học đầu tiên, các câu đã học sẽ quay lại đây theo lịch 1, 3, 7 và 16 ngày."
                }
                action="Ôn sớm"
                disabled={!seenAny}
                onAction={() => start({ mode: "review", count: REVIEW_BATCH })}
              />
            )}
            <ActionRow
              icon={Shuffle}
              title="Kiểm tra nhanh"
              line="10 câu trộn nhiều dạng từ những gì đã học và các bài đầu."
              action="Làm kiểm tra"
              onAction={() => start({ mode: "quiz" })}
            />
            <NavRow icon={Tags} title="Từ vựng" line={`${overview.words.total} từ theo ${overview.content.topics} chủ đề · đã gặp ${overview.words.seen}${overview.words.due ? ` · ${overview.words.due} từ đến hạn` : ""}`} to="vocab" go={go} />
            <NavRow icon={MessagesSquare} title="Hội thoại" line={`${overview.dialogues} đoạn hội thoại ở phòng khám để nghe và đóng vai`} to="dialogues" go={go} />
            <NavRow icon={AudioLines} title="Phát âm" line={`Âm, thanh điệu và mẹo đọc ${LANG_NAME[lang]}`} to="sounds" go={go} />
            <NavRow
              icon={Bookmark}
              title="Câu của tôi"
              line={overview.my.total ? `${overview.my.total} câu lưu từ phiên dịch${overview.my.due ? ` · ${overview.my.due} câu đến hạn` : ""}` : "Lưu câu thật từ màn hình Phiên dịch để học lại"}
              to="my"
              go={go}
            />
            <NavRow icon={BookMarked} title="Sổ tay" line={`Tra ${overview.content.phrases} câu theo tình huống và người nói`} to="book" go={go} />
          </ul>
        </section>
      </div>

      <aside className="lx-home-side" aria-label="Hôm nay">
        <TodayPanel overview={overview} days={week.data?.days ?? null} onGoal={() => go("people")} />
        <section className="panel lx-side" aria-label="Đã học">
          <h2>Đã học {LANG_NAME[lang]}</h2>
          <dl className="lx-facts">
            <div>
              <dt>Bài học</dt>
              <dd className="num">
                {overview.path.lessons_done}
                <small>/{overview.path.lessons_total}</small>
              </dd>
            </div>
            <div>
              <dt>Câu đã gặp</dt>
              <dd className="num">
                {overview.phrases.seen}
                <small>/{overview.phrases.total}</small>
              </dd>
            </div>
            <div>
              <dt>Từ đã gặp</dt>
              <dd className="num">
                {overview.words.seen}
                <small>/{overview.words.total}</small>
              </dd>
            </div>
          </dl>
          <button type="button" className="lx-link" onClick={() => go("progress")}>
            Xem tiến độ và thành tích ({overview.achievements.unlocked}/{overview.achievements.total})
            <ChevronRight size={15} aria-hidden />
          </button>
        </section>
      </aside>
    </div>
  );
}

function LessonTicket({
  lesson,
  unit,
  title,
  isNew,
  onStart,
}: {
  lesson: PathLesson | null;
  unit: PathUnit | null;
  title: string;
  isNew: boolean;
  onStart: () => void;
}) {
  const started = !!lesson && lesson.seen > 0;
  return (
    <section className="lx-ticket" aria-label="Việc tiếp theo">
      <div className="lx-stub">
        <span className="lx-stub-t">Bài</span>
        <span className="lx-stub-n num">{lesson ? lesson.index + 1 : "…"}</span>
      </div>
      <div className="lx-ticket-body">
        <h2>{title}</h2>
        <p className="lx-ticket-meta">
          {isNew ? "Bài đầu tiên" : started ? "Đang học dở" : "Bài tiếp theo"}
          {unit ? ` · chương ${unit.index + 1}: ${unit.vi}` : ""}
        </p>
        {lesson?.use_vi && <p>{lesson.use_vi}</p>}
        <div className="lx-ticket-actions">
          <button type="button" className="btn btn-primary btn-lg" onClick={onStart}>
            {started ? "Học tiếp" : "Bắt đầu bài học"}
            <ArrowRight size={18} aria-hidden />
          </button>
          {lesson && <span className="lx-muted">{lesson.count} câu trong bài</span>}
        </div>
      </div>
    </section>
  );
}

function ReviewTicket({ overview, review, onStart }: { overview: Overview; review: ReviewInfo | null; onStart: () => void }) {
  const d = overview.due;
  const parts = [d.phrases ? `${d.phrases} câu` : "", d.words ? `${d.words} từ` : "", d.my ? `${d.my} câu của tôi` : ""].filter(Boolean);
  const n = Math.min(d.count, REVIEW_BATCH);
  return (
    <section className="lx-ticket" aria-label="Việc tiếp theo">
      <div className="lx-stub">
        <span className="lx-stub-t">Đến hạn</span>
        <span className="lx-stub-n num">{d.count}</span>
      </div>
      <div className="lx-ticket-body">
        <h2>Ôn lại {parts.join(", ")}</h2>
        <p>Ôn trước, học mới sau: những mục này đã đến ngày nhắc lại, ôn đúng hạn thì nhớ lâu hơn học dồn.</p>
        {review && review.items.length > 0 && (
          <p className="lx-due-list" lang={overview.lang}>
            {review.items.slice(0, 4).map((it) => (
              <span key={it.ref}>{it.text}</span>
            ))}
            {d.count > 4 && <span className="lx-muted" lang="vi">và {d.count - 4} mục nữa</span>}
          </p>
        )}
        <div className="lx-ticket-actions">
          <button type="button" className="btn btn-primary btn-lg" onClick={onStart}>
            Ôn {n} mục
            <ArrowRight size={18} aria-hidden />
          </button>
          <span className="lx-muted">mỗi lượt tối đa {REVIEW_BATCH} mục</span>
        </div>
      </div>
    </section>
  );
}

/** First visit: a short check that proposes where to start. Declining keeps lesson 1. */
function PlacementOffer({ overview, onStart }: { overview: Overview; onStart: () => void }) {
  const key = `mv.learn.noplacement.${overview.profile.id}.${overview.lang}`;
  const [hidden, setHidden] = useState(() => stored(key, ["1"] as const, "" as "1") === "1");
  if (hidden) return null;
  return (
    <section className="lx-offer" aria-label="Kiểm tra đầu vào">
      <ClipboardCheck size={22} aria-hidden />
      <div>
        <h2>Đã biết ít nhiều {LANG_NAME[overview.lang]}?</h2>
        <p>Làm bài kiểm tra đầu vào ngắn, không tính điểm. Máy đề xuất bài nên bắt đầu; bạn nhận hoặc từ chối.</p>
      </div>
      <div className="lx-offer-actions">
        <button type="button" className="btn btn-soft" onClick={onStart}>
          Kiểm tra đầu vào
        </button>
        <button
          type="button"
          className="btn btn-ghost"
          onClick={() => {
            store(key, "1");
            setHidden(true);
          }}
        >
          Không cần
        </button>
      </div>
    </section>
  );
}

function ActionRow({
  icon: Icon,
  title,
  line,
  action,
  onAction,
  disabled,
}: {
  icon: LucideIcon;
  title: string;
  line: string;
  action: string;
  onAction: () => void;
  disabled?: boolean;
}) {
  return (
    <li className="lx-row">
      <span className="lx-row-icon" aria-hidden>
        <Icon size={20} />
      </span>
      <span className="lx-row-text">
        <strong>{title}</strong>
        <small>{line}</small>
      </span>
      <button type="button" className="btn btn-soft" onClick={onAction} disabled={disabled}>
        {action}
      </button>
    </li>
  );
}

function NavRow({ icon: Icon, title, line, to, go }: { icon: LucideIcon; title: string; line: string; to: ViewId; go: (v: ViewId) => void }) {
  return (
    <li>
      <button type="button" className="lx-row lx-row-nav" onClick={() => go(to)}>
        <span className="lx-row-icon" aria-hidden>
          <Icon size={20} />
        </span>
        <span className="lx-row-text">
          <strong>{title}</strong>
          <small>{line}</small>
        </span>
        <ChevronRight size={18} aria-hidden />
      </button>
    </li>
  );
}

function TodayPanel({ overview, days, onGoal }: { overview: Overview; days: HistoryDay[] | null; onGoal: () => void }) {
  const t = overview.today;
  const lv = overview.level;
  return (
    <section className="panel lx-side lx-today" aria-label="Mục tiêu hôm nay">
      <h2>Hôm nay</h2>
      <p className="lx-xp">
        <strong className="num">{t.xp}</strong>
        <span className="num"> / {t.goal_xp} XP</span>
        {t.goal_met && (
          <span className="chip chip-ok">
            <Check size={14} aria-hidden /> Đạt mục tiêu
          </span>
        )}
      </p>
      <Bar value={t.xp} max={t.goal_xp} tone={t.goal_met ? "ok" : ""} label="XP hôm nay so với mục tiêu" />
      <button type="button" className="lx-link" onClick={onGoal}>
        Đổi mục tiêu ngày
        <ChevronRight size={15} aria-hidden />
      </button>

      <div className="lx-streak">
        <Flame size={20} aria-hidden className={t.streak > 0 ? "on" : ""} />
        <span>{t.streak > 0 ? <><strong className="num">{t.streak}</strong> ngày học liên tiếp</> : "Chưa có chuỗi ngày học"}</span>
      </div>
      {days && (
        <ol className="lx-week" aria-label="7 ngày gần đây">
          {days.map((d) => {
            const state = d.goal_met ? "goal" : d.xp > 0 ? "some" : "none";
            const word = d.goal_met ? "đạt mục tiêu" : d.xp > 0 ? `${d.xp} XP` : "không học";
            return (
              <li key={d.day} className={state} title={`${shortDay(d.day)}: ${word}`}>
                <span aria-hidden>{weekday(d.day)}</span>
                <i aria-hidden>{d.goal_met ? <Check size={13} /> : null}</i>
                <span className="visually-hidden">
                  {shortDay(d.day)}: {word}
                </span>
              </li>
            );
          })}
        </ol>
      )}

      <div className="lx-level">
        <p>
          <strong>Cấp {lv.level}</strong> · {lv.title_vi}
        </p>
        <Bar value={lv.progress * 100} label={`Tiến tới cấp ${lv.level + 1}`} />
        <small className="num">{lv.next === null ? `Cấp cao nhất · ${lv.xp} XP` : `${lv.xp} XP · còn ${lv.to_next} XP đến cấp ${lv.level + 1}`}</small>
      </div>
    </section>
  );
}
