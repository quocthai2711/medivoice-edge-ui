// "Tiến độ": what the learner did (7 / 30 days), how accurate each skill is, the words most
// often missed, mastery by unit / situation / vocabulary topic, achievements and the level.
import { useEffect, useMemo, useRef, useState } from "react";
import { Check, Lock } from "lucide-react";
import { lget } from "./api";
import { Bar, LANG_NAME, LANG_TITLE, Problem, Skeleton, shortDay, useLoad, weekday, type Accuracy, type Achievement, type AchievementsView, type HistoryDay, type Lang, type MasteryRow, type Skill, type Stats } from "./common";
import { achievementIcon } from "./icons";
import { useLearn } from "./context";
import "./views.css";

const SKILLS: { id: Skill; label: string; what: string }[] = [
  { id: "listen", label: "Nghe", what: "nghe chọn nghĩa, nghe chọn câu, nghe chép" },
  { id: "speak", label: "Nói", what: "nói theo, đóng vai (mức khớp với bộ nhận dạng)" },
  { id: "read", label: "Đọc", what: "chọn nghĩa, chọn câu, ghép cặp" },
  { id: "write", label: "Viết", what: "xếp câu, điền từ, nghe chép" },
];
const GROUPS: { id: Achievement["group"]; label: string }[] = [
  { id: "lessons", label: "Bài học" },
  { id: "streak", label: "Đều đặn" },
  { id: "content", label: "Câu và từ" },
  { id: "skills", label: "Kỹ năng" },
  { id: "languages", label: "Ngôn ngữ" },
];

export function Progress() {
  const { lang, epoch, go } = useLearn();
  const stats = useLoad(() => lget<Stats>(`/api/learn/stats?lang=${lang}&days=30`), `stats:${lang}:${epoch}`);
  const ach = useLoad(() => lget<AchievementsView>("/api/learn/achievements"), `ach:${epoch}`);
  const [span, setSpan] = useState<7 | 30>(7);
  const [by, setBy] = useState<"units" | "categories" | "topics">("units");

  const s = stats.data;
  if (!s) return stats.error ? <Problem title="Chưa mở được tiến độ" message={stats.error} onRetry={stats.reload} /> : <Skeleton rows={8} label="Đang mở tiến độ…" />;
  const days = s.history.slice(-span);
  const active = days.filter((d) => d.xp > 0).length;
  const spanXp = days.reduce((n, d) => n + d.xp, 0);
  const spanAnswers = days.reduce((n, d) => n + d.answers, 0);
  const started = Object.keys(s.languages) as Lang[];
  const nothing = s.history.every((d) => d.answers === 0) && s.level.xp === 0;
  const lv = s.level;

  return (
    <div className="lx-progress">
      <div className="lx-view-head">
        <div>
          <h2>Tiến độ của {s.profile.name}</h2>
          <p className="lx-muted num">
            {LANG_TITLE[lang]}
            {started.length > 0 && (
              <>
                {" "}
                · đang học:{" "}
                {started.map((l, i) => (
                  <span key={l}>
                    {i > 0 && ", "}
                    {LANG_NAME[l]}
                    {s.languages[l] ? ` (${s.languages[l]} mục đến hạn)` : ""}
                  </span>
                ))}
              </>
            )}
          </p>
        </div>
      </div>

      {nothing && (
        <div className="panel lx-empty">
          <strong>Chưa có số liệu</strong>
          <p>Mỗi câu trả lời trong bài học, lượt ôn hay hội thoại sẽ được ghi lại ở đây: hoạt động theo ngày, độ chính xác từng kỹ năng, những từ hay nhầm.</p>
          <button type="button" className="btn btn-soft" onClick={() => go("home")}>
            Về Hôm nay để bắt đầu
          </button>
        </div>
      )}

      <div className="lx-progress-grid">
        <section className="panel lx-block lx-block-wide" aria-label="Hoạt động theo ngày">
          <div className="lx-block-head">
            <h3>XP mỗi ngày</h3>
            <div className="segmented segmented-sm" role="group" aria-label="Khoảng thời gian">
              <button type="button" aria-pressed={span === 7} onClick={() => setSpan(7)}>
                7 ngày
              </button>
              <button type="button" aria-pressed={span === 30} onClick={() => setSpan(30)}>
                30 ngày
              </button>
            </div>
          </div>
          <p className="lx-muted num">
            {active}/{span} ngày có học · {spanXp} XP · {spanAnswers} câu trả lời · mọi ngôn ngữ của hồ sơ này
          </p>
          <ActivityChart days={days} goal={s.today.goal_xp} />
          <details className="lx-table-view">
            <summary>Xem dạng bảng</summary>
            <table>
              <thead>
                <tr>
                  <th scope="col">Ngày</th>
                  <th scope="col">XP</th>
                  <th scope="col">Câu trả lời</th>
                  <th scope="col">Đúng</th>
                  <th scope="col">Mục tiêu</th>
                </tr>
              </thead>
              <tbody>
                {days.map((d) => (
                  <tr key={d.day}>
                    <th scope="row">
                      {weekday(d.day)} {shortDay(d.day)}
                    </th>
                    <td className="num">{d.xp}</td>
                    <td className="num">{d.answers}</td>
                    <td className="num">{d.correct}</td>
                    <td>{d.goal_met ? "đạt" : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </section>

        <section className="panel lx-block" aria-label="Cấp độ">
          <h3>Cấp độ</h3>
          <p className="lx-level-line">
            <strong className="num">
              Cấp {lv.level}
              <small>/{lv.max_level}</small>
            </strong>
            <span>{lv.title_vi}</span>
          </p>
          <ol className="lx-ladder" aria-label={`Cấp ${lv.level} trên ${lv.max_level}`}>
            {Array.from({ length: lv.max_level }, (_, i) => (
              <li key={i} className={i + 1 < lv.level ? "past" : i + 1 === lv.level ? "now" : ""} aria-hidden>
                {i + 1}
              </li>
            ))}
          </ol>
          <Bar value={lv.progress * 100} label={`Tiến tới cấp ${lv.level + 1}`} />
          <p className="lx-muted num">{lv.next === null ? `Cấp cao nhất · ${lv.xp} XP` : `${lv.xp} XP · còn ${lv.to_next} XP đến cấp ${lv.level + 1}`}</p>
          <dl className="lx-counters num">
            <Counter label={`Bài đã xong (${LANG_NAME[lang]})`} value={s.counters.lessons_done} />
            <Counter label="Bài không sai câu nào" value={s.counters.perfect_lessons} />
            <Counter label="Lượt ôn" value={s.counters.reviews} />
            <Counter label="Hội thoại đã đóng vai" value={s.counters.roleplays} />
            <Counter label="Ngày đạt mục tiêu" value={s.counters.goal_days} />
            <Counter label="Chuỗi ngày dài nhất" value={s.counters.best_streak} />
          </dl>
        </section>

        <section className="panel lx-block" aria-label="Độ chính xác theo kỹ năng">
          <h3>Độ chính xác theo kỹ năng</h3>
          <ul className="lx-meters">
            {SKILLS.map((k) => (
              <Meter key={k.id} label={k.label} sub={k.what} a={s.skills[k.id]} />
            ))}
          </ul>
          <p className="lx-muted">Tính trên các câu trả lời được ghi nhận bằng {LANG_NAME[lang]}. Điểm nói đo mức khớp với bộ nhận dạng giọng nói, không phải độ chuẩn phát âm.</p>
        </section>

        <section className="panel lx-block" aria-label="Từ hay nhầm">
          <h3>Từ hay nhầm nhất</h3>
          {s.missed.length === 0 ? (
            <p className="lx-muted">Chưa ghi nhận từ nào bị nhầm bằng {LANG_NAME[lang]}.</p>
          ) : (
            <ol className="lx-missed-words">
              {s.missed.map((m) => (
                <li key={m.token}>
                  <span lang={lang} className={lang === "zh" || lang === "ko" ? "cjk" : ""}>
                    {m.token}
                  </span>
                  <span className="lx-muted num">
                    {m.count} lần · gần nhất {shortDay(m.last)}
                  </span>
                </li>
              ))}
            </ol>
          )}
          <p className="lx-muted">Là những từ của câu mẫu mà câu gõ hoặc câu nói của bạn chưa khớp.</p>
        </section>

        <section className="panel lx-block lx-block-wide" aria-label="Độ vững">
          <div className="lx-block-head">
            <h3>Độ vững</h3>
            <div className="segmented segmented-sm" role="group" aria-label="Xem độ vững theo">
              <button type="button" aria-pressed={by === "units"} onClick={() => setBy("units")}>
                Theo chương
              </button>
              <button type="button" aria-pressed={by === "categories"} onClick={() => setBy("categories")}>
                Theo tình huống
              </button>
              <button type="button" aria-pressed={by === "topics"} onClick={() => setBy("topics")}>
                Theo chủ đề từ
              </button>
            </div>
          </div>
          <p className="lx-muted">Độ vững tăng khi một câu được trả lời đúng ở các lần ôn cách xa dần (1, 3, 7, 16 ngày) và giảm khi trả lời sai.</p>
          <ul className="lx-mastery">
            {s.mastery[by].map((m) => (
              <MasteryLine key={m.id} m={m} unit={by === "units"} />
            ))}
          </ul>
        </section>

        <section className="panel lx-block lx-block-wide" aria-label="Thành tích">
          <div className="lx-block-head">
            <h3>Thành tích</h3>
            {ach.data && (
              <span className="lx-muted num">
                {ach.data.unlocked}/{ach.data.total} đã mở
              </span>
            )}
          </div>
          {!ach.data ? (
            ach.error ? (
              <Problem title="Chưa mở được thành tích" message={ach.error} onRetry={ach.reload} />
            ) : (
              <Skeleton rows={3} />
            )
          ) : (
            GROUPS.map((g) => {
              const items = ach.data!.achievements.filter((a) => a.group === g.id);
              if (!items.length) return null;
              return (
                <div key={g.id} className="lx-ach-group">
                  <h4>{g.label}</h4>
                  <ul className="lx-ach">
                    {items.map((a) => (
                      <AchievementItem key={a.id} a={a} />
                    ))}
                  </ul>
                </div>
              );
            })
          )}
        </section>
      </div>
    </div>
  );
}

function Counter({ label, value }: { label: string; value: number }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function Meter({ label, sub, a }: { label: string; sub: string; a: Accuracy }) {
  return (
    <li>
      <span className="lx-meter-label">
        <strong>{label}</strong>
        <small>{sub}</small>
      </span>
      <Bar value={a.accuracy ?? 0} label={`Độ chính xác ${label}`} />
      <span className="lx-meter-value num">
        {a.accuracy === null ? (
          <span className="lx-muted">chưa có</span>
        ) : (
          <>
            <strong>{a.accuracy}%</strong>
            <small>
              {a.correct}/{a.answers} câu
            </small>
          </>
        )}
      </span>
    </li>
  );
}

function MasteryLine({ m, unit }: { m: MasteryRow; unit: boolean }) {
  return (
    <li>
      <span className="lx-meter-label">
        <strong>{m.vi}</strong>
        <small className="num">{unit ? `${m.lessons_done}/${m.lessons_total} bài · ${m.stars}/${m.stars_max} sao` : `đã gặp ${m.seen}/${m.total}`}</small>
      </span>
      <Bar value={m.mastery} label={`Độ vững ${m.vi}`} tone={m.state === "done" ? "ok" : ""} />
      <span className="lx-meter-value num">
        <strong>{m.mastery}%</strong>
      </span>
    </li>
  );
}

function AchievementItem({ a }: { a: Achievement }) {
  const Icon = achievementIcon(a.icon);
  const done = !!a.unlocked;
  return (
    <li className={done ? "done" : "locked"}>
      <span className="lx-ach-icon" aria-hidden>
        <Icon size={20} />
      </span>
      <span className="lx-ach-text">
        <strong>{a.title_vi}</strong>
        <small>{a.desc_vi}</small>
        {done ? (
          <small className="lx-ach-state num">
            <Check size={13} aria-hidden /> Đã mở ngày {shortDay(a.unlocked)}
          </small>
        ) : (
          <span className="lx-ach-progress">
            <Bar value={a.value} max={a.target} label={`Tiến độ ${a.title_vi}`} />
            <small className="num">
              <Lock size={12} aria-hidden /> {Math.min(a.value, a.target)}/{a.target}
            </small>
          </span>
        )}
      </span>
    </li>
  );
}

function niceMax(v: number): number {
  if (v <= 10) return 10;
  const pow = 10 ** Math.floor(Math.log10(v));
  for (const step of [1, 2, 2.5, 5, 10]) if (v <= step * pow) return step * pow;
  return 10 * pow;
}

/** Columns of XP per day against the daily goal. One series: the heading names it. Values
 *  are read from the hover line, the two direct labels (highest day, today) and the table. */
function ActivityChart({ days, goal }: { days: HistoryDay[]; goal: number }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(720);
  const [hover, setHover] = useState(-1);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(Math.max(320, Math.round(el.clientWidth))));
    ro.observe(el);
    setWidth(Math.max(320, Math.round(el.clientWidth)));
    return () => ro.disconnect();
  }, []);

  const H = 210;
  const m = { l: 38, r: 14, t: 18, b: 40 };
  const iw = width - m.l - m.r;
  const ih = H - m.t - m.b;
  const n = days.length;
  const top = useMemo(() => niceMax(Math.max(goal, ...days.map((d) => d.xp)) * 1.08), [days, goal]);
  const band = iw / Math.max(1, n);
  const bw = Math.max(4, Math.min(24, band - 4));
  const y = (v: number) => m.t + ih - (v / top) * ih;
  const maxI = days.reduce((best, d, i) => (d.xp > (days[best]?.xp ?? -1) ? i : best), 0);
  const ticks = [0, top / 2, top];
  const every = n <= 8 ? 1 : 5;
  const h = hover >= 0 ? days[hover] : null;

  return (
    <div className="lx-chart" ref={box}>
      <p className="lx-chart-read num" aria-live="off">
        {h ? (
          <>
            <strong>
              {weekday(h.day)} {shortDay(h.day)}
            </strong>{" "}
            · {h.xp} XP · {h.answers} câu trả lời, {h.correct} đúng{h.goal_met ? " · đạt mục tiêu" : ""}
          </>
        ) : (
          <span className="lx-muted">Rê chuột lên một cột để xem số của ngày đó.</span>
        )}
      </p>
      <svg width={width} height={H} role="img" aria-label={`XP mỗi ngày trong ${n} ngày, mục tiêu hiện tại ${goal} XP một ngày. Số liệu có trong bảng bên dưới.`} onMouseLeave={() => setHover(-1)}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={width - m.r} y1={y(t)} y2={y(t)} className="lx-grid" />
            <text x={m.l - 8} y={y(t) + 4} textAnchor="end" className="lx-axis">
              {Math.round(t)}
            </text>
          </g>
        ))}
        {goal <= top && <line x1={m.l} x2={width - m.r} y1={y(goal)} y2={y(goal)} className="lx-goal" />}
        {days.map((d, i) => {
          const cx = m.l + band * i + band / 2;
          const bh = (d.xp / top) * ih;
          const x0 = cx - bw / 2;
          const r = Math.min(4, bw / 2, bh);
          const y0 = y(d.xp);
          const label = (i === maxI && d.xp > 0) || (i === n - 1 && d.xp > 0);
          return (
            <g key={d.day}>
              {d.xp > 0 && <path className={`lx-col${hover === i ? " on" : ""}`} d={`M${x0},${m.t + ih} V${y0 + r} Q${x0},${y0} ${x0 + r},${y0} H${x0 + bw - r} Q${x0 + bw},${y0} ${x0 + bw},${y0 + r} V${m.t + ih} Z`} />}
              {label && (
                <text x={cx} y={y0 - 6} textAnchor="middle" className="lx-axis value">
                  {d.xp}
                </text>
              )}
              {d.goal_met && <circle cx={cx} cy={m.t + ih + 9} r={3} className="lx-goal-dot" />}
              {(i % every === (n - 1) % every || n <= 8) && (
                <text x={cx} y={H - 8} textAnchor="middle" className="lx-axis">
                  {n <= 8 ? weekday(d.day) : shortDay(d.day)}
                </text>
              )}
              <rect x={m.l + band * i} y={m.t} width={band} height={ih + 16} fill="transparent" onMouseEnter={() => setHover(i)} />
            </g>
          );
        })}
      </svg>
      <p className="lx-chart-legend num">
        <span>
          <svg width="22" height="10" aria-hidden>
            <line x1="0" x2="22" y1="5" y2="5" className="lx-goal" />
          </svg>
          Mục tiêu hiện tại: {goal} XP mỗi ngày
        </span>
        <span>
          <svg width="10" height="10" aria-hidden>
            <circle cx="5" cy="5" r="3" className="lx-goal-dot" />
          </svg>
          Ngày đạt mục tiêu
        </span>
      </p>
    </div>
  );
}
