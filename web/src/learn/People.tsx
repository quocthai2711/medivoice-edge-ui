// "Người học": the learner profiles of this laptop (create, rename, recolour, delete), the daily
// goal, a profile file to take to another laptop (export / import) and resetting progress.
import { useEffect, useRef, useState } from "react";
import { Check, Download, Plus, RotateCcw, SquarePen, Upload, UserRoundMinus } from "lucide-react";
import { toast } from "../ui";
import { errText, lget, lpost } from "./api";
import { Avatar, LANG_NAME, Problem, Skeleton, useConfirm, useLoad, type Profile, type Profiles } from "./common";
import { useLearn } from "./context";
import "./views.css";

const GOALS = [30, 50, 100, 150, 200];
const COLORS = [0, 1, 2, 3, 4, 5, 6, 7];
const COLOR_NAME = ["xanh cô-ban", "xanh ngọc", "xanh lá", "hổ phách", "san hô", "tím", "xám đá", "mận"];

function Swatches({ value, onChange, label }: { value: number; onChange: (c: number) => void; label: string }) {
  return (
    <span className="lx-swatches" role="radiogroup" aria-label={label}>
      {COLORS.map((c) => (
        <button key={c} type="button" role="radio" aria-checked={value === c} aria-label={`Màu ${COLOR_NAME[c]}`} className={`lx-swatch lx-c${c}`} onClick={() => onChange(c)}>
          {value === c && <Check size={15} aria-hidden />}
        </button>
      ))}
    </span>
  );
}

export function People() {
  const { epoch, bump, refresh, overview } = useLearn();
  const list = useLoad(() => lget<Profiles>("/api/learn/profiles"), `profiles:${epoch}`);
  const confirm = useConfirm();
  const [editing, setEditing] = useState<{ id: string; name: string; color: number } | null>(null);
  const [adding, setAdding] = useState<{ name: string; color: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [customGoal, setCustomGoal] = useState("");
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!confirm.asking) return;
    const on = (e: KeyboardEvent) => e.key === "Escape" && confirm.cancel();
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [confirm]);

  const run = async (fn: () => Promise<Profiles | void>, opts: { reloadAll?: boolean } = {}) => {
    setBusy(true);
    try {
      const out = await fn();
      if (out) list.set(out);
      if (opts.reloadAll) bump();
      else refresh();
      return true;
    } catch (e) {
      toast(errText(e));
      return false;
    } finally {
      setBusy(false);
    }
  };

  const data = list.data;
  if (!data) return list.error ? <Problem title="Chưa mở được danh sách người học" message={list.error} onRetry={list.reload} /> : <Skeleton rows={5} label="Đang mở hồ sơ…" />;
  const me = data.profiles.find((p) => p.active) ?? data.profiles[0];
  const full = data.profiles.length >= data.max;

  const saveEdit = async () => {
    if (!editing) return;
    const name = editing.name.trim();
    if (!name) return toast("Tên người học không được để trống.");
    if (await run(() => lpost<Profiles>(`/api/learn/profiles/${editing.id}`, { name, color: editing.color }))) setEditing(null);
  };
  const add = async () => {
    if (!adding) return;
    const name = adding.name.trim();
    if (!name) return toast("Hãy nhập tên người học.");
    if (await run(() => lpost<Profiles>("/api/learn/profiles", { name, color: adding.color, activate: true }), { reloadAll: true })) setAdding(null);
  };
  const setGoal = (goal: number) => run(() => lpost("/api/learn/goal", { goal_xp: goal }).then(() => lget<Profiles>("/api/learn/profiles")));
  const importFile = async (f: File) => {
    let parsed: unknown;
    try {
      parsed = JSON.parse(await f.text());
    } catch {
      toast("Tệp này không phải tệp hồ sơ MediVoice (không đọc được JSON).");
      return;
    }
    await run(() => lpost<Profiles>("/api/learn/profiles/import", { data: parsed, activate: false }));
    toast("Đã thêm hồ sơ từ tệp. Hồ sơ đang học không đổi.");
  };

  return (
    <div className="lx-people">
      <div className="lx-view-head">
        <div>
          <h2>Người học trên máy này</h2>
          <p className="lx-muted">
            Mỗi người một hồ sơ riêng: tiến độ, mục tiêu và «Câu của tôi». Tối đa {data.max} hồ sơ; tất cả lưu trong thư mục data/learn_progress của máy, không gửi đi đâu.
          </p>
        </div>
        <div className="lx-head-actions">
          <input
            ref={file}
            type="file"
            accept="application/json,.json"
            className="visually-hidden"
            tabIndex={-1}
            aria-hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) void importFile(f);
            }}
          />
          <button type="button" className="btn btn-quiet" onClick={() => file.current?.click()} disabled={busy || full} title={full ? `Máy đã có đủ ${data.max} hồ sơ` : undefined}>
            <Upload size={16} aria-hidden />
            Nhập hồ sơ từ tệp
          </button>
          <button type="button" className="btn btn-primary" onClick={() => setAdding({ name: "", color: data.profiles.length % 8 })} disabled={busy || full || !!adding}>
            <Plus size={17} aria-hidden />
            Thêm người học
          </button>
        </div>
      </div>

      {adding && (
        <form
          className="panel lx-person lx-person-form"
          onSubmit={(e) => {
            e.preventDefault();
            void add();
          }}
        >
          <Avatar profile={{ name: adding.name || "?", color: adding.color }} size={44} />
          <label className="lx-field">
            <span className="field-label">Tên người học mới</span>
            <input className="input" value={adding.name} maxLength={40} autoFocus onChange={(e) => setAdding({ ...adding, name: e.target.value })} placeholder="Ví dụ: Chị Lan (lễ tân)" />
          </label>
          <span className="lx-field">
            <span className="field-label">Màu</span>
            <Swatches value={adding.color} onChange={(c) => setAdding({ ...adding, color: c })} label="Màu của hồ sơ mới" />
          </span>
          <span className="lx-person-actions">
            <button type="submit" className="btn btn-primary" disabled={busy}>
              Tạo và chuyển sang
            </button>
            <button type="button" className="btn btn-quiet" onClick={() => setAdding(null)}>
              Thôi
            </button>
          </span>
        </form>
      )}

      <ul className="lx-person-list">
        {data.profiles.map((p) => (
          <PersonRow
            key={p.id}
            p={p}
            only={data.profiles.length === 1}
            busy={busy}
            editing={editing?.id === p.id ? editing : null}
            asking={confirm.asking === `del:${p.id}`}
            onEdit={() => setEditing({ id: p.id, name: p.name, color: p.color })}
            onEditChange={setEditing}
            onSave={() => void saveEdit()}
            onCancel={() => setEditing(null)}
            onActivate={() => void run(() => lpost<Profiles>(`/api/learn/profiles/${p.id}/activate`), { reloadAll: true })}
            onAskDelete={() => confirm.ask(`del:${p.id}`)}
            onDelete={() => void run(() => lpost<Profiles>(`/api/learn/profiles/${p.id}/delete`, { confirm: true }), { reloadAll: true }).then((ok) => ok && confirm.cancel())}
            onKeep={confirm.cancel}
          />
        ))}
      </ul>

      <section className="panel lx-block" aria-label="Mục tiêu mỗi ngày">
        <h3>Mục tiêu mỗi ngày của {me.name}</h3>
        <p className="lx-muted">Mục tiêu chỉ để tự theo dõi: ngày không học không bị trừ gì, chuỗi ngày học chỉ là một con số.</p>
        <div className="lx-goal-row">
          <div className="segmented" role="group" aria-label="Mục tiêu XP mỗi ngày">
            {GOALS.map((g) => (
              <button key={g} type="button" aria-pressed={me.goal_xp === g} onClick={() => void setGoal(g)} disabled={busy}>
                <span className="num">{g} XP</span>
              </button>
            ))}
          </div>
          <form
            className="lx-goal-custom"
            onSubmit={(e) => {
              e.preventDefault();
              const g = Number(customGoal);
              if (!Number.isInteger(g) || g < 10 || g > 1000) return toast("Mục tiêu mỗi ngày phải từ 10 đến 1000 XP.");
              void setGoal(g).then((ok) => ok && setCustomGoal(""));
            }}
          >
            <label className="field-label" htmlFor="lx-goal-own">
              Số khác
            </label>
            <input id="lx-goal-own" className="input num" inputMode="numeric" value={customGoal} onChange={(e) => setCustomGoal(e.target.value.replace(/[^0-9]/g, ""))} placeholder={GOALS.includes(me.goal_xp) ? "10–1000" : String(me.goal_xp)} size={7} />
            <button type="submit" className="btn btn-quiet" disabled={busy || !customGoal}>
              Đặt
            </button>
          </form>
        </div>
        <p className="lx-muted num">
          Đang đặt: {me.goal_xp} XP mỗi ngày{overview ? ` · hôm nay ${overview.today.xp} XP` : ""}.
        </p>
      </section>

      <section className="panel lx-block lx-danger" aria-label="Xoá tiến độ">
        <h3>Xoá tiến độ của {me.name}</h3>
        <p className="lx-muted">
          Xoá toàn bộ tiến độ, thành tích và các câu trong «Câu của tôi» của hồ sơ đang học. Tên, màu và mục tiêu ngày được giữ. Không khôi phục được: hãy xuất hồ sơ ra tệp
          trước nếu muốn giữ một bản.
        </p>
        {confirm.asking === "reset" ? (
          <p className="lx-confirm" role="alertdialog" aria-label="Xoá tiến độ">
            <strong>Xoá hết tiến độ của «{me.name}»?</strong>
            <button
              type="button"
              className="btn btn-stop"
              disabled={busy}
              onClick={() =>
                void run(() => lpost("/api/learn/progress/reset").then(() => lget<Profiles>("/api/learn/profiles")), { reloadAll: true }).then((ok) => {
                  if (ok) {
                    confirm.cancel();
                    toast(`Đã xoá tiến độ của ${me.name}.`);
                  }
                })
              }
            >
              Xoá tiến độ
            </button>
            <button type="button" className="btn btn-quiet" onClick={confirm.cancel} autoFocus>
              Giữ lại
            </button>
          </p>
        ) : (
          <button type="button" className="btn btn-quiet" onClick={() => confirm.ask("reset")} disabled={busy}>
            <RotateCcw size={16} aria-hidden />
            Xoá tiến độ…
          </button>
        )}
      </section>
    </div>
  );
}

function PersonRow({
  p,
  only,
  busy,
  editing,
  asking,
  onEdit,
  onEditChange,
  onSave,
  onCancel,
  onActivate,
  onAskDelete,
  onDelete,
  onKeep,
}: {
  p: Profile;
  only: boolean;
  busy: boolean;
  editing: { id: string; name: string; color: number } | null;
  asking: boolean;
  onEdit: () => void;
  onEditChange: (e: { id: string; name: string; color: number }) => void;
  onSave: () => void;
  onCancel: () => void;
  onActivate: () => void;
  onAskDelete: () => void;
  onDelete: () => void;
  onKeep: () => void;
}) {
  if (editing) {
    return (
      <li>
        <form
          className="panel lx-person lx-person-form"
          onSubmit={(e) => {
            e.preventDefault();
            onSave();
          }}
        >
          <Avatar profile={{ name: editing.name || "?", color: editing.color }} size={44} />
          <label className="lx-field">
            <span className="field-label">Tên</span>
            <input className="input" value={editing.name} maxLength={40} autoFocus onChange={(e) => onEditChange({ ...editing, name: e.target.value })} />
          </label>
          <span className="lx-field">
            <span className="field-label">Màu</span>
            <Swatches value={editing.color} onChange={(c) => onEditChange({ ...editing, color: c })} label={`Màu của ${p.name}`} />
          </span>
          <span className="lx-person-actions">
            <button type="submit" className="btn btn-primary" disabled={busy}>
              Lưu
            </button>
            <button type="button" className="btn btn-quiet" onClick={onCancel}>
              Thôi
            </button>
          </span>
        </form>
      </li>
    );
  }
  return (
    <li className={`panel lx-person${p.active ? " active" : ""}`}>
      <Avatar profile={p} size={44} />
      <span className="lx-person-text">
        <strong>
          {p.name}
          {p.active && (
            <span className="chip chip-info">
              <Check size={13} aria-hidden /> Đang học
            </span>
          )}
        </strong>
        <small className="num">
          Cấp {p.level.level} · {p.level.title_vi} · {p.xp} XP{p.streak > 0 ? ` · ${p.streak} ngày liên tiếp` : ""} · mục tiêu {p.goal_xp} XP/ngày
        </small>
        <small>{p.languages.length ? `Đang học ${p.languages.map((l) => LANG_NAME[l]).join(", ")}` : "Chưa bắt đầu ngôn ngữ nào"}</small>
      </span>
      {asking ? (
        <span className="lx-confirm" role="alertdialog" aria-label={`Xoá hồ sơ ${p.name}`}>
          <span>
            <strong>Xoá hồ sơ «{p.name}»?</strong> Tiến độ và câu riêng của người này mất hẳn.
          </span>
          <button type="button" className="btn btn-stop btn-sm" onClick={onDelete} disabled={busy}>
            Xoá hồ sơ
          </button>
          <button type="button" className="btn btn-quiet btn-sm" onClick={onKeep} autoFocus>
            Giữ lại
          </button>
        </span>
      ) : (
        <span className="lx-person-actions">
          {!p.active && (
            <button type="button" className="btn btn-soft btn-sm" onClick={onActivate} disabled={busy}>
              Chuyển sang
            </button>
          )}
          <button type="button" className="btn btn-ghost btn-sm" onClick={onEdit} disabled={busy}>
            <SquarePen size={15} aria-hidden />
            Sửa
          </button>
          <a className="btn btn-ghost btn-sm" href={`/api/learn/profiles/${p.id}/export`} download title="Tải tệp hồ sơ (JSON) về máy, gồm cả «Câu của tôi»">
            <Download size={15} aria-hidden />
            Xuất tệp
          </a>
          <button type="button" className="btn btn-ghost btn-sm" onClick={onAskDelete} disabled={busy || only} title={only ? "Máy cần ít nhất một hồ sơ" : undefined}>
            <UserRoundMinus size={15} aria-hidden />
            Xoá
          </button>
        </span>
      )}
    </li>
  );
}
