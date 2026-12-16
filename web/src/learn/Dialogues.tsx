// "Hội thoại": read and listen to a clinic dialogue, then play one role while the app speaks
// the other, with the full text or with the meaning only.
import { useEffect, useRef, useState } from "react";
import { ArrowRight, Square, Volume2 } from "lucide-react";
import { lget, speakItem } from "./api";
import { DraftNote, HearButton, LANG_NAME, Note, Problem, SPEAKER, Skeleton, shortDay, tellPlay, tx, useLoad, type Dialogue, type DialoguesView, type Role } from "./common";
import { lessonIcon } from "./icons";
import { useLearn } from "./context";
import "./views.css";

export function Dialogues() {
  const { lang, meaningLang, epoch, start, langStatus, hold } = useLearn();
  const view = useLoad(() => lget<DialoguesView>(`/api/learn/dialogues?lang=${lang}&meaning_lang=${meaningLang}`), `dialogues:${lang}:${meaningLang}:${epoch}`);
  const [id, setId] = useState("");
  const [role, setRole] = useState<Role>("staff");
  const [reveal, setReveal] = useState<"full" | "meaning">("full");
  const [reading, setReading] = useState(-1);
  const stop = useRef(false);
  useEffect(
    () => () => {
      stop.current = true;
    },
    [],
  );

  const data = view.data;
  if (!data) return view.error ? <Problem title="Chưa mở được hội thoại" message={view.error} onRetry={view.reload} /> : <Skeleton rows={7} label="Đang mở hội thoại…" />;
  const d: Dialogue | undefined = data.dialogues.find((x) => x.id === id) ?? data.dialogues[0];
  if (!data.available || !d) {
    return (
      <div className="empty">
        <strong>Chưa có dữ liệu hội thoại</strong>
        Tệp data/phrasebook/dialogues.json chưa có trên máy này.
      </div>
    );
  }
  const noSound = !langStatus?.speak ? `Chưa có giọng đọc ${LANG_NAME[lang]} trên máy này.` : hold;
  const noMic = !langStatus?.listen;

  const readAll = async () => {
    stop.current = false;
    for (let i = 0; i < d.turns.length && !stop.current; i++) {
      setReading(i);
      const out = await speakItem(`dlg:${d.id}:${i}`, lang, { ref: d.turns[i].phrase_id });
      if (!out.ok) {
        tellPlay(out);
        break;
      }
    }
    setReading(-1);
  };

  return (
    <div className="lx-split">
      <nav className="panel lx-side-list" aria-label="Các hội thoại">
        <ul>
          {data.dialogues.map((x) => {
            const Icon = lessonIcon(x.icon);
            const done = (x.best.staff ? 1 : 0) + (x.best.patient ? 1 : 0);
            return (
              <li key={x.id}>
                <button
                  type="button"
                  className="lx-side-item with-icon"
                  aria-current={x.id === d.id ? "true" : undefined}
                  onClick={() => {
                    stop.current = true;
                    setId(x.id);
                  }}
                >
                  <Icon size={19} aria-hidden />
                  <span className="lx-side-item-text">
                    <strong>{x.vi}</strong>
                    <small className="num">
                      {x.turns.length} lượt lời{done ? ` · đã đóng ${done}/2 vai` : ""}
                    </small>
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      <section className="lx-main" aria-label="Hội thoại đang xem">
        <div className="lx-view-head">
          <div>
            <h2>{d.vi}</h2>
            <p className="lx-muted">{d.use_vi}</p>
          </div>
          {reading >= 0 ? (
            <button type="button" className="btn btn-stop" onClick={() => (stop.current = true)}>
              <Square size={15} aria-hidden />
              Dừng sau câu này
            </button>
          ) : (
            <button type="button" className="btn btn-quiet" onClick={() => void readAll()} disabled={!!noSound}>
              <Volume2 size={17} aria-hidden />
              Nghe cả hội thoại
            </button>
          )}
        </div>
        {noSound && <Note tone="info">{noSound} Vẫn đọc được hội thoại; phần nghe tạm tắt.</Note>}

        <ol className="panel lx-script">
          {d.turns.map((t, i) => (
            <li key={i} className={`${t.speaker}${reading === i ? " reading" : ""}`}>
              <span className="lx-script-who">{SPEAKER[t.speaker]}</span>
              <div className="lx-script-text">
                <p className={tx(lang, "lx-script-target")} lang={lang}>
                  {t.text}
                </p>
                {t.roman ? (
                  <p className="lx-roman" lang={`${lang}-Latn`}>
                    {t.roman}
                  </p>
                ) : null}
                <p className={tx(t.meaning_lang, "lx-script-meaning")} lang={t.meaning_lang}>
                  {t.meaning}
                </p>
              </div>
              <HearButton
                k={`dlg:${d.id}:${i}`}
                onPlay={() => void speakItem(`dlg:${d.id}:${i}`, lang, { ref: t.phrase_id }).then(tellPlay)}
                disabled={!!noSound || reading >= 0}
                size="sm"
                iconOnly
                label={`Nghe lượt lời ${i + 1}`}
              />
            </li>
          ))}
        </ol>

        <section className="panel lx-roleplay" aria-label="Đóng vai">
          <h3>Đóng vai</h3>
          <p className="lx-muted">
            Máy đọc lời của vai kia, bạn nói lời của vai mình.{noMic ? ` Chưa có bộ nhận dạng ${LANG_NAME[lang]} trên máy này: lượt của bạn sẽ là chọn câu đúng thay cho nói.` : ""}
          </p>
          <div className="lx-roleplay-controls">
            <div>
              <span className="field-label">Vai của bạn</span>
              <div className="segmented segmented-sm" role="group" aria-label="Vai của bạn">
                {(["staff", "patient"] as const).map((r) => (
                  <button key={r} type="button" aria-pressed={role === r} onClick={() => setRole(r)}>
                    {SPEAKER[r]}
                    <small className="num">{d.roles[r]} lượt</small>
                  </button>
                ))}
              </div>
            </div>
            <div>
              <span className="field-label">Lượt của bạn hiện</span>
              <div className="segmented segmented-sm" role="group" aria-label="Lượt của bạn hiện gì">
                <button type="button" aria-pressed={reveal === "full"} onClick={() => setReveal("full")}>
                  Cả câu
                </button>
                <button type="button" aria-pressed={reveal === "meaning"} onClick={() => setReveal("meaning")}>
                  Chỉ nghĩa
                </button>
              </div>
            </div>
            <button type="button" className="btn btn-primary btn-lg" disabled={!d.playable} onClick={() => start({ mode: "roleplay", dialogue_id: d.id, role, reveal })}>
              Bắt đầu đóng vai
              <ArrowRight size={18} aria-hidden />
            </button>
          </div>
          {!d.playable && <p className="lx-muted">Hội thoại này chưa có đủ câu {LANG_NAME[lang]} để đóng vai.</p>}
          <dl className="lx-best">
            {(["staff", "patient"] as const).map((r) => {
              const b = d.best[r];
              return (
                <div key={r}>
                  <dt>Vai {SPEAKER[r].toLowerCase()}</dt>
                  <dd className="num">{b ? `tốt nhất ${b.best_pct}% · ${b.runs} lần · gần nhất ${shortDay(b.day)}` : "chưa đóng lần nào"}</dd>
                </div>
              );
            })}
          </dl>
        </section>
        <DraftNote />
      </section>
    </div>
  );
}
