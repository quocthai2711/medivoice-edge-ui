// "Câu của tôi": phrases the learner saved from real interpreter turns. List, add from the
// finished turns of the current interpreter session, delete, practise.
import { useEffect, useState } from "react";
import { ArrowRight, BookmarkCheck, BookmarkMinus, BookmarkPlus, TriangleAlert } from "lucide-react";
import { useSnap } from "../live";
import { toast } from "../ui";
import { errText, ldel, lget, lpost, speakItem } from "./api";
import { HearButton, LANG_NAME, LANG_TITLE, Problem, Skeleton, Strength, shortDay, tellPlay, tx, useConfirm, useLoad, type Candidate, type Lang, type MyCard, type MyList } from "./common";
import { useLearn } from "./context";
import "./views.css";

export function MyPhrases() {
  const { lang, epoch, start, refresh, status, hold, go } = useLearn();
  const mine = useLoad(() => lget<MyList>("/api/learn/my"), `my:${epoch}`);
  // The interpreter's finished turns change while this view is open: follow their count only.
  const turns = useSnap((s) => s?.history_count ?? 0);
  const cand = useLoad(() => lget<{ turns: Candidate[] }>("/api/learn/my/candidates"), `cand:${epoch}:${turns}`);
  const [saving, setSaving] = useState<number | null>(null);
  const [removing, setRemoving] = useState("");
  const confirm = useConfirm();

  const today = new Date();
  const todayKey = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}-${String(today.getDate()).padStart(2, "0")}`;

  const save = async (t: Candidate) => {
    setSaving(t.request_id);
    try {
      const r = await lpost<{ ok: boolean; duplicate: boolean }>("/api/learn/my", { request_id: t.request_id });
      if (r.duplicate) toast("Câu này đã có trong sổ của bạn.");
      mine.reload();
      cand.reload();
      refresh();
    } catch (e) {
      toast(errText(e));
    } finally {
      setSaving(null);
    }
  };
  const remove = async (c: MyCard) => {
    setRemoving(c.id);
    try {
      mine.set(await ldel<MyList>(`/api/learn/my/${c.id}`));
      confirm.cancel();
      cand.reload();
      refresh();
    } catch (e) {
      toast(errText(e));
    } finally {
      setRemoving("");
    }
  };

  // Esc closes an open "delete?" question.
  useEffect(() => {
    if (!confirm.asking) return;
    const on = (e: KeyboardEvent) => e.key === "Escape" && confirm.cancel();
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [confirm]);

  const list = mine.data;
  const usable = list?.by_lang[lang] ?? 0;
  const soundOff = (l: Lang) => (!status?.[l]?.speak ? `Chưa có giọng đọc ${LANG_NAME[l]} trên máy này.` : hold);

  return (
    <div className="lx-my">
      <section className="lx-main" aria-label="Các câu đã lưu">
        <div className="lx-view-head">
          <div>
            <h2>Câu của tôi</h2>
            <p className="lx-muted num">
              {list ? (list.count ? `${list.count} câu đã lưu · ${usable} câu có bản ${LANG_NAME[lang]}` : "Câu thật từ buổi khám, lưu lại để học") : "…"}
            </p>
          </div>
          <button type="button" className="btn btn-primary" disabled={!usable} onClick={() => start({ mode: "my" })} title={usable ? undefined : `Chưa có câu nào có bản ${LANG_NAME[lang]}`}>
            Luyện câu của tôi
            <ArrowRight size={17} aria-hidden />
          </button>
        </div>

        {!list ? (
          mine.error ? (
            <Problem title="Chưa mở được sổ câu" message={mine.error} onRetry={mine.reload} />
          ) : (
            <Skeleton rows={4} />
          )
        ) : list.count === 0 ? (
          <div className="panel lx-empty">
            <BookmarkPlus size={26} aria-hidden />
            <strong>Sổ của bạn chưa có câu nào</strong>
            <p>
              Khi một câu trong buổi khám đáng học lại, hãy lưu nó: bấm «Lưu» ở danh sách bên cạnh, hoặc dấu trang trên một lượt dịch ở màn hình Phiên dịch. Câu đã lưu
              sẽ được luyện như mọi câu khác và quay lại trong Ôn lại.
            </p>
          </div>
        ) : (
          <ul className="lx-cards">
            {[...list.cards.filter((c) => c.langs.includes(lang)), ...list.cards.filter((c) => !c.langs.includes(lang))].map((c) => {
              const hasLang = c.langs.includes(lang);
              const st = c.state[lang];
              const asking = confirm.asking === c.id;
              return (
                <li key={c.id} className={`panel lx-mycard${hasLang ? "" : " other"}`}>
                  <div className="lx-mycard-texts">
                    {c.langs
                      .slice()
                      .sort((a) => (a === lang ? -1 : 1))
                      .map((l) => (
                        <p key={l} className={l === lang ? "main" : ""}>
                          <span className="lx-lang-tag">{l.toUpperCase()}</span>
                          <span className={tx(l)} lang={l}>
                            {c.texts[l]}
                          </span>
                          <HearButton
                            k={`my:${c.id}:${l}`}
                            onPlay={() => void speakItem(`my:${c.id}:${l}`, l, { card_id: c.id }).then(tellPlay)}
                            disabled={!!soundOff(l)}
                            size="sm"
                            iconOnly
                            label={`Nghe bản ${LANG_NAME[l]}`}
                          />
                        </p>
                      ))}
                  </div>
                  {c.advisory && (
                    <p className="lx-advisory">
                      <TriangleAlert size={15} aria-hidden />
                      <span>
                        <strong>Bản dịch máy cần đối chiếu:</strong> {c.reasons.join("; ") || "cổng an toàn có cảnh báo"}.
                      </span>
                    </p>
                  )}
                  <div className="lx-mycard-foot">
                    <span className="lx-muted num">Lưu ngày {shortDay(c.created)}</span>
                    {hasLang ? <Strength state={st} due={!!st && st.due <= todayKey} /> : <span className="lx-muted">Không có bản {LANG_NAME[lang]}</span>}
                    <span className="lx-spacer" />
                    {asking ? (
                      <span className="lx-confirm" role="alertdialog" aria-label="Xoá câu này">
                        Xoá câu này và tiến độ của nó?
                        <button type="button" className="btn btn-stop btn-sm" onClick={() => void remove(c)} disabled={removing === c.id}>
                          Xoá
                        </button>
                        <button type="button" className="btn btn-quiet btn-sm" onClick={confirm.cancel} autoFocus>
                          Giữ lại
                        </button>
                      </span>
                    ) : (
                      <button type="button" className="btn btn-ghost btn-sm" onClick={() => confirm.ask(c.id)}>
                        <BookmarkMinus size={15} aria-hidden />
                        Xoá
                      </button>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <aside className="panel lx-cand" aria-label="Thêm từ phiên dịch">
        <h3>Thêm từ phiên dịch</h3>
        <p className="lx-muted">Các lượt đã dịch xong trong phiên hiện tại. Lượt bị cổng an toàn chặn không bao giờ xuất hiện ở đây.</p>
        {!cand.data ? (
          cand.error ? (
            <Problem title="Chưa đọc được các lượt dịch" message={cand.error} onRetry={cand.reload} />
          ) : (
            <Skeleton rows={3} />
          )
        ) : cand.data.turns.length === 0 ? (
          <div className="lx-empty small">
            <strong>Phiên dịch chưa có lượt nào</strong>
            <p>Dịch vài câu ở màn hình Phiên dịch, rồi quay lại đây để lưu câu muốn học.</p>
            <a className="btn btn-quiet btn-sm" href="#/dich">
              Mở Phiên dịch
            </a>
          </div>
        ) : (
          <ul className="lx-cand-list">
            {cand.data.turns.map((t) => (
              <li key={t.request_id}>
                <div className="lx-cand-text">
                  <p>
                    <span className="lx-lang-tag">{t.source_lang.toUpperCase()}</span>
                    <span className={tx(t.source_lang)} lang={t.source_lang}>
                      {t.source_text}
                    </span>
                  </p>
                  <p>
                    <span className="lx-lang-tag">{t.target_lang.toUpperCase()}</span>
                    <span className={tx(t.target_lang)} lang={t.target_lang}>
                      {t.translated_text}
                    </span>
                  </p>
                  {t.advisory && (
                    <p className="lx-advisory">
                      <TriangleAlert size={14} aria-hidden />
                      <span>Cần đối chiếu: {t.reasons.join("; ") || "cổng an toàn có cảnh báo"}.</span>
                    </p>
                  )}
                  <span className="lx-muted num">
                    Câu {String(t.request_id).padStart(2, "0")} · {t.time} · {LANG_TITLE[t.source_lang]} → {LANG_TITLE[t.target_lang]}
                  </span>
                </div>
                {t.saved ? (
                  <span className="chip chip-ok">
                    <BookmarkCheck size={14} aria-hidden /> Đã lưu
                  </span>
                ) : t.too_long ? (
                  <span className="chip" title="Mỗi ngôn ngữ tối đa 300 ký tự">
                    Quá dài để lưu
                  </span>
                ) : (
                  <button type="button" className="btn btn-soft btn-sm" onClick={() => void save(t)} disabled={saving !== null}>
                    <BookmarkPlus size={15} aria-hidden />
                    Lưu
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
        {list && list.count > 0 && usable === 0 && (
          <p className="lx-muted">
            Chưa câu nào có bản {LANG_NAME[lang]}. Đổi ngôn ngữ đang học ở đầu trang, hoặc{" "}
            <button type="button" className="lx-link inline" onClick={() => go("book")}>
              tra Sổ tay
            </button>
            .
          </p>
        )}
      </aside>
    </div>
  );
}
