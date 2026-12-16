// "Phát âm": the pronunciation primer of the language being learned: groups of sounds, each
// item with a playable example and a tip.
import { lget } from "./api";
import { DraftNote, HearPair, LANG_NAME, Note, Problem, Skeleton, tx, useLoad, type SoundsView } from "./common";
import { useLearn } from "./context";
import "./views.css";

export function Primer() {
  const { lang, ownLang, langStatus, hold } = useLearn();
  const view = useLoad(() => lget<SoundsView>(`/api/learn/sounds?lang=${lang}`), `sounds:${lang}`);
  const data = view.data;
  if (!data) return view.error ? <Problem title="Chưa mở được phần phát âm" message={view.error} onRetry={view.reload} /> : <Skeleton rows={7} label="Đang mở phần phát âm…" />;
  if (!data.available || data.groups.length === 0) {
    return (
      <div className="empty">
        <strong>Chưa có phần phát âm cho {LANG_NAME[lang]}</strong>
        Tệp data/phrasebook/sounds.json chưa có nội dung cho ngôn ngữ này.
      </div>
    );
  }
  // A learner of Vietnamese reads the tips in English (the primer is written in vi and en).
  const en = lang === "vi";
  const noSound = !langStatus?.speak ? `Chưa có giọng đọc ${LANG_NAME[lang]} trên máy này.` : hold;
  return (
    <div className="lx-primer">
      <div className="lx-view-head">
        <div>
          <h2>Phát âm {LANG_NAME[lang]}</h2>
          <p className="lx-primer-intro" lang={en ? "en" : "vi"}>
            {en ? data.intro_en : data.intro_vi}
          </p>
          {en && ownLang !== "en" && <p className="lx-muted">Phần mẹo phát âm hiện mới có tiếng Việt và tiếng Anh.</p>}
        </div>
      </div>
      <nav className="lx-jump" aria-label="Các nhóm âm">
        {data.groups.map((g) => (
          <a key={g.id} href={`#snd-${g.id}`} onClick={(e) => (e.preventDefault(), document.getElementById(`snd-${g.id}`)?.scrollIntoView({ behavior: "smooth", block: "start" }))}>
            {en ? g.en : g.vi}
          </a>
        ))}
      </nav>
      {noSound && <Note tone="info">{noSound} Các nút Nghe tạm tắt.</Note>}
      {data.groups.map((g) => (
        <section key={g.id} id={`snd-${g.id}`} className="panel lx-sound-group" aria-label={en ? g.en : g.vi}>
          <h3>
            {en ? <span lang="en">{g.en}</span> : g.vi}
            {en ? <small> · {g.vi}</small> : null}
          </h3>
          <ul>
            {g.items.map((it) => (
              <li key={it.id}>
                <span className="lx-sound-symbol">{it.symbol}</span>
                <span className="lx-sound-example">
                  <span className={tx(lang, "lx-sound-text")} lang={lang}>
                    {it.example}
                  </span>
                  {it.roman ? (
                    <span className="lx-roman" lang={`${lang}-Latn`}>
                      {it.roman}
                    </span>
                  ) : null}
                  <span className="lx-sound-meaning" lang={en ? "en" : "vi"}>
                    {en ? it.meaning_en : it.meaning_vi}
                  </span>
                </span>
                <span className="lx-sound-tip" lang={en ? "en" : "vi"}>
                  {en ? it.tip_en : it.tip_vi}
                </span>
                <HearPair k={`snd:${it.id}`} lang={lang} what={{ text: it.example }} disabled={!!noSound} size="sm" iconOnly />
              </li>
            ))}
          </ul>
        </section>
      ))}
      <DraftNote />
    </div>
  );
}
