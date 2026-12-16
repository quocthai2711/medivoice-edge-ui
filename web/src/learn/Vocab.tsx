// "Từ vựng": topics and words, each word with its sound (normal / slow), example sentences,
// memory strength and due state; a topic can be practised as a session.
import { useMemo, useState } from "react";
import { ArrowRight, ChevronDown, Search } from "lucide-react";
import { lget } from "./api";
import { Bar, DraftNote, HearButton, HearPair, LANG_NAME, Note, Problem, Skeleton, Strength, tellPlay, tx, useLoad, type VocabTopic, type VocabView, type VocabWord } from "./common";
import { speakItem } from "./api";
import { useLearn } from "./context";
import "./views.css";

export function Vocab() {
  const { lang, meaningLang, epoch, start, langStatus, hold } = useLearn();
  const vocab = useLoad(() => lget<VocabView>(`/api/learn/vocab?lang=${lang}&meaning_lang=${meaningLang}`), `vocab:${lang}:${meaningLang}:${epoch}`);
  const [topicId, setTopicId] = useState("");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<string | null>(null);

  const data = vocab.data;
  const topic: VocabTopic | undefined = data?.topics.find((t) => t.id === topicId) ?? data?.topics[0];
  const needle = q.trim().toLowerCase();
  const found = useMemo(() => {
    if (!data || !needle) return null;
    return data.topics.flatMap((t) => t.words).filter((w) => [w.text, w.roman, w.meaning, ...Object.values(w.texts)].some((s) => s && s.toLowerCase().includes(needle)));
  }, [data, needle]);

  if (!data) return vocab.error ? <Problem title="Chưa mở được từ vựng" message={vocab.error} onRetry={vocab.reload} /> : <Skeleton rows={7} label="Đang mở từ vựng…" />;
  if (!data.available || !topic) {
    return (
      <div className="empty">
        <strong>Chưa có dữ liệu từ vựng</strong>
        Tệp data/phrasebook/vocab.json chưa có trên máy này.
      </div>
    );
  }
  const noSound = !langStatus?.speak ? `Chưa có giọng đọc ${LANG_NAME[lang]} trên máy này.` : hold;
  const words = found ?? topic.words;

  return (
    <div className="lx-split">
      <nav className="panel lx-side-list" aria-label="Chủ đề từ vựng">
        <label className="lx-search">
          <Search size={16} aria-hidden />
          <input type="search" placeholder="Tìm từ…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Tìm trong tất cả chủ đề" />
        </label>
        <ul>
          {data.topics.map((t) => (
            <li key={t.id}>
              <button
                type="button"
                className="lx-side-item"
                aria-current={!found && t.id === topic.id ? "true" : undefined}
                onClick={() => {
                  setQ("");
                  setTopicId(t.id);
                  setOpen(null);
                }}
              >
                <span className="lx-side-item-text">
                  <strong>{t.vi}</strong>
                  <small className="num">
                    {t.seen}/{t.total} từ đã gặp{t.due ? ` · ${t.due} đến hạn` : ""}
                  </small>
                </span>
                <Bar value={t.mastery} label={`Độ vững chủ đề ${t.vi}`} />
              </button>
            </li>
          ))}
        </ul>
      </nav>

      <section className="lx-main" aria-label="Danh sách từ">
        <div className="lx-view-head">
          <div>
            <h2>{found ? `Kết quả cho “${q.trim()}”` : topic.vi}</h2>
            <p className="lx-muted num">
              {found
                ? `${found.length} từ trong ${data.totals.words} từ`
                : `${topic.total} từ · đã gặp ${topic.seen} · nhớ chắc ${topic.learned}${topic.due ? ` · ${topic.due} đến hạn ôn` : ""}`}
            </p>
          </div>
          {!found && (
            <button type="button" className="btn btn-primary" onClick={() => start({ mode: "vocab", topic_id: topic.id })}>
              Luyện chủ đề này
              <ArrowRight size={17} aria-hidden />
            </button>
          )}
        </div>
        {noSound && <Note tone="info">{noSound} Các nút Nghe tạm tắt.</Note>}
        {words.length === 0 ? (
          <div className="empty">
            <strong>Không có từ nào khớp</strong>
            Thử gõ ít chữ hơn, hoặc gõ nghĩa tiếng Việt của từ.
          </div>
        ) : (
          <ul className="lx-words">
            {words.map((w) => (
              <WordRow key={w.id} w={w} lang={lang} noSound={noSound} open={open === w.id} onToggle={() => setOpen(open === w.id ? null : w.id)} />
            ))}
          </ul>
        )}
        <DraftNote />
      </section>
    </div>
  );
}

function WordRow({ w, lang, noSound, open, onToggle }: { w: VocabWord; lang: VocabView["lang"]; noSound: string; open: boolean; onToggle: () => void }) {
  return (
    <li className={`lx-word${open ? " open" : ""}`}>
      <div className="lx-word-row">
        <div className="lx-word-main">
          <span className={tx(lang, "lx-word-text")} lang={lang}>
            {w.text}
          </span>
          {w.roman ? (
            <span className="lx-roman" lang={`${lang}-Latn`}>
              {w.roman}
            </span>
          ) : null}
          <span className={tx(w.meaning_lang, "lx-word-meaning")} lang={w.meaning_lang}>
            {w.meaning}
          </span>
        </div>
        <Strength state={w.state} due={w.due} />
        <HearPair k={`w:${w.id}`} lang={lang} what={{ ref: w.ref }} disabled={!!noSound} size="sm" iconOnly />
        {w.examples.length > 0 ? (
          <button type="button" className="btn btn-ghost btn-sm lx-word-more" aria-expanded={open} onClick={onToggle}>
            {w.examples.length} câu ví dụ
            <ChevronDown size={15} aria-hidden className="lx-chev" />
          </button>
        ) : (
          <span className="lx-muted lx-word-more none" title="Sổ tay chưa có câu nào chứa từ này">
            chưa có ví dụ
          </span>
        )}
      </div>
      {open && (
        <ul className="lx-examples">
          {w.examples.map((e) => (
            <li key={e.ref}>
              <div>
                <p className={tx(lang, "lx-ex-text")} lang={lang}>
                  {e.text}
                </p>
                {e.roman ? (
                  <p className="lx-roman" lang={`${lang}-Latn`}>
                    {e.roman}
                  </p>
                ) : null}
                <p className={tx(w.meaning_lang, "lx-ex-meaning")} lang={w.meaning_lang}>
                  {e.meaning}
                </p>
              </div>
              <HearButton k={`we:${w.id}:${e.ref}`} onPlay={() => void speakItem(`we:${w.id}:${e.ref}`, lang, { ref: e.ref }).then(tellPlay)} disabled={!!noSound} size="sm" />
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}
