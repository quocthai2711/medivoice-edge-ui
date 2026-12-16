// "Sổ tay": every phrase of the book, by situation and by who says it, searchable in all four
// languages and both romanisations; hear a phrase or open it for practice.
import { useDeferredValue, useMemo, useState } from "react";
import { Mic, Search } from "lucide-react";
import { lget } from "./api";
import {
  DraftNote,
  HearPair,
  LANG_NAME,
  Note,
  Problem,
  SPEAKER,
  Skeleton,
  Stars,
  meaning,
  meaningLangOf,
  roman,
  tx,
  useLoad,
  type Book,
  type Phrase,
  type SrsItem,
} from "./common";
import { lessonIcon } from "./icons";
import { useLearn } from "./context";
import "./views.css";

type Who = "all" | "staff" | "patient";
interface ProgressView {
  items: Record<string, Pick<SrsItem, "stars" | "best" | "box" | "due" | "attempts">>;
}

export function Phrasebook() {
  const { lang, meaningLang, epoch, start, langStatus, hold } = useLearn();
  const book = useLoad(() => lget<Book>("/api/learn/phrasebook"), "book");
  const progress = useLoad(() => lget<ProgressView>(`/api/learn/progress?lang=${lang}`), `progress:${lang}:${epoch}`);
  const [cat, setCat] = useState("all");
  const [who, setWho] = useState<Who>("all");
  const [q, setQ] = useState("");
  const needle = useDeferredValue(q.trim().toLowerCase());

  const data = book.data;
  const counts = useMemo(() => {
    const out: Record<string, number> = {};
    for (const p of data?.phrases ?? []) {
      if (who !== "all" && p.speaker !== who && p.speaker !== "both") continue;
      out[p.category] = (out[p.category] ?? 0) + 1;
      out.all = (out.all ?? 0) + 1;
    }
    return out;
  }, [data, who]);
  const phrases = useMemo(() => {
    let list: Phrase[] = data?.phrases ?? [];
    if (who !== "all") list = list.filter((p) => p.speaker === who || p.speaker === "both");
    if (needle) return list.filter((p) => [p.vi, p.en, p.zh, p.ko, p.zh_pinyin, p.ko_rr].some((s) => s.toLowerCase().includes(needle)));
    return cat === "all" ? list : list.filter((p) => p.category === cat);
  }, [data, who, needle, cat]);

  if (!data) return book.error ? <Problem title="Chưa mở được sổ tay câu" message={book.error} onRetry={book.reload} /> : <Skeleton rows={7} label="Đang mở sổ tay…" />;

  const noSound = !langStatus?.speak ? `Chưa có giọng đọc ${LANG_NAME[lang]} trên máy này.` : hold;
  const ownLang = meaningLangOf(lang, meaningLang);
  const catName = cat === "all" ? "Tất cả tình huống" : (data.categories.find((c) => c.id === cat)?.vi ?? "");
  const practise = (p: Phrase) => start({ mode: "practice", refs: [p.id], kinds: ["card", "meaning_pick", "order", "dictation", "speak"] });

  return (
    <div className="lx-split">
      <nav className="panel lx-side-list" aria-label="Lọc sổ tay">
        <label className="lx-search">
          <Search size={16} aria-hidden />
          <input type="search" placeholder="Tìm câu, pinyin, phiên âm…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Tìm trong sổ tay" />
        </label>
        <div className="segmented segmented-sm lx-who-filter" role="group" aria-label="Ai nói câu này">
          {(["all", "staff", "patient"] as const).map((w) => (
            <button key={w} type="button" aria-pressed={who === w} onClick={() => setWho(w)}>
              {w === "all" ? "Tất cả" : w === "staff" ? "Nhân viên" : "Người bệnh"}
            </button>
          ))}
        </div>
        <ul>
          <li>
            <button type="button" className="lx-side-item with-icon" aria-current={!needle && cat === "all" ? "true" : undefined} onClick={() => (setQ(""), setCat("all"))}>
              <Search size={18} aria-hidden style={{ visibility: "hidden" }} />
              <span className="lx-side-item-text">
                <strong>Tất cả tình huống</strong>
              </span>
              <small className="num">{counts.all ?? 0}</small>
            </button>
          </li>
          {data.categories.map((c) => {
            const Icon = lessonIcon(c.id);
            return (
              <li key={c.id}>
                <button type="button" className="lx-side-item with-icon" aria-current={!needle && cat === c.id ? "true" : undefined} onClick={() => (setQ(""), setCat(c.id))}>
                  <Icon size={18} aria-hidden />
                  <span className="lx-side-item-text">
                    <strong>{c.vi}</strong>
                  </span>
                  <small className="num">{counts[c.id] ?? 0}</small>
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      <section className="lx-main" aria-label="Danh sách câu">
        <div className="lx-view-head">
          <div>
            <h2>{needle ? `Kết quả cho “${q.trim()}”` : catName}</h2>
            <p className="lx-muted num">
              {phrases.length} câu{who !== "all" ? ` · ${who === "staff" ? "nhân viên y tế" : "người bệnh"} nói` : ""} · sổ có {data.phrases.length} câu
            </p>
          </div>
        </div>
        {noSound && <Note tone="info">{noSound} Các nút Nghe tạm tắt.</Note>}
        {phrases.length === 0 ? (
          <div className="empty">
            <strong>Không có câu nào khớp</strong>
            Thử từ khác, bỏ bớt bộ lọc người nói, hoặc gõ không dấu bằng tiếng Anh.
          </div>
        ) : (
          <ol className="lx-phrases">
            {phrases.map((p) => {
              const r = roman(p, lang);
              const st = progress.data?.items[p.id];
              return (
                <li key={p.id} className="lx-phrase">
                  <div className="lx-phrase-text">
                    <p className={tx(ownLang, "lx-phrase-meaning")} lang={ownLang}>
                      {meaning(p, lang, meaningLang)}
                    </p>
                    <p className={tx(lang, "lx-phrase-target")} lang={lang}>
                      {p[lang]}
                    </p>
                    {r ? (
                      <p className="lx-roman" lang={`${lang}-Latn`}>
                        {r}
                      </p>
                    ) : null}
                    <p className="lx-phrase-who">
                      {SPEAKER[p.speaker]}
                      {p.speaker !== "both" ? " nói" : ""}
                      {st && st.stars > 0 ? (
                        <>
                          {" "}
                          · nói tốt nhất <Stars n={st.stars} size={13} />
                        </>
                      ) : st ? (
                        <span className="num"> · đã học, điểm tốt nhất {st.best}</span>
                      ) : null}
                    </p>
                  </div>
                  <div className="lx-phrase-actions">
                    <HearPair k={`pb:${p.id}`} lang={lang} what={{ ref: p.id }} disabled={!!noSound} size="sm" />
                    <button type="button" className="btn btn-soft btn-sm" onClick={() => practise(p)}>
                      <Mic size={15} aria-hidden />
                      Luyện câu này
                    </button>
                  </div>
                </li>
              );
            })}
          </ol>
        )}
        <DraftNote
          extra={
            <>
              {data.native_review?.length ? `${data.native_review.length} câu đang được đánh dấu cần duyệt kỹ. ` : ""}Pinyin ghi thanh điệu gốc (không ghi biến điệu); tiếng Hàn
              theo Romaja quốc ngữ (2000).
            </>
          }
        />
      </section>
    </div>
  );
}
