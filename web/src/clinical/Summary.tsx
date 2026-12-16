// "Phiếu tóm tắt buổi khám song ngữ": the session's translated turns grouped into symptoms,
// medicines, measurements, advice/warnings and follow-up (extracted on the server by
// src/clinical/visit_summary.py, no model). The clinician unticks or edits items, then prints
// or saves a PDF from the print dialog. The QR codes carry the summary text itself.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AlertTriangle, FileText, Pencil, Printer, QrCode, Siren, X } from "lucide-react";
import { ApiError, get, LANG_SHORT, LANG_VI, post, type Turn } from "../api";
import { Dots, toast } from "../ui";
import { scrollToTurn, type SummaryRequest } from "./bus";

type Lang = string;
type ByLang = Record<Lang, string>;

interface FieldRow {
  key: string;
  label: string;
  values: ByLang;
}

export interface SumItem {
  id: string;
  section: string;
  turn: number;
  no: number;
  time: string;
  spoken_lang: Lang;
  kind: "ok" | "advisory";
  check: string[];
  emergency: string;
  tag: string;
  level?: string;
  summary: ByLang | null;
  text: ByLang;
  notes: string[];
  include: boolean;
  fields?: FieldRow[];
  drug?: { id: string; names: ByLang; generic: string };
  vital?: { kind: string; value: unknown };
  edited?: boolean;
}

interface QrPart {
  index: number;
  total: number;
  text: string;
  bytes: number;
  version: number;
  modules: number;
  ecc: string;
  svg: string;
}

interface QrResult {
  parts: QrPart[];
  omitted_note: string;
  total_bytes: number;
  max_bytes: number;
  library: string;
}

interface Summary {
  title: ByLang;
  notice: ByLang;
  pair: string;
  langs: Lang[];
  date: string;
  created: string;
  time_from: string;
  time_to: string;
  turn_count: number;
  used_turns: number;
  sections: { id: string; title: ByLang; items: SumItem[] }[];
  excluded: { turn: number; no: number; time: string; source_text: string; spoken_lang: Lang }[];
  method: string;
  other_pair_turns: number;
  fake: boolean;
  qr: QrResult;
}

type Paper = "A4" | "A5";
const PAPER_KEY = "mv.summaryPaper";

function cjk(lang: Lang): string {
  return lang === "zh" || lang === "ko" ? "cjk" : "";
}

function setPageSize(paper: Paper): void {
  let el = document.getElementById("mv-page-size") as HTMLStyleElement | null;
  if (!el) {
    el = document.createElement("style");
    el.id = "mv-page-size";
    document.head.appendChild(el);
  }
  el.textContent = `@page { size: ${paper} portrait; margin: ${paper === "A4" ? "13mm 14mm" : "9mm 10mm"}; }`;
}

/** `request`: what to summarise; a new object opens the sheet again (App's SummaryHost listens
 *  for the "mv-summary" event and passes it here, so this module can be fetched on demand). */
export function SummarySheet({ history, request }: { history: Turn[]; request: SummaryRequest }) {
  const [req, setReq] = useState<SummaryRequest | null>(request);
  const [data, setData] = useState<Summary | null>(null);
  const [items, setItems] = useState<SumItem[]>([]);
  const [qr, setQr] = useState<QrResult | null>(null);
  const [qrBusy, setQrBusy] = useState(false);
  const [patient, setPatient] = useState("");
  const [paper, setPaper] = useState<Paper>(() => {
    try {
      return localStorage.getItem(PAPER_KEY) === "A5" ? "A5" : "A4";
    } catch {
      return "A4";
    }
  });
  const [editing, setEditing] = useState<string | null>(null);
  const [minimized, setMinimized] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const dirty = useRef(false);
  const closeRef = useRef<HTMLButtonElement>(null);
  const open = req !== null;

  const load = useCallback(async (r: SummaryRequest) => {
    setLoading(true);
    setError("");
    try {
      const q = new URLSearchParams({ after: String(r.after) });
      if (r.upto != null) q.set("upto", String(r.upto));
      const s = await get<Summary>(`/api/summary?${q}`);
      setData(s);
      setItems(s.sections.flatMap((sec) => sec.items.map((it) => ({ ...it }))));
      setQr(s.qr);
      dirty.current = false;
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Không đọc được phiên.");
    } finally {
      setLoading(false);
    }
  }, []);

  // Opened from Hội thoại (Dừng) or from the session list.
  useEffect(() => {
    setReq(request);
    setMinimized(false);
    setEditing(null);
    setPatient("");
    void load(request);
  }, [request, load]);

  // A sentence that was still being translated when Dừng was pressed arrives a moment later:
  // refresh while nothing has been edited yet.
  const histLen = history.length;
  useEffect(() => {
    if (!open || dirty.current || loading) return;
    const id = window.setTimeout(() => req && void load(req), 600);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [histLen]);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("sheet-open", open && !minimized);
    if (open && !minimized) closeRef.current?.focus({ preventScroll: true });
    return () => root.classList.remove("sheet-open");
  }, [open, minimized]);

  useEffect(() => {
    setPageSize(paper);
    try {
      localStorage.setItem(PAPER_KEY, paper);
    } catch {
      /* not persisted */
    }
  }, [paper]);

  // QR follows the clinician's edits (debounced; computed on the local server).
  const langs = data?.langs ?? ["vi", "en"];
  const meta = data
    ? { date: data.date, time_from: data.time_from, time_to: data.time_to, langs, patient }
    : null;
  const qrKey = JSON.stringify([items.map((i) => [i.include, i.summary, i.text]), patient]);
  useEffect(() => {
    if (!open || !meta || !dirty.current) return;
    setQrBusy(true);
    const id = window.setTimeout(async () => {
      try {
        setQr(await post<QrResult>("/api/summary/qr", { items, meta }));
      } catch (e) {
        toast(e instanceof Error ? e.message : String(e));
      } finally {
        setQrBusy(false);
      }
    }, 350);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [qrKey]);

  const close = useCallback(() => {
    setReq(null);
    setData(null);
    setItems([]);
    setQr(null);
    setMinimized(false);
  }, []);

  useEffect(() => {
    if (!open || minimized) return;
    const on = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        // Esc first leaves an open edit, then closes the sheet.
        if (editing) setEditing(null);
        else close();
      }
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [open, minimized, editing, close]);

  const update = (id: string, patch: Partial<SumItem>) => {
    dirty.current = true;
    setItems((xs) => xs.map((x) => (x.id === id ? { ...x, ...patch } : x)));
  };

  const bySection = useMemo(() => {
    const m = new Map<string, SumItem[]>();
    for (const it of items) m.set(it.section, [...(m.get(it.section) ?? []), it]);
    return m;
  }, [items]);

  if (!open) return null;
  if (minimized) {
    return (
      <button className="btn btn-soft sum-restore" onClick={() => setMinimized(false)}>
        <FileText size={18} aria-hidden />
        Quay lại phiếu tóm tắt
      </button>
    );
  }

  const chosen = items.filter((i) => i.include).length;
  const [l0, l1] = langs;
  const range =
    data && data.time_from ? (data.time_from === data.time_to ? data.time_from : `${data.time_from}–${data.time_to}`) : "";

  // Portal to <body>: the printout hides everything else on the page.
  return createPortal(
    <div className="sum-overlay" role="dialog" aria-modal="true" aria-labelledby="sum-title" translate="no">
      <div className="sum-window">
        <header className="sum-bar">
          <div className="sum-bar-text">
            <h2 id="sum-title">Phiếu tóm tắt buổi khám</h2>
            <span>
              {req?.origin === "conversation" ? "Hội thoại vừa kết thúc" : "Toàn bộ phiên"}
              {data ? ` · ${data.used_turns} trong ${data.turn_count} câu có thông tin để ghi` : ""}
            </span>
          </div>
          <button ref={closeRef} className="btn btn-ghost" onClick={close} aria-label="Đóng phiếu tóm tắt" aria-keyshortcuts="Escape">
            <X size={20} aria-hidden /> Đóng
          </button>
        </header>

        <div className="sum-body">
          <div className="sum-scroll">
            {loading && !data ? (
              <div className="empty">
                <Dots /> Đang tóm tắt các câu trong phiên…
              </div>
            ) : error ? (
              <div className="empty">
                <strong>Chưa tạo được phiếu</strong>
                {error}
              </div>
            ) : data ? (
              <article className={`sum-paper paper-${paper}`} aria-label="Bản xem trước phiếu in">
                <header className="paper-head">
                  <div>
                    <h1 className="paper-title">{data.title[l0]}</h1>
                    <p className={`paper-title-2 ${cjk(l1)}`} lang={l1}>
                      {data.title[l1]}
                    </p>
                  </div>
                  <dl className="paper-meta num">
                    <div>
                      <dt>Ngày</dt>
                      <dd>{data.date}</dd>
                    </div>
                    {range && (
                      <div>
                        <dt>Giờ</dt>
                        <dd>{range}</dd>
                      </div>
                    )}
                    <div>
                      <dt>Cặp</dt>
                      <dd>
                        {LANG_VI[l0]} ⇄ {LANG_VI[l1]}
                      </dd>
                    </div>
                  </dl>
                </header>

                <p className="paper-notice">
                  <AlertTriangle size={18} aria-hidden />
                  <span>
                    <strong>{data.notice[l0]}</strong>
                    <span className={cjk(l1)} lang={l1}>
                      {data.notice[l1]}
                    </span>
                  </span>
                </p>
                {data.fake && <p className="paper-fake">GIẢ LẬP · câu nói và bản dịch là dữ liệu mẫu, không phải buổi khám thật</p>}

                <p className="paper-patient">
                  <span>Người bệnh / {l1 === "en" ? "Patient" : l1 === "zh" ? "患者" : "환자"}:</span>
                  <span className={patient ? "" : "paper-blank"}>{patient || " "}</span>
                </p>

                {data.sections.map((sec) => {
                  const list = bySection.get(sec.id) ?? [];
                  const visible = list.filter((i) => i.include).length;
                  return (
                    <section key={sec.id} className={`paper-sec ${visible === 0 ? "is-empty" : ""}`}>
                      <h3>
                        {sec.title[l0]}
                        <span className={cjk(l1)} lang={l1}>
                          {sec.title[l1]}
                        </span>
                      </h3>
                      {list.length === 0 ? (
                        <p className="paper-none">Không có câu nào trong phiên nói về mục này.</p>
                      ) : (
                        <ul className="sum-list">
                          {list.map((it) => (
                            <SumRow
                              key={it.id}
                              it={it}
                              langs={langs}
                              editing={editing === it.id}
                              onEdit={() => setEditing(editing === it.id ? null : it.id)}
                              onChange={(patch) => update(it.id, patch)}
                              onJump={() => {
                                setMinimized(true);
                                window.setTimeout(() => {
                                  if (!scrollToTurn(it.turn)) toast(`Câu ${it.no} không còn trên màn hình.`);
                                }, 60);
                              }}
                            />
                          ))}
                        </ul>
                      )}
                    </section>
                  );
                })}

                <footer className="paper-foot">
                  <div className="paper-qr">
                    {(qr?.parts ?? []).map((p) => (
                      <figure key={p.index} className={qrBusy ? "is-stale" : ""}>
                        <div
                          className="qr-img"
                          style={{ ["--mods" as string]: p.modules }}
                          role="img"
                          aria-label={`Mã QR ${p.index}/${p.total}: nội dung phiếu dạng chữ, ${p.bytes} byte`}
                          dangerouslySetInnerHTML={{ __html: p.svg }}
                        />
                        <figcaption>
                          {p.total > 1 ? `Mã ${p.index}/${p.total}` : "Quét bằng camera điện thoại"}
                        </figcaption>
                      </figure>
                    ))}
                  </div>
                  <div className="paper-sign">
                    <p className="paper-method">{data.method}</p>
                    {qr?.omitted_note && <p className="paper-method">{qr.omitted_note}</p>}
                    <p className="paper-signline">
                      <span>Nhân viên y tế xác nhận</span>
                      <span className="paper-blank"> </span>
                    </p>
                    <p className="paper-brand">MediVoice Edge · chạy ngoại tuyến trên máy · lập lúc {data.created}</p>
                  </div>
                </footer>
              </article>
            ) : null}
          </div>

          <aside className="sum-side" aria-label="Xuất phiếu">
            <label className="sum-field">
              <span>Người bệnh (không bắt buộc)</span>
              <input
                className="input"
                value={patient}
                maxLength={60}
                onChange={(e) => {
                  dirty.current = true;
                  setPatient(e.target.value);
                }}
                placeholder="Để trống nếu không cần"
              />
              <small>App không tự điền danh tính. Chỉ in và đưa vào mã QR điều bạn gõ ở đây.</small>
            </label>

            <div className="sum-field">
              <span>Khổ giấy</span>
              <div className="segmented segmented-sm" role="group" aria-label="Khổ giấy">
                {(["A4", "A5"] as Paper[]).map((p) => (
                  <button key={p} aria-pressed={paper === p} onClick={() => setPaper(p)}>
                    {p}
                  </button>
                ))}
              </div>
            </div>

            <div className="sum-counts num">
              <strong>{chosen}</strong> mục sẽ in
              {items.length > chosen && <span> · {items.length - chosen} mục đã bỏ chọn</span>}
            </div>

            <div className="sum-qrinfo">
              <QrCode size={18} aria-hidden />
              <p>
                {qr && qr.parts.length > 0 ? (
                  <>
                    {qr.parts.length > 1 ? `${qr.parts.length} mã QR` : "1 mã QR"}, chứa chính nội dung phiếu dưới dạng chữ (
                    {qr.parts.map((p) => `${p.bytes} byte`).join(" + ")}). Không có đường link, không cần mạng: người bệnh
                    quét bằng camera điện thoại là đọc được.
                  </>
                ) : (
                  "Mã QR hiện ở cuối phiếu khi có mục được chọn."
                )}
                {qrBusy && <span className="muted"> Đang cập nhật…</span>}
              </p>
            </div>
            {qr?.omitted_note && <p className="sum-omitted">{qr.omitted_note}</p>}

            {data && data.excluded.length > 0 && (
              <div className="sum-excluded">
                <strong>Không đưa vào phiếu</strong>
                <ul>
                  {data.excluded.map((x) => (
                    <li key={x.turn}>
                      Câu {String(x.no).padStart(2, "0")} · {x.time}: bị cổng an toàn chặn, bản dịch không được hiện.
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {data && data.other_pair_turns > 0 && (
              <p className="sum-omitted">{data.other_pair_turns} câu thuộc cặp ngôn ngữ khác không được tóm tắt ở đây.</p>
            )}

            <button className="btn btn-primary btn-lg sum-print" onClick={() => window.print()} disabled={!data || chosen === 0}>
              <Printer size={20} aria-hidden />
              In / Lưu PDF
            </button>
            <p className="sum-hint">
              Hộp thoại in mở ra: chọn máy in, hoặc “Microsoft Print to PDF” / “Lưu dưới dạng PDF” để có file PDF.
            </p>
          </aside>
        </div>
      </div>
    </div>,
    document.body,
  );
}

function SumRow({
  it,
  langs,
  editing,
  onEdit,
  onChange,
  onJump,
}: {
  it: SumItem;
  langs: Lang[];
  editing: boolean;
  onEdit: () => void;
  onChange: (patch: Partial<SumItem>) => void;
  onJump: () => void;
}) {
  const [l0, l1] = langs;
  const other = it.spoken_lang === l0 ? l1 : l0;
  const lines: ByLang = it.summary ?? it.text;
  const showFields = !!it.fields?.length && !it.edited && !editing;
  const tagClass =
    it.tag === "Dặn dò" || it.tag === "Lưu ý" ? "tag-info" : it.tag ? "tag-warn" : "";

  const setLine = (lang: Lang, value: string) => {
    if (it.summary) onChange({ summary: { ...it.summary, [lang]: value }, edited: true });
    else onChange({ text: { ...it.text, [lang]: value }, edited: true });
  };

  return (
    <li className={`sum-item ${it.include ? "" : "is-off"} ${it.emergency ? "is-emergency" : ""}`}>
      <label className="sum-check" title={it.include ? "Bỏ chọn: không in, không đưa vào QR" : "Chọn lại"}>
        <input type="checkbox" checked={it.include} onChange={(e) => onChange({ include: e.target.checked })} />
        <span className="visually-hidden">Đưa mục này vào phiếu</span>
      </label>

      <div className="sum-content">
        {(it.tag || it.emergency || it.kind === "advisory" || it.edited) && (
          <div className="sum-chips">
            {it.emergency && (
              <span className="sum-tag tag-bad">
                <Siren size={13} aria-hidden /> Cấp cứu: {it.emergency}
              </span>
            )}
            {it.tag && <span className={`sum-tag ${tagClass}`}>{it.tag}</span>}
            {it.kind === "advisory" && <span className="sum-tag tag-warn">Cần đối chiếu</span>}
            {it.edited && <span className="sum-tag">Đã sửa tay</span>}
          </div>
        )}

        {editing ? (
          <div className="sum-edit">
            {[l0, l1].map((lang) => (
              <label key={lang}>
                <span>{LANG_VI[lang]}</span>
                <textarea
                  className={`input ${cjk(lang)}`}
                  lang={lang}
                  rows={2}
                  value={lines[lang] ?? ""}
                  onChange={(e) => setLine(lang, e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") {
                      e.stopPropagation();
                      onEdit();
                    }
                  }}
                />
              </label>
            ))}
            <button className="btn btn-quiet btn-sm" onClick={onEdit}>
              Xong
            </button>
          </div>
        ) : showFields && it.drug ? (
          <>
            <p className="sum-drug">
              <span>{it.drug.names[l0]}</span>
              {it.drug.names[l1] && it.drug.names[l1] !== it.drug.names[l0] && (
                <span className={`sum-drug-2 ${cjk(l1)}`} lang={l1}>
                  {it.drug.names[l1]}
                </span>
              )}
            </p>
            <dl className="sum-fields">
              {it.fields!.map((f) => (
                <div key={f.key}>
                  <dt>{f.label}</dt>
                  <dd>
                    <span lang={l0}>{f.values[l0]}</span>
                    {f.values[l1] && f.values[l1] !== f.values[l0] && (
                      <span className={`sum-v2 ${cjk(l1)}`} lang={l1}>
                        {f.values[l1]}
                      </span>
                    )}
                  </dd>
                </div>
              ))}
            </dl>
          </>
        ) : (
          <>
            <p className={`sum-line ${cjk(l0)}`} lang={l0}>
              {lines[l0]}
            </p>
            <p className={`sum-line sum-line-2 ${cjk(l1)}`} lang={l1}>
              {lines[l1]}
            </p>
          </>
        )}

        {it.summary && !editing && (
          <p className="sum-said">
            <span>Câu nói ({LANG_SHORT[it.spoken_lang]}):</span> <q lang={it.spoken_lang}>{it.text[it.spoken_lang]}</q>{" "}
            <span>· Bản dịch máy ({LANG_SHORT[other]}):</span> <q lang={other}>{it.text[other]}</q>
          </p>
        )}
        {!it.summary && !editing && (
          <p className="sum-said sum-said-sm">
            {LANG_SHORT[it.spoken_lang]}: câu nói · {LANG_SHORT[other]}: bản dịch máy
          </p>
        )}
        {[...it.notes, ...(it.check.length ? [`Cổng an toàn: ${it.check.join("; ")}`] : [])].map((n) => (
          <p key={n} className="sum-note">
            <AlertTriangle size={14} aria-hidden /> {n}
          </p>
        ))}
      </div>

      <div className="sum-ref">
        <button className="sum-turn" onClick={onJump} title="Xem câu này trong phiên">
          Câu {String(it.no).padStart(2, "0")}
          <span className="num">{it.time}</span>
        </button>
        <button className="btn btn-ghost btn-sm" onClick={onEdit} aria-pressed={editing}>
          <Pencil size={14} aria-hidden /> Sửa
        </button>
      </div>
    </li>
  );
}
