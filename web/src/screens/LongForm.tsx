// "Đoạn dài": one person speaks for minutes (a doctor explaining a diagnosis, discharge
// advice, a short talk). The server finds the sentence ends from the words, the recogniser's
// punctuation and the pauses (not pauses alone), translates sentence by sentence while the
// speaker goes on, and keeps the bilingual passage. Backend: src/web/longform_routes.py.
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  AudioLines,
  Copy,
  Download,
  FileAudio,
  Headphones,
  Siren,
  Square,
  Volume2,
  VolumeX,
} from "lucide-react";
import { LANG_NAME, LANG_VI, clock, ms, post, type Snapshot } from "../api";
import { Dots, SafetyLine, act, scrollToEnd, toast, useFollowFeed } from "../ui";
import { EmergencyNote, isAlert } from "../clinical/Emergency";
import { num, secs, useLongForm, type LFSentence, type LFState } from "../longform/api";
import "../longform/longform.css";

type Props = { snap: Snapshot };
const NO_SENTENCES: LFSentence[] = [];

const SPEEDS: [number, string][] = [
  [1, "×1 như đang nói"],
  [2, "×2"],
  [0, "Nhanh nhất"],
];

function useSourceLang(pair: string): [string, (l: string) => void] {
  const langs = pair.split("-");
  const key = `mv.longform.lang.${pair}`;
  const [lang, setLang] = useState<string>(() => {
    try {
      const v = localStorage.getItem(key);
      return v && langs.includes(v) ? v : langs[0];
    } catch {
      return langs[0];
    }
  });
  useEffect(() => {
    if (!langs.includes(lang)) setLang(langs[0]);
  }, [pair]); // eslint-disable-line react-hooks/exhaustive-deps
  const set = (l: string) => {
    setLang(l);
    try {
      localStorage.setItem(key, l);
    } catch {
      /* private window */
    }
  };
  return [langs.includes(lang) ? lang : langs[0], set];
}

export default function LongFormScreen({ snap }: Props) {
  const lf = useLongForm();
  const pair = snap.pair || "vi-en";
  const [lang, setLang] = useSourceLang(pair);
  const [speed, setSpeed] = useState(1);
  const fileRef = useRef<HTMLInputElement>(null);
  const feed = useRef<HTMLDivElement>(null);
  const { pinned, follow } = useFollowFeed(feed, 160);
  const [busy, setBusy] = useState(false);

  const active = !!lf?.active;
  const sentences = lf?.sentences ?? NO_SENTENCES;
  const finals = useMemo(() => sentences.filter((s) => s.status === "final").length, [sentences]);
  const target = pair.split("-").find((l) => l !== lang) ?? "en";
  const shownLang = active || sentences.length ? lf?.lang ?? lang : lang;
  const shownTarget = active || sentences.length ? lf?.target ?? target : target;
  const otherBusy = !active && (snap.continuous.active || snap.batch?.state === "running" || (!!snap.guard && snap.guard !== "đoạn dài"));

  const start = async () => {
    setBusy(true);
    await act(() => post("/api/longform/start", { lang }));
    setBusy(false);
  };
  const stop = () => act(() => post("/api/longform/stop"));
  const toggle = () => (active ? void stop() : void start());

  const upload = async (file: File) => {
    setBusy(true);
    try {
      const res = await fetch(
        `/api/longform/file?name=${encodeURIComponent(file.name)}&lang=${lang}&speed=${speed}`,
        { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file },
      );
      if (!res.ok) {
        const d = (await res.json().catch(() => null)) as { message?: string; detail?: string } | null;
        toast(d?.message || d?.detail || `Lỗi máy chủ (${res.status})`);
      }
    } finally {
      setBusy(false);
    }
  };

  // F1 = start / stop (this screen owns F1 in Đoạn dài); Esc also stops reading aloud.
  // One window listener for the screen's life; it calls the handler of the latest render.
  const onKey = useRef<(e: KeyboardEvent) => void>(undefined);
  useLayoutEffect(() => {
    onKey.current = (e: KeyboardEvent) => {
      if (e.key === "F1") {
        e.preventDefault();
        if (!otherBusy && !busy) toggle();
      } else if (e.key === "Escape" && lf?.reading.active) {
        void post("/api/longform/stop_audio");
      }
    };
  });
  useEffect(() => {
    const on = (e: KeyboardEvent) => onKey.current?.(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  // Follow the newest sentence unless the reader scrolled up.
  useLayoutEffect(() => {
    const el = feed.current;
    if (el && pinned) scrollToEnd(el);
  }, [sentences.length, lf?.tail, pinned, sentences[sentences.length - 1]?.translation]);

  const paragraphs = useMemo(() => {
    const out: LFSentence[][] = [];
    for (const s of sentences) {
      if (!out.length || out[out.length - 1][0].paragraph !== s.paragraph) out.push([]);
      out[out.length - 1].push(s);
    }
    return out;
  }, [sentences]);

  const alerts = useMemo(() => sentences.filter((s) => isAlert(s.emergency)), [sentences]);
  const langs = pair.split("-");
  const readingId = lf?.reading.active ? lf.reading.sentence_id : null;

  return (
    <div className="lf">
      <div className={`conv-bar lf-bar ${active ? "is-live" : ""}`}>
        <div className="conv-status">
          {active ? (
            <LiveStatus lf={lf!} />
          ) : (
            <div className="lf-idle">
              <div className="segmented segmented-sm" role="radiogroup" aria-label="Người nói dùng tiếng">
                {langs.map((l) => (
                  <button
                    key={l}
                    role="radio"
                    aria-checked={lang === l}
                    aria-pressed={lang === l}
                    onClick={() => setLang(l)}
                  >
                    Nói tiếng {LANG_NAME[l] ?? l}
                  </button>
                ))}
              </div>
              <span className="conv-idle">
                Một người nói liền một đoạn dài. App tự tách câu theo <strong>ý câu và chỗ ngừng</strong>, dịch từng
                câu sang tiếng {LANG_NAME[target] ?? target} ngay khi câu xong.
              </span>
            </div>
          )}
        </div>
        <div className="conv-actions">
          {!active && (
            <>
              <label className="lf-speed" title="Tốc độ phát file vào bộ tách câu">
                <span>File:</span>
                <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Tốc độ phát file">
                  {SPEEDS.map(([v, label]) => (
                    <option key={v} value={v}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="btn btn-quiet btn-lg"
                disabled={otherBusy || busy}
                onClick={() => fileRef.current?.click()}
                title="Nạp một file WAV dài (bài nói, lời dặn đã ghi âm) và dịch như đang nghe trực tiếp"
              >
                <FileAudio size={19} aria-hidden />
                Nạp file WAV
              </button>
              <input
                ref={fileRef}
                type="file"
                accept=".wav,.flac,.ogg,audio/wav,audio/x-wav,audio/flac,audio/ogg"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f) void upload(f);
                }}
              />
            </>
          )}
          <button
            className={`btn btn-lg ${active ? "btn-stop" : "btn-rec"}`}
            onClick={toggle}
            disabled={(otherBusy && !active) || busy || lf?.phase === "finishing"}
            aria-pressed={active}
            aria-keyshortcuts="F1"
          >
            {active ? <Square size={18} fill="currentColor" aria-hidden /> : <AudioLines size={20} aria-hidden />}
            {active ? (lf?.source === "file" ? "Dừng file" : "Dừng") : "Bắt đầu nghe"}
          </button>
        </div>
      </div>

      {(lf?.fake || lf?.mic_replay) && (
        <div className="lf-note lf-note-sim" role="note">
          {lf.fake
            ? "GIẢ LẬP: đoạn nói, thời điểm và bản dịch là dữ liệu mẫu (bộ tách câu thật chạy trên chữ mẫu); không chạy model."
            : "MICRO GIẢ LẬP: “micro” phát lại các file WAV trong thư mục phát lại; model và thời gian là thật."}
        </div>
      )}
      {otherBusy && !active && (
        <div className="lf-note" role="status">
          Đang bận với chế độ khác (hội thoại, loạt file hoặc luyện nói). Dừng nó trước khi nghe đoạn dài.
        </div>
      )}
      {lf?.warning && (
        <div className="lf-note lf-note-warn" role="status">
          {lf.warning}
        </div>
      )}
      {lf?.error && (
        <div className="lf-note lf-note-bad" role="alert">
          Lỗi: {lf.error}
        </div>
      )}
      {alerts.length > 0 && (
        <div className="lf-alert" role="alert">
          <Siren size={20} aria-hidden />
          <span>
            <strong>Cảnh báo cấp cứu:</strong> {alerts[alerts.length - 1].emergency!.label} · câu{" "}
            {alerts[alerts.length - 1].no}
          </span>
        </div>
      )}

      <div className="lf-feed" ref={feed} aria-live="polite">
        {sentences.length === 0 && !lf?.tail ? (
          <div className="conv-empty">
            <strong>
              {lf?.phase === "loading"
                ? "Đang nạp nhận dạng giọng nói…"
                : active
                  ? "Đang nghe… cứ nói liền mạch"
                  : "Chưa có đoạn nào"}
            </strong>
            <p>
              Câu gốc bên trái, bản dịch bên phải, xếp theo đoạn. Câu đang nói hiện màu xám; câu dịch “tạm” ở chỗ ngừng
              có thể được sửa một lần khi người nói nói tiếp.
            </p>
          </div>
        ) : (
          <div className="lf-doc">
            <div className="lf-head" aria-hidden>
              <span />
              <span>{LANG_VI[shownLang] ?? shownLang} · câu gốc (nhận dạng)</span>
              <span>{LANG_VI[shownTarget] ?? shownTarget} · bản dịch máy</span>
            </div>
            {paragraphs.map((p, k) => (
              <section className="lf-para" key={`p-${k}`} aria-label={`Đoạn ${k + 1}`}>
                {p.map((s) => (
                  <Row key={s.id} s={s} lang={lf!.lang} target={lf!.target} reading={readingId === s.id} />
                ))}
              </section>
            ))}
            {lf?.tail && (
              <div className="lf-row lf-tail">
                <span className="lf-no" aria-hidden />
                <p className="lf-src" lang={shownLang}>
                  <span className="lf-tag">đang nghe</span> {lf.tail}
                </p>
                <p className="lf-tgt lf-wait">
                  <Dots label="chờ hết câu" />
                </p>
              </div>
            )}
          </div>
        )}
      </div>
      {!pinned && sentences.length > 0 && (
        <button className="btn btn-quiet btn-sm conv-jump" onClick={follow}>
          Xuống câu mới nhất
        </button>
      )}

      <Footer lf={lf} finals={finals} />
    </div>
  );
}

function LiveStatus({ lf }: { lf: LFState }) {
  const label =
    lf.phase === "loading"
      ? "Đang nạp…"
      : lf.phase === "finishing"
        ? "Đang dịch nốt câu cuối"
        : lf.source === "file"
          ? "Đang phát file"
          : lf.source === "simulated"
            ? "Đang nghe (giả lập)"
            : "Đang nghe đoạn dài";
  return (
    <>
      <span className="conv-live">
        <i className="rec-dot" aria-hidden />
        {label}
      </span>
      <span className="conv-clock num" aria-label="Thời gian đã nghe">
        {clock(lf.elapsed_s)}
        {lf.total_s ? <small className="lf-total"> / {clock(lf.total_s)}</small> : null}
      </span>
      <span className="lf-level" aria-hidden>
        <i style={{ transform: `scaleX(${Math.min(1, lf.level * 1.4)})` }} />
      </span>
      <span className="conv-count">
        {lf.stats.sentences} câu · {LANG_NAME[lf.lang] ?? lf.lang} → {LANG_NAME[lf.target] ?? lf.target}
        {lf.file_name ? ` · ${lf.file_name}` : ""}
      </span>
    </>
  );
}

/** One sentence. Re-rendered only when that sentence changes (unchanged sentences keep their
 *  identity between stream events) or starts/stops being read aloud. */
const Row = memo(function Row({
  s,
  lang,
  target,
  reading,
}: {
  s: LFSentence;
  lang: string;
  target: string;
  reading: boolean;
}) {
  const alert = isAlert(s.emergency);
  const cls = [
    "lf-row",
    `lf-${s.status}`,
    `lf-k-${s.kind}`,
    reading ? "is-reading" : "",
    alert ? "lf-emergency" : "",
  ].join(" ");
  return (
    <div className={cls} id={`lf-${s.id}`}>
      <span className="lf-no num" aria-label={`Câu ${s.no}`}>
        {String(s.no).padStart(2, "0")}
      </span>
      <div className="lf-src-wrap">
        <p className="lf-src" lang={lang}>
          {s.status === "open" && <span className="lf-tag">đang nghe tiếp</span>} {s.text}
        </p>
        <div className="lf-meta">
          {s.status === "provisional" && (
            <span className="chip chip-info" title="Dịch ở chỗ ngừng; nếu người nói nói tiếp câu này, câu được sửa một lần">
              tạm
            </span>
          )}
          {s.revision > 0 && s.status !== "open" && (
            <span className="chip" title="Câu đã được nhận dạng lại với phần nói tiếp và dịch lại">
              đã sửa
            </span>
          )}
          {alert && (
            <span className="em-chip">
              <Siren size={13} aria-hidden /> CẤP CỨU · {s.emergency!.label}
            </span>
          )}
          <EmergencyNote e={s.emergency} />
          {s.lag_s !== null && s.status === "final" && (
            <span className="lf-lag num" title="Từ lúc hết câu trong âm thanh tới khi bản dịch hiện">
              trễ {secs(s.lag_s)}
            </span>
          )}
        </div>
      </div>
      <div className="lf-tgt-wrap">
        {s.kind === "pending" ? (
          <p className="lf-tgt lf-wait">
            {s.translation ? <span className="lf-old">{s.translation}</span> : null}
            <Dots label="đang dịch" />
          </p>
        ) : s.kind === "blocked" ? (
          <div className="conv-blocked-body">
            <span className="stamp stamp-sm">ĐÃ CHẶN · KHÔNG PHÁT</span>
            <SafetyLine kind="blocked" reasons={s.reasons} />
          </div>
        ) : s.kind === "error" ? (
          <p className="conv-err">Không dịch được câu này.</p>
        ) : (
          <>
            <p className={`lf-tgt ${s.status !== "final" ? "lf-soft" : ""}`} lang={target}>
              {reading && <Volume2 size={18} aria-label="Đang đọc" className="lf-reading-icon" />}
              {s.translation}
            </p>
            {s.kind === "advisory" && <SafetyLine kind="advisory" reasons={s.reasons} />}
          </>
        )}
      </div>
    </div>
  );
});

function Footer({ lf, finals }: { lf: LFState | null; finals: number }) {
  if (!lf) return null;
  const st = lf.stats;
  const done = !lf.active && finals > 0;
  const copy = async () => {
    try {
      const res = await fetch("/api/longform/export.txt", { cache: "no-store" });
      const text = (await res.text()).replace(/^﻿/, "");
      await navigator.clipboard.writeText(text);
      toast("Đã sao chép đoạn song ngữ.");
    } catch {
      toast("Không sao chép được (trình duyệt chặn). Dùng Tải TXT.");
    }
  };
  return (
    <div className="lf-foot">
      <div className="lf-stats" aria-label="Số đo phiên này">
        {st.audio_s > 0 ? (
          <>
            <span>
              Âm thanh <b className="num">{clock(st.audio_s)}</b>
            </span>
            <span title="Thời gian nhận dạng / thời lượng âm thanh (dưới 1 = theo kịp lời nói)">
              ASR RTF <b className="num">{num(st.asr_rtf)}</b>
            </span>
            <span title="Nhận dạng + dịch / thời lượng âm thanh">
              Tổng RTF <b className="num">{num(st.rtf)}</b>
            </span>
            <span>
              Dịch p50 <b className="num">{ms(st.mt_p50_ms)}</b>
            </span>
            <span title="Từ lúc hết câu trong âm thanh tới khi bản dịch hiện (p50 / p90)">
              Trễ <b className="num">{secs(st.lag_p50_s)}</b> / <b className="num">{secs(st.lag_p90_s)}</b>
            </span>
            <span>
              {st.sentences} câu{st.revised ? ` · ${st.revised} câu sửa` : ""}
            </span>
            {st.simulated && <span className="chip chip-warn">giả lập</span>}
          </>
        ) : (
          <span className="lf-hint">
            Mặc định chỉ hiện chữ khi đang nghe (loa đọc sẽ lọt vào micro). Nghe xong bấm Đọc bản dịch.
          </span>
        )}
      </div>
      <div className="lf-out">
        <label className="lf-switch" title="Đọc từng câu ngay khi dịch xong. Chỉ bật khi người nói đeo tai nghe.">
          <input
            type="checkbox"
            checked={lf.live_read}
            onChange={(e) => void act(() => post("/api/longform/options", { live_read: e.target.checked }))}
          />
          <Headphones size={17} aria-hidden />
          Đọc ngay từng câu (tai nghe)
        </label>
        <button className="btn btn-quiet" disabled={!finals} onClick={() => void copy()}>
          <Copy size={17} aria-hidden />
          Sao chép
        </button>
        <a
          className={`btn btn-quiet ${finals ? "" : "is-disabled"}`}
          href="/api/longform/export.txt"
          download
          aria-disabled={!finals}
          onClick={(e) => {
            if (!finals) e.preventDefault();
          }}
        >
          <Download size={17} aria-hidden />
          Tải TXT
        </a>
        {lf.reading.active ? (
          <button className="btn btn-stop" onClick={() => void act(() => post("/api/longform/stop_audio"))}>
            <VolumeX size={18} aria-hidden />
            Dừng đọc
          </button>
        ) : (
          <button
            className={`btn ${done ? "btn-primary" : "btn-quiet"}`}
            disabled={!finals}
            onClick={() => void act(() => post("/api/longform/read", {}))}
          >
            <Volume2 size={18} aria-hidden />
            Đọc bản dịch
          </button>
        )}
      </div>
    </div>
  );
}
