import { useEffect, useRef, useState } from "react";
import { Download, FileAudio, FolderOpen, Play, Square, Trash2 } from "lucide-react";
import { LANG_VI, get, ms, post, postBytes, type BatchRow, type BatchSummary, type Snapshot } from "../api";
import { act, toast } from "../ui";

const AUDIO = /\.(wav|flac|ogg)$/i;
const collator = new Intl.Collator("vi", { numeric: true, sensitivity: "base" });

interface Picked {
  file: File;
  name: string;
}

async function walkEntry(entry: FileSystemEntry, prefix: string, out: Picked[]): Promise<void> {
  if (entry.isFile) {
    const file = await new Promise<File>((res, rej) => (entry as FileSystemFileEntry).file(res, rej));
    if (AUDIO.test(file.name)) out.push({ file, name: prefix + file.name });
    return;
  }
  if (entry.isDirectory) {
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    for (;;) {
      const batch = await new Promise<FileSystemEntry[]>((res, rej) => reader.readEntries(res, rej));
      if (!batch.length) break;
      for (const e of batch) await walkEntry(e, `${prefix}${entry.name}/`, out);
    }
  }
}

export function BatchPanel({ snap }: { snap: Snapshot }) {
  const [files, setFiles] = useState<Picked[]>([]);
  const [lang, setLang] = useState<string>("auto");
  const other = (snap.pair || "vi-en").split("-")[1] || "en";
  const otherName = LANG_VI[other] ?? other;
  useEffect(() => {
    if (lang !== "auto" && lang !== "vi" && lang !== other) setLang("auto");
  }, [other]); // eslint-disable-line react-hooks/exhaustive-deps
  const [play, setPlay] = useState(true);
  const [job, setJob] = useState<(BatchSummary & { rows: BatchRow[] }) | null>(null);
  const [uploading, setUploading] = useState<number | null>(null);
  const [over, setOver] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const dirInput = useRef<HTMLInputElement>(null);

  const running = job?.state === "running" || snap.batch?.state === "running";
  const busyElsewhere = snap.continuous.active || snap.stage === "RECORDING_MIC";

  // Pick up a batch that is still running after the tab was switched.
  useEffect(() => {
    if (!job && snap.batch && snap.batch.total > 0) {
      void get<BatchSummary & { rows: BatchRow[] }>(`/api/batch/${snap.batch.id}`).then(setJob).catch(() => undefined);
    }
  }, [snap.batch?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!job || (job.state !== "running" && snap.batch?.state !== "running")) return;
    const id = window.setInterval(async () => {
      try {
        setJob(await get(`/api/batch/${job.id}`));
      } catch {
        /* keep last table */
      }
    }, 700);
    return () => window.clearInterval(id);
  }, [job?.id, job?.state, snap.batch?.state]); // eslint-disable-line react-hooks/exhaustive-deps

  const addFiles = (list: Picked[]) => {
    const audio = list.filter((p) => AUDIO.test(p.name));
    if (!audio.length) {
      toast("Không thấy file WAV nào trong lựa chọn này.");
      return;
    }
    setFiles((prev) => {
      const seen = new Set(prev.map((p) => p.name));
      const merged = [...prev, ...audio.filter((p) => !seen.has(p.name))];
      return merged.sort((a, b) => collator.compare(a.name, b.name));
    });
  };

  const fromInput = (fl: FileList | null) => {
    if (!fl) return;
    addFiles(Array.from(fl).map((f) => ({ file: f, name: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name })));
  };

  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setOver(false);
    const out: Picked[] = [];
    const items = Array.from(e.dataTransfer.items);
    for (const it of items) {
      const entry = it.webkitGetAsEntry?.();
      if (entry) await walkEntry(entry, "", out);
      else {
        const f = it.getAsFile();
        if (f) out.push({ file: f, name: f.name });
      }
    }
    addFiles(out);
  };

  const run = async () => {
    if (!files.length) return;
    const created = await act(() => post<BatchSummary & { rows: BatchRow[] }>("/api/batch", { lang, play }));
    if (!created) return;
    for (let i = 0; i < files.length; i++) {
      setUploading(i + 1);
      const ok = await act(() =>
        postBytes(`/api/batch/${created.id}/file?name=${encodeURIComponent(files[i].name)}`, files[i].file),
      );
      if (!ok) {
        setUploading(null);
        return;
      }
    }
    setUploading(null);
    const started = await act(() => post<BatchSummary>(`/api/batch/${created.id}/start`));
    if (started) setJob(await get(`/api/batch/${created.id}`));
  };

  const rows = job?.rows ?? [];
  const summary = job;

  return (
    <div className="batch">
      <div className="batch-setup panel">
        <div
          className={`drop ${over ? "is-over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={onDrop}
        >
          <FileAudio size={30} aria-hidden />
          <div>
            <strong>Kéo thả file WAV hoặc cả thư mục vào đây</strong>
            <span>Chạy lần lượt từng câu qua cùng pipeline: nhận dạng → dịch → kiểm tra an toàn → đọc to.</span>
          </div>
          <div className="drop-actions">
            <button className="btn btn-quiet" onClick={() => fileInput.current?.click()} disabled={running}>
              <FileAudio size={17} aria-hidden /> Chọn file
            </button>
            <button className="btn btn-quiet" onClick={() => dirInput.current?.click()} disabled={running}>
              <FolderOpen size={17} aria-hidden /> Chọn thư mục
            </button>
          </div>
          <input
            ref={fileInput}
            type="file"
            accept=".wav,.flac,.ogg,audio/wav"
            multiple
            hidden
            onChange={(e) => {
              fromInput(e.target.files);
              e.target.value = "";
            }}
          />
          <input
            ref={dirInput}
            type="file"
            hidden
            {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
            onChange={(e) => {
              fromInput(e.target.files);
              e.target.value = "";
            }}
          />
        </div>

        <div className="batch-opts">
          <label className="opt">
            <span className="field-label">Ngôn ngữ trong file</span>
            <select className="select" value={lang} onChange={(e) => setLang(e.target.value)} disabled={running}>
              <option value="auto">Tự nhận (Việt hoặc {otherName.replace("Tiếng ", "")})</option>
              <option value="vi">Tiếng Việt → {otherName.replace("Tiếng ", "")}</option>
              <option value={other}>{otherName} → Việt</option>
            </select>
          </label>
          <label className="switch opt-switch">
            <input type="checkbox" checked={play} onChange={(e) => setPlay(e.target.checked)} disabled={running} />
            <span>
              Đọc to từng bản dịch
              <small>Cần bật để đo thời gian đến âm thanh đầu</small>
            </span>
          </label>
          <div className="batch-go">
            {files.length > 0 && !running && (
              <button className="btn btn-ghost btn-sm" onClick={() => setFiles([])}>
                <Trash2 size={15} aria-hidden /> Bỏ chọn
              </button>
            )}
            {running ? (
              <button
                className="btn btn-stop"
                onClick={() => job && act(() => post(`/api/batch/${job.id}/cancel`))}
              >
                <Square size={15} fill="currentColor" aria-hidden /> Dừng loạt
              </button>
            ) : (
              <button
                className="btn btn-primary btn-lg"
                onClick={run}
                disabled={!files.length || uploading !== null || busyElsewhere}
                title={busyElsewhere ? "Dừng hội thoại hoặc thu âm trước" : undefined}
              >
                <Play size={18} aria-hidden />
                {uploading !== null ? `Đang nạp ${uploading}/${files.length}…` : `Chạy ${files.length || ""} file`}
              </button>
            )}
          </div>
        </div>
        {files.length > 0 && !job?.rows.length && (
          <p className="picked">
            Đã chọn {files.length} file: {files.slice(0, 6).map((f) => f.name).join(", ")}
            {files.length > 6 ? ` và ${files.length - 6} file khác` : ""}.
          </p>
        )}
      </div>

      {summary && rows.length > 0 && (
        <section className="batch-result panel" aria-label="Kết quả loạt file">
          <div className="batch-sum">
            <div>
              <span className="field-label">Tiến độ</span>
              <strong className="num">
                {summary.done}/{summary.total}
              </strong>
              <span className="sum-sub">
                {summary.state === "running" ? "đang chạy" : summary.state === "cancelled" ? "đã dừng" : "xong"}
                {summary.errors ? ` · ${summary.errors} lỗi` : ""}
              </span>
            </div>
            <div>
              <span className="field-label">Trung vị tổng</span>
              <strong className="num">{ms(summary.p50_ms)}</strong>
              <span className="sum-sub">p95 {ms(summary.p95_ms)}</span>
            </div>
            <div>
              <span className="field-label">Dưới 2 giây</span>
              <strong className="num">
                {summary.under_2s}/{summary.measured}
              </strong>
              <span className="sum-sub">{snap.fake ? "giả lập" : "đo trên máy này"}</span>
            </div>
            <a className="btn btn-quiet" href={`/api/batch/${summary.id}/csv`} download>
              <Download size={17} aria-hidden /> Xuất CSV
            </a>
          </div>
          <div className="table-wrap">
            <table className="results">
              <thead>
                <tr>
                  <th className="c-n">#</th>
                  <th>File</th>
                  <th>Câu nguồn</th>
                  <th>Bản dịch</th>
                  <th className="c-ms">Nhận dạng</th>
                  <th className="c-ms">Dịch</th>
                  <th className="c-ms">Âm thanh đầu</th>
                  <th className="c-ms">Tổng</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.index} className={`row-${r.status} row-${r.outcome || "none"}`}>
                    <td className="c-n num">{r.index}</td>
                    <td className="c-file">
                      <span>{r.name}</span>
                      {r.direction && <small>{r.direction.replace("_to_", " → ").toUpperCase()}</small>}
                    </td>
                    <td>{r.status === "waiting" ? <span className="muted">chờ</span> : r.status === "running" && !r.source_text ? <span className="muted">đang chạy…</span> : r.source_text}</td>
                    <td>
                      {r.status === "error" ? (
                        <span className="cell-bad">{r.error}</span>
                      ) : r.outcome === "blocked" ? (
                        <span className="cell-bad">ĐÃ CHẶN · KHÔNG PHÁT</span>
                      ) : (
                        <>
                          {r.translated_text}
                          {r.outcome === "advisory" && <span className="cell-warn"> · cần đối chiếu</span>}
                        </>
                      )}
                    </td>
                    <td className="c-ms num">{ms(r.asr_ms)}</td>
                    <td className="c-ms num">{ms(r.mt_ms)}</td>
                    <td className="c-ms num">{ms(r.tts_first_ms)}</td>
                    <td className={`c-ms num ${r.total_ms === null ? "" : r.total_ms < 2000 ? "fast" : "slow"}`}>{ms(r.total_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
