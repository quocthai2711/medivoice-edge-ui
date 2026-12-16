import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Bluetooth,
  Camera,
  CheckCircle2,
  HeartPulse,
  ImageUp,
  Keyboard,
  Info,
  RefreshCw,
  ScanFace,
} from "lucide-react";
import { get, post, postBytes, type Snapshot } from "../api";
import { act, toast } from "../ui";
import { frameSize, grabFrame, useCamera } from "../health/camera";
import { estimateHeartRate, pulseTrace, type RgbSample } from "../health/rppg";
import { TrendChart } from "../health/TrendChart";

interface Category {
  code: string;
  label_vi: string;
  label_en?: string;
  severity: number;
  advice_vi: string;
  guideline?: string;
  disclaimer_vi?: string;
}
interface Reading {
  id?: string;
  kind: string;
  values: { systolic?: number; diastolic?: number; pulse?: number | null; bpm?: number; quality?: number };
  source: string;
  ts: number;
  category?: Category;
}
interface Trend {
  baseline: null | { n?: number; systolic?: { median: number; low: number; high: number }; diastolic?: { median: number; low: number; high: number } };
  latest: Reading | null;
  alerts: { why_vi: string }[];
  status_vi?: string;
}
interface Status {
  reader_ready: boolean;
  classifier: string;
  store: string;
  ble_available: boolean;
  ble_connected: string | null;
  fake: boolean;
}
interface ReadResult {
  ok: boolean;
  systolic: number | null;
  diastolic: number | null;
  pulse: number | null;
  confidence: "high" | "medium" | "low";
  needs_retake: boolean;
  reason_vi: string;
  boxes: { field: string; x: number; y: number; w: number; h: number }[];
  ms: number;
  category?: Category;
}

type Method = "photo" | "pulse" | "manual" | "ble";

const SOURCE_VI: Record<string, string> = {
  camera: "Ảnh máy đo",
  upload: "Ảnh tải lên",
  manual: "Nhập tay",
  camera_rppg: "Camera (mạch)",
  rppg: "Camera (mạch)",
  ble: "Bluetooth",
  "giả lập": "Mẫu giả lập",
};

export function sevClass(sev: number | undefined): string {
  if (sev === undefined) return "";
  return sev <= 0 ? "sev-0" : sev === 1 ? "sev-1" : sev === 2 ? "sev-2" : "sev-3";
}

function when(ts: number): string {
  const d = new Date(ts * 1000);
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  const hm = d.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
  if (sameDay) return `Hôm nay, ${hm}`;
  return `${d.toLocaleDateString("vi-VN", { day: "numeric", month: "numeric" })}, ${hm}`;
}

export function HealthScreen({ snap }: { snap: Snapshot }) {
  const [method, setMethod] = useState<Method>("photo");
  const [status, setStatus] = useState<Status | null>(null);
  const [bp, setBp] = useState<Reading[]>([]);
  const [pulses, setPulses] = useState<Reading[]>([]);
  const [trend, setTrend] = useState<Trend | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [st, b, p, t] = await Promise.all([
        get<Status>("/api/health/status"),
        get<{ items: Reading[] }>("/api/health/readings?kind=bp&limit=60"),
        get<{ items: Reading[] }>("/api/health/readings?kind=hr&limit=20"),
        get<Trend>("/api/health/trend?kind=bp"),
      ]);
      setStatus(st);
      setBp(b.items);
      setPulses(p.items);
      setTrend(t);
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useEffect(() => {
    void refresh();
    const on = () => void refresh();
    window.addEventListener("mv-ble", on);
    return () => window.removeEventListener("mv-ble", on);
  }, [refresh]);

  const latest = bp[0];
  const baseline = trend?.baseline;

  return (
    <div className="page health">
      <div className="page-head">
        <div>
          <h1 className="page-title">Sức khỏe · Trạm Xa</h1>
          <p className="page-lede">
            Đo huyết áp và nhịp mạch tại nhà hoặc ở trạm y tế xa, lưu lại và so với mức thường ngày của chính người đó.
          </p>
        </div>
        <span className="chip chip-warn not-device">
          <Info size={15} aria-hidden /> Không phải thiết bị y tế · số liệu để tham khảo
        </span>
      </div>

      <div className="health-grid">
        <section className="panel measure" aria-label="Đo mới">
          <div className="segmented segmented-sm method-tabs" role="tablist" aria-label="Cách đo">
            {(
              [
                ["photo", Camera, "Chụp máy đo"],
                ["pulse", ScanFace, "Mạch camera"],
                ["manual", Keyboard, "Nhập tay"],
                ["ble", Bluetooth, "Bluetooth"],
              ] as const
            ).map(([id, Icon, label]) => (
              <button key={id} role="tab" aria-pressed={method === id} onClick={() => setMethod(id)}>
                <Icon size={16} aria-hidden />
                {label}
              </button>
            ))}
          </div>
          {method === "photo" && <PhotoReader status={status} onSaved={refresh} />}
          {method === "pulse" && <PulseCam onSaved={refresh} />}
          {method === "manual" && (
            <div className="measure-body">
              <p className="measure-hint">Nhập số đọc trên màn hình máy đo huyết áp.</p>
              <BpForm initial={null} source="manual" onSaved={refresh} />
            </div>
          )}
          {method === "ble" && <BlePanel status={status} onChanged={refresh} />}
        </section>

        <section className="health-side" aria-label="Kết quả và xu hướng">
          <div className="panel latest">
            {latest ? (
              <>
                <div className="latest-top">
                  <span className="field-label">Huyết áp gần nhất</span>
                  <span className="latest-when">
                    {when(latest.ts)} · {SOURCE_VI[latest.source] ?? latest.source}
                  </span>
                </div>
                <div className="latest-value">
                  <span className="bp-big num">
                    {latest.values.systolic}/{latest.values.diastolic}
                  </span>
                  <span className="unit">mmHg</span>
                  {latest.values.pulse ? (
                    <span className="pulse-small num">
                      <HeartPulse size={18} aria-hidden /> {latest.values.pulse} <span className="unit">lần/phút</span>
                    </span>
                  ) : null}
                </div>
                {latest.category && (
                  <div className={`category ${sevClass(latest.category.severity)}`}>
                    {latest.category.severity >= 2 ? <AlertTriangle size={18} aria-hidden /> : <CheckCircle2 size={18} aria-hidden />}
                    <div>
                      <strong>{latest.category.label_vi}</strong>
                      <p>{latest.category.advice_vi}</p>
                      {latest.category.guideline && (
                        <small>Phân loại theo {latest.category.guideline.split(" (")[0].split(";")[0]}</small>
                      )}
                    </div>
                  </div>
                )}
                {trend && trend.alerts.length > 0 && (
                  <ul className="alerts">
                    {trend.alerts.map((a, i) => (
                      <li key={i}>
                        <AlertTriangle size={16} aria-hidden />
                        {a.why_vi}
                      </li>
                    ))}
                  </ul>
                )}
                {baseline?.systolic && baseline?.diastolic ? (
                  <p className="baseline-line">
                    Mức thường ngày của người này: khoảng{" "}
                    <strong className="num">
                      {Math.round(baseline.systolic.median)}/{Math.round(baseline.diastolic.median)}
                    </strong>{" "}
                    mmHg, tính từ {baseline.n ?? "các"} lần đo trước.
                  </p>
                ) : (
                  <p className="baseline-line">
                    {trend?.status_vi || "Cần ít nhất 3 lần đo để biết mức thường ngày của người này."}
                  </p>
                )}
              </>
            ) : (
              <div className="empty">
                <strong>Chưa có lần đo nào</strong>
                Chụp màn hình máy đo huyết áp hoặc nhập tay để bắt đầu theo dõi.
              </div>
            )}
          </div>

          {bp.length >= 2 && (
            <div className="panel chart-panel">
              <div className="chart-head">
                <h2>Huyết áp các lần đo</h2>
                <span className="chart-note">Dải nhạt: mức thường ngày (tâm thu)</span>
              </div>
              <TrendChart readings={[...bp].reverse().slice(-30)} baseline={baseline ?? null} />
            </div>
          )}

          <div className="panel history">
            <div className="chart-head">
              <h2>Lịch sử</h2>
              <button className="btn btn-ghost btn-sm" onClick={() => void refresh()}>
                <RefreshCw size={15} aria-hidden /> Làm mới
              </button>
            </div>
            {bp.length + pulses.length === 0 ? (
              <p className="muted">Các lần đo đã lưu sẽ hiện ở đây.</p>
            ) : (
              <table className="htable">
                <thead>
                  <tr>
                    <th>Thời gian</th>
                    <th>Chỉ số</th>
                    <th>Đánh giá</th>
                    <th>Nguồn</th>
                  </tr>
                </thead>
                <tbody>
                  {[...bp, ...pulses]
                    .sort((a, b) => b.ts - a.ts)
                    .slice(0, 40)
                    .map((r, i) => (
                      <tr key={r.id ?? `${r.ts}-${i}`}>
                        <td>{when(r.ts)}</td>
                        <td className="num">
                          {r.kind === "bp" ? (
                            <>
                              <strong>
                                {r.values.systolic}/{r.values.diastolic}
                              </strong>{" "}
                              mmHg{r.values.pulse ? ` · mạch ${r.values.pulse}` : ""}
                            </>
                          ) : (
                            <>
                              Mạch <strong>{r.values.bpm}</strong> lần/phút
                            </>
                          )}
                        </td>
                        <td>
                          {r.category ? (
                            <span className={`chip cat-chip ${sevClass(r.category.severity)}`}>{r.category.label_vi}</span>
                          ) : r.kind === "hr" ? (
                            <span className="chip">Ước tính camera</span>
                          ) : null}
                        </td>
                        <td className="muted">{SOURCE_VI[r.source] ?? r.source}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            )}
          </div>
          {snap.fake && <p className="muted small">Chế độ giả lập: lịch sử 14 ngày là dữ liệu mẫu.</p>}
        </section>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
function CameraPreview({ cam, mirror }: { cam: ReturnType<typeof useCamera>; mirror?: boolean }) {
  const className = mirror ? "camera-feed mirror" : "camera-feed";
  return (
    <>
      <video className={className} ref={cam.videoRef} hidden={cam.board} muted playsInline aria-label="Hình camera" />
      <img className={className} ref={cam.imageRef} hidden={!cam.board} alt="Hình camera RB3" />
    </>
  );
}

function PhotoReader({ status, onSaved }: { status: Status | null; onSaved: () => void }) {
  const [phase, setPhase] = useState<"camera" | "reading" | "review">("camera");
  const [image, setImage] = useState<string | null>(null);
  const [result, setResult] = useState<ReadResult | null>(null);
  const [source, setSource] = useState<"camera" | "upload">("camera");
  const cam = useCamera(phase === "camera", "environment");
  const upload = useRef<HTMLInputElement>(null);

  const read = async (blob: Blob, src: "camera" | "upload") => {
    setSource(src);
    setImage((old) => {
      if (old) URL.revokeObjectURL(old);
      return URL.createObjectURL(blob);
    });
    setPhase("reading");
    const res = await act(() => postBytes<ReadResult>("/api/health/bp/read", blob));
    setResult(res ?? null);
    setPhase("review");
  };

  const capture = async () => {
    const v = cam.frame();
    if (!v) return;
    const blob = await grabFrame(v);
    if (blob) await read(blob, "camera");
  };

  const retake = () => {
    setResult(null);
    setPhase("camera");
  };

  return (
    <div className="measure-body">
      {!status?.reader_ready && (
        <p className="measure-note">
          <Info size={15} aria-hidden /> Bộ đọc số từ ảnh {status?.fake ? "không chạy ở chế độ giả lập" : "chưa cài trên máy này"}. Ảnh
          vẫn được giữ để bạn nhìn và nhập số.
        </p>
      )}
      {phase === "camera" && (
        <>
          <div className="viewport">
            <CameraPreview cam={cam} />
            {cam.state === "on" && <div className="frame-guide" aria-hidden><span>Đặt màn hình máy đo vào khung</span></div>}
            {cam.state === "starting" && <div className="viewport-msg">Đang mở camera…</div>}
            {cam.state === "error" && <div className="viewport-msg viewport-err">{cam.error}</div>}
          </div>
          <div className="measure-actions">
            <button className="btn btn-quiet" onClick={() => upload.current?.click()}>
              <ImageUp size={17} aria-hidden /> Tải ảnh lên
            </button>
            <button className="btn btn-primary btn-lg" onClick={capture} disabled={cam.state !== "on"}>
              <Camera size={19} aria-hidden /> Chụp và đọc số
            </button>
          </div>
          <p className="measure-hint">Đưa màn hình máy đo chiếm khoảng nửa khung, chụp thẳng, đủ sáng, không lóa. Ảnh chỉ xử lý trên máy này.</p>
        </>
      )}
      {phase !== "camera" && (
        <div className="review">
          <div className="shot">
            {image && <img src={image} alt="Ảnh máy đo vừa chụp" onLoad={(e) => e.currentTarget.setAttribute("data-ready", "1")} />}
            {result?.boxes?.length && image ? <Boxes boxes={result.boxes} /> : null}
            {phase === "reading" && <div className="viewport-msg">Đang đọc số trên ảnh…</div>}
          </div>
          {phase === "review" && (
            <div className="review-form">
              {result && (
                <ReadNote result={result} />
              )}
              <BpForm
                key={`${result?.systolic}-${result?.diastolic}-${result?.pulse}`}
                initial={result}
                source={source}
                onSaved={() => {
                  onSaved();
                  retake();
                }}
                extra={
                  <button className="btn btn-ghost" onClick={retake}>
                    <Camera size={16} aria-hidden /> Chụp lại
                  </button>
                }
              />
            </div>
          )}
        </div>
      )}
      <input
        ref={upload}
        type="file"
        accept="image/*"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) void read(f, "upload");
        }}
      />
    </div>
  );
}

function ReadNote({ result }: { result: ReadResult }) {
  if (result.ok && !result.needs_retake) {
    const conf = { high: "chắc chắn", medium: "khá chắc", low: "chưa chắc" }[result.confidence];
    return (
      <p className={`read-note ${result.confidence === "low" ? "warn" : "ok"}`}>
        <CheckCircle2 size={16} aria-hidden /> Đã đọc số ({conf}, {Math.round(result.ms)} ms). Kiểm tra lại với màn hình máy đo rồi
        bấm Lưu.
      </p>
    );
  }
  return (
    <p className="read-note warn">
      <AlertTriangle size={16} aria-hidden /> {result.reason_vi || "Chưa đọc được số."} {result.needs_retake ? "Nên chụp lại." : ""}
    </p>
  );
}

function Boxes({ boxes }: { boxes: ReadResult["boxes"] }) {
  // Boxes come in image pixels; the overlay uses the image's natural size as its viewBox.
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const ref = useRef<SVGSVGElement>(null);
  useEffect(() => {
    const img = ref.current?.parentElement?.querySelector("img");
    if (!img) return;
    const set = () => img.naturalWidth && setSize({ w: img.naturalWidth, h: img.naturalHeight });
    set();
    img.addEventListener("load", set);
    return () => img.removeEventListener("load", set);
  }, []);
  const label: Record<string, string> = { systolic: "Tâm thu", diastolic: "Tâm trương", pulse: "Mạch" };
  return (
    <svg ref={ref} className="boxes" viewBox={size ? `0 0 ${size.w} ${size.h}` : "0 0 1 1"} preserveAspectRatio="xMidYMid meet" aria-hidden>
      {size &&
        boxes.map((b, i) => (
          <g key={i}>
            <rect x={b.x} y={b.y} width={b.w} height={b.h} rx={6} />
            <text x={b.x} y={Math.max(14, b.y - 6)}>{label[b.field] ?? b.field}</text>
          </g>
        ))}
    </svg>
  );
}

function BpForm({
  initial,
  source,
  onSaved,
  extra,
}: {
  initial: { systolic: number | null; diastolic: number | null; pulse: number | null } | null;
  source: string;
  onSaved: () => void;
  extra?: React.ReactNode;
}) {
  const [sys, setSys] = useState(initial?.systolic ? String(initial.systolic) : "");
  const [dia, setDia] = useState(initial?.diastolic ? String(initial.diastolic) : "");
  const [pulse, setPulse] = useState(initial?.pulse ? String(initial.pulse) : "");
  const [cat, setCat] = useState<Category | null>(null);
  const [saving, setSaving] = useState(false);

  const s = Number(sys);
  const d = Number(dia);
  const valid = Number.isFinite(s) && Number.isFinite(d) && s >= 50 && s <= 260 && d >= 30 && d <= 160 && d < s;
  const problem =
    sys && dia && !valid ? "Số chưa hợp lý: tâm thu 50–260, tâm trương 30–160, và tâm trương nhỏ hơn tâm thu." : "";

  useEffect(() => {
    if (!valid) {
      setCat(null);
      return;
    }
    const id = window.setTimeout(async () => {
      try {
        setCat(await post<Category>("/api/health/classify", { systolic: s, diastolic: d, pulse: pulse ? Number(pulse) : null }));
      } catch {
        setCat(null);
      }
    }, 200);
    return () => window.clearTimeout(id);
  }, [s, d, pulse, valid]);

  const save = async () => {
    setSaving(true);
    const res = await act(() =>
      post("/api/health/readings", {
        kind: "bp",
        source,
        values: { systolic: s, diastolic: d, pulse: pulse ? Number(pulse) : null },
      }),
    );
    setSaving(false);
    if (res) {
      toast(`Đã lưu ${s}/${d} mmHg.`);
      onSaved();
      setSys("");
      setDia("");
      setPulse("");
    }
  };

  return (
    <div className="bp-form">
      <div className="bp-fields">
        <label>
          <span className="field-label">Tâm thu (SYS)</span>
          <input className="bp-input num" inputMode="numeric" value={sys} onChange={(e) => setSys(e.target.value.replace(/\D/g, "").slice(0, 3))} aria-describedby="bp-unit" />
        </label>
        <span className="bp-slash" aria-hidden>
          /
        </span>
        <label>
          <span className="field-label">Tâm trương (DIA)</span>
          <input className="bp-input num" inputMode="numeric" value={dia} onChange={(e) => setDia(e.target.value.replace(/\D/g, "").slice(0, 3))} aria-describedby="bp-unit" />
        </label>
        <label className="bp-pulse">
          <span className="field-label">Mạch</span>
          <input className="bp-input num" inputMode="numeric" value={pulse} onChange={(e) => setPulse(e.target.value.replace(/\D/g, "").slice(0, 3))} />
        </label>
      </div>
      <p id="bp-unit" className="muted small">
        mmHg · mạch tính bằng lần/phút, không bắt buộc
      </p>
      {problem && <p className="form-err">{problem}</p>}
      {cat && (
        <div className={`category ${sevClass(cat.severity)}`}>
          {cat.severity >= 2 ? <AlertTriangle size={18} aria-hidden /> : <CheckCircle2 size={18} aria-hidden />}
          <div>
            <strong>{cat.label_vi}</strong>
            <p>{cat.advice_vi}</p>
          </div>
        </div>
      )}
      <div className="measure-actions">
        {extra}
        <button className="btn btn-primary btn-lg" onClick={save} disabled={!valid || saving}>
          Lưu chỉ số
        </button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
const PULSE_SECONDS = 20;

function PulseCam({ onSaved }: { onSaved: () => void }) {
  const on = true;
  const cam = useCamera(on, "user");
  const [phase, setPhase] = useState<"ready" | "measuring" | "done">("ready");
  const [progress, setProgress] = useState(0);
  const [trace, setTrace] = useState<number[]>([]);
  const [est, setEst] = useState<{ bpm: number; quality: number } | null>(null);
  const samples = useRef<RgbSample[]>([]);
  const raf = useRef(0);

  useEffect(() => () => cancelAnimationFrame(raf.current), []);

  useEffect(() => {
    if (phase === "measuring" && cam.state !== "on") {
      cancelAnimationFrame(raf.current);
      setPhase("ready");
      setProgress(0);
      setTrace([]);
    }
  }, [cam.state, phase]);

  const start = () => {
    const v = cam.frame();
    if (!v) return;
    samples.current = [];
    setEst(null);
    setTrace([]);
    setPhase("measuring");
    const c = document.createElement("canvas");
    c.width = 48;
    c.height = 48;
    const ctx = c.getContext("2d", { willReadFrequently: true })!;
    const t0 = performance.now();
    let lastTrace = 0;
    let shown = -1;
    const tick = () => {
      const now = performance.now();
      const { width: w, height: h } = frameSize(v);
      if (w && h) {
        // Forehead and cheeks: the middle of the oval guide.
        ctx.drawImage(v, w * 0.38, h * 0.22, w * 0.24, h * 0.36, 0, 0, 48, 48);
        const d = ctx.getImageData(0, 0, 48, 48).data;
        let r = 0;
        let g = 0;
        let b = 0;
        for (let i = 0; i < d.length; i += 4) {
          r += d[i];
          g += d[i + 1];
          b += d[i + 2];
        }
        const n = d.length / 4;
        samples.current.push({ t: now, r: r / n, g: g / n, b: b / n });
      }
      const elapsed = (now - t0) / 1000;
      // Whole-percent steps: the bar and the countdown re-render 5 times a second, not on
      // every camera frame.
      const step = Math.min(1, Math.floor((elapsed / PULSE_SECONDS) * 100) / 100);
      if (step !== shown) {
        shown = step;
        setProgress(step);
      }
      if (now - lastTrace > 500 && samples.current.length > 60) {
        lastTrace = now;
        const tr = pulseTrace(samples.current.slice(-30 * 8));
        setTrace(tr.slice(-30 * 6));
      }
      if (elapsed >= PULSE_SECONDS) {
        const e = estimateHeartRate(samples.current);
        setEst(Number.isFinite(e.bpm) ? { bpm: e.bpm, quality: e.quality } : { bpm: NaN, quality: 0 });
        setPhase("done");
        return;
      }
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
  };

  const save = async () => {
    if (!est || !Number.isFinite(est.bpm)) return;
    const res = await act(() =>
      post("/api/health/readings", { kind: "hr", source: "rppg", values: { bpm: est.bpm, quality: Number(est.quality.toFixed(2)) } }),
    );
    if (res) {
      toast(`Đã lưu mạch ${est.bpm} lần/phút.`);
      onSaved();
      setPhase("ready");
      setEst(null);
    }
  };

  const qWord = !est ? "" : est.quality >= 0.6 ? "Tín hiệu tốt" : est.quality >= 0.35 ? "Tín hiệu tạm được" : "Tín hiệu yếu";
  const path = useMemo(() => {
    if (trace.length < 2) return "";
    const min = Math.min(...trace);
    const max = Math.max(...trace);
    const span = max - min || 1;
    return trace
      .map((v, i) => `${i ? "L" : "M"}${((i / (trace.length - 1)) * 100).toFixed(2)},${(36 - ((v - min) / span) * 32).toFixed(2)}`)
      .join(" ");
  }, [trace]);

  return (
    <div className="measure-body">
      <div className="viewport viewport-face">
        <CameraPreview cam={cam} mirror />
        {cam.state === "on" && <div className="face-guide" aria-hidden />}
        {cam.state === "starting" && <div className="viewport-msg">Đang mở camera…</div>}
        {cam.state === "error" && <div className="viewport-msg viewport-err">{cam.error}</div>}
        {phase === "measuring" && (
          <div className="pulse-progress" aria-hidden>
            <span style={{ transform: `scaleX(${progress})` }} />
          </div>
        )}
      </div>
      {phase === "measuring" && (
        <div className="trace">
          <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-label="Sóng mạch ước tính từ camera">
            <path d={path} />
          </svg>
          <span className="muted small num">Giữ yên mặt · còn {Math.ceil(PULSE_SECONDS * (1 - progress))} giây</span>
        </div>
      )}
      {phase === "done" && est && (
        <div className={`pulse-result ${est.quality < 0.35 ? "weak" : ""}`}>
          {Number.isFinite(est.bpm) ? (
            <>
              <span className="bp-big num">{est.bpm}</span>
              <span className="unit">lần/phút</span>
              <span className={`chip ${est.quality >= 0.6 ? "chip-ok" : est.quality >= 0.35 ? "chip-warn" : "chip-bad"}`}>
                {qWord} · {Math.round(est.quality * 100)}%
              </span>
            </>
          ) : (
            <span>Chưa đủ dữ liệu. Giữ yên và đủ sáng rồi đo lại.</span>
          )}
        </div>
      )}
      <div className="measure-actions">
        {phase === "done" && est && Number.isFinite(est.bpm) && est.quality >= 0.35 && (
          <button className="btn btn-quiet" onClick={save}>
            Lưu nhịp mạch
          </button>
        )}
        <button className="btn btn-primary btn-lg" onClick={start} disabled={cam.state !== "on" || phase === "measuring"}>
          <HeartPulse size={19} aria-hidden /> {phase === "done" ? "Đo lại" : `Đo ${PULSE_SECONDS} giây`}
        </button>
      </div>
      <p className="measure-hint">
        Ngồi yên, mặt đủ sáng, đặt mặt vào khung oval. Ước tính từ thay đổi màu da rất nhỏ (rPPG, phương pháp POS), chạy trong trình
        duyệt, không gửi hình đi đâu. Chỉ để tham khảo; tín hiệu yếu thì không lưu.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------
function BlePanel({ status, onChanged }: { status: Status | null; onChanged: () => void }) {
  const [devices, setDevices] = useState<{ address: string; name?: string; kind?: string }[]>([]);
  const [scanning, setScanning] = useState(false);
  if (!status?.ble_available) {
    return (
      <div className="measure-body">
        <div className="empty ble-empty">
          <Bluetooth size={30} aria-hidden />
          <strong>Bluetooth chưa sẵn sàng trên máy này</strong>
          Khi có bộ kết nối Bluetooth, đồng hồ hoặc máy đo huyết áp hỗ trợ chuẩn Bluetooth Sức khỏe sẽ gửi số đo thẳng vào đây.
          Trong lúc chờ, hãy chụp màn hình máy đo hoặc nhập tay.
        </div>
      </div>
    );
  }
  const scan = async () => {
    setScanning(true);
    const res = await act(() => post<{ ok: boolean; devices: { address: string; name?: string }[]; message?: string }>("/api/health/ble/scan"));
    setScanning(false);
    if (res) {
      setDevices(res.devices);
      if (!res.devices.length) toast(res.message || "Không thấy thiết bị nào. Bật chế độ ghép nối trên máy đo rồi quét lại.");
    }
  };
  return (
    <div className="measure-body">
      {status.ble_connected ? (
        <div className="ble-connected">
          <span className="chip chip-ok">
            <Bluetooth size={14} aria-hidden /> Đã kết nối {status.ble_connected}
          </span>
          <p className="measure-hint">Số đo mới từ thiết bị sẽ tự lưu vào lịch sử.</p>
          <button className="btn btn-quiet" onClick={() => act(() => post("/api/health/ble/disconnect")).then(onChanged)}>
            Ngắt kết nối
          </button>
        </div>
      ) : (
        <>
          <button className="btn btn-primary btn-lg" onClick={scan} disabled={scanning}>
            <Bluetooth size={18} aria-hidden /> {scanning ? "Đang tìm thiết bị…" : "Tìm thiết bị"}
          </button>
          <ul className="ble-list">
            {devices.map((d) => (
              <li key={d.address}>
                <span>
                  <strong>{d.name || "Thiết bị không tên"}</strong>
                  <small>{d.address}</small>
                </span>
                <button
                  className="btn btn-quiet btn-sm"
                  onClick={() => act(() => post("/api/health/ble/connect", { address: d.address })).then(onChanged)}
                >
                  Kết nối
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}
