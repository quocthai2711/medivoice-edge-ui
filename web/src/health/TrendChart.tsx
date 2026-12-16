import { useMemo, useState } from "react";

interface R {
  ts: number;
  values: { systolic?: number; diastolic?: number; pulse?: number | null };
}
interface Band {
  median: number;
  low: number;
  high: number;
}

// Series colours validated with the dataviz palette checker (light surface): cobalt + teal.
const SYS = "#1F5BD8";
const DIA = "#00897B";

/** Systolic and diastolic over the readings, one y-axis (mmHg), personal systolic band shaded. */
export function TrendChart({ readings, baseline }: { readings: R[]; baseline: { systolic?: Band; diastolic?: Band } | null }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 640;
  const H = 220;
  const m = { l: 40, r: 44, t: 14, b: 28 };
  const pts = readings.filter((r) => r.values.systolic && r.values.diastolic);

  const { x, y, ticks, lo, hi } = useMemo(() => {
    const vals = pts.flatMap((r) => [r.values.systolic!, r.values.diastolic!]);
    if (baseline?.systolic) vals.push(baseline.systolic.low, baseline.systolic.high);
    const lo = Math.floor((Math.min(...vals, 60) - 5) / 20) * 20;
    const hi = Math.ceil((Math.max(...vals, 140) + 5) / 20) * 20;
    const x = (i: number) => m.l + (pts.length < 2 ? 0 : (i / (pts.length - 1)) * (W - m.l - m.r));
    const y = (v: number) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const ticks: number[] = [];
    for (let v = lo; v <= hi; v += 20) ticks.push(v);
    return { x, y, ticks, lo, hi };
  }, [pts, baseline]); // eslint-disable-line react-hooks/exhaustive-deps

  if (pts.length < 2) return null;
  const line = (k: "systolic" | "diastolic") => pts.map((r, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(r.values[k]!).toFixed(1)}`).join(" ");
  const last = pts[pts.length - 1];
  const fmt = (ts: number) => new Date(ts * 1000).toLocaleDateString("vi-VN", { day: "numeric", month: "numeric" });
  const band = baseline?.systolic;
  const h = hover !== null ? pts[hover] : null;

  return (
    <div className="trend">
      <div className="trend-legend" aria-hidden>
        <span>
          <i style={{ background: SYS }} /> Tâm thu
        </span>
        <span>
          <i style={{ background: DIA }} /> Tâm trương
        </span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Huyết áp ${pts.length} lần đo, gần nhất ${last.values.systolic}/${last.values.diastolic} mmHg`}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const rect = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const px = ((e.clientX - rect.left) / rect.width) * W;
          const i = Math.round(((px - m.l) / (W - m.l - m.r)) * (pts.length - 1));
          setHover(Math.max(0, Math.min(pts.length - 1, i)));
        }}
      >
        {ticks.map((v) => (
          <g key={v}>
            <line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} className="grid" />
            <text x={m.l - 8} y={y(v) + 4} className="axis" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {band && (
          <rect
            x={m.l}
            width={W - m.l - m.r}
            y={y(Math.min(hi, band.high))}
            height={Math.max(0, y(Math.max(lo, band.low)) - y(Math.min(hi, band.high)))}
            className="band"
          />
        )}
        <path d={line("systolic")} fill="none" stroke={SYS} strokeWidth={2} strokeLinejoin="round" />
        <path d={line("diastolic")} fill="none" stroke={DIA} strokeWidth={2} strokeLinejoin="round" />
        {pts.map((r, i) => (
          <g key={i}>
            <circle cx={x(i)} cy={y(r.values.systolic!)} r={hover === i ? 5 : 3.5} fill={SYS} stroke="#fff" strokeWidth={2} />
            <circle cx={x(i)} cy={y(r.values.diastolic!)} r={hover === i ? 5 : 3.5} fill={DIA} stroke="#fff" strokeWidth={2} />
          </g>
        ))}
        <text x={W - m.r + 8} y={y(last.values.systolic!) + 4} className="end-label">
          {last.values.systolic}
        </text>
        <text x={W - m.r + 8} y={y(last.values.diastolic!) + 4} className="end-label">
          {last.values.diastolic}
        </text>
        <text x={m.l} y={H - 8} className="axis">
          {fmt(pts[0].ts)}
        </text>
        <text x={W - m.r} y={H - 8} className="axis" textAnchor="end">
          {fmt(last.ts)}
        </text>
        {h && hover !== null && (
          <g pointerEvents="none">
            <line x1={x(hover)} x2={x(hover)} y1={m.t} y2={H - m.b} className="crosshair" />
          </g>
        )}
      </svg>
      {h && hover !== null && (
        <div className="trend-tip" style={{ left: `${(x(hover) / W) * 100}%` }}>
          <strong className="num">
            {h.values.systolic}/{h.values.diastolic}
          </strong>{" "}
          mmHg
          <small>
            {new Date(h.ts * 1000).toLocaleString("vi-VN", { day: "numeric", month: "numeric", hour: "2-digit", minute: "2-digit" })}
          </small>
        </div>
      )}
    </div>
  );
}
