"""Personal-baseline trend engine (port of AstroVitals src/engine/engine.ts).

Layers kept from AstroVitals (see its docs/DECISIONS.md):
  * input cleaning (plausible range per indicator),
  * robust personal baseline: median / 1.4826*MAD over a guarded window,
    with a per-indicator minimum scale,
  * cold start: shrink centre and scale towards a population prior,
  * EWMA on the signed z and two one-sided CUSUMs (restart after a signal),
  * persistence counts real deviations only,
  * guarded baseline excludes only clear outliers (|z| >= 3 or warning level),
  * fusion: a caution-level absolute reading needs corroboration; a warning
    level always escalates,
  * alert suppression: rising edge + refractory period,
  * plain-language explanations (Vietnamese).

Adaptations for a health station (documented in HEALTH_STATION_2026-11.md):
  * the unit of time is a measurement day: several readings on one local
    day are averaged first (ESH home-BP practice), days without a reading
    are simply absent;
  * the baseline window is the last 14 measurement days within 90 calendar
    days (AstroVitals: 14 calendar days of daily check-ins), because people
    visit a station a few times a week, not daily;
  * no spaceflight drift model; absolute limits follow ESH 2023.
The AstroVitals evaluation (simulated crews) does not transfer to this
setting; nothing here has been validated on real patients.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

MAD_TO_SD = 1.4826


@dataclass(frozen=True)
class Indicator:
    id: str
    label_vi: str
    unit: str
    bad_direction: int          # 0 both, +1 high is bad, -1 low is bad
    valid: tuple[float, float]
    caution: tuple[float | None, float | None]   # (low, high)
    warning: tuple[float | None, float | None]
    pop_mean: float
    between_sd: float
    within_sd: float
    min_scale: float
    source: str


INDICATORS = {
    "systolic": Indicator("systolic", "Huyết áp tâm thu", "mmHg", 0, (60, 260), (90, 140), (80, 180),
                          125, 15, 8, 5, "ESH 2023 grade-1 / grade-3 cut-offs; low < 90 screen"),
    "diastolic": Indicator("diastolic", "Huyết áp tâm trương", "mmHg", 0, (30, 160), (60, 90), (50, 110),
                           78, 9, 5, 3, "ESH 2023 grade-1 / grade-3 cut-offs; low < 60 screen"),
    "pulse": Indicator("pulse", "Nhịp tim", "lần/phút", 0, (30, 220), (45, 100), (40, 120),
                       72, 9, 5, 3, "Adult resting range; limits as AstroVitals hr"),
    "spo2": Indicator("spo2", "SpO2", "%", -1, (70, 100), (95, None), (92, None),
                      97.5, 0.8, 0.7, 0.8, "Adult ranges; limits as AstroVitals spo2"),
}

KIND_INDICATORS = {"bp": ["systolic", "diastolic", "pulse"], "hr": ["pulse"], "spo2": ["spo2", "pulse"]}


@dataclass
class Config:
    window_n: int = 14
    window_days: int = 90
    min_baseline: int = 5
    cold_start_k: float = 5
    z_deviant: float = 2.0
    z_strong: float = 3.0
    ewma_lambda: float = 0.3
    ewma_L: float = 3.0
    cusum_k: float = 0.5
    cusum_h: float = 4.0
    persist: int = 2
    refractory_days: int = 3


@dataclass
class _Mem:
    history: list = field(default_factory=list)  # (day, value, flagged)
    ewma: float = 0.0
    up: float = 0.0
    down: float = 0.0
    streak: int = 0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _mad(xs):
    m = _median(xs)
    return _median([abs(x - m) for x in xs])


def _abs_level(v: float, ind: Indicator) -> int:
    def beyond(b):
        lo, hi = b
        return (lo is not None and v < lo) or (hi is not None and v > hi)
    if beyond(ind.warning):
        return 3
    if beyond(ind.caution):
        return 2
    return 0


def _assess(ind: Indicator, mem: _Mem, day: int, value: float, cfg: Config) -> dict:
    st = {"indicator": ind.id, "day": day, "value": value, "rejected": False, "center": None, "scale": None,
          "z": None, "abs_level": 0, "deviant": False, "strong": False, "trend": False, "trend_dir": 0,
          "streak": 0, "baseline_n": 0, "band": None}
    if not (ind.valid[0] <= value <= ind.valid[1]):
        st["rejected"] = True
        return st
    st["abs_level"] = _abs_level(value, ind)
    window = [h for h in mem.history if h[0] >= day - cfg.window_days and h[0] < day and not h[2]]
    window = window[-cfg.window_n:]
    vals = [h[1] for h in window]
    n = len(vals)
    st["baseline_n"] = n
    wc = n / (n + 2)
    ws = n / (n + cfg.cold_start_k)
    pc = _median(vals) if n > 0 else ind.pop_mean
    psc = max(MAD_TO_SD * _mad(vals), ind.min_scale) if n >= 3 else ind.within_sd
    center = wc * pc + (1 - wc) * ind.pop_mean
    within = max(ws * psc + (1 - ws) * ind.within_sd, ind.min_scale)
    scale = math.hypot(within, (1 - wc) * ind.between_sd)
    z = (value - center) / scale
    z_bad = abs(z) if ind.bad_direction == 0 else z * ind.bad_direction
    st.update(center=center, scale=scale, z=z, deviant=z_bad >= cfg.z_deviant, strong=z_bad >= cfg.z_strong,
              band=(center - cfg.z_deviant * scale, center + cfg.z_deviant * scale))

    lam = cfg.ewma_lambda
    mem.ewma = lam * z + (1 - lam) * mem.ewma
    mem.up = max(0.0, mem.up + z - cfg.cusum_k)
    mem.down = max(0.0, mem.down - z - cfg.cusum_k)
    limit = cfg.ewma_L * math.sqrt(lam / (2 - lam))
    watch_up = ind.bad_direction >= 0
    watch_down = ind.bad_direction <= 0
    up = watch_up and (mem.ewma > limit or mem.up > cfg.cusum_h)
    down = watch_down and (mem.ewma < -limit or mem.down > cfg.cusum_h)
    st["trend"] = bool(up or down)
    st["trend_dir"] = 1 if up else (-1 if down else 0)
    st["ewma"] = mem.ewma
    if up and mem.up > cfg.cusum_h:
        mem.up = 0.0
    if down and mem.down > cfg.cusum_h:
        mem.down = 0.0

    flagged = st["strong"] or st["abs_level"] >= 3
    mem.streak = mem.streak + 1 if st["deviant"] else 0
    st["streak"] = mem.streak
    mem.history.append((day, value, flagged))
    if len(mem.history) > cfg.window_n * 6:
        del mem.history[: len(mem.history) - cfg.window_n * 6]
    return st


def _fuse(states: list[dict], cfg: Config):
    reasons = []
    level = 0
    for s in states:
        if s["abs_level"] >= 3:
            reasons.append((s, "absolute_warning"))
            level = 3
    deviant = [s for s in states if s["deviant"]]
    abs_caution = [s for s in states if s["abs_level"] == 2]
    trending = [s for s in states if not s["deviant"] and s["trend"]]
    for s in deviant:
        reasons.append((s, "strong" if s["strong"] else "deviation"))
    for s in abs_caution:
        reasons.append((s, "absolute"))
    for s in trending:
        reasons.append((s, "trend"))
    strong = any(s["strong"] for s in deviant)
    persistent = next((s for s in deviant if s["streak"] >= cfg.persist), None)
    if persistent is not None:
        reasons.append((persistent, "persist"))
    abs_confirmed = any(s["deviant"] or s["trend"] for s in abs_caution)
    signals = len({s["indicator"] for s in deviant + abs_caution + trending})
    corroborated = (len(deviant) >= 2 or strong or persistent is not None or abs_confirmed
                    or (len(deviant) >= 1 and len(trending) >= 1) or len(trending) >= 2)
    if corroborated:
        level = max(level, 2)
    elif signals >= 1:
        level = max(level, 1)
    return level, reasons


LEVEL_VI = {0: "Ổn định so với mức thường ngày", 1: "Có thay đổi nhỏ, tiếp tục theo dõi",
            2: "Cần chú ý: thay đổi rõ so với mức thường ngày", 3: "Cần báo nhân viên y tế"}


def _fmt(v: float, ind: Indicator) -> str:
    return f"{v:.0f}" if ind.id != "spo2" else f"{v:.0f}"


def explain_vi(reasons) -> list[str]:
    """One Vietnamese sentence per indicator, merging its rules."""
    by_ind: dict[str, list] = {}
    for s, rule in reasons:
        by_ind.setdefault(s["indicator"], [s, []])[1].append(rule)
    out = []
    for ind_id, (s, rules) in by_ind.items():
        ind = INDICATORS[ind_id]
        v = f"{ind.label_vi} {_fmt(s['value'], ind)} {ind.unit}"
        parts = []
        if "absolute_warning" in rules or "absolute" in rules:
            lo, hi = ind.warning if "absolute_warning" in rules else ind.caution
            if hi is not None and s["value"] > hi:
                parts.append(f"cao hơn ngưỡng {hi:.0f} {ind.unit}")
            elif lo is not None and s["value"] < lo:
                parts.append(f"thấp hơn ngưỡng {lo:.0f} {ind.unit}")
        if ("deviation" in rules or "strong" in rules) and s["center"] is not None:
            direction = "cao hơn" if s["z"] > 0 else "thấp hơn"
            far = "rõ rệt " if "strong" in rules else ""
            parts.append(f"{far}{direction} mức thường ngày của bạn (thường quanh {s['center']:.0f}, "
                         f"khoảng thường ngày {s['band'][0]:.0f}–{s['band'][1]:.0f})")
        if "trend" in rules:
            parts.append("đang " + ("tăng" if s.get("trend_dir", 0) > 0 else "giảm") + " dần qua nhiều lần đo")
        if "persist" in rules:
            parts.append(f"lệch liên tiếp {s['streak']} ngày đo")
        if parts:
            out.append(v + ": " + "; ".join(parts) + ".")
    return out


def compute_trend(readings: list[dict], kind: str = "bp", cfg: Config | None = None,
                  tz_offset_s: float | None = None) -> dict:
    """readings: [{"ts": float, "values": {...}}] for one person, any order."""
    cfg = cfg or Config()
    if kind not in KIND_INDICATORS:
        raise ValueError(f"unknown kind {kind!r}")
    ids = KIND_INDICATORS[kind]
    if tz_offset_s is None:
        tz_offset_s = -time.timezone if time.localtime().tm_isdst == 0 else -time.altzone

    key_map = {"pulse": ("pulse", "bpm")}

    def get(vals: dict, ind_id: str):
        for k in key_map.get(ind_id, (ind_id,)):
            v = vals.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        return None

    days: dict[int, dict[str, list[float]]] = {}
    day_ts: dict[int, float] = {}
    for r in sorted(readings, key=lambda r: r["ts"]):
        d = int((r["ts"] + tz_offset_s) // 86400)
        for ind_id in ids:
            v = get(r.get("values", {}), ind_id)
            if v is not None:
                days.setdefault(d, {}).setdefault(ind_id, []).append(v)
                day_ts[d] = r["ts"]

    mems = {i: _Mem() for i in ids}
    prev_level = 0
    last_alert_day = None
    alerts = []
    series = []
    last_states: dict[str, dict] = {}
    last_level, last_reasons = 0, []
    for d in sorted(days):
        states = []
        for ind_id, vals in days[d].items():
            st = _assess(INDICATORS[ind_id], mems[ind_id], d, sum(vals) / len(vals), cfg)
            st["n_readings"] = len(vals)
            if not st["rejected"]:
                states.append(st)
                last_states[ind_id] = st
        level, reasons = _fuse(states, cfg)
        rising = level >= 2 and level > prev_level
        out_of_refr = last_alert_day is None or d - last_alert_day > cfg.refractory_days
        if rising and out_of_refr:
            alerts.append({"ts": day_ts[d], "date": time.strftime("%Y-%m-%d", time.gmtime(d * 86400)),
                           "level": level, "title_vi": LEVEL_VI[level], "why_vi": explain_vi(reasons),
                           "indicators": sorted({s['indicator'] for s, _ in reasons})})
            last_alert_day = d
        prev_level = level
        last_level, last_reasons = level, reasons
        series.append({"date": time.strftime("%Y-%m-%d", time.gmtime(d * 86400)), "ts": day_ts[d],
                       **{s["indicator"]: round(s["value"], 1) for s in states}, "level": level})

    indicators = {}
    for ind_id in ids:
        st = last_states.get(ind_id)
        if st is None:
            continue
        indicators[ind_id] = {
            "label_vi": INDICATORS[ind_id].label_vi, "unit": INDICATORS[ind_id].unit,
            "latest": round(st["value"], 1), "baseline": round(st["center"], 1) if st["center"] is not None else None,
            "band": [round(st["band"][0], 1), round(st["band"][1], 1)] if st["band"] else None,
            "z": round(st["z"], 2) if st["z"] is not None else None,
            "baseline_n": st["baseline_n"], "deviant": st["deviant"], "trend": st["trend"],
            "trend_dir": st["trend_dir"], "abs_level": st["abs_level"],
            "baseline_ready": st["baseline_n"] >= cfg.min_baseline,
        }
    n_days = len(days)
    first = next(iter(indicators.values()), None)
    learned = first["baseline_n"] if first else 0
    if n_days == 0:
        status, status_vi = "empty", "Chưa có số đo nào."
    elif learned < cfg.min_baseline:
        status = "cold_start"
        status_vi = (f"Đang học mức thường ngày của bạn ({min(learned, cfg.min_baseline)}/{cfg.min_baseline} ngày đo). "
                     "Trong thời gian này, so sánh dựa một phần vào mức trung bình của người trưởng thành.")
    else:
        status, status_vi = "ok", f"Mức thường ngày được tính từ {learned} ngày đo gần nhất."
    return {
        "kind": kind,
        "n_readings": len(readings),
        "n_days": n_days,
        "status": status,
        "status_vi": status_vi,
        "level": last_level if n_days else 0,
        "level_vi": LEVEL_VI[last_level] if n_days else None,
        "why_vi": explain_vi(last_reasons) if n_days else [],
        "indicators": indicators,
        "alerts": alerts,
        "series": series[-120:],
        "method": "AstroVitals personal baseline (median/MAD, cold-start shrinkage, EWMA+CUSUM, "
                  "fusion, rising-edge + 3-day refractory)",
        "disclaimer_vi": "Theo dõi xu hướng cá nhân để tham khảo, không phải chẩn đoán. "
                         "Khi có cảnh báo hoặc thấy khó chịu, hãy hỏi nhân viên y tế.",
    }
