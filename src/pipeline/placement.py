"""Measured, device-aware placement of models on CPU, NPU and GPU, plus a heat and memory guard.

MediVoice runs several specialised models next to each other: speech recognition per
language, translation per direction, voices, language ID, sign-language recognition. The
board (Qualcomm RB3 Gen 2, QCS6490) has three compute units: Kryo CPU, Adreno 643 GPU and
Hexagon V68 NPU. This module answers, for the running device, where each model should run
and why, from measurements only (configs/placement_profiles.yaml):

* a backend is chosen only if the unit is present on this device AND its quality check on
  this device passed (quality: ok). The fastest such backend wins; otherwise CPU.
* "parity_fail" (ran, but output differed from the app's CPU path), "untested" and
  "unsupported" backends are reported with their reason and never chosen.

The guard reads temperatures (/sys/class/thermal) and free memory (/proc/meminfo) and returns
a level with concrete load-shedding actions, most important model kept first:
  hot      -> fewer threads, voice prefetch off, release idle pairs
  low RAM  -> release models of the idle language pairs, skip the dual-ASR language check
The controller applies what it supports (src/desktop) and /api/system shows the plan, so the
screen tells judges and clinicians exactly what runs where, measured, not claimed.
"""

from __future__ import annotations

import glob
import importlib.util
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROFILES = Path(__file__).resolve().parents[2] / "configs" / "placement_profiles.yaml"
UNITS = ("cpu", "htp", "gpu", "browser")
UNIT_LABELS = {"cpu": "CPU", "htp": "NPU (Hexagon)", "gpu": "GPU (Adreno)", "browser": "Trình duyệt"}
QUALITY_LABELS = {
    "ok": "đạt",
    "parity_fail": "chạy được nhưng lệch so với CPU",
    "untested": "chưa đo",
    "unsupported": "không hỗ trợ",
}

# Guard thresholds (°C, MB). QCS6490 throttles near 95 °C; act earlier so speech stays fluent.
WARM_C = 75.0
HOT_C = 85.0
TIGHT_MB = 900
LOW_MB = 500


# ----------------------------------------------------------------------------------- device
@dataclass(frozen=True)
class Device:
    key: str                       # profile key, e.g. "rb3_qcs6490", or "unknown"
    label: str
    machine: str
    compatible: tuple[str, ...] = ()
    units: dict[str, bool] = field(default_factory=dict)        # hardware present
    runtimes: dict[str, bool] = field(default_factory=dict)     # usable from this Python process

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["compatible"] = list(self.compatible)
        return d


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _compatible(root: Path) -> tuple[str, ...]:
    for rel in ("proc/device-tree/compatible", "sys/firmware/devicetree/base/compatible"):
        try:
            raw = (root / rel).read_bytes()
        except OSError:
            continue
        return tuple(x for x in raw.decode("ascii", "replace").split("\0") if x)
    return ()


def detect_device(profiles: dict[str, Any] | None = None, root: Path = Path("/")) -> Device:
    """Which profiled device this is, and which compute units it has. Side-effect free."""
    profiles = profiles if profiles is not None else load_profiles()
    machine = platform.machine().lower()
    compatible = _compatible(root)
    key, label = "unknown", f"Thiết bị chưa có số đo ({platform.system()} {machine})"
    for dev_key, dev in (profiles.get("devices") or {}).items():
        match = dev.get("match") or {}
        if compatible and set(match.get("device_tree_compatible") or ()) & set(compatible):
            key, label = dev_key, dev.get("label", dev_key)
            break
        if not compatible and machine in (match.get("machine") or ()):
            key, label = dev_key, dev.get("label", dev_key)
    units = {
        "cpu": True,
        "htp": any((root / p).exists() for p in ("dev/fastrpc-cdsp", "dev/adsprpc-smd")),
        "gpu": (root / "dev/kgsl-3d0").exists() or bool(glob.glob(str(root / "etc/OpenCL/vendors/*.icd"))),
        "browser": True,   # the sign screen runs in whatever browser shows the page
    }
    runtimes = {
        "cpu": True,
        "htp": units["htp"] and importlib.util.find_spec("onnxruntime_qnn") is not None,
        "gpu": False,      # no GPU runtime wired into the app yet (QNN plugin lists no GPU on RB3)
        "browser": True,
    }
    return Device(key, label, machine, compatible, units, runtimes)


# ---------------------------------------------------------------------------------- profiles
def load_profiles(path: Path = PROFILES) -> dict[str, Any]:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError:
        return {}
    return data if isinstance(data, dict) else {}


@dataclass(frozen=True)
class Choice:
    task: str
    label: str
    unit: str
    unit_label: str
    p50_ms: float | None
    reason: str
    alternatives: list[dict[str, Any]]


def plan(profiles: dict[str, Any], device: Device, experiments: bool = False) -> list[Choice]:
    """One choice per task profiled for this device: fastest unit that is present and passed.
    Tasks marked in_app: false (measurements of paths the app does not use) are returned only
    with experiments=True; units marked in_app: false are listed but never chosen."""
    out: list[Choice] = []
    for task, spec in (profiles.get("tasks") or {}).items():
        if (spec or {}).get("in_app", True) is False and not experiments:
            continue
        if (spec or {}).get("in_app", True) is not False and experiments:
            continue
        per_unit = (spec or {}).get(device.key)
        if not isinstance(per_unit, dict):
            continue
        rows = []
        for unit, m in per_unit.items():
            if unit not in UNITS or not isinstance(m, dict):
                continue
            quality = str(m.get("quality", "untested"))
            rows.append({
                "unit": unit, "unit_label": UNIT_LABELS[unit],
                "p50_ms": m.get("p50_ms"), "p95_ms": m.get("p95_ms"), "quality": quality,
                "quality_label": QUALITY_LABELS.get(quality, quality),
                "present": bool(device.units.get(unit)), "usable": bool(device.runtimes.get(unit)),
                "in_app": m.get("in_app", True) is not False,
                "note": m.get("parity") or m.get("note") or m.get("what") or "",
            })
        ok = [r for r in rows if r["quality"] == "ok" and r["usable"] and (r["in_app"] or experiments)]
        timed = [r for r in ok if isinstance(r["p50_ms"], (int, float))]
        best = min(timed, key=lambda r: r["p50_ms"]) if timed else (ok[0] if ok else None)
        if best is None:
            best = {"unit": "cpu", "unit_label": UNIT_LABELS["cpu"], "p50_ms": None}
            reason = "Chưa có đơn vị nào đạt kiểm tra trên máy này: chạy CPU."
        else:
            beaten = [r for r in rows if r is not best and r["quality"] == "ok" and r["in_app"]
                      and isinstance(r["p50_ms"], (int, float))]
            bench = [r for r in rows if r is not best and not r["in_app"]]
            held = [r for r in rows if r["quality"] != "ok"]
            parts = [f"Nhanh nhất trong các đơn vị đạt kiểm tra ({_ms(best['p50_ms'])})." if timed
                     else "Đường chạy duy nhất đạt kiểm tra trong ứng dụng."]
            for r in beaten:
                parts.append(f"{r['unit_label']} chậm hơn ({_ms(r['p50_ms'])}).")
            for r in bench:
                t = _ms(r["p50_ms"]) if r["p50_ms"] is not None else (f"p95 {_ms(r['p95_ms'])}" if r["p95_ms"] else "chưa đo")
                parts.append(f"{r['unit_label']} chỉ là phép đo riêng ({t}), ứng dụng không dùng.")
            for r in held:
                parts.append(f"{r['unit_label']}: {r['quality_label']}" + (f" ({r['note']})." if r["note"] else "."))
            reason = " ".join(parts)
        out.append(Choice(task, spec.get("label", task), best["unit"], UNIT_LABELS[best["unit"]],
                          best.get("p50_ms"), reason, [r for r in rows if r["unit"] != best["unit"]]))
    return out


def _ms(v: Any) -> str:
    return f"{v:g} ms" if isinstance(v, (int, float)) else "chưa đo"


# ------------------------------------------------------------------------------------- guard
def _zone_kind(kind: str) -> str | None:
    k = kind.lower()
    if k.startswith(("cpu", "cpuss")):
        return "cpu"
    if k.startswith("gpu"):
        return "gpu"
    if k.startswith(("nsp", "cdsp", "q6")):
        return "npu"
    if "skin" in k:
        return "skin"
    return None


def read_temperatures(root: Path = Path("/")) -> dict[str, float]:
    """Hottest zone per unit in °C (cpu, gpu, npu, skin); empty off Linux."""
    temps: dict[str, float] = {}
    for zone in glob.glob(str(root / "sys/class/thermal/thermal_zone*")):
        kind = _zone_kind(_read(Path(zone) / "type"))
        raw = _read(Path(zone) / "temp")
        if kind is None or not raw.lstrip("-").isdigit():
            continue
        c = int(raw) / 1000.0 if abs(int(raw)) > 1000 else float(raw)
        if -40 < c < 150:
            temps[kind] = max(temps.get(kind, -273.0), c)
    return temps


def read_memory(root: Path = Path("/")) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in _read(root / "proc/meminfo").splitlines():
        name, _, rest = line.partition(":")
        if name in ("MemTotal", "MemAvailable") and rest.split():
            out[name] = int(rest.split()[0]) // 1024
    if not out and root == Path("/"):
        try:   # Windows / macOS: no /proc
            import psutil  # noqa: PLC0415

            vm = psutil.virtual_memory()
            out = {"MemTotal": vm.total // (1024 * 1024), "MemAvailable": vm.available // (1024 * 1024)}
        except Exception:  # noqa: BLE001 - optional
            pass
    return out


@dataclass(frozen=True)
class GuardState:
    level: str                     # normal | warm | hot | tight | low_memory
    temps_c: dict[str, float]
    mem_available_mb: int | None
    mem_total_mb: int | None
    actions: list[dict[str, str]]
    checked_at: float


def guard(root: Path = Path("/")) -> GuardState:
    temps = read_temperatures(root)
    mem = read_memory(root)
    avail = mem.get("MemAvailable")
    hottest = max(temps.values()) if temps else None
    actions: list[dict[str, str]] = []
    level = "normal"
    if avail is not None and avail < LOW_MB:
        level = "low_memory"
        actions += [
            {"code": "release_idle_pairs", "text": "Giải phóng mô hình của các cặp ngôn ngữ không dùng."},
            {"code": "single_asr", "text": "Bỏ chạy hai ASR để đoán ngôn ngữ, chỉ dùng nhận diện ngôn ngữ."},
        ]
    elif avail is not None and avail < TIGHT_MB:
        level = "tight"
        actions.append({"code": "release_idle_pairs", "text": "Giải phóng mô hình của các cặp ngôn ngữ không dùng."})
    if hottest is not None and hottest >= HOT_C:
        level = "hot" if level == "normal" else level
        actions += [
            {"code": "fewer_threads", "text": "Giảm số luồng CPU cho dịch và nhận giọng."},
            {"code": "tts_no_prefetch", "text": "Tắt tạo trước giọng đọc."},
        ]
    elif hottest is not None and hottest >= WARM_C and level == "normal":
        level = "warm"
        actions.append({"code": "watch", "text": "Theo dõi nhiệt, chưa cần giảm tải."})
    return GuardState(level, temps, avail, mem.get("MemTotal"), actions, time.time())


APPLIED = {"release_idle_pairs", "tts_no_prefetch"}   # what the running app can change itself
ACTION_LABELS = {
    "release_idle_pairs": "Đã giải phóng mô hình của các cặp ngôn ngữ không dùng.",
    "tts_no_prefetch": "Đã tắt tạo trước giọng đọc.",
    "tts_prefetch_back": "Đã bật lại tạo trước giọng đọc.",
}


class Governor:
    """Applies the guard's actions that the running app supports, once per change, and undoes
    the reversible ones when the device recovers. Others stay recommendations (shown, not
    applied): thread counts are fixed when the worker starts."""

    def __init__(self, release_idle=None, env: Any = None) -> None:
        import os

        self.release_idle = release_idle
        self.env = os.environ if env is None else env
        self.active: set[str] = set()
        self.saved_prefetch: str | None = None
        self.log: list[dict[str, Any]] = []

    def step(self, state: GuardState) -> list[str]:
        codes = {a["code"] for a in state.actions}
        notes: list[str] = []
        if "release_idle_pairs" in codes and "release_idle_pairs" not in self.active and self.release_idle:
            ok = bool(self.release_idle())
            notes.append(ACTION_LABELS["release_idle_pairs"] if ok else "Không gửi được lệnh giải phóng mô hình.")
        if "tts_no_prefetch" in codes and "tts_no_prefetch" not in self.active:
            self.saved_prefetch = self.env.get("MEDIVOICE_TTS_PREFETCH")
            self.env["MEDIVOICE_TTS_PREFETCH"] = "0"
            notes.append(ACTION_LABELS["tts_no_prefetch"])
        if "tts_no_prefetch" not in codes and "tts_no_prefetch" in self.active:
            if self.saved_prefetch is None:
                self.env.pop("MEDIVOICE_TTS_PREFETCH", None)
            else:
                self.env["MEDIVOICE_TTS_PREFETCH"] = self.saved_prefetch
            notes.append(ACTION_LABELS["tts_prefetch_back"])
        self.active = codes & APPLIED
        if notes:
            self.log = ([{"at": state.checked_at, "level": state.level, "notes": notes}] + self.log)[:10]
        return notes

    def as_dict(self) -> dict[str, Any]:
        return {"active": sorted(self.active), "log": self.log, "applies": sorted(APPLIED)}


# ---------------------------------------------------------------------------------- snapshot
_cache: dict[str, Any] = {}


def guard_cached(root: Path = Path("/"), max_age_s: float = 5.0) -> GuardState:
    now = time.time()
    if now - _cache.get("guard_at", 0.0) > max_age_s or "guard_state" not in _cache:
        _cache["guard_state"] = guard(root)
        _cache["guard"] = asdict(_cache["guard_state"])
        _cache["guard_at"] = now
    return _cache["guard_state"]


def snapshot(root: Path = Path("/"), max_age_s: float = 5.0) -> dict[str, Any]:
    """Everything /api/system shows: device, placement per task, guard state. Cheap to call:
    the plan is computed once per process, the guard at most every `max_age_s` seconds."""
    now = time.time()
    if "plan" not in _cache:
        profiles = load_profiles()
        device = detect_device(profiles, root)
        _cache["device"] = device.as_dict()
        _cache["plan"] = [asdict(c) for c in plan(profiles, device)]
        _cache["experiments"] = [asdict(c) for c in plan(profiles, device, experiments=True)]
        _cache["profiles_updated"] = profiles.get("updated")
    guard_cached(root, max_age_s)
    return {"device": _cache["device"], "placement": _cache["plan"], "experiments": _cache["experiments"],
            "guard": _cache["guard"],
            "profiles_updated": _cache.get("profiles_updated"), "source": "configs/placement_profiles.yaml"}


def reset_cache() -> None:
    _cache.clear()


def env_threads_for(level: str, default: int) -> int:
    """Thread count the guard recommends for a pool that normally uses `default` threads."""
    if level == "hot":
        return max(1, default // 2)
    return default


if __name__ == "__main__":  # python -m src.pipeline.placement
    import json

    print(json.dumps(snapshot(), ensure_ascii=False, indent=2))
