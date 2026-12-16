"""Health station (Trạm Xa) adapter for the web UI.

Codes against the ``src.health`` contract (another module, written in parallel):

    read_bp_monitor(image_bytes) -> {ok, systolic, diastolic, pulse, confidence,
                                     needs_retake, reason_vi, boxes, ms}
    classify_bp(sys, dia, pulse=None) -> {code, label_vi, label_en, severity, advice_vi, guideline}
    HealthStore().add_reading(kind, values, source, ts=None) / .list_readings(kind, limit) / .trend(kind)
    BleVitals().available() / .scan(timeout_s) / .connect(address) / .disconnect() / .subscribe(cb)

Until that package exists (or when one of its parts fails to import) the adapter falls back to
small local stand-ins and says so in ``status()`` so the UI can label them. The fallbacks never
invent a reading: the image reader returns ``ok: False`` and asks for manual entry.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Callable

from src.desktop.model_manifest import ROOT


def _try_import() -> tuple[dict[str, Any], dict[str, str]]:
    found: dict[str, Any] = {}
    errors: dict[str, str] = {}
    try:
        import src.health as health  # noqa: PLC0415
    except Exception as exc:  # package missing or broken: everything falls back
        return found, {"package": f"{type(exc).__name__}: {exc}"}
    for name in ("read_bp_monitor", "classify_bp", "HealthStore", "BleVitals"):
        obj = getattr(health, name, None)
        if obj is None:
            errors[name] = "chưa có trong src.health"
        else:
            found[name] = obj
    return found, errors


# ---------------------------------------------------------------------------
# Fallbacks (clearly labelled in status())
# ---------------------------------------------------------------------------
def _fallback_read_bp_monitor(_image_bytes: bytes) -> dict[str, Any]:
    return {
        "ok": False,
        "systolic": None,
        "diastolic": None,
        "pulse": None,
        "confidence": "low",
        "needs_retake": False,
        "reason_vi": "Bộ đọc ảnh máy đo chưa được cài trên máy này. Hãy nhập số thủ công.",
        "boxes": [],
        "ms": 0.0,
    }


def _fallback_classify_bp(sys_v: float, dia_v: float, pulse: float | None = None) -> dict[str, Any]:
    """ACC/AHA 2017 adult categories, used only until src.health provides classify_bp."""
    s, d = float(sys_v), float(dia_v)
    if s >= 180 or d >= 120:
        code, vi, en, sev = "crisis", "Rất cao, cần khám ngay", "Hypertensive crisis", 3
        advice = "Huyết áp rất cao. Nghỉ ngồi yên, đo lại sau 5 phút; nếu vẫn cao hoặc có đau ngực, khó thở, yếu tay chân thì gọi cấp cứu 115."
    elif s >= 140 or d >= 90:
        code, vi, en, sev = "stage2", "Tăng huyết áp độ 2", "Stage 2 hypertension", 2
        advice = "Cao hơn mức khuyến nghị. Đo lại hai lần nữa trong ngày và hẹn gặp bác sĩ sớm."
    elif s >= 130 or d >= 80:
        code, vi, en, sev = "stage1", "Tăng huyết áp độ 1", "Stage 1 hypertension", 1
        advice = "Hơi cao. Theo dõi thêm vài ngày, giảm muối, vận động nhẹ và báo bác sĩ ở lần khám tới."
    elif s >= 120:
        code, vi, en, sev = "elevated", "Hơi cao", "Elevated", 1
        advice = "Hơi cao hơn bình thường. Tiếp tục đo đều đặn vào cùng giờ mỗi ngày."
    elif s < 90 or d < 60:
        code, vi, en, sev = "low", "Thấp", "Low", 1
        advice = "Huyết áp thấp. Nếu chóng mặt, mệt lả thì ngồi nghỉ, uống nước và báo nhân viên y tế."
    else:
        code, vi, en, sev = "normal", "Bình thường", "Normal", 0
        advice = "Trong khoảng bình thường. Tiếp tục đo đều đặn."
    return {
        "code": code,
        "label_vi": vi,
        "label_en": en,
        "severity": sev,
        "advice_vi": advice,
        "guideline": "ACC/AHA 2017 (bản dự phòng của giao diện)",
    }


class _FallbackStore:
    """JSON-lines store under logs/health (gitignored), used until src.health.HealthStore exists."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (ROOT / "logs" / "health" / "readings_fallback.jsonl")
        self._lock = threading.Lock()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    def add_reading(self, kind: str, values: dict[str, Any], source: str, ts: float | None = None) -> dict[str, Any]:
        row = {
            "id": f"{int(time.time() * 1000)}",
            "kind": kind,
            "values": values,
            "source": source,
            "ts": float(ts if ts is not None else time.time()),
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def list_readings(self, kind: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._load()
        if kind:
            rows = [r for r in rows if r.get("kind") == kind]
        rows.sort(key=lambda r: r.get("ts", 0), reverse=True)
        return rows[:limit]

    def trend(self, kind: str = "bp") -> dict[str, Any]:
        rows = list(reversed(self.list_readings(kind, limit=60)))
        if not rows:
            return {"baseline": None, "latest": None, "alerts": []}
        keys = ("systolic", "diastolic", "pulse") if kind == "bp" else ("bpm",)
        latest = rows[-1]
        history = rows[:-1][-14:]
        baseline: dict[str, Any] | None = None
        alerts: list[dict[str, Any]] = []
        if len(history) >= 3:
            baseline = {"n": len(history)}
            for k in keys:
                vals = [float(r["values"][k]) for r in history if r.get("values", {}).get(k) is not None]
                if len(vals) >= 3:
                    med = statistics.median(vals)
                    mad = statistics.median([abs(v - med) for v in vals]) or 1.0
                    baseline[k] = {"median": med, "low": med - 2.5 * 1.4826 * mad, "high": med + 2.5 * 1.4826 * mad}
                    cur = latest.get("values", {}).get(k)
                    if cur is not None and not (baseline[k]["low"] <= float(cur) <= baseline[k]["high"]):
                        name = {"systolic": "Huyết áp tâm thu", "diastolic": "Huyết áp tâm trương", "pulse": "Mạch", "bpm": "Mạch"}[k]
                        direction = "cao hơn" if float(cur) > med else "thấp hơn"
                        alerts.append({
                            "field": k,
                            "why_vi": f"{name} {cur:.0f} {direction} hẳn mức thường ngày của bạn (khoảng {med:.0f}, từ {len(vals)} lần đo trước).",
                        })
        return {"baseline": baseline, "latest": latest, "alerts": alerts}


class _FallbackBle:
    def available(self) -> bool:
        return False

    def scan(self, timeout_s: float = 5.0) -> list[dict[str, Any]]:
        return []

    def connect(self, address: str) -> bool:
        return False

    def disconnect(self) -> None:
        return None

    def subscribe(self, cb: Callable[[dict[str, Any]], None]) -> None:
        return None


def normalize_trend(t: dict[str, Any]) -> dict[str, Any]:
    """src.health.HealthStore.trend() -> the shape the UI reads:
    {baseline: {n, systolic: {median, low, high}, ...} | None, latest, alerts: [{why_vi}],
     status_vi, level, level_vi}. The fallback store already returns that shape."""
    if "indicators" not in t:
        return t
    baseline: dict[str, Any] | None = None
    for key, ind in (t.get("indicators") or {}).items():
        if not isinstance(ind, dict) or not ind.get("baseline_ready") or ind.get("baseline") is None:
            continue
        band = ind.get("band") or [None, None]
        baseline = baseline or {"n": ind.get("baseline_n")}
        baseline[key] = {"median": ind["baseline"], "low": band[0], "high": band[1]}
    why = t.get("why_vi") or []
    if isinstance(why, str):
        why = [why]
    return {
        "baseline": baseline,
        "latest": t.get("latest"),
        "alerts": [{"why_vi": w} for w in why],
        "status_vi": t.get("status_vi"),
        "level": t.get("level"),
        "level_vi": t.get("level_vi"),
    }


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
class HealthAdapter:
    def __init__(
        self,
        *,
        fake: bool = False,
        store_path: Path | None = None,
        use_package: bool = True,
    ) -> None:
        """fake: the speech pipeline is simulated; the health module still uses src.health
        (it needs no speech model) but stores readings in ``store_path``. Bluetooth is not
        used in fake mode."""
        self.fake = fake
        found, errors = _try_import() if use_package else ({}, {"package": "không dùng"})
        if fake:
            found.pop("BleVitals", None)
        self.import_errors = errors
        self._read = found.get("read_bp_monitor", _fallback_read_bp_monitor)
        self._classify = found.get("classify_bp", _fallback_classify_bp)
        self.real_parts = sorted(found)
        store_cls = found.get("HealthStore")
        self.store: Any
        try:
            if store_cls is None:
                self.store = _FallbackStore(store_path)
            else:
                self.store = store_cls(store_path.with_suffix(".sqlite3")) if store_path else store_cls()
        except Exception as exc:
            self.import_errors["HealthStore"] = f"{type(exc).__name__}: {exc}"
            self.store = _FallbackStore(store_path)
        ble_cls = found.get("BleVitals")
        try:
            self.ble = ble_cls() if ble_cls is not None else _FallbackBle()
        except Exception as exc:
            self.import_errors["BleVitals"] = f"{type(exc).__name__}: {exc}"
            self.ble = _FallbackBle()
        self._ble_listeners: list[Callable[[dict[str, Any]], None]] = []
        self.ble_connected: str | None = None
        try:
            self.ble.subscribe(self._on_ble)
        except Exception:
            pass

    # -- status -------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        try:
            ble_ok = bool(self.ble.available())
        except Exception:
            ble_ok = False
        return {
            "reader_ready": "read_bp_monitor" in self.real_parts,
            "classifier": "src.health" if "classify_bp" in self.real_parts else "fallback",
            "store": "src.health" if "HealthStore" in self.real_parts else "fallback",
            "ble_available": ble_ok,
            "ble_connected": self.ble_connected,
            "fallbacks": self.import_errors,
            "fake": self.fake,
        }

    # -- BP image -----------------------------------------------------------
    def read_bp(self, image_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            res = dict(self._read(image_bytes))
        except Exception as exc:
            res = _fallback_read_bp_monitor(image_bytes)
            res["reason_vi"] = f"Không đọc được ảnh ({type(exc).__name__}). Hãy chụp lại hoặc nhập số thủ công."
        res.setdefault("ms", (time.perf_counter() - t0) * 1000.0)
        res.setdefault("boxes", [])
        if res.get("ok") and res.get("systolic") and res.get("diastolic"):
            res["category"] = self.classify(res["systolic"], res["diastolic"], res.get("pulse"))
        return res

    def classify(self, sys_v: float, dia_v: float, pulse: float | None = None) -> dict[str, Any]:
        try:
            return dict(self._classify(sys_v, dia_v, pulse))
        except Exception:
            return _fallback_classify_bp(sys_v, dia_v, pulse)

    # -- store --------------------------------------------------------------
    def add_reading(self, kind: str, values: dict[str, Any], source: str) -> dict[str, Any]:
        row = self.store.add_reading(kind, values, source)
        out = dict(row) if isinstance(row, dict) else {"kind": kind, "values": values, "source": source, "ts": time.time()}
        if kind == "bp" and values.get("systolic") and values.get("diastolic"):
            out["category"] = self.classify(values["systolic"], values["diastolic"], values.get("pulse"))
        return out

    def list_readings(self, kind: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        rows = [dict(r) for r in self.store.list_readings(kind, limit)]
        for r in rows:
            v = r.get("values") or {}
            if r.get("kind") == "bp" and v.get("systolic") and v.get("diastolic"):
                r["category"] = self.classify(v["systolic"], v["diastolic"], v.get("pulse"))
        return rows

    def trend(self, kind: str = "bp") -> dict[str, Any]:
        try:
            return normalize_trend(dict(self.store.trend(kind)))
        except Exception as exc:
            return {"baseline": None, "latest": None, "alerts": [], "error": str(exc)}

    # -- BLE ----------------------------------------------------------------
    def _on_ble(self, reading: dict[str, Any]) -> None:
        # A finished measurement from a cuff/watch is stored like any other reading, unless
        # src.health already stored it (it says so with "stored": True).
        # Heart-rate notifications stream every second and are only shown live.
        try:
            if isinstance(reading, dict) and reading.get("kind") == "bp" and not reading.get("stored"):
                vals = reading.get("values") or {k: reading.get(k) for k in ("systolic", "diastolic", "pulse")}
                if vals.get("systolic") and vals.get("diastolic"):
                    self.store.add_reading("bp", {k: v for k, v in vals.items() if v is not None}, "ble")
        except Exception:
            pass
        for cb in list(self._ble_listeners):
            try:
                cb(reading)
            except Exception:
                pass

    def on_ble_reading(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._ble_listeners.append(cb)

    def ble_scan(self, timeout_s: float = 6.0) -> list[dict[str, Any]]:
        if not self.ble.available():
            return []
        return [dict(d) if isinstance(d, dict) else {"address": str(d), "name": str(d)} for d in self.ble.scan(timeout_s)]

    def ble_connect(self, address: str) -> bool:
        # src.health.BleVitals.connect returns None and raises on failure.
        try:
            res = self.ble.connect(address)
        except Exception:
            self.ble_connected = None
            raise
        ok = res is None or bool(res)
        self.ble_connected = address if ok else None
        return ok

    def ble_disconnect(self) -> None:
        try:
            self.ble.disconnect()
        finally:
            self.ble_connected = None
