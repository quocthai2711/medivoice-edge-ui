"""Local SQLite store for station readings (offline, single file)."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from .bp_classify import classify_bp, pulse_flag
from .trend import compute_trend

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "health" / "health_station.sqlite3"

KINDS = ("bp", "hr", "spo2")
SOURCES = ("camera", "ble", "manual", "rppg")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    person TEXT NOT NULL DEFAULT 'default',
    values_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_readings_kind_ts ON readings(person, kind, ts);
"""


def _num(v, name, lo, hi, integer=True):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
    if v != v or not (lo <= v <= hi):
        raise ValueError(f"{name}={v} outside {lo}-{hi}")
    return int(round(v)) if integer else round(float(v), 1)


def validate_values(kind: str, values: dict) -> dict:
    """Normalise and range-check one reading's values. Raises ValueError."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if not isinstance(values, dict):
        raise ValueError("values must be a dict")
    out = {}
    if kind == "bp":
        out["systolic"] = _num(values.get("systolic"), "systolic", 50, 300)
        out["diastolic"] = _num(values.get("diastolic"), "diastolic", 20, 200)
        if out["systolic"] <= out["diastolic"]:
            raise ValueError("systolic must be greater than diastolic")
        if values.get("pulse") is not None:
            out["pulse"] = _num(values["pulse"], "pulse", 20, 250)
    elif kind == "hr":
        bpm = values.get("bpm", values.get("pulse"))
        out["bpm"] = _num(bpm, "bpm", 20, 250)
        rr = values.get("rr_ms")
        if rr:
            out["rr_ms"] = [round(float(x), 1) for x in list(rr)[:64]]
    else:
        out["spo2"] = _num(values.get("spo2"), "spo2", 50, 100)
        if values.get("pulse") is not None:
            out["pulse"] = _num(values["pulse"], "pulse", 20, 250)
    for k in ("device", "confidence", "note", "simulated"):
        if k in values and values[k] is not None:
            out[k] = values[k] if isinstance(values[k], (bool, int, float)) else str(values[k])[:200]
    return out


class HealthStore:
    """Thread-safe (one lock, short-lived connections) local store.

    path: SQLite file; default data/health/health_station.sqlite3
    (override with env MEDIVOICE_HEALTH_DB). person: single-person station by
    default; pass another id for a shared station.
    """

    def __init__(self, path: str | os.PathLike | None = None, person: str = "default"):
        self.path = Path(path or os.environ.get("MEDIVOICE_HEALTH_DB") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.person = person
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(_SCHEMA)

    @contextlib.contextmanager
    def _connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            with con:  # commit / rollback
                yield con
        finally:
            con.close()  # release the file handle (Windows)

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        values = json.loads(r["values_json"])
        out = {"id": r["id"], "ts": r["ts"], "kind": r["kind"], "source": r["source"], "values": values}
        if r["kind"] == "bp":
            out["assessment"] = classify_bp(values["systolic"], values["diastolic"], values.get("pulse"))
        elif r["kind"] == "hr":
            out["assessment"] = {"pulse_flag": pulse_flag(values["bpm"])}
        return out

    def add_reading(self, kind: str, values: dict, source: str = "manual", ts: float | None = None) -> dict:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        clean = validate_values(kind, values)
        ts = float(ts) if ts is not None else time.time()
        with self._lock, self._connect() as con:
            cur = con.execute(
                "INSERT INTO readings(ts, kind, source, person, values_json, created_at) VALUES (?,?,?,?,?,?)",
                (ts, kind, source, self.person, json.dumps(clean, ensure_ascii=False), time.time()))
            row = con.execute("SELECT * FROM readings WHERE id=?", (cur.lastrowid,)).fetchone()
        return self._row(row)

    def list_readings(self, kind: str | None = None, limit: int = 200) -> list[dict]:
        limit = max(1, min(int(limit), 10000))
        q = "SELECT * FROM readings WHERE person=?"
        args: list = [self.person]
        if kind is not None:
            if kind not in KINDS:
                raise ValueError(f"kind must be one of {KINDS}")
            q += " AND kind=?"
            args.append(kind)
        q += " ORDER BY ts DESC, id DESC LIMIT ?"
        args.append(limit)
        with self._lock, self._connect() as con:
            rows = con.execute(q, args).fetchall()
        return [self._row(r) for r in rows]

    def delete_reading(self, reading_id: int) -> bool:
        with self._lock, self._connect() as con:
            cur = con.execute("DELETE FROM readings WHERE id=? AND person=?", (int(reading_id), self.person))
        return cur.rowcount > 0

    def trend(self, kind: str = "bp") -> dict:
        rows = self.list_readings(kind, limit=2000)
        if kind == "hr":
            # pulse from BP readings also informs the resting-pulse baseline
            rows += [{"ts": r["ts"], "values": {"pulse": r["values"]["pulse"]}}
                     for r in self.list_readings("bp", limit=2000) if "pulse" in r["values"]]
        out = compute_trend(rows, kind)
        latest = self.list_readings(kind, limit=1)
        out["latest"] = latest[0] if latest else None
        return out
