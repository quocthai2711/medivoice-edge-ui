"""Session export routes ("Xuất phiên") for Hội thoại and Từng câu.

Registered by ``src/web/server.py`` (``register(app, be)``). Exports the in-memory
session turns held by ``WebBackend`` as either:

* UTF-8 BOM CSV (``/api/session/export.csv``) so Microsoft Excel on Windows opens
  Vietnamese, Chinese, and Korean characters directly without encoding mojibake.
* Pretty-printed UTF-8 JSON (``/api/session/export.json``) with session metadata,
  latency percentiles, and full per-turn records for scenario evaluation.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import statistics
import time
from datetime import datetime
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import Response

from src.desktop.state import pair_id
from src.web.backend import WebBackend

CSV_COLUMNS: tuple[str, ...] = (
    "turn_index",
    "request_id",
    "time",
    "direction",
    "source_lang",
    "target_lang",
    "source_text",
    "translated_text",
    "safety_status",
    "safety_codes",
    "safety_reasons",
    "origin",
    "engine",
    "asr_confidence",
    "asr_ms",
    "mt_ms",
    "tts_first_ms",
    "total_ms",
    "emergency",
    "pair",
)

LATENCY_FIELDS: tuple[str, ...] = ("asr_ms", "mt_ms", "tts_first_ms", "total_ms")


def resolve_after(
    backend: WebBackend,
    *,
    after: int = 0,
    scope: str = "all",
    explicit_after: bool = False,
) -> int:
    """Resolve the lower request_id bound for session export."""
    if explicit_after:
        return max(0, int(after))
    if scope == "conv" and isinstance(backend.conv_run, dict):
        conv_after = backend.conv_run.get("after")
        if conv_after is not None:
            return max(0, int(conv_after))
    return max(0, int(after))


def _pct(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if q == 0.5:
        return round(float(statistics.median(sorted_vals)), 1)
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return round(float(sorted_vals[idx]), 1)


def _stage_latency_stats(values: list[float]) -> dict[str, Any]:
    ys = sorted(values)
    return {
        "count": len(ys),
        "p50_ms": _pct(ys, 0.50),
        "p90_ms": _pct(ys, 0.90),
        "p95_ms": _pct(ys, 0.95),
        "max_ms": round(float(ys[-1]), 1) if ys else None,
    }


def export_turn_rows(backend: WebBackend, after: int = 0) -> list[dict[str, Any]]:
    """Build canonical exported turn dicts from backend history."""
    items = backend.history(max(0, int(after)))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        src_lang = str(item.get("source_lang") or "")
        tgt_lang = str(item.get("target_lang") or "")
        direction = f"{src_lang}_to_{tgt_lang}" if src_lang and tgt_lang else ""
        rows.append(
            {
                "turn_index": idx,
                "request_id": int(item["request_id"]),
                "time": str(item.get("time") or ""),
                "direction": direction,
                "source_lang": src_lang,
                "target_lang": tgt_lang,
                "source_text": str(item.get("source_text") or ""),
                "translated_text": str(item.get("translated_text") or ""),
                "safety_status": str(item.get("kind") or "ok"),
                "safety_codes": [str(c) for c in (item.get("codes") or [])],
                "safety_reasons": [str(r) for r in (item.get("reasons") or [])],
                "origin": str(item.get("origin") or ""),
                "engine": str(item.get("engine") or ""),
                "asr_confidence": item.get("asr_confidence"),
                "asr_ms": item.get("asr_ms"),
                "mt_ms": item.get("mt_ms"),
                "tts_first_ms": item.get("tts_first_ms"),
                "total_ms": item.get("total_ms"),
                "emergency": _emergency_label(item.get("emergency")),
                "pair": _turn_pair(src_lang, tgt_lang),
            }
        )
    return rows


def _emergency_label(em: Any) -> str:
    """"alert: <label>" (red alert) / "notice: <label>" (negated, asked...) / "" (none)."""
    if not isinstance(em, dict) or not em.get("level"):
        return ""
    return f"{em.get('level')}: {em.get('label') or em.get('concept') or ''}".strip()


def _turn_pair(src_lang: str, tgt_lang: str) -> str:
    other = tgt_lang if src_lang == "vi" else src_lang
    return f"vi-{other}" if other and other != "vi" else ""


def build_export_csv(
    backend: WebBackend,
    *,
    after: int = 0,
    scope: str = "all",
    explicit_after: bool = False,
) -> str:
    """Serialize exported turns to UTF-8 BOM CSV for Excel."""
    eff_after = resolve_after(
        backend, after=after, scope=scope, explicit_after=explicit_after
    )
    turns = export_turn_rows(backend, eff_after)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_COLUMNS)
    for turn in turns:
        row_out: list[Any] = []
        for col in CSV_COLUMNS:
            val = turn.get(col)
            if col == "safety_codes":
                row_out.append(",".join(val or []))
            elif col == "safety_reasons":
                row_out.append("; ".join(val or []))
            elif val is None:
                row_out.append("")
            else:
                row_out.append(val)
        writer.writerow(row_out)
    return "\ufeff" + buf.getvalue()


def build_export_payload(
    backend: WebBackend,
    *,
    after: int = 0,
    scope: str = "all",
    explicit_after: bool = False,
) -> dict[str, Any]:
    """Build full JSON export payload with metadata, latency summary, and turns."""
    eff_after = resolve_after(
        backend, after=after, scope=scope, explicit_after=explicit_after
    )
    turns = export_turn_rows(backend, eff_after)
    st = backend.controller.state

    latency_summary: dict[str, Any] = {}
    for field in LATENCY_FIELDS:
        if field == "asr_ms":
            vals = [
                float(t[field])
                for t in turns
                if t.get(field) is not None and float(t[field]) > 0.0
            ]
        else:
            vals = [float(t[field]) for t in turns if t.get(field) is not None]
        latency_summary[field] = _stage_latency_stats(vals)

    return {
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "pair": pair_id(backend.controller.language_pair),
        "direction": st.direction,
        "voice": st.tts_voice,
        "translation_modes": dict(getattr(st, "translation_modes", None) or {}),
        "fake": bool(backend.fake),
        "scope": scope,
        "after": eff_after,
        "turn_count": len(turns),
        "latency_summary": latency_summary,
        "turns": turns,
    }


def register(app: FastAPI, be: Callable[[], WebBackend]) -> None:
    from src.web.backend import audio_log_enabled

    # "Eval Mode · Log âm thanh" (the organisers' field-test recorder) is not part of the
    # product UI; MEDIVOICE_AUDIO_LOG=1 brings it back for an evaluation run.
    if audio_log_enabled():
        from src.web.eval_audio_routes import register_audio_eval

        register_audio_eval(app, be)

    @app.get("/api/session/export.csv")
    async def session_export_csv(
        request: Request,
        after: int = 0,
        scope: str = "all",
    ) -> Response:
        explicit = "after" in request.query_params
        csv_text = await asyncio.to_thread(
            build_export_csv,
            be(),
            after=after,
            scope=scope,
            explicit_after=explicit,
        )
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        return Response(
            csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="medivoice_session_{stamp}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/session/export.json")
    async def session_export_json(
        request: Request,
        after: int = 0,
        scope: str = "all",
    ) -> Response:
        explicit = "after" in request.query_params
        payload = await asyncio.to_thread(
            build_export_payload,
            be(),
            after=after,
            scope=scope,
            explicit_after=explicit,
        )
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        body = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        return Response(
            body,
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="medivoice_session_{stamp}.json"',
                "Cache-Control": "no-store",
            },
        )
