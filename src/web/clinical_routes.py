"""Clinical routes of the local web server: visit summary + its QR codes, emergency list.

Registered by ``src/web/server.py`` (``register(app, be)``). Everything is computed from the
session history held by the backend; nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request

from src.clinical.emergency import load_terms
from src.clinical.summary_qr import MAX_BYTES, MAX_PARTS, compose
from src.clinical.visit_summary import build_summary
from src.desktop.state import pair_id

MAX_QR_ITEMS = 200


def summary_for(backend: Any, after: int = 0, upto: int | None = None) -> dict[str, Any]:
    pair = pair_id(backend.controller.language_pair)
    langs = set(pair.split("-"))
    turns = backend.summary_turns(after, upto)
    in_pair = [t for t in turns if {t["source_lang"], t["target_lang"]} == langs]
    summary = build_summary(in_pair, pair=pair)
    summary["other_pair_turns"] = len(turns) - len(in_pair)
    summary["range"] = {"after": after, "upto": upto}
    summary["fake"] = bool(backend.fake)
    items = [it for section in summary["sections"] for it in section["items"]]
    summary["qr"] = compose(items, _meta(summary))
    return summary


def _meta(summary: dict[str, Any], patient: str = "") -> dict[str, Any]:
    return {
        "date": summary.get("date", ""),
        "time_from": summary.get("time_from", ""),
        "time_to": summary.get("time_to", ""),
        "langs": summary.get("langs") or ["vi", "en"],
        "patient": patient,
    }


def _clean_items(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise HTTPException(400, "items phải là danh sách.")
    out = []
    for it in raw[:MAX_QR_ITEMS]:
        if not isinstance(it, dict):
            continue
        text = it.get("text") if isinstance(it.get("text"), dict) else {}
        summ = it.get("summary") if isinstance(it.get("summary"), dict) else None
        out.append({
            "section": str(it.get("section", "")),
            "tag": str(it.get("tag") or "")[:40],
            "include": bool(it.get("include", True)),
            "text": {str(k)[:3]: str(v)[:600] for k, v in text.items()},
            "summary": {str(k)[:3]: str(v)[:400] for k, v in summ.items()} if summ else None,
        })
    return out


def register(app: FastAPI, be: Callable[[], Any]) -> None:
    @app.get("/api/summary")
    async def summary(after: int = 0, upto: int | None = None) -> dict[str, Any]:
        """Visit summary of the turns with request id in (after, upto] (default: the whole
        session). The latest Hội thoại run is ``after = snapshot.conv_run.after``."""
        return await asyncio.to_thread(summary_for, be(), max(0, after), upto)

    @app.post("/api/summary/qr")
    async def summary_qr(request: Request) -> dict[str, Any]:
        """QR texts for the items as the clinician left them (unticked / edited)."""
        data = await request.body()
        try:
            body = json.loads(data.decode("utf-8")) if data else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(400, f"JSON không hợp lệ: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "Cần một đối tượng JSON.")
        items = _clean_items(body.get("items", []))
        meta_in = body.get("meta") if isinstance(body.get("meta"), dict) else {}
        langs = [str(x) for x in (meta_in.get("langs") or ["vi", "en"])][:2]
        meta = {
            "date": str(meta_in.get("date", ""))[:20],
            "time_from": str(meta_in.get("time_from", ""))[:8],
            "time_to": str(meta_in.get("time_to", ""))[:8],
            "langs": langs if len(langs) == 2 else ["vi", "en"],
            "patient": str(meta_in.get("patient", ""))[:60],
        }
        return await asyncio.to_thread(compose, items, meta, max_bytes=MAX_BYTES, max_parts=MAX_PARTS)

    @app.get("/api/emergency/terms")
    async def emergency_terms() -> dict[str, Any]:
        """The reviewed emergency list (for the Hệ thống page / judges)."""
        terms = load_terms()
        return {
            "size": terms.size,
            "rule": terms.rule,
            "concepts": [
                {
                    "id": c.id,
                    "severity": c.severity,
                    "label": c.label_vi,
                    "forms": {k: list(v) for k, v in c.forms.items()},
                    "standalone": {k: list(v) for k, v in c.standalone.items()},
                }
                for c in terms.concepts
            ],
        }
