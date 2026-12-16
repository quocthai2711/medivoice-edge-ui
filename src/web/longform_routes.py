"""Routes of the "Đoạn dài" screen (long passage, one speaker): start/stop listening, load a
long WAV, live state (JSON and its own server-sent event stream), read the translation aloud,
export TXT, visit summary of the passage.

Registered by ``src/web/server.py`` (``register(app, be)``). The session lives next to the
backend (one per server) and uses the controller's public handles only.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from src.web.learn_adapter import Busy

MAX_FILE_BYTES = 200 * 1024 * 1024  # ~1 h of 16 kHz 16-bit mono WAV is 115 MB
OWNER = "đoạn dài"


def _session(be: Callable[[], Any], holder: dict[str, Any]) -> Any:
    backend = be()
    sess = holder.get("session")
    if sess is None or holder.get("backend") is not backend:
        from src.pipeline.longform.session import LongFormSession  # noqa: PLC0415

        sess = LongFormSession(backend.controller, fake=bool(backend.fake), mic_replay=backend.mic_replay)
        holder["session"] = sess
        holder["backend"] = backend
    return sess


def _enter_hold(backend: Any) -> Any:
    """Exclusive use of the pipeline for the session (refused while Hội thoại, a batch or
    practice runs); released by the session when it ends."""
    batch = getattr(backend, "active_batch", None)
    if batch is not None and getattr(batch, "state", "") == "running":
        raise Busy("Đang chạy loạt file. Đợi xong hoặc bấm Dừng loạt.")
    hold = backend.guard.hold(OWNER)
    hold.__enter__()
    return hold


def _lang(body: dict[str, Any], sess: Any) -> str:
    pair = tuple(sess.controller.language_pair)
    lang = str(body.get("lang") or pair[0])
    if lang not in pair:
        raise HTTPException(400, f"Ngôn ngữ nguồn phải là {pair[0]} hoặc {pair[1]} (cặp đang dùng).")
    return lang


def register(app: FastAPI, be: Callable[[], Any]) -> None:
    holder: dict[str, Any] = {}
    app.state.longform = holder

    def sess() -> Any:
        return _session(be, holder)

    async def _body(request: Request) -> dict[str, Any]:
        data = await request.body()
        if not data:
            return {}
        try:
            val = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(400, f"JSON không hợp lệ: {exc}") from exc
        if not isinstance(val, dict):
            raise HTTPException(400, "Cần một đối tượng JSON.")
        return val

    @app.get("/api/longform/state")
    async def lf_state() -> dict[str, Any]:
        return sess().snapshot()

    @app.get("/api/longform/stream")
    async def lf_stream(request: Request) -> StreamingResponse:
        """Server-sent events. ``longform``: the whole state, sent when the sentences changed
        (and first). ``longform-tick``: the state without ``sentences`` (level, elapsed time,
        the words being heard, stats), for the several-a-second ticks in between, so a long
        passage is not re-sent and re-drawn five times a second."""
        s = sess()

        async def gen() -> AsyncIterator[str]:
            last = -1
            sent_sentences: Any = None
            idle = 0.0
            yield "retry: 1000\n\n"
            while True:
                if await request.is_disconnected():
                    break
                if s.version != last:
                    last = s.version
                    idle = 0.0
                    snap = s.snapshot()
                    if snap.get("sentences") != sent_sentences:
                        sent_sentences = snap.get("sentences")
                        yield f"event: longform\ndata: {json.dumps(snap, ensure_ascii=False)}\n\n"
                    else:
                        tick = {k: v for k, v in snap.items() if k != "sentences"}
                        yield f"event: longform-tick\ndata: {json.dumps(tick, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.15)
                idle += 0.15
                if idle >= 10.0:
                    idle = 0.0
                    yield ": keep-alive\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/longform/start")
    async def lf_start(request: Request) -> dict[str, Any]:
        """{lang}: listen on the microphone (mic-replay folder / simulated passage in those
        modes) until /api/longform/stop."""
        body = await _body(request)
        s = sess()
        lang = _lang(body, s)
        hold = await asyncio.to_thread(_enter_hold, be())
        try:
            s.start(lang, source="mic", hold=hold)
        except Exception:
            hold.__exit__(None, None, None)
            raise
        return {"ok": True, "state": s.snapshot()}

    @app.post("/api/longform/file")
    async def lf_file(request: Request, name: str = "doan_dai.wav", lang: str = "", speed: float = 1.0) -> dict[str, Any]:
        """Body: a WAV/FLAC/OGG file. It is played into the segmenter at ``speed`` x real
        time (1 = as if spoken now; 0 = as fast as the CPU allows)."""
        data = await request.body()
        if not data:
            raise HTTPException(400, "File rỗng.")
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, "File quá lớn (tối đa 200 MB).")
        s = sess()
        src_lang = _lang({"lang": lang}, s)
        from src.web.batch import decode_wav  # noqa: PLC0415

        try:
            audio, seconds = await asyncio.to_thread(decode_wav, data)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Không đọc được file âm thanh: {type(exc).__name__}") from exc
        if seconds < 0.5:
            raise HTTPException(400, "File quá ngắn.")
        hold = await asyncio.to_thread(_enter_hold, be())
        try:
            s.start(src_lang, source="file", audio=audio, file_name=Path(name).name[:120],
                    speed=max(0.0, min(4.0, float(speed))), hold=hold)
        except Exception:
            hold.__exit__(None, None, None)
            raise
        return {"ok": True, "seconds": round(seconds, 1), "state": s.snapshot()}

    @app.post("/api/longform/stop")
    async def lf_stop() -> dict[str, Any]:
        s = sess()
        await asyncio.to_thread(s.stop)
        return {"ok": True}

    @app.post("/api/longform/reset")
    async def lf_reset() -> dict[str, Any]:
        s = sess()
        try:
            await asyncio.to_thread(s.reset)
        except RuntimeError as exc:
            raise Busy(str(exc)) from exc
        return {"ok": True}

    @app.post("/api/longform/read")
    async def lf_read(request: Request) -> dict[str, Any]:
        """{from_id?}: read the translated passage aloud (final sentences, from that one on)."""
        body = await _body(request)
        s = sess()
        fid = body.get("from_id")
        n = await asyncio.to_thread(s.read_all, int(fid) if fid not in (None, "") else None)
        return {"ok": n > 0, "sentences": n, "message": "" if n else "Chưa có câu nào dịch xong để đọc."}

    @app.post("/api/longform/stop_audio")
    async def lf_stop_audio() -> dict[str, Any]:
        await asyncio.to_thread(sess().stop_audio)
        return {"ok": True}

    @app.post("/api/longform/options")
    async def lf_options(request: Request) -> dict[str, Any]:
        """{live_read: bool}: read each translation as soon as it is ready (headphones)."""
        body = await _body(request)
        s = sess()
        if "live_read" in body:
            s.set_live_read(bool(body["live_read"]))
        return {"ok": True, "live_read": s.live_read}

    @app.get("/api/longform/export.txt")
    async def lf_export() -> Response:
        s = sess()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(s.started_at or time.time()))
        return Response("﻿" + s.export_txt(), media_type="text/plain; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="medivoice_doan_dai_{stamp}.txt"'})

    @app.get("/api/longform/summary")
    async def lf_summary() -> dict[str, Any]:
        """Visit summary (src/clinical/visit_summary.py) of the passage's final sentences."""
        from src.clinical.visit_summary import build_summary  # noqa: PLC0415

        s = sess()
        pair = f"{s.controller.language_pair[0]}-{s.controller.language_pair[1]}"
        out = await asyncio.to_thread(build_summary, s.summary_turns(), pair=pair)
        out["fake"] = bool(s.fake)
        out["source"] = "longform"
        return out
