"""MediVoice Edge local web server (FastAPI): REST actions, an SSE state stream and the built
frontend from web/dist. Binds to 127.0.0.1 only; nothing is fetched from the network.

Run: ``python -m src.web`` (see src/web/__main__.py) or ``Run_MediVoice.bat``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from src.desktop.model_manifest import ROOT
from src.web.backend import WebBackend, audio_log_enabled
from src.web.board_camera import register as register_board_camera
from src.web.clinical_routes import register as register_clinical
from src.web.learn_adapter import Busy
from src.web.learn_routes import register_learn
from src.web.longform_routes import register as register_longform
from src.web.session_export import register as register_session_export
from src.web.sign_routes import register as register_sign
from src.web.translation_audio import register as register_translation_audio
from src.web.translation_audio_local_export import register as register_translation_audio_local_export

DIST = ROOT / "web" / "dist"
MAX_IMAGE_BYTES = 12 * 1024 * 1024


def _json_body(data: bytes) -> dict[str, Any]:
    if not data:
        return {}
    try:
        val = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(400, f"JSON không hợp lệ: {exc}") from exc
    if not isinstance(val, dict):
        raise HTTPException(400, "Cần một đối tượng JSON.")
    return val


# The state stream (/api/stream). A "state" event (the whole snapshot) is sent only when the
# snapshot changed; while a level meter is on screen, small "meter" events carry the mic level
# and the recording clock; an idle stream only gets a keep-alive comment.
PUMP_TICK_S = 0.08  # pump period, and the meter period (about 12 per second)
STATE_CHECK_FAST_S = 0.2  # recording / listening / practising: look for a change this often
STATE_CHECK_IDLE_S = 1.0  # otherwise (changes normally mark the backend dirty at once)
KEEPALIVE_S = 15.0


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def state_core(snap: dict[str, Any]) -> dict[str, Any]:
    """The snapshot without the fields that move on their own while nothing happened (the
    change counter, the recording clock and level, which travel in "meter" events): two
    snapshots with the same core are the same state for the browser."""
    core = dict(snap)
    core.pop("version", None)
    rec = core.get("recording")
    if isinstance(rec, dict):
        core["recording"] = {k: v for k, v in rec.items() if k not in ("elapsed_s", "level")}
    return core


class _Client:
    """One open /api/stream connection. It holds the newest unsent state and meter (not a
    queue: a slow reader skips stale snapshots and never misses the latest one) and a short
    queue for the rare other events (Bluetooth readings, errors)."""

    __slots__ = ("wake", "state", "meter", "other")

    def __init__(self) -> None:
        self.wake = asyncio.Event()
        self.state: str | None = None
        self.meter: str | None = None
        self.other: deque[str] = deque(maxlen=32)

    def take(self) -> str:
        parts = list(self.other)
        self.other.clear()
        if self.state is not None:
            parts.append(self.state)
        if self.meter is not None:
            parts.append(self.meter)
        self.state = self.meter = None
        return "".join(parts)


class _Hub:
    """Fan-out of state snapshots to every open /api/stream connection."""

    def __init__(self) -> None:
        self.clients: set[_Client] = set()
        self.core: Any = None  # state_core of the last snapshot sent (None: nobody listening)

    def publish(self, event: str, data: Any) -> None:
        msg = _sse(event, data)
        for c in list(self.clients):
            if event == "state":
                c.state = msg
                c.meter = None  # the snapshot carries the current level too
            elif event == "meter":
                c.meter = msg
            else:
                c.other.append(msg)
            c.wake.set()


def create_app(
    backend_factory: Callable[[], WebBackend] | None = None,
    *,
    dist: Path = DIST,
    on_ready: Callable[[], None] | None = None,
) -> FastAPI:
    """``on_ready``: called once the backend exists, just before the server starts accepting
    requests (src/web/__main__.py stops its loading page there)."""
    hub = _Hub()
    holder: dict[str, Any] = {}

    async def _pump(backend: WebBackend) -> None:
        last_check = 0.0
        last_meter: Any = None
        while True:
            await asyncio.sleep(PUMP_TICK_S)
            if not hub.clients:
                # Nobody is listening: a new connection starts from a fresh snapshot.
                backend.dirty.clear()
                hub.core = last_meter = None
                continue
            try:
                now = time.monotonic()
                period = STATE_CHECK_FAST_S if backend.wants_fast_ticks() else STATE_CHECK_IDLE_S
                if backend.dirty.is_set() or now - last_check >= period:
                    backend.dirty.clear()
                    last_check = now
                    snap = backend.snapshot()
                    core = state_core(snap)
                    if core != hub.core:
                        hub.core = core
                        last_meter = None
                        hub.publish("state", snap)
                        continue
            except Exception as exc:  # keep streaming whatever one snapshot did
                hub.publish("server_error", {"message": f"{type(exc).__name__}: {exc}"})
                continue
            try:
                meter = backend.meter()
            except Exception:  # a level meter is never worth an error
                meter = None
            if meter != last_meter:
                last_meter = meter
                if meter is not None:
                    hub.publish("meter", meter)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        backend = backend_factory() if backend_factory else WebBackend(
            fake=os.environ.get("MEDIVOICE_WEB_FAKE") == "1",
            replay_dir=os.environ.get("MEDIVOICE_WEB_MIC_REPLAY") or None,
        )
        holder["backend"] = backend
        loop = asyncio.get_running_loop()
        backend.health.on_ble_reading(
            lambda reading: loop.call_soon_threadsafe(hub.publish, "ble", reading)
        )
        task = asyncio.create_task(_pump(backend))
        try:
            if on_ready is not None:
                on_ready()
            yield
        finally:
            task.cancel()
            await asyncio.to_thread(backend.shutdown)

    app = FastAPI(title="MediVoice Edge", lifespan=lifespan, docs_url=None, redoc_url=None)

    def be() -> WebBackend:
        return holder["backend"]

    @app.exception_handler(Busy)
    async def _busy(_req: Request, exc: Busy) -> JSONResponse:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=409)

    @app.exception_handler(ValueError)
    async def _bad(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    # ------------------------------------------------------------------ state
    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        return be().snapshot()

    @app.get("/api/history")
    async def history(after: int = 0) -> dict[str, Any]:
        # In a thread: a long session's first full read checks every turn for emergency
        # phrases (hundreds of ms), which must not stall the state stream.
        return {"items": await asyncio.to_thread(be().history, after)}

    @app.get("/api/stream")
    async def stream(request: Request) -> StreamingResponse:
        async def gen() -> AsyncIterator[str]:
            client = _Client()
            hub.clients.add(client)
            try:
                snap = be().snapshot()
                if hub.core is None:  # first listener: later snapshots are compared with this one
                    hub.core = state_core(snap)
                yield "retry: 1000\n\n" + _sse("state", snap)
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        await asyncio.wait_for(client.wake.wait(), timeout=KEEPALIVE_S)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    client.wake.clear()
                    out = client.take()
                    if out:
                        yield out
            finally:
                hub.clients.discard(client)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------ translation
    @app.post("/api/translate/record")
    async def record(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        stage = await asyncio.to_thread(be().record, str(body.get("action", "toggle")))
        return {"ok": True, "stage": stage}

    @app.post("/api/translate/text")
    async def translate_text(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        text = str(body.get("text", ""))
        stage = await asyncio.to_thread(be().translate_text, text)
        return {"ok": True, "stage": stage}

    @app.post("/api/translate/source")
    async def set_source(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        await asyncio.to_thread(be().set_source, str(body.get("text", "")))
        return {"ok": True}

    @app.post("/api/translate/direction")
    async def direction(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        d = await asyncio.to_thread(be().set_direction, body.get("direction"))
        return {"ok": True, "direction": d}

    @app.post("/api/translate/replay")
    async def replay() -> dict[str, Any]:
        ok, msg = await asyncio.to_thread(be().controller.play_verified_audio, run_async=True)
        return {"ok": ok, "message": msg}

    @app.post("/api/translate/confirm")
    async def confirm() -> dict[str, Any]:
        ok, msg = await asyncio.to_thread(be().controller.confirm_and_play_audio, run_async=True)
        return {"ok": ok, "message": msg}

    @app.post("/api/translate/stop_audio")
    async def stop_audio() -> dict[str, Any]:
        await asyncio.to_thread(be().controller.stop_audio)
        return {"ok": True}

    @app.post("/api/translate/cancel")
    async def cancel() -> dict[str, Any]:
        await asyncio.to_thread(be().controller.cancel_active_job, restart_worker=False)
        return {"ok": True}

    @app.post("/api/session/reset")
    async def reset() -> dict[str, Any]:
        await asyncio.to_thread(be().controller.reset_session)
        return {"ok": True}

    @app.post("/api/conversation/start")
    async def conv_start() -> dict[str, Any]:
        await asyncio.to_thread(be().conversation, True)
        return {"ok": True}

    @app.post("/api/conversation/stop")
    async def conv_stop() -> dict[str, Any]:
        await asyncio.to_thread(be().conversation, False)
        return {"ok": True}

    @app.post("/api/settings")
    async def settings(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        return {"ok": True, **(await asyncio.to_thread(be().settings, body))}

    @app.post("/api/settings/translation_mode")
    async def translation_mode(request: Request) -> dict[str, Any]:
        """{lang: "ko", mode: "fast" | "accurate"}: 409 until the pipeline offers modes."""
        body = _json_body(await request.body())
        mode = await asyncio.to_thread(
            be().set_translation_mode, str(body.get("lang", "ko")), str(body.get("mode", ""))
        )
        return {"ok": True, "mode": mode, "translation_modes": be().translation_modes()}

    @app.get("/api/pairs")
    async def pairs() -> dict[str, Any]:
        return {"pairs": be().pairs()}

    @app.post("/api/translate/pair")
    async def set_pair(request: Request) -> dict[str, Any]:
        """Select the active language pair ("vi-en" | "vi-zh" | "vi-ko") for every mode."""
        body = _json_body(await request.body())
        pid = await asyncio.to_thread(be().set_pair, str(body.get("pair", "")))
        return {"ok": True, "pair": pid, "pairs": be().pairs()}

    # ------------------------------------------------------------------ batch
    @app.post("/api/batch")
    async def batch_create(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        job = be().batch_create(str(body.get("lang", "auto")), bool(body.get("play", True)))
        return job.to_dict()

    def _job(batch_id: int) -> Any:
        job = be().batches.get(batch_id)
        if job is None:
            raise HTTPException(404, "Không tìm thấy loạt file.")
        return job

    @app.post("/api/batch/{batch_id}/file")
    async def batch_file(batch_id: int, request: Request, name: str = "audio.wav") -> dict[str, Any]:
        job = _job(batch_id)
        data = await request.body()
        if not data:
            raise HTTPException(400, "File rỗng.")
        row = job.add_file(Path(name).name or "audio.wav", data)
        be().mark_dirty()
        return {"ok": True, "index": row.index, "total": len(job.rows)}

    @app.post("/api/batch/{batch_id}/start")
    async def batch_start(batch_id: int) -> dict[str, Any]:
        job = _job(batch_id)
        be().batch_start(job)
        return job.summary()

    @app.post("/api/batch/{batch_id}/cancel")
    async def batch_cancel(batch_id: int) -> dict[str, Any]:
        job = _job(batch_id)
        job.cancel.set()
        be().controller.stop_audio()
        return job.summary()

    @app.get("/api/batch/{batch_id}")
    async def batch_get(batch_id: int) -> dict[str, Any]:
        return _job(batch_id).to_dict()

    @app.get("/api/batch/{batch_id}/csv")
    async def batch_csv(batch_id: int) -> Response:
        job = _job(batch_id)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(job.created))
        return Response(
            job.to_csv(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="medivoice_batch_{stamp}.csv"'},
        )

    # ----------------------------------------------------------------- health
    @app.get("/api/health/status")
    async def health_status() -> dict[str, Any]:
        return be().health.status()

    @app.post("/api/health/bp/read")
    async def health_read(request: Request) -> dict[str, Any]:
        data = await request.body()
        if not data:
            raise HTTPException(400, "Chưa có ảnh.")
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Ảnh quá lớn (tối đa 12 MB).")
        return await asyncio.to_thread(be().health.read_bp, data)

    @app.post("/api/health/classify")
    async def health_classify(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        try:
            s, d = float(body["systolic"]), float(body["diastolic"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, "Cần số huyết áp tâm thu và tâm trương.") from exc
        p = body.get("pulse")
        return be().health.classify(s, d, float(p) if p not in (None, "") else None)

    @app.post("/api/health/readings")
    async def health_add(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        kind = str(body.get("kind", "bp"))
        values = body.get("values") or {}
        if not isinstance(values, dict):
            raise HTTPException(400, "values phải là đối tượng.")
        if kind == "bp":
            try:
                s, d = int(values["systolic"]), int(values["diastolic"])
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(400, "Cần số huyết áp tâm thu và tâm trương.") from exc
            if not (50 <= s <= 260 and 30 <= d <= 160 and d < s):
                raise HTTPException(400, "Số đo nằm ngoài khoảng hợp lý (tâm thu 50–260, tâm trương 30–160, tâm trương nhỏ hơn tâm thu).")
            pulse = values.get("pulse")
            values = {"systolic": s, "diastolic": d}
            if pulse not in (None, ""):
                values["pulse"] = int(pulse)
        elif kind in ("hr", "pulse"):
            kind = "hr"  # src.health stores heart rate as kind "hr"
            try:
                bpm = int(values["bpm"])
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(400, "Cần số nhịp mạch.") from exc
            if not 30 <= bpm <= 220:
                raise HTTPException(400, "Nhịp mạch nằm ngoài khoảng hợp lý (30–220).")
            values = {"bpm": bpm}
            if isinstance(body.get("values", {}).get("quality"), (int, float)):
                values["quality"] = float(body["values"]["quality"])
        else:
            raise HTTPException(400, "Loại chỉ số không hỗ trợ.")
        # src.health.HealthStore accepts camera | ble | manual | rppg.
        source = {"upload": "camera", "camera_rppg": "rppg"}.get(str(body.get("source", "manual")), str(body.get("source", "manual")))
        if source not in ("camera", "ble", "manual", "rppg"):
            source = "manual"
        row = await asyncio.to_thread(be().health.add_reading, kind, values, source)
        return {"ok": True, "reading": row}

    @app.get("/api/health/readings")
    async def health_list(kind: str | None = None, limit: int = 200) -> dict[str, Any]:
        return {"items": await asyncio.to_thread(be().health.list_readings, kind, min(max(limit, 1), 500))}

    @app.get("/api/health/trend")
    async def health_trend(kind: str = "bp") -> dict[str, Any]:
        return await asyncio.to_thread(be().health.trend, kind)

    @app.post("/api/health/ble/scan")
    async def ble_scan() -> dict[str, Any]:
        h = be().health
        if not h.status()["ble_available"]:
            return {"ok": False, "devices": [], "message": "Bluetooth chưa sẵn sàng trên máy này."}
        return {"ok": True, "devices": await asyncio.to_thread(h.ble_scan, 6.0)}

    @app.post("/api/health/ble/connect")
    async def ble_connect(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        ok = await asyncio.to_thread(be().health.ble_connect, str(body.get("address", "")))
        return {"ok": ok}

    @app.post("/api/health/ble/disconnect")
    async def ble_disconnect() -> dict[str, Any]:
        await asyncio.to_thread(be().health.ble_disconnect)
        return {"ok": True}

    # ------------------------------------- learn (/api/learn/*: src/web/learn_routes.py)
    register_learn(app, be)
    # --------------------------------------------- clinical (summary, QR, emergency)
    register_clinical(app, be)
    # ------------------------------------------- Đoạn dài (long passage, one speaker)
    register_longform(app, be)
    # ----------------------------------------------- Xuất phiên (CSV / JSON export)
    register_session_export(app, be)
    register_board_camera(app)
    # ------------------------- Kí hiệu (MediaPipe assets + taught sign examples)
    register_sign(app, be)
    # Per-turn audio log routes exist only when the log itself is on (MEDIVOICE_AUDIO_LOG=1).
    if audio_log_enabled():
        register_translation_audio(app, be)
        register_translation_audio_local_export(app, be)

    # ----------------------------------------------------------------- system
    @app.get("/api/system")
    async def system() -> dict[str, Any]:
        return await asyncio.to_thread(be().system)

    @app.post("/api/system/reverify")
    async def reverify() -> dict[str, Any]:
        be().controller.reverify_models_async()
        return {"ok": True}

    # ------------------------------------------------------------ fake only
    @app.post("/api/fake/seed")
    async def fake_seed(request: Request) -> dict[str, Any]:
        """Fake mode only: fill the session with scripted turns (screenshots, UI work)."""
        backend = be()
        if not backend.fake:
            raise HTTPException(404)
        body = _json_body(await request.body())
        n = await asyncio.to_thread(
            backend.seed_fake_turns, int(body.get("turns", 6)), str(body.get("script", "default"))
        )
        return {"ok": True, "turns": n}

    # --------------------------------------------------------------- frontend
    @app.get("/{path:path}", include_in_schema=False)
    async def frontend(path: str) -> Response:
        if path.startswith("api/"):
            raise HTTPException(404)
        if not dist.is_dir():
            return Response(
                "<h1>MediVoice Edge</h1><p>Chưa có giao diện đã build (web/dist). Chạy: cd web &amp;&amp; pnpm install &amp;&amp; pnpm build</p>",
                media_type="text/html; charset=utf-8",
                status_code=503,
            )
        target = (dist / path).resolve()
        if path and target.is_file() and dist.resolve() in target.parents:
            headers = {"Cache-Control": "public, max-age=31536000, immutable"} if "/assets/" in f"/{path}" else {}
            return FileResponse(target, headers=headers)
        if path.startswith("assets/"):
            # A hashed file that is not in this build (the UI was rebuilt while a window stayed
            # open): a 404, not index.html under a script or stylesheet URL.
            raise HTTPException(404)
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-store"})

    app.state.holder = holder
    return app
