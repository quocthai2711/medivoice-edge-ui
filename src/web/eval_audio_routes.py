"""Field evaluation on the device microphone, using the web app's active model worker."""

from __future__ import annotations

import csv
import re
import tempfile
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

from src.eval import ovac_eval as ev

SESSION_ID = re.compile(r"session_\d{8}_\d{6}_[a-zA-Z0-9_-]+")
TURN_ID = re.compile(r"MIC_\d{4,}")
NO_STORE = {"Cache-Control": "no-store"}


class _Navigation:
    """Add the field-testing link to both shipped SPA builds without changing their assets."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["method"] != "GET" or scope["path"] not in ("/", "/index.html"):
            await self.app(scope, receive, send)
            return
        start = None
        chunks = []

        async def add_link(message: dict) -> None:
            nonlocal start
            if message["type"] == "http.response.start" and message["status"] == 200:
                headers = dict(message["headers"])
                if headers.get(b"content-type", b"").startswith(b"text/html") and b"content-encoding" not in headers:
                    start = message
                    return
            if start and message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body"):
                    body = b"".join(chunks).replace(b"</body>", b'<script src="/api/eval-audio/nav.js" defer></script></body>', 1)
                    headers = [(k, v) for k, v in start["headers"] if k not in (b"content-length", b"etag", b"cache-control")]
                    await send({**start, "headers": headers + [(b"cache-control", b"no-store"), (b"content-length", str(len(body)).encode())]})
                    await send({"type": "http.response.body", "body": body})
                return
            await send(message)

        # FileResponse uses ordinary body events for the small shell, including on servers with pathsend.
        extensions = dict(scope.get("extensions", {}))
        extensions.pop("http.response.pathsend", None)
        await self.app({**scope, "extensions": extensions}, receive, add_link)


NAV_JS = """
(() => {
  const link = document.createElement('a');
  link.href = '/eval-audio';
  link.className = 'nav-item';
  link.setAttribute('aria-label', 'Eval Mode · Log âm thanh');
  link.innerHTML = '<span aria-hidden="true">♫</span><span class="nav-text">Eval Mode<small>Log âm thanh</small></span>';
  const place = () => {
    const nav = document.querySelector('.rail .nav, nav.nav');
    if (nav) { link.style.cssText='text-decoration:none;color:inherit'; nav.append(link); return true; }
    return false;
  };
  if (!place()) {
    link.style.cssText='position:fixed;bottom:12px;right:16px;z-index:1000;color:#fff;background:#0a605c;padding:8px 14px;border-radius:6px;text-decoration:none';
    document.body.append(link);
    const observer = new MutationObserver(() => { if (place()) observer.disconnect(); });
    observer.observe(document.body, {childList:true, subtree:true});
  }
})();
"""


def register_audio_eval(app: FastAPI, be: Callable[[], Any]) -> None:
    app.add_middleware(_Navigation)
    lock = threading.RLock()
    active = ""
    phase = "idle"
    stop = threading.Event()
    exporting: set[str] = set()

    def root() -> Path:
        return Path(be().project_root) / "logs" / "eval_audio"

    def session_path(name: str) -> Path:
        folder = root() / name
        if (not SESSION_ID.fullmatch(name) or not folder.is_dir() or folder.is_symlink()
                or folder.resolve().parent != root().resolve()):
            raise HTTPException(404, "Không tìm thấy phiên Eval Mode.")
        return folder

    def require_operator(request: Request) -> None:
        if request.headers.get("X-MediVoice-Eval") != "1":
            raise HTTPException(403, "Thao tác này cần thực hiện từ giao diện Eval Mode.")
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            raise HTTPException(403, "Nguồn yêu cầu không hợp lệ.")

    def state(name: str = "") -> dict:
        backend = be()
        with lock:
            folders = sorted((p for p in root().glob("session_*") if p.is_dir() and not p.is_symlink()
                              and SESSION_ID.fullmatch(p.name)), key=lambda p: p.stat().st_mtime_ns, reverse=True)
            names = [p.name for p in folders]
            selected = name or active or (names[0] if names else "")
            records = []
            if selected:
                folder = session_path(selected)
                with (folder / "result.csv").open(encoding="utf-8", newline="") as source:
                    for row in csv.DictReader(source):
                        if TURN_ID.fullmatch(row["id"] or "") and row.get("status") in ev.STATUSES:
                            file = row["id"] + ".wav"
                            records.append({**row, "input": (folder / "input_audio" / file).is_file(),
                                            "output": (folder / "output_audio" / file).is_file()})
            mode = "fake" if backend.fake else "replay" if backend.mic_replay else "live"
            pair = tuple(backend.controller.language_pair)
            directions = [key for key, langs in ev.DIRECTIONS.items() if langs in (pair, pair[::-1])]
            return {"session": selected or None, "sessions": names, "directions": directions, "mode": mode,
                    "phase": phase if selected == active else "idle", "turns": records}

    def update_phase(new: str) -> None:
        nonlocal phase
        with lock:
            phase = new

    @app.get("/eval-audio", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(Path(__file__).with_name("eval_audio.html"), media_type="text/html", headers=NO_STORE)

    @app.get("/api/eval-audio/nav.js", include_in_schema=False)
    def navigation() -> Response:
        return Response(NAV_JS, media_type="text/javascript", headers=NO_STORE)

    @app.get("/api/eval-audio/state")
    def snapshot(session: str = "") -> dict:
        return state(session)

    @app.post("/api/eval-audio/session")
    def new_session(request: Request) -> dict:
        require_operator(request)
        with lock:
            if active:
                raise HTTPException(409, "Đợi lượt ghi hiện tại kết thúc.")
            return state(ev.create_microphone_session(root()).name)

    @app.post("/api/eval-audio/turn")
    def record(request: Request, session: str, direction: str) -> dict:
        nonlocal active
        require_operator(request)
        backend = be()
        with lock:
            snap = state(session)
            if snap["mode"] != "live":
                raise HTTPException(409, "Mở MediVoice ở chế độ microphone thật để ghi log.")
            if active or session in exporting:
                raise HTTPException(409, "Đang ghi hoặc xuất phiên này.")
            if direction not in snap["directions"]:
                raise HTTPException(400, "Chọn chiều dịch của cặp ngôn ngữ đang mở trong ứng dụng.")
            folder = session_path(session)
            used = [r["id"] for r in snap["turns"]]
            used += [p.stem for sub in ("input_audio", "output_audio") for p in (folder / sub).glob("MIC_*.wav")]
            next_id = 1 + max((int(i[4:]) for i in used if TURN_ID.fullmatch(i)), default=0)
            active = session
            stop.clear()
        try:
            if backend.controller.state.stage in ("PLAYING_TTS", "SYNTHESIZING_TTS", "LOADING_TTS"):
                raise HTTPException(409, "Đợi ứng dụng phát xong bản dịch trước.")
            with backend.guard.hold("Eval Mode"):
                with closing(ev.Log(folder / "log.txt")) as log, closing(ev.ResultWriter(folder / "result.csv")) as writer:
                    pipe = ev.Pipeline(log, client=backend.controller.client)
                    ev.process_microphone_turn(pipe, folder, f"MIC_{next_id:04d}", direction, writer, log,
                                               stop=stop, phase=update_phase, shared_client=True)
        finally:
            with lock:
                active = ""
                update_phase("idle")
        return state(session)

    @app.post("/api/eval-audio/stop")
    def stop_recording(request: Request, session: str) -> dict:
        require_operator(request)
        with lock:
            if active == session and phase == "recording":
                stop.set()
            return state(session)

    @app.get("/api/eval-audio/wav")
    def wav(session: str, turn: str, source: str) -> FileResponse:
        if not TURN_ID.fullmatch(turn) or source not in ("input", "output"):
            raise HTTPException(400, "File âm thanh không hợp lệ.")
        folder = session_path(session)
        path = folder / (source + "_audio") / (turn + ".wav")
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(folder):
            raise HTTPException(404, "Lượt này chưa có file âm thanh đó.")
        return FileResponse(path, media_type="audio/wav", headers=NO_STORE)

    @app.get("/api/eval-audio/export")
    def export(session: str) -> FileResponse:
        from src.eval.export_audio import export_session

        folder = session_path(session)
        with lock:
            if active == session or session in exporting:
                raise HTTPException(409, "Đợi lượt ghi hoặc xuất hiện tại kết thúc.")
            exporting.add(session)
        temp = tempfile.TemporaryDirectory(prefix="medivoice_eval_")
        try:
            dest = export_session(folder, Path(temp.name) / (session + ".zip"))
            return FileResponse(dest, media_type="application/zip", filename=dest.name, headers=NO_STORE,
                                background=BackgroundTask(temp.cleanup))
        except BaseException:
            temp.cleanup()
            raise
        finally:
            with lock:
                exporting.discard(session)
