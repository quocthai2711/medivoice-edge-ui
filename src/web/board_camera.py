"""On-demand, local-page preview of the RB3 CSI camera."""

import asyncio
import logging
import platform
import shutil
import signal
import subprocess
from functools import lru_cache
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, StreamingResponse


log = logging.getLogger(__name__)
BOUNDARY = "medivoice-rb3-frame"
DELIMITER = b"--" + BOUNDARY.encode() + b"\r\n"
HEADERS = {"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"}


def _loopback_origin(url: str) -> tuple[str, str, int] | None:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return parsed.scheme, parsed.hostname, port if port is not None else (443 if parsed.scheme == "https" else 80)


def _require_local_page(request: Request) -> None:
    origin = _loopback_origin(str(request.url))
    site = request.headers.get("sec-fetch-site")
    senders = request.headers.getlist("origin") + request.headers.getlist("referer")
    if (
        origin is None
        or site not in {None, "same-origin"}
        or (not senders and site != "same-origin")
        or any(_loopback_origin(sender) != origin for sender in senders)
    ):
        raise HTTPException(403, "Chỉ trang MediVoice đang mở trên localhost được phép dùng camera.")


@lru_cache(maxsize=1)
def _available() -> bool:
    if platform.machine().lower() not in {"aarch64", "arm64"} or not shutil.which("gst-launch-1.0"):
        return False
    try:
        return subprocess.run(
            ["gst-inspect-1.0", "--exists", "qtiqmmfsrc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


async def _read_frame(reader: asyncio.StreamReader) -> bytes:
    # multipartmux reports the exact frame length, including embedded JPEG metadata.
    await reader.readuntil(DELIMITER)
    header = await reader.readuntil(b"\r\n\r\n")
    fields = {}
    for line in header[:-4].split(b"\r\n"):
        key, _, value = line.partition(b":")
        fields[key.lower()] = value.strip()
    length = int(fields.get(b"content-length", b"0"))
    if fields.get(b"content-type") != b"image/jpeg" or not 4 <= length <= 4 * 1024 * 1024:
        raise ValueError("Invalid GStreamer JPEG header")
    frame = await reader.readexactly(length)
    if not frame.startswith(b"\xff\xd8") or not frame.endswith(b"\xff\xd9"):
        raise ValueError("Invalid GStreamer JPEG frame")
    return DELIMITER + header + frame + b"\r\n"


async def _first_frame(reader, request):
    pending = asyncio.create_task(_read_frame(reader))
    try:
        async with asyncio.timeout(12):
            while not pending.done():
                await asyncio.wait((pending,), timeout=0.25)
                if not pending.done() and await request.is_disconnected():
                    raise HTTPException(499, "Đã đóng cửa sổ xem trước.")
            return pending.result()
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


async def _release(process, lock: asyncio.Lock) -> None:
    # StreamingResponse cancels on disconnect. Always drain and reap gst-launch
    # before allowing the next tab to acquire the sensor.
    with anyio.CancelScope(shield=True):
        try:
            if process is None:
                return
            if process.returncode is None:
                try:
                    process.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
            try:
                await asyncio.wait_for(process.communicate(), timeout=2)
            except asyncio.TimeoutError:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                await process.communicate()
        finally:
            lock.release()


class _CameraPreview(StreamingResponse):
    def __init__(self, process, lock, first_frame, binary_stream):
        self.process = process
        self.lock = lock
        super().__init__(
            self.frames(first_frame),
            media_type=(
                "application/octet-stream" if binary_stream else f"multipart/x-mixed-replace; boundary={BOUNDARY}"
            ),
            headers={**HEADERS, "Vary": "Accept"},
        )

    async def frames(self, first_frame):
        yield first_frame
        try:
            while True:
                yield await asyncio.wait_for(_read_frame(self.process.stdout), timeout=6)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError):
            log.warning("RB3 camera preview stopped receiving JPEG frames")

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _release(self.process, self.lock)


def register(app: FastAPI) -> None:
    camera = asyncio.Lock()

    @app.get("/api/board-camera/status")
    def camera_status(request: Request):
        _require_local_page(request)
        return JSONResponse({"available": _available()}, headers=HEADERS)

    @app.get("/api/board-camera/stream.mjpg")
    async def camera_stream(request: Request):
        _require_local_page(request)
        if not await run_in_threadpool(_available):
            raise HTTPException(503, "Bộ điều khiển camera RB3 chưa sẵn sàng.")
        # Switching screens can open the new preview while the previous sensor
        # session is still processing its final buffers.
        try:
            await asyncio.wait_for(camera.acquire(), timeout=2.5)
        except asyncio.TimeoutError:
            raise HTTPException(409, "Camera RB3 đang được dùng. Hãy đóng cửa sổ xem trước khác.") from None
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                "gst-launch-1.0", "-q", "-e", "qtiqmmfsrc", "camera=0",
                "!", "video/x-raw,format=NV12,width=1280,height=720,framerate=30/1",
                "!", "jpegenc", "quality=82", "!", "multipartmux", f"boundary={BOUNDARY}",
                "!", "fdsink", "fd=1", "sync=false",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            first = await _first_frame(process.stdout, request)
            binary_stream = request.headers.getlist("accept") == ["application/octet-stream"]
            return _CameraPreview(process, camera, first, binary_stream)
        except BaseException as exc:
            await _release(process, camera)
            if isinstance(exc, (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError)):
                log.warning("RB3 camera could not start: %s", type(exc).__name__)
                raise HTTPException(503, "Camera RB3 chưa gửi được hình. Kiểm tra kết nối camera rồi thử lại.") from exc
            raise
