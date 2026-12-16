"""Start the MediVoice Edge web app: ``python -m src.web [--port 8765] [--fake] [--open]``.

--open launches Microsoft Edge in app mode (a window without browser chrome), falling back to
the default browser.

Start-up order (so the window is up as early as possible): the port is bound first and answers
with a small loading page; Edge is launched at once, in parallel with the Python imports and
the backend; when the real server is ready it takes the same listening socket over and the
loading page reloads itself into the app.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

# The page shown while the server starts. Same words and colours as the app's own
# "connecting" state (web/src/App.tsx); no external resource. It asks /api/pairs until the
# real server answers, then reloads the same address.
SPLASH_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="color-scheme" content="light">
<title>MediVoice Edge</title>
<style>
html,body{height:100%;margin:0}
body{display:grid;place-items:center;background:#edf2f8;color:#56657d;
font:15px/1.5 "Segoe UI",system-ui,sans-serif}
div{text-align:center;padding:26px}
strong{display:block;color:#3e4d66;font-size:16px;margin-bottom:4px}
</style>
</head>
<body>
<div role="status"><strong>Đang mở MediVoice Edge…</strong><span id="m">Máy chủ cục bộ đang khởi động.</span></div>
<script>
(function () {
  var refusedSince = 0;
  function again() { setTimeout(poll, 200); }
  function poll() {
    fetch("/api/pairs", { cache: "no-store" }).then(function (r) {
      refusedSince = 0;
      if (r.ok) location.reload(); else again();
    }).catch(function () {
      // Nothing answers on the port: the server process has stopped (or is switching over).
      if (!refusedSince) refusedSince = Date.now();
      if (Date.now() - refusedSince > 8000) {
        document.getElementById("m").textContent =
          "Máy chủ cục bộ đã dừng. Xem cửa sổ dòng lệnh MediVoice Edge rồi mở lại ứng dụng.";
      }
      again();
    });
  }
  poll();
})();
</script>
</body>
</html>
""".encode("utf-8")


class Splash:
    """Owns the app's listening socket from the first moment and answers on it until the real
    server takes the socket over: the loading page for a page address, 503 for /api/... and
    for files. One short thread per connection (a browser may open idle connections)."""

    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.sock.bind((host, port))
            self.sock.listen(128)
        except OSError:
            self.sock.close()
            raise
        self.port = int(self.sock.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="medivoice-splash", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self.sock.settimeout(0.05)
        while not self._stop.is_set():
            try:
                conn, _addr = self.sock.accept()
            except (socket.timeout, TimeoutError, BlockingIOError):
                continue
            except OSError:
                break
            threading.Thread(target=self._answer, args=(conn,), daemon=True).start()

    @staticmethod
    def _answer(conn: socket.socket) -> None:
        try:
            conn.settimeout(2.0)
            data = b""
            while b"\r\n\r\n" not in data and len(data) < 16384:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            if not data:
                return
            parts = data.split(b"\r\n", 1)[0].decode("latin-1").split(" ")
            path = (parts[1] if len(parts) > 1 else "/").split("?", 1)[0]
            if path.startswith("/api/") or "." in path.rsplit("/", 1)[-1]:
                status, ctype, body = "503 Service Unavailable", "application/json", b'{"ok": false, "message": "starting"}'
            else:
                status, ctype, body = "200 OK", "text/html; charset=utf-8", SPLASH_HTML
            head = (
                f"HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                "Cache-Control: no-store\r\nConnection: close\r\n\r\n"
            )
            conn.sendall(head.encode("latin-1") + (b"" if parts[0] == "HEAD" else body))
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def stop(self) -> None:
        """Stop answering (the socket stays open and listening for whoever takes it over)."""
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join(2.0)

    def close(self) -> None:
        self.stop()
        try:
            self.sock.close()
        except OSError:
            pass


def _edge_path() -> str | None:
    found = shutil.which("msedge")
    if found:
        return found
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            p = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.is_file():
                return str(p)
    return None


def _dist() -> dict[str, Path]:
    """MEDIVOICE_WEB_DIST serves another build of the UI instead of web/dist."""
    d = os.environ.get("MEDIVOICE_WEB_DIST", "").strip()
    return {"dist": Path(d).resolve()} if d else {}


def _open_window(url: str) -> None:
    """Open the UI now: the port already answers (loading page first, then the app)."""
    edge = _edge_path()
    if edge:
        profile = Path(os.environ.get("LOCALAPPDATA", ".")) / "MediVoiceEdge" / "edge-profile"
        try:
            subprocess.Popen([
                edge,
                f"--app={url}",
                f"--user-data-dir={profile}",
                "--window-size=1440,900",
                "--no-first-run",
                "--disable-features=Translate",
            ])
            return
        except OSError:
            pass
    webbrowser.open(url)


def _who_answers(url: str) -> str:
    """What is on the port: "running" (a MediVoice server), "starting" (its loading page) or
    "other" (something else, or nothing that speaks HTTP)."""
    try:
        with urllib.request.urlopen(url + "api/pairs", timeout=2.0):
            return "running"
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(200)
        except Exception:
            body = b""
        return "starting" if exc.code == 503 and b'"starting"' in body else "other"
    except Exception:
        return "other"


def _lan_addresses() -> list[str]:
    """IPv4 addresses other devices can reach (no network access: reads local interfaces)."""
    import socket  # noqa: PLC0415

    found: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in found:
                found.append(ip)
    except OSError:
        pass
    return found or ["<địa-chỉ-IP-của-máy>"]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = argparse.ArgumentParser(prog="python -m src.web")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MEDIVOICE_WEB_PORT", "8765")))
    ap.add_argument("--fake", action="store_true", help="scripted pipeline, no models (UI work only)")
    ap.add_argument("--open", action="store_true", help="open the UI in Edge app mode")
    ap.add_argument("--mic-replay", metavar="DIR", help="real models, but the microphone replays the WAV files in DIR (testing)")
    ap.add_argument(
        "--lan",
        action="store_true",
        default=os.environ.get("MEDIVOICE_WEB_LAN") == "1",
        help="also accept the touch tablet / big screen on the device's own Wi-Fi (binds 0.0.0.0). "
        "Only on a closed network: the UI has no login.",
    )
    args = ap.parse_args(argv)
    if args.fake:
        os.environ["MEDIVOICE_WEB_FAKE"] = "1"
    if args.mic_replay:
        os.environ["MEDIVOICE_WEB_MIC_REPLAY"] = str(Path(args.mic_replay).resolve())

    url = f"http://127.0.0.1:{args.port}/"
    # Taking the port is the "already running?" test: instant when it is free (asking a closed
    # port over HTTP costs a full second on Windows).
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    try:
        splash = Splash(args.port, host)
    except OSError:
        who = _who_answers(url)
        if who == "other":
            print(f"[MediVoice Web] Cổng {args.port} đang được chương trình khác dùng. Đặt MEDIVOICE_WEB_PORT sang cổng khác.", flush=True)
            return 1
        # Second double-click: just bring up a window on the instance that owns the port.
        print(f"[MediVoice Web] Đã chạy sẵn ở {url}", flush=True)
        if args.open:
            _open_window(url)
        return 0

    mode = "GIẢ LẬP (không chạy model)" if os.environ.get("MEDIVOICE_WEB_FAKE") == "1" else "model offline thật"
    print(f"[MediVoice Web] {url} · {mode}", flush=True)
    if args.lan:
        for ip in _lan_addresses():
            print(f"[MediVoice Web] Máy tính bảng / màn hình lớn: http://{ip}:{args.port}/  ·  phụ đề: http://{ip}:{args.port}/?view=stage", flush=True)
    if args.open:
        # In parallel with the imports and the backend below: the window shows the loading page.
        threading.Thread(target=_open_window, args=(url,), daemon=True).start()
    try:
        import uvicorn  # noqa: PLC0415

        from src.web.server import create_app  # noqa: PLC0415

        # on_ready runs when the backend exists, just before uvicorn starts accepting on the
        # same socket: connections made in between wait in the listen queue.
        config = uvicorn.Config(
            create_app(on_ready=splash.stop, **_dist()), host=host, port=args.port, log_level="warning", access_log=False
        )
        server = uvicorn.Server(config)
        server.run(sockets=[splash.sock])
        if not server.started:
            return 3  # uvicorn's STARTUP_FAILURE, as uvicorn.run() would exit
    finally:
        splash.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
