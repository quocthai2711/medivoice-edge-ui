"""Screenshots + a sample PDF of the clinical features from the FAKE backend (no models).

Usage (repo root):
    .venv\\Scripts\\python.exe web\\tools\\capture_clinical.py [--port 8791] [--out docs\\submission\\ui]

Drives headless Microsoft Edge over the DevTools protocol (a tiny built-in WebSocket client,
no extra package): the visit summary sheet, its print layout (print media emulated) and a PDF
printed by Edge itself (Page.printToPDF = what "Lưu dưới dạng PDF" produces), the QR codes
(decoded back from the screenshot with OpenCV), and the emergency alert. Everything shows the
"GIẢ LẬP" label: the sentences are scripted.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "web" / "tools"))
from capture_screens import call, edge  # noqa: E402


class CDP:
    """Minimal DevTools client: one page target, text frames only."""

    def __init__(self, ws_url: str) -> None:
        u = urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname, u.port), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (
                f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.sock.recv(1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError(head.decode(errors="replace"))
        self.next_id = 0

    def _send(self, text: str) -> None:
        data = text.encode()
        mask = os.urandom(4)
        n = len(data)
        header = bytes([0x81])
        if n < 126:
            header += bytes([0x80 | n])
        elif n < 65536:
            header += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            header += bytes([0x80 | 127]) + struct.pack(">Q", n)
        self.sock.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("devtools closed")
            buf += chunk
        return bytes(buf)

    def _recv(self) -> str:
        message = bytearray()
        while True:
            b0, b1 = self._exact(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._exact(8))[0]
            payload = self._exact(n)
            message += payload
            if b0 & 0x80:
                return message.decode()

    def call(self, method: str, **params):
        self.next_id += 1
        mid = self.next_id
        self._send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(self._recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def eval(self, expr: str):
        return self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True).get("result", {}).get("value")


def open_page(port: int) -> CDP:
    for _ in range(100):
        try:
            targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2).read())
            pages = [t for t in targets if t.get("type") == "page"]
            if pages:
                return CDP(pages[0]["webSocketDebuggerUrl"])
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("Edge DevTools did not start")


def goto(cdp: CDP, url: str, size: tuple[int, int], wait: float = 2.5) -> None:
    cdp.call("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=1, mobile=False)
    cdp.call("Emulation.setEmulatedMedia", media="screen")
    cdp.call("Page.navigate", url=url)
    time.sleep(wait)


def shot(cdp: CDP, out: Path, clip: dict | None = None, full: bool = False) -> Path:
    params: dict = {"format": "png"}
    if clip:
        params["clip"] = {**clip, "scale": 1}
    if full:
        params["captureBeyondViewport"] = True
    data = cdp.call("Page.captureScreenshot", **params)["data"]
    out.write_bytes(base64.b64decode(data))
    print("ok  ", out.name, flush=True)
    return out


def rect(cdp: CDP, selector: str) -> dict:
    return cdp.eval(
        f"(() => {{ const r = document.querySelector({json.dumps(selector)}).getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; })()"
    )


def decode_qr_png(path: Path) -> list[str]:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    ok, texts, _pts, _ = cv2.QRCodeDetectorAruco().detectAndDecodeMulti(img)
    return [t for t in (texts if ok else []) if t]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--devtools-port", type=int, default=9341)
    ap.add_argument("--out", default=str(ROOT / "docs" / "submission" / "ui"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MEDIVOICE_WEB_FAKE="1", MEDIVOICE_WEB_SETTINGS=str(Path(tempfile.gettempdir()) / f"mv-capture-settings-{time.time_ns()}.json"))
    server = subprocess.Popen([sys.executable, "-m", "src.web", "--fake", "--port", str(args.port)], cwd=ROOT, env=env)
    profile = Path(tempfile.mkdtemp(prefix="mv-edge-cdp-"))
    browser = None
    try:
        for _ in range(100):
            try:
                call(base, "/api/pairs", timeout=2)
                break
            except Exception:
                time.sleep(0.3)
        browser = subprocess.Popen(
            [edge(), "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={profile}",
             f"--remote-debugging-port={args.devtools_port}", "--window-size=1440,900", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        cdp = open_page(args.devtools_port)
        cdp.call("Page.enable")
        D, S = (1440, 900), (1366, 768)

        # A visit without the emergency sentence: the summary sheet on its own.
        call(base, "/api/session/reset", {})
        call(base, "/api/fake/seed", {"turns": 8, "script": "visit"})
        goto(cdp, f"{base}/?static=1&mode=conversation&summary=session#/dich", D, 3.5)
        shot(cdp, out / "20_phieu_tom_tat.png")
        cdp.eval("document.querySelector('.paper-qr').scrollIntoView({block: 'center'}); 0")
        time.sleep(0.8)
        r = rect(cdp, ".paper-qr")
        pad = 24
        clip = {"x": max(0, r["x"] - pad), "y": max(0, r["y"] - pad), "width": r["width"] + 2 * pad, "height": r["height"] + 2 * pad}
        qr_png = shot(cdp, out / "22_phieu_tom_tat_qr.png", clip=clip)
        decoded = decode_qr_png(qr_png)
        expected = cdp.eval("Array.from(document.querySelectorAll('.qr-img')).length")
        print(f"     QR codes on the sheet: {expected}; decoded from the screenshot: {len(decoded)}")
        for text in decoded:
            print("     ---\n     " + text.replace("\n", "\n     "))
        goto(cdp, f"{base}/?static=1&mode=conversation&summary=session#/dich", S, 3.5)
        shot(cdp, out / "23_phieu_tom_tat_1366x768.png")

        # Print layout: the same page with print media, A4 paper width (210 mm ~ 794 px).
        goto(cdp, f"{base}/?static=1&mode=conversation&summary=session#/dich", (794, 1123), 3.5)
        cdp.call("Emulation.setEmulatedMedia", media="print")
        time.sleep(0.6)
        height = int(cdp.eval("document.documentElement.scrollHeight"))
        cdp.call("Emulation.setDeviceMetricsOverride", width=794, height=max(1123, height), deviceScaleFactor=1, mobile=False)
        time.sleep(0.4)
        shot(cdp, out / "21_phieu_tom_tat_ban_in.png")
        pdf = cdp.call("Page.printToPDF", printBackground=True, preferCSSPageSize=True)["data"]
        (out / "phieu_tom_tat_mau_GIA_LAP.pdf").write_bytes(base64.b64decode(pdf))
        print("ok   phieu_tom_tat_mau_GIA_LAP.pdf", flush=True)

        # Emergency alert: the visit's last sentence ("Help! ... can't breathe!").
        call(base, "/api/session/reset", {})
        call(base, "/api/fake/seed", {"turns": 9, "script": "visit"})
        # ?static=1 freezes motion: the frame is captured at full red rather than mid-pulse.
        goto(cdp, f"{base}/?static=1&mode=conversation#/dich", D, 3.0)
        shot(cdp, out / "24_canh_bao_cap_cuu.png")
        goto(cdp, f"{base}/?static=1&mode=conversation#/dich", S, 3.0)
        shot(cdp, out / "25_canh_bao_cap_cuu_1366x768.png")
    finally:
        if browser is not None:
            browser.terminate()
            try:
                browser.wait(10)
            except subprocess.TimeoutExpired:
                browser.kill()
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(profile, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
