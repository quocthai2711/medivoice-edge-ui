"""Capture the UI screenshots in docs/submission/ui/ from the FAKE backend (no models).

Usage (from the repo root):
    .venv\\Scripts\\python.exe web\\tools\\capture_screens.py [--port 8790] [--out docs\\submission\\ui]

Starts ``python -m src.web --fake`` on its own port, fills the session with scripted turns
(POST /api/fake/seed), then renders each screen with headless Microsoft Edge in the UI's
``?static=1`` mode (one snapshot instead of the live stream, so the page finishes loading).
Every screenshot shows the "CHẾ ĐỘ GIẢ LẬP" label: the sentences and numbers are synthetic.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def edge() -> str:
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            p = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.is_file():
                return str(p)
    found = shutil.which("msedge")
    if not found:
        sys.exit("Microsoft Edge not found")
    return found


def call(base: str, path: str, body: object | None = None, raw: bytes | None = None, timeout: float = 120) -> dict:
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None or body is not None else "GET")
    if raw is not None:
        req.add_header("Content-Type", "application/octet-stream")
    elif body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


ONLY: set[str] = set()


def shot(url: str, out: Path, size: tuple[int, int], profile: Path, budget_ms: int = 10000) -> None:
    if ONLY and not any(key in out.name for key in ONLY):
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            edge(),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            f"--user-data-dir={profile}",
            f"--window-size={size[0]},{size[1]}",
            f"--virtual-time-budget={budget_ms}",
            f"--screenshot={out}",
            url,
        ],
        check=False,
        timeout=90,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(("ok   " if out.is_file() else "FAIL ") + out.name, flush=True)


def wav_bytes(seconds: float = 2.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        t = np.arange(int(16000 * seconds)) / 16000
        w.writeframes((np.sin(2 * np.pi * 200 * t) * 3000).astype(np.int16).tobytes())
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--out", default=str(ROOT / "docs" / "submission" / "ui"))
    ap.add_argument("--only", nargs="*", default=[], help="file-name prefixes to (re)capture, e.g. 02 04")
    args = ap.parse_args()
    ONLY.update(args.only)
    out = Path(args.out)
    base = f"http://127.0.0.1:{args.port}"
    env = dict(
        os.environ,
        PYTHONIOENCODING="utf-8",
        MEDIVOICE_WEB_FAKE="1",
        # A clean settings file (Việt ⇄ Anh, auto-play, female voice) and a slow fake pair
        # load, so the "Đang nạp" state can be photographed.
        MEDIVOICE_WEB_SETTINGS=str(Path(tempfile.gettempdir()) / f"mv-capture-settings-{time.time_ns()}.json"),
        MEDIVOICE_FAKE_PAIR_LOAD_S="8",
    )
    server = subprocess.Popen([sys.executable, "-m", "src.web", "--fake", "--port", str(args.port)], cwd=ROOT, env=env)
    profile = Path(tempfile.mkdtemp(prefix="mv-edge-shot-"))
    try:
        for _ in range(100):
            try:
                call(base, "/api/pairs", timeout=2)
                break
            except Exception:
                time.sleep(0.3)
        D, S = (1440, 900), (1366, 768)

        # Batch first (the session must be idle), three synthetic WAV files.
        job = call(base, "/api/batch", {"lang": "auto", "play": True})
        for name in ("btc_vi_001.wav", "btc_en_002.wav", "btc_vi_003.wav"):
            call(base, f"/api/batch/{job['id']}/file?name={name}", raw=wav_bytes())
        call(base, f"/api/batch/{job['id']}/start", {})
        for _ in range(120):
            if call(base, f"/api/batch/{job['id']}")["state"] != "running":
                break
            time.sleep(0.5)
        shot(f"{base}/?static=1&mode=single&tab=files#/dich", out / "03_tung_cau_nap_file.png", D, profile)

        # Conversation: 13 scripted turns (last one blocked by the safety gate).
        call(base, "/api/session/reset", {})
        call(base, "/api/fake/seed", {"turns": 13})
        shot(f"{base}/?static=1&mode=conversation#/dich", out / "02_hoi_thoai_lien_tuc.png", D, profile)
        shot(f"{base}/?static=1&mode=conversation#/dich", out / "08_hoi_thoai_1366x768.png", S, profile)
        call(base, "/api/conversation/start", {})
        time.sleep(7)
        shot(f"{base}/?static=1&mode=conversation#/dich", out / "02b_hoi_thoai_dang_nghe.png", D, profile)
        call(base, "/api/conversation/stop", {})
        time.sleep(4)

        # One sentence at a time: 6 turns, the last one with an advisory warning.
        call(base, "/api/session/reset", {})
        call(base, "/api/fake/seed", {"turns": 6})
        shot(f"{base}/?static=1&mode=single#/dich", out / "01_tung_cau.png", D, profile)
        shot(f"{base}/?static=1&mode=single#/dich", out / "07_tung_cau_1366x768.png", S, profile)

        shot(f"{base}/?static=1#/suc-khoe", out / "04_suc_khoe_tram_xa.png", D, profile)
        shot(f"{base}/?static=1#/hoc", out / "05_hoc_cau_co_ban.png", D, profile)
        shot(f"{base}/?static=1#/cai-dat", out / "06_cai_dat.png", D, profile)
        shot(f"{base}/?static=1#/cai-dat", out / "06b_cai_dat_1366x768.png", S, profile)

        # Việt ⇄ Hàn chosen in Cài đặt: the models load (fake: 8 s), then the same flows.
        call(base, "/api/translate/pair", {"pair": "vi-ko"})
        shot(f"{base}/?static=1#/cai-dat", out / "17_cai_dat_dang_nap_viet_han.png", D, profile, budget_ms=1500)
        for _ in range(60):
            if all(p["status"] != "loading" for p in call(base, "/api/pairs")["pairs"]):
                break
            time.sleep(0.5)
        call(base, "/api/session/reset", {})
        call(base, "/api/fake/seed", {"turns": 6})
        shot(f"{base}/?static=1&mode=single#/dich", out / "18_tung_cau_viet_han.png", D, profile)
        shot(f"{base}/?static=1&mode=conversation#/dich", out / "19_hoi_thoai_viet_han_1366x768.png", S, profile)
        call(base, "/api/translate/pair", {"pair": "vi-en"})
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(profile, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
