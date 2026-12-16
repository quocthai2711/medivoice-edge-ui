"""Capture the "Học câu cơ bản" screenshots (docs/submission/ui/*_hoc_*.png) from the FAKE backend.

Usage (from the repo root; run it after capture_screens.py, which also writes 05_hoc_cau_co_ban.png):
    .venv\\Scripts\\python.exe web\\tools\\capture_learn_screens.py [--port 8792] [--out docs\\submission\\ui]
    ... --base http://127.0.0.1:8793    use a FAKE server that is already running (its learning
                                        progress is replaced by the demo seed) instead of starting one

Starts ``python -m src.web --fake`` on its own port with a throw-away progress file, fills it with
the scripted two-week demo (POST /api/learn/fake/seed) and a few interpreter turns, then drives
headless Microsoft Edge over the DevTools protocol (stdlib-only WebSocket client below) through
the learning module and saves PNGs:

    05_hoc_cau_co_ban.png            Hôm nay: goal, streak, level, the one next action
    10_hoc_cham_diem.png             a spoken answer scored (Mandarin: pinyin under each character)
    11_hoc_cham_diem_1366x768.png    a dictation typed in pinyin without tones: the tone hints
    12_hoc_xong_bai.png              the end of a lesson: score, stars, XP, what to look at again
    13_hoc_tieng_han.png             Korean: matching phrases with their meanings, checked
    14_hoc_do_nhanh.png              Kiểm tra nhanh: a choice checked by the server
    15_hoc_tien_do.png               Tiến độ: activity, skills, missed words, level
    16_hoc_lo_trinh_1366x768.png     Lộ trình: units, lessons and their states
    16b_hoc_tu_vung.png              Từ vựng: a topic, a word with its example sentences
    16c_hoc_dong_vai.png             Hội thoại: role-play, the conversation so far
    16d_hoc_cau_cua_toi.png          Câu của tôi: saved phrases and the interpreter's turns
    16e_hoc_nguoi_hoc.png            Người học: profiles, daily goal

Every screenshot shows the "CHẾ ĐỘ GIẢ LẬP" label: recognised text, scores, pace and timings are
synthetic. Answers are worked out from the phrasebook; the two listening-choice kinds cannot be
(nothing on the page gives the answer away), so the script picks the first option there and the
lesson result is whatever that gives.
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

ROOT = Path(__file__).resolve().parents[2]
D = (1440, 900)
S = (1366, 768)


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


def call(base: str, path: str, body: object | None = None, timeout: float = 60) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class CDP:
    """Just enough of a WebSocket client (RFC 6455, text frames) to talk to DevTools."""

    def __init__(self, ws_url: str) -> None:
        rest = ws_url.split("://", 1)[1]
        hostport, path = rest.split("/", 1)
        host, port = hostport.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (
                f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        self._pending = buf.split(b"\r\n\r\n", 1)[1]
        self._id = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self._pending) < n:
            chunk = self.sock.recv(1 << 16)
            if not chunk:
                raise ConnectionError("DevTools closed the connection")
            self._pending += chunk
        out, self._pending = self._pending[:n], self._pending[n:]
        return out

    def _recv_message(self) -> dict:
        data = b""
        while True:
            b0, b1 = self._recv_exact(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recv_exact(8))[0]
            payload = self._recv_exact(n)
            if b0 & 0x0F in (0x1, 0x0):
                data += payload
                if b0 & 0x80:
                    return json.loads(data.decode("utf-8"))

    def send(self, method: str, **params: object) -> dict:
        self._id += 1
        msg = json.dumps({"id": self._id, "method": method, "params": params}).encode()
        mask = os.urandom(4)
        header = bytes([0x81])
        n = len(msg)
        if n < 126:
            header += bytes([0x80 | n])
        elif n < 65536:
            header += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            header += bytes([0x80 | 127]) + struct.pack(">Q", n)
        self.sock.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(msg)))
        while True:
            reply = self._recv_message()
            if reply.get("id") == self._id:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply.get("result", {})

    def js(self, expr: str) -> object:
        res = self.send("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True, timeout=120000)
        if res.get("exceptionDetails"):
            d = res["exceptionDetails"]
            raise RuntimeError(d.get("exception", {}).get("description") or d.get("text"))
        return res.get("result", {}).get("value")

    def run(self, body: str) -> object:
        return self.js("(async () => { " + body + " })()")

    def size(self, wh: tuple[int, int]) -> None:
        self.send("Emulation.setDeviceMetricsOverride", width=wh[0], height=wh[1], deviceScaleFactor=1, mobile=False)

    def shot(self, out: Path) -> None:
        time.sleep(0.8)  # let the 280-460 ms arrivals settle
        data = self.send("Page.captureScreenshot", format="png")["data"]
        out.write_bytes(base64.b64decode(data))
        print("ok   " + out.name, flush=True)


# Page-side helpers: wait, click by label, and work an exercise out from the phrasebook.
HELPERS = r"""
window.__s = (ms) => new Promise(r => setTimeout(r, ms));
window.__q = (sel) => document.querySelector(sel);
window.__qa = (sel) => [...document.querySelectorAll(sel)];
window.__btn = (t) => __qa('button, a.btn').find(b => b.textContent.trim().replace(/\s+/g, ' ').startsWith(t));
window.__until = async (fn, ms = 15000) => { const end = Date.now() + ms; while (Date.now() < end) { try { if (fn()) return true; } catch (e) {} await __s(60); } return false; };
window.__click = async (t) => { if (!(await __until(() => __btn(t) && !__btn(t).disabled, 8000))) throw new Error('no button: ' + t); __btn(t).click(); await __s(150); };
window.__type = (el, text) => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, text); el.dispatchEvent(new Event('input', { bubbles: true })); };
window.__norm = (s) => (s || '').normalize('NFC').toLowerCase().replace(/[\s.,!?;:()"“”«»…。，？！、；：'’\-]+/g, '');
window.__kind = () => { const c = __q('.lx-p-card'); return c ? c.dataset.kind : (__q('.lx-finish') ? 'finish' : __q('.lx-skel') ? 'loading' : 'none'); };
window.__txt = (el) => el.querySelector('.lx-opt-text > span, .lx-tile-text > span').textContent;
window.__find = (text, key) => window.__book.phrases.find(p => __norm(p[key]) === __norm(text));
// Arrange the answer of the exercise on screen (not submitted). `plain`: type pinyin without tones.
window.__solve = async (lang, plain) => {
  const k = __kind();
  const tap = async (el) => { el.click(); await __s(45); };
  if (k === 'meaning_pick' || k === 'text_meaning') {
    const p = k === 'meaning_pick' ? __find(__q('.lx-prompt').textContent, 'vi') : __find(__q('.lx-target').textContent, lang);
    const want = p ? __norm(k === 'meaning_pick' ? p[lang] : p.vi) : '';
    const o = __qa('.lx-opt');
    await tap(o.find(x => __norm(__txt(x)) === want) || o[0]);
  } else if (k === 'listen_meaning' || k === 'listen_text') {
    await tap(__qa('.lx-opt')[0]);
  } else if (k === 'order') {
    const p = __find(__q('.lx-prompt').textContent, 'vi');
    const goal = p ? __norm(p[lang]) : '';
    const tiles = __qa('.lx-bank .lx-tile');
    const words = tiles.map(t => __norm(__txt(t)));
    const walk = (rest, used) => {
      if (used.length === tiles.length) return rest === '' ? used : null;
      for (let i = 0; i < tiles.length; i++) {
        if (used.includes(i) || (words[i] && !rest.startsWith(words[i]))) continue;
        const got = walk(rest.slice(words[i].length), [...used, i]);
        if (got) return got;
      }
      return null;
    };
    for (const i of walk(goal, []) || tiles.map((_, i) => i)) await tap(tiles[i]);
  } else if (k === 'fill_choose' || k === 'fill_type') {
    const p = __find(__q('.lx-prompt').textContent, 'vi');
    const target = p ? p[lang].normalize('NFC') : '';
    const sent = __q('.lx-sentence');
    const blank = sent.querySelector('.lx-blank, .lx-blank-input');
    let before = '', after = '', past = false;
    for (const n of sent.childNodes) { if (n === blank) past = true; else if (n.nodeType === 3) { if (past) after += n.textContent; else before += n.textContent; } }
    const answer = target.slice(before.length, target.length - after.length);
    if (k === 'fill_choose') { const o = __qa('.lx-opt'); await tap(o.find(x => __norm(__txt(x)) === __norm(answer)) || o[0]); }
    else __type(blank, answer);
  } else if (k === 'dictation') {
    const p = __find(__q('.lx-hint-line span').textContent, 'vi');
    let text = p ? p[lang] : '?';
    if (plain && p && lang === 'zh') text = p.zh_pinyin.normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/[.,!?]/g, '');
    __type(__q('.lx-type'), text);
  } else if (k === 'match') {
    const left = __qa('.lx-match ul:first-child .lx-match-pick'), right = __qa('.lx-match ul:last-child .lx-match-pick');
    for (const l of left) {
      const p = __find(__txt(l), lang);
      await tap(l);
      await tap(right.find(r => p && __norm(__txt(r)) === __norm(p.vi)) || right.find(r => !r.closest('li').classList.contains('paired')));
    }
  }
  await __s(120);
  return k;
};
// Submit what __solve arranged (or speak / continue) and wait for the server's verdict.
window.__submit = async (k) => {
  if (k === 'card' || k === 'line') { (__btn('Tiếp tục') || __btn('Xong buổi học')).click(); await __s(260); return; }
  if (k === 'speak') __q('.lx-mic').click(); else await __click('Kiểm tra');
  await __until(() => __q('.lx-fb') || __q('.lx-p-notice'), 20000);
  await __s(150);
};
window.__next = async () => { const n = __btn('Tiếp tục') || __btn('Xong buổi học'); if (n) n.click(); await __s(260); };
true
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--out", default=str(ROOT / "docs" / "submission" / "ui"))
    ap.add_argument("--base", default="", help="URL of a fake server that is already running")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = args.base.rstrip("/") or f"http://127.0.0.1:{args.port}"
    profile = Path(tempfile.mkdtemp(prefix="mv-edge-learn-"))
    env = dict(
        os.environ,
        PYTHONIOENCODING="utf-8",
        MEDIVOICE_WEB_FAKE="1",
        MEDIVOICE_LEARN_PROGRESS=str(profile / "learn_progress.json"),
        MEDIVOICE_WEB_SETTINGS=str(profile / "web_settings.json"),
        MEDIVOICE_FAKE_LEARN_SPEED="0",  # no scripted waits: the pictures are the same
    )
    server = None
    if not args.base:
        server = subprocess.Popen([sys.executable, "-m", "src.web", "--fake", "--port", str(args.port)], cwd=ROOT, env=env)
    browser = None
    try:
        for _ in range(100):
            try:
                call(base, "/api/pairs", timeout=2)
                break
            except Exception:
                time.sleep(0.3)
        if not call(base, "/api/state").get("fake"):
            sys.exit("This script only drives the fake backend (python -m src.web --fake).")
        call(base, "/api/learn/fake/seed", {})
        call(base, "/api/fake/seed", {"turns": 6})
        book = call(base, "/api/learn/phrasebook")

        dbg = 9333
        browser = subprocess.Popen(
            [edge(), "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--remote-debugging-port={dbg}",
             f"--user-data-dir={profile / 'edge'}", f"--window-size={D[0]},{D[1]}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        target = None
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{dbg}/json", timeout=2) as r:
                    target = next(t for t in json.loads(r.read()) if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.3)
        if target is None:
            sys.exit("DevTools did not start")
        cdp = CDP(target["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.size(D)
        phrases = json.dumps({"phrases": book["phrases"]}, ensure_ascii=False)
        opened = 0

        def view(name: str, lang: str = "en") -> None:
            """Open one view of the module (?static: one snapshot, no animation, no autoplay)."""
            nonlocal opened
            opened += 1
            if opened == 1:
                cdp.send("Page.navigate", url=f"{base}/?boot#/hoc")
                time.sleep(1.5)
            cdp.js(f"localStorage.setItem('mv.learn.lang', '{lang}'); localStorage.removeItem('mv.learn.skip'); true")
            cdp.send("Page.navigate", url=f"{base}/?static&learn={name}&n={opened}#/hoc")
            time.sleep(1.6)
            cdp.js(HELPERS)
            cdp.js(f"window.__book = {phrases}; true")
            cdp.run("await __until(() => __q('.lx-tabs') && !__q('.lx-skel'), 10000); await __s(300);")

        def play(lang: str, want: dict[str, Path], *, plain: bool = False, stop_after: bool = False, once: bool = False, small: set[str] = frozenset()) -> None:
            """Work through the session on screen; save the first answered exercise of each wanted
            kind. `stop_after`: leave the session once every wanted picture is taken; `once`:
            the wanted kinds are alternatives for one picture."""
            left = dict(want)
            for _ in range(140):
                kind = cdp.js("__kind()")
                if kind in ("finish", "none"):
                    return
                if kind == "loading":
                    time.sleep(0.3)
                    continue
                cdp.run(f"const k = await __solve('{lang}', {'true' if plain else 'false'}); await __submit(k);")
                if kind in left:
                    if kind in small:
                        cdp.size(S)
                    cdp.shot(left.pop(kind))
                    cdp.size(D)
                    if once:
                        left.clear()
                    if stop_after and not left:
                        cdp.run("await __click('Thoát'); if (__q('.lx-p-ask')) __q('.lx-p-ask .btn-stop').click(); await __s(400);")
                        return
                if kind not in ("card", "line"):
                    cdp.run("await __next();")

        # 1. Hôm nay and the path.
        view("home")
        cdp.shot(out / "05_hoc_cau_co_ban.png")
        view("path")
        cdp.size(S)
        cdp.shot(out / "16_hoc_lo_trinh_1366x768.png")
        cdp.size(D)

        # 2. A Mandarin lesson from the path to its end: speaking, a dictation in bare pinyin.
        view("path", "zh")
        cdp.run("__q('.lx-lesson.current .btn').click(); await __until(() => __q('.lx-p-card'), 10000); await __s(300);")
        play("zh", {"speak": out / "10_hoc_cham_diem.png", "dictation": out / "11_hoc_cham_diem_1366x768.png"}, plain=True, small={"dictation"})
        cdp.run("await __until(() => __q('.lx-finish'), 10000); await __s(700);")
        cdp.shot(out / "12_hoc_xong_bai.png")

        # 3. Korean: a matching exercise, checked.
        view("path", "ko")
        cdp.run("__q('.lx-lesson.current .btn').click(); await __until(() => __q('.lx-p-card'), 10000); await __s(300);")
        play("ko", {"match": out / "13_hoc_tieng_han.png"}, stop_after=True)

        # 4. Kiểm tra nhanh: the first choice exercise that can be worked out, checked.
        view("home")
        cdp.run("await __click('Làm kiểm tra'); await __until(() => __q('.lx-p-card'), 10000); await __s(300);")
        quiz = out / "14_hoc_do_nhanh.png"
        play("en", {"meaning_pick": quiz, "text_meaning": quiz, "fill_choose": quiz}, stop_after=True, once=True)

        # 5. The browse views.
        view("progress")
        cdp.shot(out / "15_hoc_tien_do.png")
        view("vocab", "zh")
        cdp.run("const b = __qa('.lx-word-more').find(x => x.tagName === 'BUTTON'); if (b) b.click(); await __s(300);")
        cdp.shot(out / "16b_hoc_tu_vung.png")

        # 6. Role-play: the learner is the clinician; after the third own turn the thread shows.
        view("dialogues")
        cdp.run("await __click('Bắt đầu đóng vai'); await __until(() => __q('.lx-p-card'), 10000); await __s(300);")
        spoken = 0
        for _ in range(12):
            kind = cdp.js("__kind()")
            if kind in ("finish", "none"):
                break
            cdp.run(f"await __submit('{kind}');")
            if kind == "speak":
                spoken += 1
                if spoken == 3:
                    cdp.shot(out / "16c_hoc_dong_vai.png")
                    cdp.run("await __click('Thoát'); if (__q('.lx-p-ask')) __q('.lx-p-ask .btn-stop').click(); await __s(400);")
                    break
                cdp.run("await __next();")

        view("my")
        cdp.shot(out / "16d_hoc_cau_cua_toi.png")
        view("people")
        cdp.shot(out / "16e_hoc_nguoi_hoc.png")
        return 0
    finally:
        if browser is not None:
            browser.terminate()
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
        time.sleep(0.5)
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
