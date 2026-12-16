"""Stand-in for the ``sounddevice`` package on the board (Linux, no PortAudio needed).

The web app records and plays through ``sounddevice`` (PortAudio). The RB3's Ubuntu image may
not ship ``libportaudio2``, and installing it needs apt and a network. What did work on the
board (12/11/2026) are the PipeWire / ALSA command-line tools, so this module implements the
small part of the sounddevice API the app uses on top of them:

* ``InputStream(samplerate, channels, dtype, blocksize, callback)`` with start/stop/close and
  ``with``: a recorder process writes raw 16-bit PCM to a pipe, a reader thread calls
  ``callback(indata, frames, time_info, status)`` with float32 blocks of ``blocksize`` frames;
* ``OutputStream(samplerate, channels, dtype)`` with start/write/stop/abort/close: one player
  process per stream reads raw PCM from a pipe; the pipe buffer paces ``write`` to real time,
  so a Stop request takes effect within about a second, and ``abort`` kills the player at once;
* ``play`` / ``wait`` / ``stop`` for one-shot sounds.

``board/run_web.sh`` puts ``board/shims`` first on ``PYTHONPATH`` unless MEDIVOICE_AUDIO=portaudio.

Tools, first one found wins (override with MEDIVOICE_REC_CMD / MEDIVOICE_PLAY_CMD, templates
with {rate} and {channels}, raw s16le mono on stdout / stdin):
  record: pw-record --raw  ->  parecord --raw  ->  arecord -t raw
  play:   pw-play --raw    ->  pacat --raw     ->  aplay -t raw
Devices: MEDIVOICE_MIC / MEDIVOICE_SPEAKER = a PipeWire node id or name (pw-*: --target),
a PulseAudio device (pa*: --device) or an ALSA name such as plughw:1,0 (a*: -D).
Default = the PipeWire default chosen with ``wpctl set-default``.

Self-test on the board:  .venv/bin/python board/shims/sounddevice.py --selftest
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

__version__ = "0.5.6+medivoice-cli"
_IS_SHIM = True


class PortAudioError(Exception):
    """Raised when no recorder / player tool is available (same name as the real package)."""


class CallbackFlags:
    def __init__(self) -> None:
        self.input_overflow = False

    def __bool__(self) -> bool:  # the app only tests "if status:"
        return False

    def __repr__(self) -> str:
        return "<CallbackFlags: none>"


class _Default:
    samplerate: float | None = None
    channels = (1, 1)
    dtype = ("float32", "float32")
    device = (os.environ.get("MEDIVOICE_MIC") or None, os.environ.get("MEDIVOICE_SPEAKER") or None)


default = _Default()


def _help_text(tool: str) -> str:
    try:
        out = subprocess.run([tool, "--help"], capture_output=True, text=True, timeout=5)
        return (out.stdout or "") + (out.stderr or "")
    except Exception:
        return ""


def _pick(kind: str) -> tuple[str, list[str]]:
    """(tool family, argv template) for kind 'rec' or 'play'. Raises PortAudioError."""
    override = os.environ.get("MEDIVOICE_REC_CMD" if kind == "rec" else "MEDIVOICE_PLAY_CMD", "").strip()
    if override:
        return "custom", shlex.split(override)
    device = os.environ.get("MEDIVOICE_MIC" if kind == "rec" else "MEDIVOICE_SPEAKER", "").strip()
    pw_tool, pa_tool, alsa_tool = (
        ("pw-record", "parecord", "arecord") if kind == "rec" else ("pw-play", "pacat", "aplay")
    )
    if shutil.which(pw_tool) and "--raw" in _help_text(pw_tool):
        argv = [pw_tool, "--raw", "--rate", "{rate}", "--channels", "{channels}", "--format", "s16"]
        if device:
            argv += ["--target", device]
        return "pipewire", argv + ["-"]
    if shutil.which(pa_tool):
        argv = [pa_tool, "--raw", "--format=s16le", "--rate={rate}", "--channels={channels}"]
        if kind == "play":
            argv.insert(1, "--playback")
        if device:
            argv.append(f"--device={device}")
        return "pulse", argv
    if shutil.which(alsa_tool):
        argv = [alsa_tool, "-q", "-t", "raw", "-f", "S16_LE", "-r", "{rate}", "-c", "{channels}"]
        if device:
            argv += ["-D", device]
        return "alsa", argv + ["-"]
    raise PortAudioError(
        f"no audio {'recorder' if kind == 'rec' else 'player'} found "
        f"({pw_tool} with --raw, {pa_tool} or {alsa_tool}); install pipewire-bin or alsa-utils"
    )


def _argv(template: list[str], rate: int, channels: int) -> list[str]:
    return [a.replace("{rate}", str(int(rate))).replace("{channels}", str(int(channels))) for a in template]


def _to_pcm16(data: Any) -> bytes:
    arr = np.asarray(data)
    if arr.dtype.kind == "f":
        arr = np.clip(arr, -1.0, 1.0)
        arr = (arr * 32767.0).astype("<i2")
    elif arr.dtype != np.dtype("<i2"):
        arr = arr.astype("<i2")
    return arr.tobytes()


_active_lock = threading.Lock()
_active_outputs: "set[OutputStream]" = set()


class InputStream:
    def __init__(
        self,
        samplerate: float | None = None,
        blocksize: int | None = None,
        device: Any = None,
        channels: int | None = None,
        dtype: str | None = None,
        callback: Callable[..., None] | None = None,
        **_ignored: Any,
    ) -> None:
        self.samplerate = int(samplerate or 16000)
        self.channels = int(channels or 1)
        self.blocksize = int(blocksize or 1024) or 1024
        self.dtype = dtype or "float32"
        self.callback = callback
        self.device = device
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self.family, self._template = _pick("rec")

    @property
    def active(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._proc = subprocess.Popen(
            _argv(self._template, self.samplerate, self.channels),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            bufsize=0,
        )
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, name="sd-shim-rec", daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        need = self.blocksize * self.channels * 2
        buf = b""
        status = CallbackFlags()
        while self._running:
            chunk = proc.stdout.read(need - len(buf))
            if not chunk:
                break
            buf += chunk
            if len(buf) < need:
                continue
            frames = np.frombuffer(buf, dtype="<i2").reshape(-1, self.channels)
            buf = b""
            if self.dtype == "float32":
                block = frames.astype(np.float32) / 32768.0
            else:
                block = frames.copy()
            if self.callback is not None:
                try:
                    self.callback(block, len(block), None, status)
                except Exception:  # the real PortAudio stops the stream; keep it simple: stop
                    break
        self._running = False

    def stop(self) -> None:
        self._running = False
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)

    abort = stop

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "InputStream":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class OutputStream:
    def __init__(
        self,
        samplerate: float | None = None,
        blocksize: int | None = None,
        device: Any = None,
        channels: int | None = None,
        dtype: str | None = None,
        **_ignored: Any,
    ) -> None:
        self.samplerate = int(samplerate or 22050)
        self.channels = int(channels or 1)
        self.dtype = dtype or "float32"
        self.device = device
        self._proc: subprocess.Popen | None = None
        self.family, self._template = _pick("play")

    @property
    def active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.active:
            return
        self._proc = subprocess.Popen(
            _argv(self._template, self.samplerate, self.channels),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with _active_lock:
            _active_outputs.add(self)

    def write(self, data: Any) -> bool:
        if self._proc is None:
            self.start()
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        try:
            proc.stdin.write(_to_pcm16(data))  # blocks when the pipe is full: real-time pacing
            proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            return False
        return False  # "underflowed" flag of the real API

    def stop(self) -> None:
        """Let the queued audio finish, then end the player (sounddevice semantics)."""
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=60)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        with _active_lock:
            _active_outputs.discard(self)

    def abort(self) -> None:
        """Drop the queued audio and silence the speaker now."""
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
        with _active_lock:
            _active_outputs.discard(self)

    def close(self) -> None:
        if self._proc is not None:
            self.abort()

    def __enter__(self) -> "OutputStream":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


_last_play: OutputStream | None = None


def play(data: Any, samplerate: float | None = None, **_ignored: Any) -> None:
    """Start playing ``data`` in the background (``wait()`` blocks until it has finished)."""
    global _last_play
    stop()
    arr = np.asarray(data)
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    stream = OutputStream(samplerate=samplerate, channels=channels)
    stream.start()
    _last_play = stream

    def _feed() -> None:
        stream.write(arr)
        if stream._proc is not None and stream._proc.stdin is not None:
            try:
                stream._proc.stdin.close()
            except Exception:
                pass

    threading.Thread(target=_feed, name="sd-shim-play", daemon=True).start()


def wait(ignore_errors: bool = True) -> None:
    stream = _last_play
    if stream is None:
        return
    proc = stream._proc
    while proc is not None and proc.poll() is None:
        time.sleep(0.02)
    with _active_lock:
        _active_outputs.discard(stream)


def stop(ignore_errors: bool = True) -> None:
    """Silence every stream this module started (the real ``sd.stop`` only stops ``play``)."""
    with _active_lock:
        streams = list(_active_outputs)
    for s in streams:
        s.abort()


def query_devices(device: Any = None, kind: str | None = None) -> Any:
    rec = _pick("rec")[0]
    play_family = _pick("play")[0]
    info = {
        "name": f"default ({rec} / {play_family})",
        "max_input_channels": 1,
        "max_output_channels": 2,
        "default_samplerate": 48000.0,
        "hostapi": 0,
    }
    return info if (device is not None or kind) else [info]


def check_input_settings(**_kw: Any) -> None:
    _pick("rec")


def check_output_settings(**_kw: Any) -> None:
    _pick("play")


def _selftest() -> int:
    print(f"sounddevice shim {__version__}")
    for kind in ("rec", "play"):
        try:
            family, argv = _pick(kind)
            print(f"  {kind}: {family}: {' '.join(_argv(argv, 16000, 1))}")
        except PortAudioError as exc:
            print(f"  {kind}: LỖI {exc}")
            return 1
    print("Thu 4 giây: hãy nói vào mic...")
    chunks: list[np.ndarray] = []
    with InputStream(samplerate=16000, channels=1, blocksize=1600, callback=lambda d, *_: chunks.append(d[:, 0].copy())):
        time.sleep(4.0)
    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    if audio.size == 0:
        print("  LỖI: không thu được mẫu nào (sai mic? xem wpctl status)")
        return 1
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    db = 20 * np.log10(max(rms, 1e-9))
    print(f"  thu {audio.size / 16000:.1f} s · mức trung bình {db:.0f} dBFS · đỉnh {20 * np.log10(max(peak, 1e-9)):.0f} dBFS")
    if db < -50:
        print("  CẢNH BÁO: rất nhỏ. Mic đúng chưa, khuếch đại mic đủ chưa (mục 5 sổ tay)?")
    print("Phát lại qua loa...")
    play(audio, 16000)
    wait()
    beep = 0.3 * np.sin(2 * np.pi * 880 * np.arange(int(0.4 * 22050)) / 22050).astype(np.float32)
    with OutputStream(samplerate=22050, channels=1) as out:
        out.write(beep.reshape(-1, 1))
    print("XONG: nghe được giọng mình rồi một tiếng bíp là âm thanh chạy.")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print(__doc__)
