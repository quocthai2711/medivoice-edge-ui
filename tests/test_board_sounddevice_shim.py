"""board/shims/sounddevice.py: the PortAudio-free audio layer used on the RB3 board.

The recorder / player tools are replaced by small Python scripts through MEDIVOICE_REC_CMD /
MEDIVOICE_PLAY_CMD, so the pipe plumbing, the PCM conversion and the stop/abort semantics are
checked on any OS.
"""

from __future__ import annotations

import importlib.util
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SHIM = ROOT / "board" / "shims" / "sounddevice.py"


def _load(monkeypatch: pytest.MonkeyPatch, rec_cmd: str, play_cmd: str):
    monkeypatch.setenv("MEDIVOICE_REC_CMD", rec_cmd)
    monkeypatch.setenv("MEDIVOICE_PLAY_CMD", play_cmd)
    spec = importlib.util.spec_from_file_location("sd_shim_under_test", SHIM)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _py(code: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


FAKE_REC = _py(
    "import sys, math, struct, time\n"
    "rate = 16000\n"
    "for i in range(rate * 3):\n"
    "    sys.stdout.buffer.write(struct.pack('<h', int(16000 * math.sin(2 * math.pi * 440 * i / rate))))\n"
    "    if i % 1600 == 0: sys.stdout.buffer.flush(); time.sleep(0.005)\n"
    "sys.stdout.buffer.flush()\n"
)


def _fake_play(out: Path) -> str:
    return _py(f"import sys; data = sys.stdin.buffer.read(); open({str(out)!r}, 'wb').write(data)")


def test_input_stream_delivers_float_blocks(monkeypatch, tmp_path):
    sd = _load(monkeypatch, FAKE_REC, _fake_play(tmp_path / "out.raw"))
    blocks: list[np.ndarray] = []
    stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=800,
                            callback=lambda d, n, t, s: blocks.append(d.copy()))
    stream.start()
    deadline = time.time() + 10
    while sum(len(b) for b in blocks) < 16000 and time.time() < deadline:
        time.sleep(0.05)
    stream.stop()
    stream.close()
    assert blocks, "no audio delivered"
    assert all(b.shape == (800, 1) and b.dtype == np.float32 for b in blocks)
    audio = np.concatenate(blocks)[:, 0]
    assert 0.4 < float(np.max(np.abs(audio))) < 0.6  # 16000 / 32768


def test_output_stream_writes_pcm16_and_drains_on_stop(monkeypatch, tmp_path):
    out = tmp_path / "out.raw"
    sd = _load(monkeypatch, FAKE_REC, _fake_play(out))
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(22050) / 22050)).astype(np.float32)
    stream = sd.OutputStream(samplerate=22050, channels=1, dtype="float32")
    stream.start()
    stream.write(tone[:11025].reshape(-1, 1))
    stream.write(tone[11025:].reshape(-1, 1))
    stream.stop()
    stream.close()
    pcm = np.frombuffer(out.read_bytes(), dtype="<i2")
    assert len(pcm) == 22050
    assert abs(int(pcm.max()) - 16383) <= 2


def test_play_wait_and_global_stop(monkeypatch, tmp_path):
    out = tmp_path / "out.raw"
    sd = _load(monkeypatch, FAKE_REC, _fake_play(out))
    sd.play(np.zeros(4000, dtype=np.float32), 16000)
    sd.wait()
    assert len(np.frombuffer(out.read_bytes(), dtype="<i2")) == 4000
    # stop() with nothing playing is harmless, and a playing stream is killed at once
    slow = _py("import sys, time; time.sleep(30)")
    sd2 = _load(monkeypatch, FAKE_REC, slow)
    s = sd2.OutputStream(samplerate=16000, channels=1)
    s.start()
    t0 = time.time()
    sd2.stop()
    assert not s.active and time.time() - t0 < 5


def test_missing_tools_raise_portaudio_error(monkeypatch):
    monkeypatch.delenv("MEDIVOICE_REC_CMD", raising=False)
    monkeypatch.delenv("MEDIVOICE_PLAY_CMD", raising=False)
    spec = importlib.util.spec_from_file_location("sd_shim_bare", SHIM)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    with pytest.raises(mod.PortAudioError):
        mod.InputStream(samplerate=16000, channels=1)
