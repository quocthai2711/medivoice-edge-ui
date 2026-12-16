"""sounddevice on the tablet: play / wait / stop through the app's own player (Kotlin).

The learn module plays the learner's last attempt and the slowed-down sample with
``sd.play(audio, rate); sd.wait()``; recording never comes here (mv_bridge.AndroidRecorder).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _host() -> Any:
    from mv_bridge import host  # noqa: PLC0415

    return host()


def play(data: Any, samplerate: int, **_kw: Any) -> None:
    audio = np.asarray(data, dtype="<f4").reshape(-1)
    _host().playPcm(audio.tobytes(), int(samplerate))


def wait() -> None:
    _host().playWait()


def stop() -> None:
    _host().playStop()


class InputStream:
    """The long-form session's microphone (Đoạn dài: src/pipeline/longform/session.py
    _Capture): 16 kHz mono float32 blocks from the tablet's microphone, handed to ``callback``
    as an (n, 1) array, like sounddevice's callback stream."""

    def __init__(self, samplerate: int = 16000, channels: int = 1, dtype: str = "float32", blocksize: int = 1024,
                 callback: Any = None, **_kw: Any) -> None:
        self.callback = callback
        self.blocksize = int(blocksize)
        self._running = False
        self._thread: Any = None

    def start(self) -> None:
        import threading  # noqa: PLC0415

        if not bool(_host().streamStart(self.blocksize)):
            raise RuntimeError("Micro đang được dùng cho việc khác (Từng câu, Hội thoại hoặc Nói theo).")
        self._running = True
        self._thread = threading.Thread(target=self._pump, name="longform-mic", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        while self._running:
            data = _host().streamRead(200)
            if data is None:
                continue
            raw = bytes(data)
            if not raw:
                continue
            block = np.frombuffer(raw, dtype="<f4").reshape(-1, 1).copy()
            if self.callback is not None and self._running:
                self.callback(block, block.shape[0], None, None)

    def stop(self) -> None:
        self._running = False
        _host().streamStop()

    def close(self) -> None:
        self._running = False
