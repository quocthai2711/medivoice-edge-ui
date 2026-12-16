"""Client for scripts/vieneu_tts_server.py (VieNeu-TTS v3 Turbo in ``.venv-tts``).

The server streams float32 chunks; ``stream()`` yields them as they arrive so
playback can start on the first chunk instead of after the whole sentence.

A reader thread takes one packet off the server's pipe each time the app asks for the next
chunk, so no call can wait forever: the server gets ``startup_timeout_s`` to come up,
``first_chunk_timeout_s`` for the first chunk of a sentence and ``chunk_timeout_s`` between
chunks. The thread never reads ahead: VieNeu sizes its chunks by how far it is ahead of the
listener and learns that from its output pipe filling up. Reading ahead makes it switch to
2-second chunks, which arrive late whenever the CPU is busy. A server that misses one of
them, or exits, is killed and ``stream()`` raises ``RuntimeError``; ``restart()`` brings a
fresh one up. A sentence that is abandoned half way (Stop) is cancelled on the server.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = ROOT / ".venv-tts" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
DEFAULT_SERVER = ROOT / "scripts" / "vieneu_tts_server.py"
DEFAULT_HF_HOME = ROOT / "models" / "tts" / "vieneu_hf"


def _env_seconds(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


class VieNeuClient:
    def __init__(
        self,
        python: Path = DEFAULT_PYTHON,
        server: Path = DEFAULT_SERVER,
        hf_home: Path = DEFAULT_HF_HOME,
        startup_timeout_s: float = 180.0,
        first_chunk_timeout_s: float | None = None,
        chunk_timeout_s: float | None = None,
    ):
        self.python = Path(python)
        self.server = Path(server)
        self.hf_home = Path(hf_home)
        self.startup_timeout_s = startup_timeout_s
        # Generous on purpose: a first chunk normally takes well under a second, but a loaded
        # CPU has shown several seconds. The limits exist so a hung server cannot hold the
        # app's "speaking" state (and with it the microphone) forever.
        self.first_chunk_timeout_s = (
            first_chunk_timeout_s
            if first_chunk_timeout_s is not None
            else _env_seconds("MEDIVOICE_VIENEU_FIRST_CHUNK_TIMEOUT_S", 20.0)
        )
        self.chunk_timeout_s = (
            chunk_timeout_s if chunk_timeout_s is not None else _env_seconds("MEDIVOICE_VIENEU_CHUNK_TIMEOUT_S", 10.0)
        )
        self.proc: Optional[subprocess.Popen] = None
        self.sample_rate: Optional[int] = None
        self.voices: list[str] = []
        self._lock = threading.Lock()
        self._next_id = 0
        self._packets: queue.Queue = queue.Queue()
        self._wanted = threading.Semaphore(0)  # one release = "read one more packet"
        self._reader_stop = threading.Event()
        self._reader: Optional[threading.Thread] = None

    @property
    def is_ready(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.sample_rate is not None

    def start(self) -> None:
        if self.is_ready:
            return
        for path, label in ((self.python, ".venv-tts interpreter"), (self.server, "VieNeu server")):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {label}: {path}")
        if not self.hf_home.is_dir():
            raise FileNotFoundError(f"Missing VieNeu model bundle: {self.hf_home}")
        self._discard_process()
        env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            [str(self.python), str(self.server), "--hf-home", str(self.hf_home)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=creationflags,
        )
        packets: queue.Queue = queue.Queue()
        wanted = threading.Semaphore(0)
        stop = threading.Event()
        reader = threading.Thread(
            target=self._read_packets, args=(proc, packets, wanted, stop), name="vieneu-reader", daemon=True
        )
        reader.start()
        self.proc, self._packets, self._wanted, self._reader, self._reader_stop = proc, packets, wanted, reader, stop
        try:
            wanted.release()
            ready, _payload = packets.get(timeout=self.startup_timeout_s)
        except queue.Empty:
            self._discard_process()
            raise RuntimeError(f"VieNeu server did not start within {self.startup_timeout_s:.0f} s") from None
        if ready.get("type") != "ready":
            self._discard_process()
            raise RuntimeError(f"VieNeu server failed to start: {ready}")
        self.sample_rate = int(ready["sample_rate"])
        self.voices = list(ready.get("voices", []))
        logger.info("VieNeu TTS server ready (%d Hz, %d voices)", self.sample_rate, len(self.voices))

    @staticmethod
    def _read_packets(proc: subprocess.Popen, packets: queue.Queue, wanted: threading.Semaphore,
                      stop: threading.Event) -> None:
        """Move one packet from the server's stdout into ``packets`` per ``wanted`` release;
        ``exit`` at EOF or when the client lets go of the process."""
        out = proc.stdout
        try:
            while out is not None:
                wanted.acquire()
                if stop.is_set():
                    break
                line = out.readline()
                if not line:
                    break
                header = json.loads(line.decode("ascii"))
                payload = b""
                if header.get("type") == "chunk":
                    size = int(header["samples"]) * 4
                    payload = out.read(size)
                    if len(payload) != size:
                        break
                packets.put((header, payload))
        except Exception as exc:  # noqa: BLE001 - a broken pipe or packet ends the session
            logger.debug("VieNeu reader stopped: %s", exc)
        packets.put(({"type": "exit"}, b""))

    def _discard_process(self) -> None:
        proc, self.proc, self.sample_rate = self.proc, None, None
        reader, self._reader = self._reader, None
        if proc is None:
            return
        if os.name == "nt" and proc.poll() is None:
            # .venv-tts\Scripts\python.exe is a launcher: the server is its child process and
            # would survive kill() with its models (about 0.9 GB) still in memory.
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            except Exception:  # noqa: BLE001 - kill() below still ends the launcher
                pass
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        self._reader_stop.set()
        self._wanted.release()  # wake the reader so that it ends
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=2)
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except Exception:  # noqa: BLE001
                pass

    def _send(self, message: dict) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(message, ensure_ascii=True) + "\n").encode("ascii"))
        self.proc.stdin.flush()

    def stream(self, text: str, voice: Optional[str] = None) -> Iterator[np.ndarray]:
        """Yield float32 audio chunks at ``self.sample_rate`` for one utterance."""
        if not self.is_ready:
            raise RuntimeError("VieNeu TTS server is not running")
        with self._lock:
            if not self.is_ready:
                raise RuntimeError("VieNeu TTS server is not running")
            self._next_id += 1
            req_id = self._next_id
            packets = self._packets
            try:
                self._send({"id": req_id, "text": text, "voice": voice})
            except OSError as exc:
                self._discard_process()
                raise RuntimeError(f"VieNeu TTS server is not reachable: {exc}") from exc
            finished = False
            timeout = self.first_chunk_timeout_s
            try:
                while True:
                    self._wanted.release()
                    try:
                        header, payload = packets.get(timeout=timeout)
                    except queue.Empty:
                        finished = True  # nothing left to cancel: the server is replaced
                        self._discard_process()
                        raise RuntimeError(f"VieNeu TTS gave no audio for {timeout:.0f} s") from None
                    kind = header.get("type")
                    if kind == "exit":
                        finished = True
                        self._discard_process()
                        raise RuntimeError("VieNeu server exited")
                    if header.get("id") not in (req_id, None):
                        continue  # the tail of a sentence that was cancelled earlier
                    if kind == "chunk":
                        timeout = self.chunk_timeout_s
                        yield np.frombuffer(payload, dtype="<f4").astype(np.float32)
                    elif kind == "end":
                        finished = True
                        return
                    elif kind == "error":
                        finished = True
                        raise RuntimeError(f"VieNeu TTS failed: {header.get('message')}")
                    else:
                        finished = True
                        raise RuntimeError(f"Unexpected VieNeu packet: {header}")
            finally:
                if not finished and self.is_ready:
                    # Abandoned half way (Stop, or the player failed): tell the server to
                    # stop this sentence; its remaining packets are skipped by id.
                    try:
                        self._send({"cmd": "cancel", "id": req_id})
                    except OSError:
                        self._discard_process()

    def restart(self) -> None:
        """Replace the server process (after a timeout or a crash)."""
        with self._lock:
            self._discard_process()
            self.start()

    def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write(b'{"cmd": "quit"}\n')
                proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            pass
        self._discard_process()
