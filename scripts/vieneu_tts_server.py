"""Offline VieNeu-TTS v3 Turbo server for the desktop app (runs under ``.venv-tts``).

VieNeu pins huggingface_hub/tokenizers versions that conflict with the app's
transformers 4.46, so it lives in its own environment and talks to the app over
stdin/stdout. It never imports app code.

Protocol (one sentence is synthesized at a time):
  request  (stdin, one JSON line): {"id": 1, "text": "...", "voice": "Ngọc Huyền"}
  response (stdout, binary):
    for each audio chunk:  {"id": 1, "type": "chunk", "samples": N, "sample_rate": SR}\\n
                           followed by N little-endian float32 samples
    then:                  {"id": 1, "type": "end"}\\n
    or on failure:         {"id": 1, "type": "error", "message": "..."}\\n
  cancel   (stdin):        {"cmd": "cancel", "id": 1}  stops that sentence at the next chunk
                           (the app pressed Stop); it still ends with its "end" packet
  quit     (stdin):        {"cmd": "quit"}, or stdin closed
  startup:                 {"type": "ready", "sample_rate": SR, "voices": [...]}\\n

stdin is read on its own thread, so a cancel is seen while a sentence is being synthesized.
Models are read from ``--hf-home`` with HF_HUB_OFFLINE=1, so the server never
touches the network.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-home", type=Path, default=REPO / "models" / "tts" / "vieneu_hf")
    parser.add_argument("--precision", default="int8", choices=["int8", "fp32"])
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(args.hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    out = sys.stdout.buffer

    def send(header: dict, payload: bytes = b"") -> None:
        out.write((json.dumps(header, ensure_ascii=True) + "\n").encode("ascii"))
        if payload:
            out.write(payload)
        out.flush()

    import numpy as np
    from vieneu import Vieneu

    tts = Vieneu(precision=args.precision)
    tts.infer("Xin chào.")  # warm-up so the first real request is not slow
    voices = [str(voice_id) for _, voice_id in tts.list_preset_voices()]

    requests: queue.Queue = queue.Queue()
    cancelled: set = set()
    cancel_lock = threading.Lock()

    def read_stdin() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:  # noqa: BLE001 - report the bad line, keep serving
                requests.put({"bad": f"{type(exc).__name__}: {exc}"})
                continue
            if req.get("cmd") == "cancel":
                with cancel_lock:
                    cancelled.add(req.get("id"))
                continue
            requests.put(req)
            if req.get("cmd") == "quit":
                return
        requests.put({"cmd": "quit"})  # stdin closed: the app is gone

    threading.Thread(target=read_stdin, name="stdin", daemon=True).start()
    send({"type": "ready", "sample_rate": int(tts.sample_rate), "voices": voices})

    while True:
        req = requests.get()
        if req.get("cmd") == "quit":
            break
        req_id = req.get("id")
        try:
            if "bad" in req:
                raise ValueError(req["bad"])
            text = str(req.get("text", "")).strip()
            voice = req.get("voice") or None
            if not text:
                raise ValueError("empty text")
            stopped = False
            for chunk in tts.infer_stream(text, voice=voice):
                with cancel_lock:
                    if req_id in cancelled:
                        cancelled.discard(req_id)
                        stopped = True
                if stopped:
                    break
                samples = np.asarray(chunk, dtype="<f4").reshape(-1)
                if samples.size:
                    send(
                        {"id": req_id, "type": "chunk", "samples": int(samples.size),
                         "sample_rate": int(tts.sample_rate)},
                        samples.tobytes(),
                    )
            with cancel_lock:
                cancelled.discard(req_id)  # a cancel that arrived after the last chunk
            send({"id": req_id, "type": "end", "cancelled": stopped})
        except Exception as exc:  # noqa: BLE001 - report every failure to the app
            send({"id": req_id, "type": "error", "message": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
