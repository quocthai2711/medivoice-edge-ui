"""Per-turn benchmark evidence log (JSONL) for the desktop app.

One line per event under ``logs/benchmark/turns_<YYYYMMDD>.jsonl``:

- ``translate``: ASR and MT timings for a request.
- ``tts``: time to first audio and total playback time for the same request.

Machine latency for a voice-to-voice turn = asr_ms + mt_ms + norm_ms (translate
line) + first_audio_ms (tts line). Human review time before playback is not part
of it. Clinical text is written only when MEDIVOICE_LOG_TEXT=1 (demo recordings).
"""

from __future__ import annotations

import json
import os
import platform
import threading
from datetime import datetime
from pathlib import Path
from typing import Any


class TurnBenchmarkLog:
    def __init__(self, root: Path, include_text: bool | None = None) -> None:
        self.dir = Path(root) / "logs" / "benchmark"
        self.include_text = (
            os.environ.get("MEDIVOICE_LOG_TEXT") == "1" if include_text is None else include_text
        )
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self.dir / f"turns_{datetime.now():%Y%m%d}.jsonl"

    def write(self, event: str, *, texts: dict[str, str] | None = None, **fields: Any) -> None:
        record: dict[str, Any] = {
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "event": event,
            "host": platform.node(),
            **fields,
        }
        if self.include_text and texts:
            record.update(texts)
        try:
            with self._lock:
                self.dir.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            # Evidence logging must never break the clinical workflow.
            pass
