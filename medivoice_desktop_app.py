"""Entry point of the MediVoice Edge offline app.

    python medivoice_desktop_app.py [--port 8765] [--open] [--fake] [--mic-replay DIR]
        starts the local web app (same as ``python -m src.web``; Run_MediVoice.bat adds --open).
    python medivoice_desktop_app.py --worker
        the headless model worker the app (and the evaluation scripts) talk to over stdin/stdout
        JSON lines (src/desktop/pipeline_client.py: run_offline_model_worker).

Modules: src/desktop/ (controller, pipeline client + worker, audio capture, state, model
manifest), src/web/ (FastAPI server + web/dist UI), src/pipeline/ (ASR / MT / TTS engines).
"""

from __future__ import annotations

import sys


def _run_worker() -> None:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    from src.desktop.pipeline_client import run_offline_model_worker

    run_offline_model_worker()
    # Exit even if a library left a non-daemon thread behind (seen on the board: the
    # worker outlived the app and held ~1.5 GB of RAM).
    sys.stdout.flush()
    import os as _os

    _os._exit(0)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--worker" in args:
        _run_worker()
        return 0
    from src.web.__main__ import main as web_main

    return web_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
