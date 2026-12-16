"""Dry run of the demo chain without a human: replay synthesized scenario lines through the
real app in Hội thoại, export the session ("Xuất phiên") and score it against the scenario.

1. ``scripts/synth_scenario_audio.py`` writes one WAV per scenario line (app TTS voices).
2. This script starts ``python -m src.web --port 8792 --mic-replay <audio dir>`` (real models;
   the "microphone" replays the WAVs in name order), starts Hội thoại, waits until every WAV
   has produced a turn (or the run goes idle / hits ``--max-minutes``), stops, downloads
   ``/api/session/export.json`` + ``.csv`` and runs ``scripts/score_session_scenario.py``.

Playback is muted by default (``MEDIVOICE_MUTE_AUDIO=1``: TTS is synthesized and timed but not
sent to the speakers) so a dry run never talks into another app's microphone; ``--audible``
plays it. Settings come from a private file in the output folder, so the user's saved
settings (``logs/web/settings.json``) are not touched.

Usage:
    .venv\\Scripts\\python.exe scripts\\dryrun_scenario.py \\
        --audio data\\reports\\scenario_eval\\dryrun_audio \\
        --scenario data\\scenarios\\inpatient_30m_150turns_ref.jsonl \\
        --out data\\reports\\scenario_eval\\dryrun_<date>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default="data/reports/scenario_eval/dryrun_audio")
    ap.add_argument("--scenario", default="data/scenarios/inpatient_30m_150turns_ref.jsonl")
    ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--max-minutes", type=float, default=15.0)
    ap.add_argument("--idle-s", type=float, default=90.0, help="stop when no new turn for this long")
    ap.add_argument("--ready-timeout-s", type=float, default=600.0)
    ap.add_argument("--audible", action="store_true", help="play TTS on the speakers")
    args = ap.parse_args(argv)

    audio = (REPO / args.audio).resolve()
    wavs = sorted(p for p in audio.rglob("*.wav"))
    if not wavs:
        raise SystemExit(f"no WAV files in {audio}")
    out = (REPO / (args.out or f"data/reports/scenario_eval/dryrun_{time.strftime('%Y%m%d_%H%M%S')}")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Scenario turn ids covered by the WAVs (T001_vi.wav ...): score only those lines.
    ids = sorted(int(p.stem[1:4]) for p in wavs if p.stem[:1] == "T" and p.stem[1:4].isdigit())

    base = f"http://127.0.0.1:{args.port}"

    def call(path: str, method: str = "GET", body: dict | None = None, timeout: float = 30.0, raw: bool = False):
        data = json.dumps(body or {}).encode() if method == "POST" else None
        req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
        return payload if raw else json.loads(payload.decode("utf-8-sig"))

    try:  # never attach to (or disturb) a server that is already running on this port
        call("/api/pairs", timeout=1.0)
        raise SystemExit(f"port {args.port} is already in use; pick another --port")
    except OSError:
        pass

    settings = out / "settings_dryrun.json"
    settings.write_text(json.dumps({"pair": "vi-en", "auto_play": True}), encoding="utf-8")
    env = dict(os.environ, MEDIVOICE_WEB_SETTINGS=str(settings), PYTHONIOENCODING="utf-8")
    if not args.audible:
        env["MEDIVOICE_MUTE_AUDIO"] = "1"
    py = REPO / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    log = open(out / "server.log", "w", encoding="utf-8")
    srv = subprocess.Popen(
        [str(py), "-m", "src.web", "--port", str(args.port), "--mic-replay", str(audio)],
        cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    run: dict = {"audio": str(audio), "wavs": len(wavs), "scenario_ids": [ids[0], ids[-1]] if ids else None,
                 "muted": not args.audible, "port": args.port}
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise SystemExit(f"server exited (code {srv.returncode}); see {out / 'server.log'}")
            try:
                s = call("/api/state", timeout=5)
                m = s.get("models", {})
                if s.get("pair") == "vi-en" and m.get("tts") == "READY" and m.get("vinai_ct2") == "READY":
                    break
            except OSError:
                pass
            if time.time() - t0 > args.ready_timeout_s:
                print("models not all READY; starting anyway", flush=True)
                break
            time.sleep(2)
        run["ready_s"] = round(time.time() - t0, 1)
        print(f"ready after {run['ready_s']} s", flush=True)

        call("/api/conversation/start", "POST")
        start = last_change = time.time()
        count = 0
        while True:
            time.sleep(3)
            s = call("/api/state", timeout=15)
            n = int(s.get("history_count") or 0)
            if n != count:
                count, last_change = n, time.time()
                print(f"{time.time() - start:6.0f} s  turns={n}", flush=True)
            if n >= len(wavs):
                break
            if time.time() - last_change > args.idle_s:
                print("idle: no new turn", flush=True)
                break
            if time.time() - start > args.max_minutes * 60:
                print("max minutes reached", flush=True)
                break
        call("/api/conversation/stop", "POST")
        run["conversation_s"] = round(time.time() - start, 1)
        end = time.time() + 60
        while time.time() < end:  # let an in-flight turn finish
            s = call("/api/state", timeout=15)
            if not s.get("busy") and not s.get("speaking"):
                break
            time.sleep(1)

        (out / "session.json").write_bytes(call("/api/session/export.json", raw=True))
        (out / "session.csv").write_bytes(call("/api/session/export.csv", raw=True))
        (out / "system.json").write_text(json.dumps(call("/api/system"), ensure_ascii=False, indent=1), encoding="utf-8")
        run["turns"] = count
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
        log.close()
        (out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")

    cmd = [str(py), str(REPO / "scripts" / "score_session_scenario.py"), "--session", str(out / "session.json"),
           "--scenario", str(REPO / args.scenario), "--out", str(out / "score")]
    if ids and ids[0] == 1:
        cmd += ["--limit", str(ids[-1])]
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=REPO, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


if __name__ == "__main__":
    sys.exit(main())
