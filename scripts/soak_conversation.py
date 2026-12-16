"""30-minute continuous-conversation soak through the real web app (real models, mic replay).

Starts `python -m src.web --mic-replay <mix dir>`, starts Hội thoại, samples state + worker RAM every
30 s for MINUTES, stops, and writes history + samples + a summary JSON to OUT.
Usage: .venv\Scripts\python.exe scripts\soak_conversation.py <repo> <mix_dir> <out_dir> [minutes]
(mix_dir = a folder of WAVs, e.g. BTC VE/EV clips interleaved; they are replayed in name order)
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

repo, mix, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
minutes = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
out.mkdir(parents=True, exist_ok=True)
PORT = 8791
BASE = f"http://127.0.0.1:{PORT}"


def call(path, method="GET", body=None, timeout=30):
    data = json.dumps(body or {}).encode() if method == "POST" else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


log = open(out / "server.log", "w", encoding="utf-8")
srv = subprocess.Popen([str(repo / ".venv/Scripts/python.exe"), "-m", "src.web", "--port", str(PORT), "--mic-replay", str(mix)],
                       cwd=repo, stdout=log, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    while True:
        try:
            s = call("/api/state")
            if s.get("models", {}).get("asr") == "READY" and s.get("models", {}).get("tts") == "READY":
                break
        except Exception:
            pass
        if time.time() - t0 > 300:
            raise SystemExit("server not ready in 300 s")
        time.sleep(2)
    print("ready after", round(time.time() - t0, 1), "s", flush=True)
    call("/api/conversation/start", "POST")
    start = time.time()
    samples = []
    while time.time() - start < minutes * 60:
        time.sleep(30)
        try:
            s = call("/api/state")
            sysi = call("/api/system")
        except Exception as e:
            samples.append({"t": round(time.time() - start), "error": str(e)})
            continue
        samples.append({"t": round(time.time() - start), "history": s.get("history_count"),
                        "continuous": s.get("continuous", {}).get("active"), "stage": s.get("stage"),
                        "rss": {k: v for k, v in (sysi.get("host") or sysi).items() if "rss" in k.lower()}})
        print(json.dumps(samples[-1], ensure_ascii=False), flush=True)
    call("/api/conversation/stop", "POST")
    time.sleep(20)
    hist = call("/api/history")
    (out / "history.json").write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done; history items:", len(hist) if isinstance(hist, list) else hist.keys(), flush=True)
finally:
    srv.terminate()
    try:
        srv.wait(timeout=20)
    except Exception:
        srv.kill()
