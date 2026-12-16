"""Run several experiment commands one after another inside ONE locked run (one model process
at a time, never two): free windows on this machine are rare, so related short runs share one.

    multi.py ["env:KEY=VALUE" ...] "script.py args..." "script2.py args..."
    (script paths are relative to this folder unless they contain a slash; an
     "env:KEY=VALUE" argument sets an environment variable for the commands after it)
"""
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
worst = 0
for spec in sys.argv[1:]:
    if spec.startswith("env:"):
        key, _, value = spec[4:].partition("=")
        os.environ[key] = value
        print(f"[multi] env {key}={value}", flush=True)
        continue
    parts = shlex.split(spec, posix=True)
    script = parts[0]
    if "/" not in script and "\\" not in script:
        script = str(HERE / script)
    t0 = time.time()
    print(f"[multi] start: {spec}", flush=True)
    rc = subprocess.call([sys.executable, script, *parts[1:]])
    print(f"[multi] done rc={rc} in {time.time() - t0:.0f}s: {spec}", flush=True)
    worst = worst or rc
sys.exit(worst)
