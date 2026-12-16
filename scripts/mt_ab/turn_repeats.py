"""How often is a source sentence repeated exactly within a day of real app turns?"""
import json
import sys
from collections import Counter
from pathlib import Path

d = Path(r"D:\QBao projects\medivoice-edge-submission\logs\benchmark")
tot = rep = 0
keys = Counter()
for p in sorted(d.glob("turns_*.jsonl")):
    seen = Counter()
    n = r = 0
    ms_rep = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        for k in e:
            keys[k] += 1
        if e.get("event") != "translate":
            continue
        text = e.get("source_text") or e.get("source") or e.get("text")
        if not text or e.get("origin") not in ("MODEL_RESULT", "FLASH_CACHE"):
            continue
        key = (e.get("direction"), " ".join(str(text).casefold().split()))
        n += 1
        if seen[key]:
            r += 1
            ms_rep.append(float(e.get("mt_ms") or 0))
        seen[key] += 1
    tot += n
    rep += r
    print(f"{p.name}: translate turns with text {n}, exact repeats {r}, mt_ms of repeats sum {sum(ms_rep):.0f}")
print("TOTAL", tot, "repeats", rep)
print("keys:", dict(keys.most_common(40)))
