"""Re-run only the MT stage of an eval-mode run on its saved ASR text, to compare pipeline
changes without re-running ASR and TTS.

    python scripts/exp_mt_from_trace.py <pair_dir> <trace.jsonl> <out_dir> [--directions en2vi,vi2en]

<pair_dir> is a scored eval run (input/manifest.csv, refs.jsonl). For every traced row of the
chosen directions, the ASR text is sent through the app's worker exactly as eval mode does
(SubprocessPipelineClient.translate: MT, normalisation, number verbaliser, clinical safety gate).
Writes <out_dir>/selftest_output/result.csv (+ copies manifest and refs), so
scripts/score_eval_output.py and scripts/score_critical_info.py score it as a normal run.
Rows of other directions are copied from the original result.csv unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pair_dir")
    ap.add_argument("trace")
    ap.add_argument("out_dir")
    ap.add_argument("--directions", default="en2vi,vi2en")
    a = ap.parse_args()

    from src.eval.ovac_eval import Log, Pipeline, SentenceError, Trace  # noqa: PLC0415

    pair_dir, out_dir = Path(a.pair_dir), Path(a.out_dir)
    dirs = set(a.directions.split(","))
    (out_dir / "selftest_output").mkdir(parents=True, exist_ok=True)
    (out_dir / "input").mkdir(exist_ok=True)
    shutil.copy(pair_dir / "input" / "manifest.csv", out_dir / "input" / "manifest.csv")
    shutil.copy(pair_dir / "refs.jsonl", out_dir / "refs.jsonl")

    traces: dict[str, dict] = {}
    for line in Path(a.trace).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            traces[t["id"]] = t
    with open(pair_dir / "selftest_output" / "result.csv", encoding="utf-8", newline="") as f:
        orig = list(csv.DictReader(f))

    log = Log(out_dir / "selftest_output" / "log.txt")
    pipe = Pipeline(log)
    pipe.start()
    pairs = {tuple(sorted((d[:2], d[3:]), key=lambda x: x != "vi")) for d in dirs}
    new_trace = []
    rows = []
    try:
        for pair in sorted(pairs):
            pipe.use_pair(pair)
            for r in orig:
                t = traces.get(r["id"])
                d = (t or {}).get("direction", "")
                if d not in dirs or (d[:2], d[3:]) not in (pair, pair[::-1]):
                    continue
                src, tgt = d[:2], d[3:]
                asr = (t.get("asr_text") or "").strip()
                tr = Trace()
                status, text, msg = "ok", "", ""
                t0 = time.perf_counter()
                if not asr:
                    status, msg = r["status"], r["message"]
                else:
                    try:
                        text = pipe.mt(asr, src, tgt, time.monotonic() + 60, tr)
                    except SentenceError as exc:
                        status, msg = exc.status, str(exc)
                rows.append((r["id"], status, text, msg))
                new_trace.append({**t, "output_text": text, "status": status, "mt_ms": tr.mt_ms,
                                  "safety": tr.safety, "wall_ms": round((time.perf_counter() - t0) * 1000, 1)})
                print(f"{r['id']} {d} {status} {text[:90]}", flush=True)
    finally:
        pipe.close()
        log.close()

    done = {rid: (st, tx, ms) for rid, st, tx, ms in rows}
    with open(out_dir / "selftest_output" / "result.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "status", "output_text", "message", "duration_ms"])
        for r in orig:
            st, tx, ms = done.get(r["id"], (r["status"], r["output_text"], r["message"]))
            w.writerow([r["id"], st, tx, ms, r["duration_ms"]])
    with open(out_dir / "trace_mt.jsonl", "w", encoding="utf-8") as f:
        for t in new_trace:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
