"""Final check of the REAL worker path (medivoice_desktop_app.py --worker, cmd "translate",
tier vinai_ct2): the 200 saved ASR transcripts of the organiser VI<->EN clips (and optionally
the drug challenge sentences) through the worker exactly as the app sends them.

    worker_check.py --tag after [--sets trace drugs] [--env KEY=VAL ...]

ASR preloading is switched off (MEDIVOICE_ASR_PRELOAD=0): only the VinAI models are loaded.
Writes out/worker_<tag>_<set>.jsonl and prints BLEU / chrF / critical info / gate / mt_ms for
ALL, DEV, TEST, plus a comparison with the shipped outputs of 28/11.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402

ROOT = mtscore.ROOT
OUT = ROOT / "data" / "reports" / "mt_2026_11" / "out"
OUT.mkdir(parents=True, exist_ok=True)
TRACE_DIR = Path(r"D:\QBao projects\_tmp\ovac_selftest\final_vi_en")


class Worker:
    def __init__(self, extra_env):
        env = dict(os.environ)
        env.update({"MEDIVOICE_ASR_PRELOAD": "0", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
        env.update(extra_env)
        self.err = open(OUT / "worker_check_stderr.log", "a", encoding="utf-8")
        self.proc = subprocess.Popen([sys.executable, str(ROOT / "medivoice_desktop_app.py"), "--worker"], cwd=ROOT,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True,
                                     encoding="utf-8", bufsize=1, env=env)
        self.req = 0
        self.wait(lambda m: m.get("tier") == "vinai_ct2" and m.get("type") in ("ready", "error"))

    def wait(self, pred):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("worker exited")
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if pred(msg):
                return msg

    def translate(self, text, direction):
        self.req += 1
        req = self.req
        self.proc.stdin.write(json.dumps({"cmd": "translate", "req_id": req, "text": text, "direction": direction,
                                          "tier": "vinai_ct2"}) + "\n")
        self.proc.stdin.flush()
        return self.wait(lambda m: m.get("type") == "result" and m.get("req_id") == req)

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
        self.err.close()


def load(name):
    rows = []
    if name == "trace":
        refs = {r["id"]: r for r in (json.loads(x) for x in (TRACE_DIR / "refs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
        per = {}
        for line in (TRACE_DIR / "trace_run1.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            d = t["direction"].replace("2", "_to_")
            i = per.get(d, 0)
            per[d] = i + 1
            r = refs[t["id"]]
            rows.append({"id": t["id"], "direction": d, "idx": i, "source": r["source"], "ref": r["ref"],
                         "input": t.get("asr_text") or "", "shipped": t.get("output_text") or ""})
    else:
        for d, (fn, sk, rk) in {"vi_to_en": ("vi_to_en_drugs.jsonl", "vi", "en_ref"), "en_to_vi": ("en_to_vi_drugs.jsonl", "en", "vi_ref")}.items():
            for i, line in enumerate(x for x in (ROOT / "data/challenge/drugs" / fn).read_text(encoding="utf-8").splitlines() if x.strip()):
                r = json.loads(line)
                rows.append({"id": r["id"], "direction": d, "idx": i, "source": r[sk], "ref": r[rk], "input": r[sk], "shipped": None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", nargs="+", default=["trace"])
    ap.add_argument("--env", nargs="*", default=[])
    ap.add_argument("--directions", nargs="+", default=["vi_to_en", "en_to_vi"])
    a = ap.parse_args()
    extra = dict(kv.split("=", 1) for kv in a.env)
    w = Worker(extra)
    try:
        for name in a.sets:
            rows = [r for r in load(name) if r["direction"] in a.directions]
            for r in rows:
                if not r["input"].strip():
                    r["out"], r["codes"], r["mt_ms"], r["engine"] = "", ["empty_source"], 0.0, ""
                    continue
                t0 = time.perf_counter()
                res = w.translate(r["input"], r["direction"])
                r["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                r["out"] = res.get("normalized_output") or ""
                r["codes"] = res.get("safety_issue_codes") or []
                r["mt_ms"] = float(res.get("mt_ms") or 0) + float(res.get("norm_ms") or 0)
                r["engine"] = res.get("engine_used")
                r["origin"] = res.get("origin")
            with open(OUT / f"worker_{a.tag}_{name}.jsonl", "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            for d in a.directions:
                src, tgt = d.split("_to_")
                sub = [r for r in rows if r["direction"] == d]
                if name == "trace":
                    same = sum(1 for r in sub if r["out"] == r["shipped"])
                    print(f"## worker {a.tag} {name} {d}: identical to the shipped outputs on {same}/{len(sub)}")
                for split, sel in (("ALL", sub), ("DEV", [r for r in sub if r["idx"] % 2 == 0]), ("TEST", [r for r in sub if r["idx"] % 2 == 1])):
                    hyps = [r["out"] for r in sel]
                    sc = mtscore.mt_scores(hyps, [r["ref"] for r in sel], tgt)
                    crit = mtscore.critical([{"id": r["id"], "source": r["source"], "ref": r["ref"], "hyp": h} for r, h in zip(sel, hyps)], src, tgt)
                    ms = [r["mt_ms"] for r in sel if r.get("origin") != "FLASH_CACHE"]
                    gate = sum(1 for r in sel if r["codes"])
                    print(f"   {name} {d} {split:4s} {mtscore.fmt(sc)} | crit {crit['correct']}/{crit['items']} {crit['cats']} | gate {gate} "
                          f"| empty {sum(1 for h in hyps if not h)} | mt ms p50 {mtscore.pct(ms, .5)} p90 {mtscore.pct(ms, .9)} mean {sum(ms) / max(1, len(ms)):.0f}", flush=True)
    finally:
        w.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
