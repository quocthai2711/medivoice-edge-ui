"""Score an OVAC eval-mode self-test run against the organizers' references.

    python scripts/score_eval_output.py <pair_dir> [--comet <comet python>]

<pair_dir> holds input/manifest.csv, refs.jsonl, selftest_output/ (result.csv, audio/) and the
optional trace (MEDIVOICE_EVAL_TRACE, *.jsonl: ASR text and per-stage times per id; the last
record per id wins). Writes <pair_dir>/scores.json and prints a summary.

Per direction:
  BLEU, chrF++ (sacreBLEU 2.6, CHRF word_order=2), and chrF2; BLEU tokenizer zh for Chinese,
  flores200 for Korean, 13a otherwise. Hypothesis = result.csv output_text (the text sent to
  TTS). Rows that are not "ok" count as empty hypotheses (the judges score them 0).
  COMET-22 (Unbabel/wmt22-comet-da) when --comet points at a Python with unbabel-comet.
  ASR: WER (en, vi word level; vi = syllable error rate) or CER (zh, ko) against the source
  sentence, normalised (NFKC, lowercase, punctuation removed).
  Latency: duration_ms p50/p95, per-stage ASR/MT/TTS p50/p95, RTF (ASR: asr_ms / input
  seconds, TTS: tts_ms / output seconds).
  Output audio: sample rate, peak dBFS, integrated LUFS of every WAV.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def pct(xs, q):
    ys = sorted(xs)
    if not ys:
        return None
    return round(ys[min(len(ys) - 1, int(round(q * (len(ys) - 1))))], 1)


def edit_rate(hyps, refs, chars: bool) -> float:
    import jiwer  # noqa: PLC0415

    if chars:
        h = [" ".join(norm(x).replace(" ", "")) or "∅" for x in hyps]
        r = [" ".join(norm(x).replace(" ", "")) for x in refs]
    else:
        h = [norm(x) or "∅" for x in hyps]
        r = [norm(x) for x in refs]
    return round(100 * jiwer.wer(r, h), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pair_dir")
    ap.add_argument("--comet", default=None, help="python executable to run COMET with")
    ap.add_argument("--comet-lib", default=r"D:\QBao projects\_tmp\cometlib")
    ap.add_argument("--comet-ckpt", default=r"D:\QBao projects\_tmp\comet22\checkpoints\model.ckpt")
    ap.add_argument("--out", default="selftest_output")
    a = ap.parse_args()
    d = Path(a.pair_dir)
    from sacrebleu.metrics import BLEU, CHRF  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from src.eval.ovac_eval import integrated_lufs  # noqa: PLC0415

    refs = {r["id"]: r for r in (json.loads(x) for x in (d / "refs.jsonl").read_text(encoding="utf-8").splitlines() if x)}
    res = {}
    with open(d / a.out / "result.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            res[r["id"]] = r
    trace = {}
    for tp in sorted(d.glob("trace*.jsonl")):
        for line in tp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                trace[t["id"]] = t
    manifest = list(csv.DictReader(open(d / "input" / "manifest.csv", encoding="utf-8")))
    out = {"n_manifest": len(manifest), "n_result": len(res), "directions": {}}
    by_dir: dict[str, list] = {}
    for m in manifest:
        by_dir.setdefault(m["direction"], []).append(m["id"])
    comet_jobs = []
    for direction, ids in by_dir.items():
        src, tgt = direction[:2], direction[3:]
        hyps = [(res[i]["output_text"] if res.get(i, {}).get("status") == "ok" else "") for i in ids]
        rr = [refs[i]["ref"] for i in ids]
        tok = "zh" if tgt == "zh" else ("flores200" if tgt == "ko" else "13a")
        bleu = BLEU(tokenize=tok).corpus_score(hyps, [rr]).score
        chrfpp = CHRF(word_order=2).corpus_score(hyps, [rr]).score
        chrf2 = CHRF().corpus_score(hyps, [rr]).score
        # "btc_form": both sides lowercased, punctuation removed, whitespace collapsed (the
        # organizers' EN->VI references ship in this form; same treatment for every direction).
        hn, rn = [norm(x) for x in hyps], [norm(x) for x in rr]
        bleu_n = BLEU(tokenize=tok).corpus_score(hn, [rn]).score
        chrfpp_n = CHRF(word_order=2).corpus_score(hn, [rn]).score
        statuses = {}
        for i in ids:
            s = res.get(i, {}).get("status", "missing")
            statuses[s] = statuses.get(s, 0) + 1
        tr = [trace[i] for i in ids if i in trace and trace[i].get("status") == "ok"]
        asr_h = [trace[i].get("asr_text", "") if i in trace else "" for i in ids]
        asr_r = [refs[i]["source"] for i in ids]
        chars = src in ("zh", "ko")
        dur = [int(res[i]["duration_ms"]) for i in ids if res.get(i, {}).get("status") == "ok"]
        e = {
            "n": len(ids), "status": statuses,
            "bleu": round(bleu, 2), "chrf_pp": round(chrfpp, 2), "chrf2": round(chrf2, 2),
            "bleu_btc_form": round(bleu_n, 2), "chrf_pp_btc_form": round(chrfpp_n, 2),
            "bleu_tokenize": tok,
            ("asr_cer" if chars else "asr_wer"): edit_rate(asr_h, asr_r, chars),
            "duration_ms": {"p50": pct(dur, .5), "p95": pct(dur, .95), "max": max(dur) if dur else None, "mean": round(statistics.mean(dur), 1) if dur else None},
            "asr_ms": {"p50": pct([t["asr_ms"] for t in tr], .5), "p95": pct([t["asr_ms"] for t in tr], .95)},
            "mt_ms": {"p50": pct([t["mt_ms"] for t in tr], .5), "p95": pct([t["mt_ms"] for t in tr], .95)},
            "tts_ms": {"p50": pct([t["tts_ms"] for t in tr], .5), "p95": pct([t["tts_ms"] for t in tr], .95)},
            "asr_rtf_p50": pct([t["asr_ms"] / 1000 / t["audio_in_s"] for t in tr if t.get("audio_in_s")], .5),
            "tts_rtf_p50": pct([t["tts_ms"] / 1000 / t["audio_out_s"] for t in tr if t.get("audio_out_s")], .5),
            "n_traced": len(tr),
        }
        if e["asr_rtf_p50"] is not None:
            e["asr_rtf_p50"] = round(float(np.median([t["asr_ms"] / 1000 / t["audio_in_s"] for t in tr if t.get("audio_in_s")])), 3)
            e["tts_rtf_p50"] = round(float(np.median([t["tts_ms"] / 1000 / t["audio_out_s"] for t in tr if t.get("audio_out_s")])), 3)
        out["directions"][direction] = e
        comet_jobs.append((direction, [{"src": refs[i]["source"], "mt": h, "ref": refs[i]["ref"]} for i, h in zip(ids, hyps)]))
    # audio check
    rates, peaks, louds, bad = {}, [], [], []
    for i, r in res.items():
        p = d / a.out / "audio" / f"{i}.wav"
        if r["status"] == "ok":
            if not p.is_file():
                bad.append(i)
                continue
            info = sf.info(str(p))
            x, sr = sf.read(str(p), dtype="float64")
            rates[sr] = rates.get(sr, 0) + 1
            if info.channels != 1 or info.subtype != "PCM_16" or len(x) == 0:
                bad.append(i)
            peaks.append(20 * np.log10(max(1e-9, float(np.max(np.abs(x))))))
            L = integrated_lufs(x, sr)
            if L is not None:
                louds.append(L)
        elif p.exists():
            bad.append(i)
    out["audio"] = {"sample_rates": rates, "peak_dbfs_max": round(max(peaks), 2) if peaks else None,
                    "lufs_p50": round(statistics.median(louds), 2) if louds else None,
                    "lufs_min": round(min(louds), 2) if louds else None, "lufs_max": round(max(louds), 2) if louds else None,
                    "bad": bad}
    # file checks
    raw = (d / a.out / "result.csv").read_bytes()
    out["result_csv"] = {"bom": raw.startswith(b"\xef\xbb\xbf"), "crlf": b"\r" in raw,
                         "order_ok": [r["id"] for r in csv.DictReader(open(d / a.out / "result.csv", encoding="utf-8"))] == [m["id"] for m in manifest],
                         "done": (d / a.out / "DONE").read_text(encoding="utf-8").strip() if (d / a.out / "DONE").is_file() else None}
    if a.comet:
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "jobs.json"
            jp.write_text(json.dumps(comet_jobs, ensure_ascii=False), encoding="utf-8")
            # --comet <python>; COMET library dir and wmt22-comet-da checkpoint (offline)
            py = a.comet
            lib = a.comet_lib
            ckpt = a.comet_ckpt
            code = (
                "import json,sys\n"
                f"sys.path.insert(0, {lib!r})\n"
                "from comet import load_from_checkpoint\n"
                f"m=load_from_checkpoint({ckpt!r})\n"
                "jobs=json.load(open(sys.argv[1],encoding='utf-8'))\n"
                "out={}\n"
                "for d,data in jobs:\n"
                "  o=m.predict(data,batch_size=16,gpus=0,progress_bar=False)\n"
                "  out[d]=round(100*o.system_score,2)\n"
                "print('COMET_JSON'+json.dumps(out))\n"
            )
            env = dict(__import__("os").environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_HOME=r"D:\QBao projects\_hf_cache", PYTHONUTF8="1")
            cp = subprocess.run([py, "-c", code, str(jp)], capture_output=True, text=True, encoding="utf-8", env=env)
            line = [x for x in cp.stdout.splitlines() if x.startswith("COMET_JSON")]
            if line:
                for k, v in json.loads(line[0][10:]).items():
                    out["directions"][k]["comet22"] = v
            else:
                out["comet_error"] = (cp.stderr or "")[-1500:]
    (d / "scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
