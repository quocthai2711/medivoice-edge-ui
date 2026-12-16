"""Offline benchmark of the shipped desktop pipeline on the organizers' 2 x 100 samples.

Drives the real desktop worker (``medivoice_desktop_app.py --worker``) over its
JSON protocol, exactly as the app does: the ASR router (gipformer vi / Parakeet en, language ID) on each sample
WAV, then MT with the selected tier. TTS time-to-first-audio is measured with the
configured voices (synthesized, not played). Run with the network disabled to
produce submission evidence.

Writes to ``<out>/<timestamp>/``:
  turns.jsonl    one raw record per sample (texts, per-stage timings, origin)
  summary.json   quality (BLEU/chrF2), latency p50/p95, peak RAM, model sizes, host
  summary.md     the same as a table for the submission document
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SETS = {
    "vi_to_en": ("data/phase3_sample/vi_to_en_samples_100.jsonl", "vi", "en_ref", "vi"),
    "en_to_vi": ("data/phase3_sample/en_to_vi_samples_100_official.jsonl", "en", "vi_ref", "en"),
}
MODEL_DIRS = {
    "ASR VI (gipformer-65M RNN-T INT8, sherpa-onnx)": "models/asr/onnx/gipformer-65m-rnnt-int8",
    "ASR EN (Parakeet-TDT-0.6B-v2 INT8, sherpa-onnx)": "models/asr/onnx/parakeet-tdt-0.6b-v2-int8",
    "Language ID (whisper-tiny CT2)": "models/asr/ct2/whisper-tiny-lid",
    "VAD (Silero v6.2)": "models/asr/vad/silero_vad.onnx",
    "MT VI→EN (VinAI v2 INT8)": "models/mt/ct2/vinai-vi2en-v2-int8",
    "MT EN→VI (VinAI v2 INT8)": "models/mt/ct2/vinai-en2vi-v2-int8",
    "TTS VI (VieNeu v3 Turbo INT8 + codec)": "models/tts/vieneu_hf",
    "TTS EN female (Piper cori-medium)": "models/tts/en_GB-cori-medium.onnx",
    "TTS EN male (Piper john-medium)": "models/tts/en_US-john-medium.onnx",
}


def _board_model() -> str:
    """Linux boards leave platform.processor() empty; use the device-tree model."""
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            return Path(path).read_text(errors="replace").strip("\x00\n ")
        except OSError:
            continue
    return ""


def btc_form(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.sub(r"[^\w\s']", " ", text).split())


def size_mb(rel: str) -> float:
    path = REPO / rel
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return round(sum(p.stat().st_size for p in files) / 1e6, 1)


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 1)


class Worker:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(REPO / "medivoice_desktop_app.py"), "--worker"],
            cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1,
        )
        self.peak_rss = 0
        self._stop = threading.Event()
        threading.Thread(target=self._sample_rss, daemon=True).start()

    def _sample_rss(self) -> None:
        import psutil

        proc = psutil.Process(self.proc.pid)
        while not self._stop.is_set():
            try:
                # A Windows venv python.exe is a launcher; the interpreter is its child.
                tree = [proc, *proc.children(recursive=True)]
                self.peak_rss = max(self.peak_rss, sum(p.memory_info().rss for p in tree))
            except psutil.Error:
                return
            time.sleep(0.2)

    def send(self, payload: dict[str, Any]) -> None:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def wait(self, predicate, log) -> dict[str, Any]:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("worker exited")
            msg = json.loads(line)
            log.write(json.dumps({"worker": msg}, ensure_ascii=False) + "\n")
            if predicate(msg):
                return msg

    def close(self) -> None:
        self._stop.set()
        try:
            self.send({"cmd": "quit"})
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", default="vinai_ct2")
    parser.add_argument("--voice", default="female", choices=["female", "male"])
    parser.add_argument("--limit", type=int, default=0, help="samples per direction (0 = all)")
    parser.add_argument("--directions", nargs="+", default=list(SETS), choices=list(SETS))
    parser.add_argument("--out", type=Path, default=REPO / "data" / "reports" / "submission_benchmark")
    parser.add_argument("--vi-tts", default="vieneu", choices=["vieneu", "piper"],
                        help="piper = lighter Vietnamese voice (fallback for slow boards)")
    parser.add_argument("--auto-lang", action="store_true",
                        help="ASR identifies the spoken language itself (lang=auto), as the app does "
                             "with auto language detection; the turn is translated in the detected direction")
    args = parser.parse_args()

    import librosa
    import numpy as np
    import psutil
    import sacrebleu

    from src.desktop.pipeline_client import _build_desktop_tts_engine, _load_desktop_tts_config

    run_dir = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_log = (run_dir / "worker_log.jsonl").open("w", encoding="utf-8")
    turns_path = run_dir / "turns.jsonl"

    t0 = time.perf_counter()
    worker = Worker()
    worker.wait(lambda m: m.get("tier") == args.tier and m.get("type") in ("ready", "error"), raw_log)
    mt_cold_s = time.perf_counter() - t0

    tts = _build_desktop_tts_engine(_load_desktop_tts_config())
    if args.vi_tts == "piper" and hasattr(tts, "vi_vieneu_voices"):
        tts.vi_vieneu_voices = {}
    # Same English voice choice as board/tts_agent.py (what the app plays on the board).
    en_quality = os.environ.get("MEDIVOICE_EN_VOICE", "medium").strip()
    if en_quality and en_quality != "high" and hasattr(tts, "en_voice_paths"):
        for gender, path in list(tts.en_voice_paths.items()):
            alt = path.with_name(path.name.replace("-high.onnx", f"-{en_quality}.onnx"))
            if alt.is_file() and Path(f"{alt}.json").is_file():
                tts.en_voice_paths[gender] = alt
    from src.pipeline.tts_engine import split_for_streaming

    def tts_pieces(text: str, language: str) -> list[str]:
        # tts_agent.py plays English clause by clause; Vietnamese (VieNeu) streams itself.
        if language == "en" and os.environ.get("MEDIVOICE_TTS_CLAUSES", "1") != "0":
            return split_for_streaming(text)
        return [text]
    t1 = time.perf_counter()
    tts.load()
    tts_cold_s = time.perf_counter() - t1
    tts.set_gender(args.voice)
    this_proc = psutil.Process()

    records = []
    tmp = Path(tempfile.mkdtemp(prefix="btc_bench_"))
    req = 0
    for direction, (manifest, src_key, ref_key, lang) in SETS.items():
        if direction not in args.directions:
            continue
        rows = [json.loads(l) for l in (REPO / manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.limit:
            rows = rows[: args.limit]
        audio_dir = REPO / "data" / "phase3_sample" / "audio" / direction
        for row in rows:
            req += 1
            audio, _ = librosa.load(audio_dir / row["audio_filename"], sr=16000, mono=True)
            npy = tmp / f"{req}.npy"
            np.save(npy, audio.astype(np.float32))
            worker.send({"cmd": "transcribe", "req_id": req, "npy_path": str(npy),
                         "lang": "auto" if args.auto_lang else lang})
            asr = worker.wait(lambda m, r=req: m.get("type") == "asr_result" and m.get("req_id") == r, raw_log)
            served_dir = direction
            if args.auto_lang and asr.get("lang") in ("vi", "en"):
                served_dir = "vi_to_en" if asr["lang"] == "vi" else "en_to_vi"
            worker.send({"cmd": "translate", "req_id": 10000 + req, "text": asr["text"],
                         "direction": served_dir, "tier": args.tier})
            mt = worker.wait(lambda m, r=req: m.get("type") == "result" and m.get("req_id") == 10000 + r, raw_log)
            output = mt.get("normalized_output") or mt.get("raw_output") or ""
            served_target = "en" if served_dir == "vi_to_en" else "vi"
            first_ms = total_ms = None
            if output:
                start = time.perf_counter()
                for piece in tts_pieces(output, served_target):
                    for _rate, _chunk in tts._chunks(piece, served_target):
                        if first_ms is None:
                            first_ms = (time.perf_counter() - start) * 1000
                total_ms = (time.perf_counter() - start) * 1000
            record = {
                "id": row["id"], "direction": direction,
                "audio_seconds": round(len(audio) / 16000, 2),
                "gold_transcript": row[src_key], "asr_text": asr["text"],
                "reference": row[ref_key], "output": output, "raw_output": mt.get("raw_output", ""),
                "origin": mt.get("origin"), "engine": mt.get("engine_used"),
                "safety_passed": mt.get("safety_passed"), "safety_issue_codes": mt.get("safety_issue_codes"),
                "asr_ms": asr.get("asr_ms"), "mt_ms": mt.get("mt_ms"), "norm_ms": mt.get("norm_ms"),
                "detected_lang": asr.get("detected_lang"), "lid_ms": asr.get("lid_ms"),
                "tts_first_audio_ms": round(first_ms, 1) if first_ms is not None else None,
                "tts_total_ms": round(total_ms, 1) if total_ms is not None else None,
            }
            record["machine_turn_ms"] = round(
                (record["asr_ms"] or 0) + (record["mt_ms"] or 0) + (record["norm_ms"] or 0)
                + (record["tts_first_audio_ms"] or 0), 1)
            records.append(record)
            with turns_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{row['id']} asr={record['asr_ms']}ms mt={record['mt_ms']}ms "
                  f"tts1={record['tts_first_audio_ms']}ms | {output[:70]}", flush=True)
    peak_worker_mb = worker.peak_rss / 1e6
    worker.close()
    # This process holds Piper; VieNeu runs in a child server process.
    tts_rss_mb = sum(p.memory_info().rss for p in [this_proc, *this_proc.children(recursive=True)]) / 1e6
    tts.close()
    raw_log.close()

    summary: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "processor": platform.processor() or _board_model(),
                 "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
                 "cpu_threads": os.environ.get("MEDIVOICE_CPU_THREADS"),
                 "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None},
        "tier": args.tier, "voice": args.voice, "vi_tts": tts.voice_label("vi") if hasattr(tts, "voice_label") else "piper",
        "vinai_beams": os.environ.get("MEDIVOICE_VINAI_BEAMS") or "config",
        "cold_start_s": {"worker_until_mt_ready": round(mt_cold_s, 1), "tts_load": round(tts_cold_s, 1)},
        "peak_rss_mb": {"asr_mt_worker": round(peak_worker_mb), "app_process_with_tts": round(tts_rss_mb)},
        "model_sizes_mb": {name: size_mb(path) for name, path in MODEL_DIRS.items()},
        "directions": {},
    }
    for direction in args.directions:
        rs = [r for r in records if r["direction"] == direction]
        hyps = [r["output"] for r in rs]
        refs = [r["reference"] for r in rs]
        stat = lambda key: {"p50": pct([r[key] for r in rs if r[key] is not None], 0.5),
                            "p95": pct([r[key] for r in rs if r[key] is not None], 0.95),
                            "mean": round(statistics.mean([r[key] for r in rs if r[key] is not None]), 1)}
        summary["directions"][direction] = {
            "samples": len(rs),
            "bleu_btc_form": round(sacrebleu.corpus_bleu([btc_form(h) for h in hyps], [[btc_form(r) for r in refs]]).score, 2),
            "chrf2_btc_form": round(sacrebleu.corpus_chrf([btc_form(h) for h in hyps], [[btc_form(r) for r in refs]], word_order=2).score, 2),
            "bleu_cased": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "flash_cache_hits": sum(1 for r in rs if r["origin"] == "FLASH_CACHE"),
            "safety_blocked": sum(1 for r in rs if not r["safety_passed"]),
            "asr_ms": stat("asr_ms"), "mt_ms": stat("mt_ms"),
            "tts_first_audio_ms": stat("tts_first_audio_ms"), "machine_turn_ms": stat("machine_turn_ms"),
            "audio_seconds_mean": round(statistics.mean(r["audio_seconds"] for r in rs), 2),
        }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    lines = [f"# Benchmark {summary['generated_at']} — {summary['host']['processor']}, {summary['host']['ram_gb']} GB RAM", "",
             "| Chiều | Mẫu | BLEU | chrF2 | ASR p50/p95 ms | MT p50/p95 ms | TTS âm thanh đầu p50/p95 ms | Tổng máy p50/p95 ms | Bị chặn an toàn | Flash cache |",
             "|---|---:|---:|---:|---|---|---|---|---:|---:|"]
    for direction, d in summary["directions"].items():
        lines.append(f"| {direction} | {d['samples']} | {d['bleu_btc_form']} | {d['chrf2_btc_form']} | "
                     f"{d['asr_ms']['p50']} / {d['asr_ms']['p95']} | {d['mt_ms']['p50']} / {d['mt_ms']['p95']} | "
                     f"{d['tts_first_audio_ms']['p50']} / {d['tts_first_audio_ms']['p95']} | "
                     f"{d['machine_turn_ms']['p50']} / {d['machine_turn_ms']['p95']} | {d['safety_blocked']} | {d['flash_cache_hits']} |")
    lines += ["", f"RAM đỉnh: worker ASR+MT {summary['peak_rss_mb']['asr_mt_worker']} MB; tiến trình TTS {summary['peak_rss_mb']['app_process_with_tts']} MB.",
              f"Khởi động lạnh: worker tới khi MT sẵn sàng {summary['cold_start_s']['worker_until_mt_ready']} s; nạp TTS {summary['cold_start_s']['tts_load']} s.",
              "", "| Model | MB |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in summary["model_sizes_mb"].items()]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nEvidence: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
