"""End-to-end evaluation of the VI<->ZH / VI<->KO engines on the organizer samples.

For each direction (vi->zh, zh->vi, vi->ko, ko->vi): source audio -> ASR (CER vs the source
text) -> MT (BLEU / chrF vs the target text) -> TTS on the first N translations (time to first
audio chunk, total synthesis time, RTF). Optional ``--text-mt`` also scores MT from the
reference source text (MT quality without ASR errors).

    .venv\\Scripts\\python.exe scripts\\eval_pairs.py                      # all four directions
    .venv\\Scripts\\python.exe scripts\\eval_pairs.py --directions ko-vi --limit 50 --text-mt
    .venv\\Scripts\\python.exe scripts\\eval_pairs.py --stage asr          # ASR only

Writes data/reports/pairs/<timestamp>/summary.json and items_<direction>.jsonl.
BLEU tokenisation: 'zh' for Chinese, 'flores200' SentencePiece for Korean, '13a' for Vietnamese.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.pipeline.pairs import PairEngines, load_config  # noqa: E402
from src.pipeline.pairs.samples import PAIR_LAYOUT, SAMPLE_ROOT, convert_pair, load_samples  # noqa: E402
from src.pipeline.pairs.textnorm import bleu_tokenizer, cer_normalize, load_audio_16k  # noqa: E402

DIRECTIONS = ("vi-zh", "zh-vi", "vi-ko", "ko-vi")


def _pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))], 1)


def _stats(values):
    return {"p50": _pct(values, 0.5), "p90": _pct(values, 0.9), "mean": round(statistics.fmean(values), 1) if values else None,
            "n": len(values)}


def _mt_scores(hyps, refs, tgt):
    from sacrebleu.metrics import BLEU, CHRF

    if not hyps:
        return {}
    metric = BLEU(tokenize=bleu_tokenizer(tgt))
    bleu = metric.corpus_score(hyps, [refs])
    chrf = CHRF().corpus_score(hyps, [refs])
    return {"bleu": round(bleu.score, 2), "chrf": round(chrf.score, 2), "bleu_tokenize": bleu_tokenizer(tgt),
            "signature": str(metric.get_signature())}


def _cer(hyps, refs):
    import jiwer

    if not hyps:
        return None
    return round(jiwer.cer([cer_normalize(r) or "-" for r in refs], [cer_normalize(h) or "-" for h in hyps]), 4)


def _rss_mb():
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6)
    except Exception:
        return None


def _peak_rss_mb():
    try:
        import psutil

        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 1e6)
    except Exception:
        return None


def evaluate_direction(eng, direction, args, out_dir):
    src, tgt = direction.split("-")
    pair = "vi_" + (tgt if src == "vi" else src)
    other = PAIR_LAYOUT[pair]["other"]
    convert_pair(pair)
    rows = load_samples(pair)
    if args.split != "all":  # fixed split by sample index: DEV = even, TEST = odd (13/11/2026)
        rows = [r for i, r in enumerate(rows) if i % 2 == (0 if args.split == "dev" else 1)]
    rows = [r for r in rows if r.get(f"{src}_audio")] if args.stage != "mt" else rows
    rows = rows[args.offset:]
    if args.limit:
        rows = rows[: args.limit]
    items, asr_ms, mt_ms, text_mt_ms, tts_first, tts_total, tts_rtf, e2e_first = [], [], [], [], [], [], [], []
    items_fh = open(out_dir / f"items_{direction}.jsonl", "w", encoding="utf-8")  # written as we go
    if args.stage == "all" and args.tts_n > 0:
        # Load and warm the target voice now so the first timed item excludes model loading.
        for _ in eng.synthesize_stream({"zh": "你好。", "ko": "안녕하세요.", "vi": "Xin chào."}[tgt], tgt):
            pass
    for i, r in enumerate(rows):
        item = {"id": r["id"], "src_ref": r[src], "tgt_ref": r[tgt]}
        src_text = r[src]
        if args.stage in ("all", "asr"):
            audio = load_audio_16k(SAMPLE_ROOT / pair / r[f"{src}_audio"])
            if i == 0:
                eng.transcribe(audio, src)  # warm-up, excluded from timing
            a = eng.transcribe(audio, src)
            item.update(asr_text=a["text"], asr_ms=round(a["ms"], 1), asr_conf=a.get("confidence"),
                        audio_s=round(len(audio) / 16000, 2))
            asr_ms.append(a["ms"])
            src_text = a["text"]
        if args.stage in ("all", "mt"):
            if i == 0:
                eng.translate(src_text or "xin chào", src, tgt)
            if args.stage == "all" or not args.text_mt:
                m = eng.translate(src_text, src, tgt, exclude_ids={r["id"]})
                item.update(mt_text=m["text"], mt_ms=round(m["ms"], 1), mt_backend=m["backend"], glossary=m["glossary"])
                if m.get("candidates"):
                    item.update(mt_candidates=m["candidates"], mt_stage_ms=m.get("stage_ms"))
                mt_ms.append(m["ms"])
            if args.text_mt:
                m2 = eng.translate(r[src], src, tgt, exclude_ids={r["id"]})
                item.update(text_mt=m2["text"], text_mt_ms=round(m2["ms"], 1), text_mt_backend=m2["backend"])
                if m2.get("candidates"):
                    item.update(text_mt_candidates=m2["candidates"], text_mt_stage_ms=m2.get("stage_ms"))
                text_mt_ms.append(m2["ms"])
        if args.stage == "all" and i < args.tts_n and item.get("mt_text"):
            t0 = time.perf_counter()
            first = None
            samples, rate = 0, None
            for chunk, rate in eng.synthesize_stream(item["mt_text"], tgt):
                if first is None:
                    first = (time.perf_counter() - t0) * 1000
                samples += len(chunk)
            total = (time.perf_counter() - t0) * 1000
            dur = samples / rate if rate else 0.0
            item.update(tts_first_ms=round(first or 0, 1), tts_total_ms=round(total, 1), tts_audio_s=round(dur, 2))
            tts_first.append(first or 0)
            tts_total.append(total)
            if dur:
                tts_rtf.append(total / 1000 / dur)
            e2e_first.append(item["asr_ms"] + item["mt_ms"] + (first or 0))
        items.append(item)
        items_fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        items_fh.flush()
        if args.verbose:
            print(json.dumps(item, ensure_ascii=False), flush=True)
    items_fh.close()
    res = {"direction": direction, "n": len(items)}
    if asr_ms:
        res["asr"] = {"cer": _cer([it["asr_text"] for it in items], [it["src_ref"] for it in items]),
                      "ms": _stats(asr_ms),
                      "rtf": round(sum(asr_ms) / 1000 / max(1e-6, sum(it["audio_s"] for it in items)), 3)}
    if mt_ms:
        key = "e2e_mt" if asr_ms else "mt"
        res[key] = {**_mt_scores([it["mt_text"] for it in items], [it["tgt_ref"] for it in items], tgt),
                    "ms": _stats(mt_ms)}
    if text_mt_ms:
        res["text_mt"] = {**_mt_scores([it["text_mt"] for it in items], [it["tgt_ref"] for it in items], tgt),
                          "ms": _stats(text_mt_ms)}
    if tts_first:
        res["tts"] = {"first_chunk_ms": _stats(tts_first), "total_ms": _stats(tts_total),
                      "rtf_mean": round(statistics.fmean(tts_rtf), 3) if tts_rtf else None}
        res["eou_to_first_audio_ms"] = _stats(e2e_first)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--directions", nargs="+", default=list(DIRECTIONS), choices=DIRECTIONS)
    ap.add_argument("--stage", choices=("all", "asr", "mt"), default="all")
    ap.add_argument("--limit", type=int, default=0, help="first N samples per direction (0 = all)")
    ap.add_argument("--offset", type=int, default=0, help="skip the first N samples")
    ap.add_argument("--split", choices=("all", "dev", "test"), default="all",
                    help="dev = even sample index, test = odd (tune on dev only), applied before offset/limit")
    ap.add_argument("--tts-n", type=int, default=10, help="synthesize the first N translations per direction")
    ap.add_argument("--text-mt", action="store_true", help="also translate the reference source text")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mt-backend", default=None, help="override mt.default (name under mt.backends)")
    ap.add_argument("--no-memory", action="store_true", help="disable the sample translation memory")
    ap.add_argument("--vi-asr", choices=["config", "app"], default="config",
                    help="app = the desktop worker's Vietnamese ASR (router: gipformer), as in the real app")
    ap.add_argument("--set", nargs="*", help="override config values: dotted.key=yaml_value")
    ap.add_argument("--mode", default=None,
                    help="translation mode for every direction (mt.modes: fast | accurate); default = config default")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.mt_backend:
        cfg["mt"]["default"] = args.mt_backend
        cfg["mt"]["directions"] = {}
    if args.no_memory:
        cfg.pop("memory", None)
    for kv in args.set or []:  # e.g. --set memory.k=3 tts.ko.num_steps=6
        key, val = kv.split("=", 1)
        node, parts = cfg, key.split(".")
        while len(parts) > 1:
            # keys may contain dots (backend "nllb-1.3b"): take the longest existing key first
            for n in range(len(parts) - 1, 0, -1):
                name = ".".join(parts[:n])
                if isinstance(node.get(name), dict):
                    break
            else:
                name, n = parts[0], 1
            node, parts = node.setdefault(name, {}), parts[n:]
        node[parts[0]] = yaml.safe_load(val)
    out_dir = Path(args.out) if args.out else ROOT / "data" / "reports" / "pairs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    delegates = None
    if args.vi_asr == "app":  # the worker hands its own Vietnamese ASR to PairEngines
        from src.pipeline.asr.router import PairSpeechRecognizer
        from src.pipeline.pairs.bridge import RouterASRDelegate

        app_asr = yaml.safe_load((ROOT / "configs" / "pipeline_config.yaml").read_text(encoding="utf-8"))["asr"]
        delegates = {"asr": {"vi": RouterASRDelegate(PairSpeechRecognizer(app_asr, ROOT, threads=4), "vi")}}
    eng = PairEngines(cfg, delegates=delegates)
    if args.mode:
        for d in args.directions:
            foreign = [x for x in d.split("-") if x != "vi"][0]
            if args.mode in eng.modes(foreign, installed_only=False):
                eng.set_mode(foreign, args.mode)
    t0 = time.perf_counter()
    summary = {"started": datetime.now().isoformat(timespec="seconds"), "config": cfg, "args": vars(args),
               "supported": eng.supported(), "machine": {"cpu_count": os.cpu_count()}, "directions": {}}
    for d in args.directions:
        print(f"== {d}", flush=True)
        res = evaluate_direction(eng, d, args, out_dir)
        summary["directions"][d] = res
        print(json.dumps(res, ensure_ascii=False), flush=True)
    summary["rss_mb_end"] = _rss_mb()
    summary["rss_mb_peak"] = _peak_rss_mb()
    summary["modes"] = {l: eng.mode(l) for l in ("zh", "ko")}
    summary["wall_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'summary.json'}")
    eng.close()
    return summary


if __name__ == "__main__":
    main()
