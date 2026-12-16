"""Evaluate the app's ASR (+ language ID) on the user's own recordings (scripts/record_dataset.py).

    .venv\\Scripts\\python.exe scripts\\eval_user_voice.py [--speaker bao] [--split test|train|all]
        [--vi-model-dir models/asr/onnx/<fine-tuned>] [--tag baseline]

Per take: language ID within vi-en (as in Hội thoại), the transcript, and normalized WER (numbers
spelled out, case/punctuation ignored, the same normalizer as scripts/eval_asr.py). Also decodes
with the language forced (as in Từng câu). Writes data/reports/user_voice/<tag>/items.jsonl and
summary.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_asr import edit_distance, norm  # noqa: E402
from src.pipeline.asr.router import PairSpeechRecognizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", default="bao")
    ap.add_argument("--split", default="all", choices=["all", "test", "train"])
    ap.add_argument("--prefix", default="", help="optional sentence ID prefix filter (e.g. U or S)")
    ap.add_argument("--vi-model-dir", default=None, help="override the Vietnamese ASR model dir")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--app-trim", action="store_true",
                    help="prepare each take like an uploaded file (prepare_recorded_audio, tight trim)")
    ap.add_argument("--mic-path", action="store_true",
                    help="prepare each take like a live microphone turn (gentle trim since 28/11/2026, the "
                         "worker's per-engine lead-in); MEDIVOICE_MIC_TRIM_THRESHOLD=0.08 = the old rule")
    ap.add_argument("--out", default=None, help="report folder (default data/reports/user_voice/<tag>)")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    folder = ROOT / "data" / "user_recordings" / args.speaker
    rows = [json.loads(l) for l in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.prefix:
        rows = [r for r in rows if str(r["id"]).upper().startswith(args.prefix.upper())]
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]

    asr_cfg = copy.deepcopy(yaml.safe_load((ROOT / "configs" / "pipeline_config.yaml").read_text(encoding="utf-8"))["asr"])
    if args.vi_model_dir:
        asr_cfg["engines"]["vi"]["model_dir"] = args.vi_model_dir
    router = PairSpeechRecognizer(asr_cfg, ROOT, threads=4)

    out = Path(args.out) if args.out else ROOT / "data" / "reports" / "user_voice" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    agg = defaultdict(lambda: {"err": 0, "words": 0, "err_forced": 0, "lid_ok": 0, "n": 0, "exact": 0,
                               "err_x": 0, "words_x": 0})
    gentle = False
    t0 = time.perf_counter()
    with (out / "items.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            audio, sr = sf.read(folder / r["wav"], dtype="float32")
            assert sr == 16000
            if args.app_trim or args.mic_path:
                from src.desktop.audio_capture import (
                    AudioValidationError, keeps_lead_in, prepare_recorded_audio, trim_threshold_for)

                threshold = trim_threshold_for(bool(args.mic_path))
                try:
                    audio = prepare_recorded_audio(audio, trim_threshold=threshold)
                    if args.mic_path:  # the controller and the client both prepare a microphone turn
                        audio = prepare_recorded_audio(audio, trim_threshold=threshold)
                    gentle = keeps_lead_in(threshold)
                except AudioValidationError:
                    gentle = False
            auto = router.transcribe(audio, "auto", pair=("vi", "en"), gentle_trimmed=gentle)
            forced = router.transcribe(audio, r["lang"], pair=("vi", "en"), gentle_trimmed=gentle)
            ref = norm(r["text"], r["lang"])
            hyp_auto = norm(auto["text"], auto["lang"])
            hyp_forced = norm(forced["text"], r["lang"])
            e_auto = edit_distance(ref, hyp_auto)
            e_forced = edit_distance(ref, hyp_forced)
            # English: contractions written out on both sides ("I'm" = "I am"), forced language
            ref_x = norm(r["text"], r["lang"], expand=True)
            e_x = edit_distance(ref_x, norm(forced["text"], r["lang"], expand=True))
            for key in (f"{r['lang']}/{r['split']}", f"{r['lang']}/all", "all"):
                a = agg[key]
                a["n"] += 1
                a["words"] += len(ref)
                a["err"] += e_auto
                a["err_forced"] += e_forced
                a["lid_ok"] += int(auto["lang"] == r["lang"])
                a["exact"] += int(e_forced == 0)
                a["err_x"] += e_x
                a["words_x"] += len(ref_x)
            rec = {"id": r["id"], "take": r["take"], "lang": r["lang"], "split": r["split"], "ref": r["text"],
                   "auto_lang": auto["lang"], "auto_text": auto["text"], "forced_text": forced["text"],
                   "wer_auto": round(e_auto / max(1, len(ref)), 3), "wer_forced": round(e_forced / max(1, len(ref)), 3),
                   "lid_dual": auto.get("lid_dual"), "decode_ms": forced.get("decode_ms")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if e_forced or auto["lang"] != r["lang"]:
                print(f"{r['id']} t{r['take']} [{auto['lang']}] REF: {r['text']}\n      HYP: {forced['text']}", flush=True)
    summary = {k: {"n": v["n"], "words": v["words"],
                   "wer_auto_lid": round(100 * v["err"] / max(1, v["words"]), 2),
                   "wer_forced_lang": round(100 * v["err_forced"] / max(1, v["words"]), 2),
                   "wer_forced_expanded": round(100 * v["err_x"] / max(1, v["words_x"]), 2),
                   "errors_forced": v["err_forced"], "errors_forced_expanded": v["err_x"],
                   "lid_acc": f"{v['lid_ok']}/{v['n']}", "sentence_exact": f"{v['exact']}/{v['n']}"}
               for k, v in sorted(agg.items())}
    summary["_meta"] = {"speaker": args.speaker, "split": args.split,
                        "audio": "mic" if args.mic_path else ("app" if args.app_trim else "raw"),
                        "vi_model_dir": args.vi_model_dir or
                        asr_cfg["engines"]["vi"]["model_dir"], "seconds": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
