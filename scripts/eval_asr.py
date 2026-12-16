"""ASR / LID / segmentation evaluation on the organizers' (BTC) samples.

Replaces the scattered scripts/exp_asr_*.py, exp_en_asr*.py, exp_lid*.py experiments.

Sub-commands (all run on CPU, offline; numbers are laptop numbers, measure alone for finals):

  asr     Transcribe the 100 VI + 100 EN BTC WAVs with one or more engine presets:
          normalized WER, decode time after end of audio (p50/p90), RTF, RAM.
            python scripts/eval_asr.py asr --presets gipformer parakeet-v2 --threads 4
  mt      Translate saved transcripts through the real worker (VinAI CT2, same pre/post
          processing as the app) and score BLEU / chrF2 against the BTC references.
            python scripts/eval_asr.py mt --runs gipformer parakeet-v2
  lid     Pair-restricted spoken language ID on the BTC WAVs, their first 1.0/1.5/2 s, and
          (optionally) the zh/ko samples.
            python scripts/eval_asr.py lid --threads 4
  stream  Concatenate BTC WAVs into long streams with realistic gaps and intra-sentence
          pauses, run the endpointer, report segmentation precision/recall and (with --asr)
          the WER/BLEU of the resulting sentences.
            python scripts/eval_asr.py stream --streams 6 --asr
  qmark   Text only: Vietnamese question-mark restoration on gold sentences (precision / recall
          of the restored "?", DEV / TEST split).
            python scripts/eval_asr.py qmark [--show dev]

Results go to data/reports/asr_eval/ (MEDIVOICE_ASR_EVAL_OUT=<dir> to write elsewhere).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# MEDIVOICE_ASR_EVAL_OUT: write the reports somewhere else (e.g. a scratch folder on another drive).
OUT = Path(os.environ.get("MEDIVOICE_ASR_EVAL_OUT") or REPO / "data" / "reports" / "asr_eval")
SETS = {
    "vi": ("data/phase3_sample/vi_to_en_samples_100.jsonl", "vi_to_en", "vi", "en_ref"),
    "en": ("data/phase3_sample/en_to_vi_samples_100_official.jsonl", "en_to_vi", "en", "vi_ref"),
}

PRESETS: dict[str, dict[str, Any]] = {
    # --- Vietnamese ---
    "phowhisper-small": {"type": "whisper_ct2", "language": "vi", "model_dir": "models/asr/ct2/phowhisper-small-int8",
                         "license": "BSD-3-Clause"},
    "phowhisper-small-fast": {"type": "whisper_ct2", "language": "vi", "fast": True,
                              "model_dir": "models/asr/ct2/phowhisper-small-int8", "license": "BSD-3-Clause"},
    "gipformer": {"type": "sherpa_transducer", "language": "vi",
                  "model_dir": "models/asr/onnx/gipformer-65m-rnnt-int8", "license": "MIT"},
    "gipformer-beam": {"type": "sherpa_transducer", "language": "vi", "decoding_method": "modified_beam_search",
                       "model_dir": "models/asr/onnx/gipformer-65m-rnnt-int8", "license": "MIT"},
    "gipformer-hot": {"type": "sherpa_transducer", "language": "vi", "decoding_method": "modified_beam_search",
                      "hotwords_file": "configs/medical_terms/asr_hotwords_vi.txt", "hotwords_score": 1.5,
                      "model_dir": "models/asr/onnx/gipformer-65m-rnnt-int8", "license": "MIT"},
    "gipformer-hot-spoken": {"type": "sherpa_transducer", "language": "vi", "decoding_method": "modified_beam_search",
                             "hotwords_file": "configs/medical_terms/asr_hotwords_vi.txt", "hotwords_score": 1.5,
                             "hotwords_lexicon_keys": ["vi_spoken"],
                             "model_dir": "models/asr/onnx/gipformer-65m-rnnt-int8", "license": "MIT"},
    "parakeet-hot-spoken": {"type": "sherpa_transducer", "language": "en", "model_type": "nemo_transducer",
                            "decoding_method": "modified_beam_search", "hotwords_score": 1.5,
                            "hotwords_file": "configs/medical_terms/asr_hotwords_en.txt",
                            "hotwords_lexicon_keys": ["en_spoken"],
                            "model_dir": "models/asr/onnx/parakeet-tdt-0.6b-v2-int8", "license": "CC-BY-4.0"},
    # gipformer fine-tuned on the user's voice (scripts/finetune_gipformer.py), app decoding settings
    "gipformer-ft-hot-spoken": {"type": "sherpa_transducer", "language": "vi", "decoding_method": "modified_beam_search",
                                "hotwords_file": "configs/medical_terms/asr_hotwords_vi.txt", "hotwords_score": 1.5,
                                "hotwords_lexicon_keys": ["vi_spoken"],
                                "model_dir": "models/asr/onnx/gipformer-65m-rnnt-int8-bao-ft", "license": "MIT"},
    "gipformer-hot25": {"type": "sherpa_transducer", "language": "vi", "decoding_method": "modified_beam_search",
                        "hotwords_file": "configs/medical_terms/asr_hotwords_vi.txt", "hotwords_score": 2.5,
                        "model_dir": "models/asr/onnx/gipformer-65m-rnnt-int8", "license": "MIT"},
    "vietasr-zipformer": {"type": "sherpa_transducer", "language": "vi",
                          "model_dir": "models/asr/onnx/zipformer-vi-int8-2025-04-20", "license": "Apache-2.0"},
    "hynt-zipformer-30m": {"type": "sherpa_transducer", "language": "vi",
                           "model_dir": "models/asr/onnx/hynt-zipformer-30m-int8", "license": "CC-BY-NC-ND-4.0"},
    # --- English ---
    "distil-small-en": {"type": "whisper_ct2", "language": "en", "model_dir": "models/asr/ct2/distil-small-en-int8",
                        "license": "MIT"},
    "distil-small-en-fast": {"type": "whisper_ct2", "language": "en", "fast": True,
                             "model_dir": "models/asr/ct2/distil-small-en-int8", "license": "MIT"},
    "whisper-small-en": {"type": "whisper_ct2", "language": "en", "fast": True,
                         "model_dir": "models/asr/ct2/whisper-small-en-ct2", "license": "MIT"},
    "whisper-turbo-en": {"type": "whisper_ct2", "language": "en", "fast": True,
                         "model_dir": "models/asr/ct2/whisper-large-v3-turbo-ct2", "license": "MIT"},
    "whisper-turbo-en-fw": {"type": "whisper_ct2", "language": "en",
                            "model_dir": "models/asr/ct2/whisper-large-v3-turbo-ct2", "license": "MIT"},
    "distil-large-v3.5": {"type": "whisper_ct2", "language": "en", "fast": True,
                          "model_dir": "models/asr/ct2/distil-large-v3.5-ct2", "license": "MIT"},
    "distil-large-v3.5-fw": {"type": "whisper_ct2", "language": "en",
                             "model_dir": "models/asr/ct2/distil-large-v3.5-ct2", "license": "MIT"},
    "parakeet-v2": {"type": "sherpa_transducer", "language": "en", "model_type": "nemo_transducer",
                    "model_dir": "models/asr/onnx/parakeet-tdt-0.6b-v2-int8", "license": "CC-BY-4.0"},
    "parakeet-hot": {"type": "sherpa_transducer", "language": "en", "model_type": "nemo_transducer",
                     "decoding_method": "modified_beam_search", "hotwords_file": "configs/medical_terms/asr_hotwords_en.txt",
                     "hotwords_score": 1.5, "model_dir": "models/asr/onnx/parakeet-tdt-0.6b-v2-int8", "license": "CC-BY-4.0"},
    "moonshine-base": {"type": "sherpa_moonshine", "language": "en",
                       "model_dir": "models/asr/onnx/moonshine-base-en-int8", "license": "MIT"},
}

FILLERS = {"um", "uh", "erm", "er", "hmm", "mm", "ah", "oh", "okey", "doke", "ừm", "ờ", "à", "ừ"}

# English spelling variants that are the same spoken words (28/11/2026): the BTC references are
# written out ("i am", "do not", "o clock"), Parakeet writes what was said ("I'm", "don't",
# "o'clock"). With ``expand=True`` both sides are brought to the written-out form, like the
# Whisper English normaliser does; "'s" and "'d" stay as they are (is/has, would/had are
# ambiguous). The default (expand=False) is the normaliser every earlier number used.
_EN_CONTRACTIONS = (
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"), (r"\bshan't\b", "shall not"),
    (r"\b(\w+)n't\b", r"\1 not"), (r"\bi'm\b", "i am"), (r"\b(\w+)'re\b", r"\1 are"), (r"\b(\w+)'ve\b", r"\1 have"),
    (r"\b(\w+)'ll\b", r"\1 will"), (r"\bwanna\b", "want to"), (r"\bgonna\b", "going to"), (r"\bgotta\b", "got to"),
    (r"(?:^|(?<=\s))'?cause\b", "because"), (r"\bo'clock\b", "o clock"), (r"\bokay\b", "ok"),
    (r"\balright\b", "all right"), (r"\ba\.m\.?(?=\s|$)", "am"), (r"\bp\.m\.?(?=\s|$)", "pm"),
)


def expand_en_contractions(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    for pattern, repl in _EN_CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    return text


# ----------------------------------------------------------------------------- helpers
def norm(text: str, lang: str, expand: bool = False) -> list[str]:
    """Normalized words: numbers spelled out, case/punctuation/apostrophes/fillers ignored.
    ``expand`` (English only): contractions written out on both sides (see _EN_CONTRACTIONS)."""
    from src.pipeline.number_verbalizer import verbalize_numbers

    if expand and lang == "en":
        text = expand_en_contractions(text)
    text = verbalize_numbers(text, lang)
    text = unicodedata.normalize("NFC", text).casefold().replace("'", "").replace("’", "")
    return [w for w in re.sub(r"[^\w\s]", " ", text).split() if w not in FILLERS]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(hyp)]


def btc_form(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def load_rows(lang: str, limit: int) -> list[dict[str, Any]]:
    manifest = SETS[lang][0]
    rows = [json.loads(l) for l in (REPO / manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[:limit]


def load_audio(lang: str, row: dict[str, Any]):
    import soundfile as sf
    import numpy as np

    path = REPO / "data/phase3_sample/audio" / SETS[lang][1] / row["audio_filename"]
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(audio, dtype=np.float32)


def rss_mb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 1e6


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))] if s else 0.0


_NATURAL_LEAD_IN: set[str] | None = None


def app_audio(audio, lang: str, microphone: bool = False):
    """The samples the recogniser of ``lang`` receives in the app.

    Default: a file (eval mode, "Nạp file WAV"): prepare_recorded_audio once, tight trim.
    ``microphone=True``: a live microphone turn since 28/11/2026: the controller and the
    client both prepare it with MIC_TRIM_THRESHOLD (the room's lead-in is kept), then the
    router re-applies the tight trim unless the language's engine is configured with
    ``natural_lead_in`` (English)."""
    global _NATURAL_LEAD_IN
    from src.desktop.audio_capture import (
        AudioValidationError, keeps_lead_in, prepare_recorded_audio, trim_threshold_for)
    from src.pipeline.asr.router import tight_trim

    threshold = trim_threshold_for(microphone)
    try:
        audio = prepare_recorded_audio(audio, trim_threshold=threshold)
        if microphone:
            audio = prepare_recorded_audio(audio, trim_threshold=threshold)
    except AudioValidationError:
        return audio
    if not keeps_lead_in(threshold):
        return audio
    if _NATURAL_LEAD_IN is None:
        import yaml

        cfg = yaml.safe_load((REPO / "configs/pipeline_config.yaml").read_text(encoding="utf-8")).get("asr", {})
        _NATURAL_LEAD_IN = {str(k) for k, v in (cfg.get("engines") or {}).items()
                            if isinstance(v, dict) and v.get("natural_lead_in")}
    return audio if lang in _NATURAL_LEAD_IN else tight_trim(audio)


def _app_engine_spec(lang: str) -> dict[str, Any]:
    """asr.engines.<lang> of configs/pipeline_config.yaml: the engine the app runs today."""
    import yaml

    cfg = yaml.safe_load((REPO / "configs/pipeline_config.yaml").read_text(encoding="utf-8")).get("asr", {})
    return dict((cfg.get("engines") or {}).get(lang) or {})


# "app-vi" / "app-en": whatever the app is configured to run (decoder, hotwords, threads).
for _lang, _license in (("vi", "MIT"), ("en", "CC-BY-4.0")):
    try:
        PRESETS[f"app-{_lang}"] = {**_app_engine_spec(_lang), "language": _lang, "license": _license, "from_config": True}
    except Exception:  # unreadable config: the fixed presets still work
        pass


def build_engine(preset: str, threads: int):
    import src.pipeline.asr  # noqa: F401  (registers engine types)
    from src.pipeline.asr.base import create_engine

    spec = dict(PRESETS[preset])
    if not (spec.pop("from_config", False) and "num_threads" in spec):
        spec["num_threads"] = threads  # app presets keep the engine's own thread count
    spec.setdefault("name", preset)
    return create_engine(spec, REPO)


# ----------------------------------------------------------------------------- asr
def cmd_asr(args: argparse.Namespace) -> int:
    from src.pipeline.asr.postprocess import finalize_transcript

    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for preset in args.presets:
        spec = PRESETS[preset]
        lang = spec["language"]
        rows = load_rows(lang, args.limit)
        audios = [load_audio(lang, r) for r in rows]
        before = rss_mb()
        t_load = time.perf_counter()
        engine = build_engine(preset, args.threads)
        load_s = time.perf_counter() - t_load
        engine.transcribe(audios[0])  # warm-up
        ram = rss_mb() - before
        records, times, errs, words = [], [], 0, 0
        errs_x = words_x = 0  # English: contractions written out on both sides (norm(expand=True))
        audio_s = 0.0
        punctuated = spec["type"] != "sherpa_transducer" or spec.get("model_type") == "nemo_transducer"
        for row, audio in zip(rows, audios):
            if args.mic_path or args.app_trim:
                audio = app_audio(audio, lang, microphone=bool(args.mic_path))
            t0 = time.perf_counter()
            res = engine.transcribe(audio)
            text, _hits = finalize_transcript(res.text, lang, punctuated=punctuated)
            ms = (time.perf_counter() - t0) * 1000.0
            times.append(ms)
            audio_s += audio.size / 16000
            gold = row[SETS[lang][2]]
            ref = norm(gold, lang)
            e = edit_distance(ref, norm(text, lang))
            errs += e
            words += len(ref)
            ref_x = norm(gold, lang, expand=True)
            errs_x += edit_distance(ref_x, norm(text, lang, expand=True))
            words_x += len(ref_x)
            records.append({"id": row["id"], "lang": lang, "gold": gold, "raw": res.text, "asr": text,
                            "conf": round(res.confidence, 3), "ms": round(ms, 1), "errs": e,
                            "ref": row[SETS[lang][3]]})
        (OUT / f"{preset}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
        line = {"preset": preset, "lang": lang, "license": spec.get("license"), "n": len(rows),
                "wer": round(100 * errs / max(words, 1), 2),
                **({"wer_expanded": round(100 * errs_x / max(words_x, 1), 2)} if lang == "en" else {}),
                "audio": "mic" if args.mic_path else ("app" if args.app_trim else "raw"),
                "p50_ms": round(statistics.median(times)),
                "p90_ms": round(pct(times, 0.9)), "rtf": round(sum(times) / 1000 / audio_s, 3),
                "ram_mb": round(ram), "load_s": round(load_s, 1),
                "threads": int(getattr(engine, "num_threads", args.threads))}
        summary.append(line)
        print(json.dumps(line), flush=True)
        del engine
    with (OUT / "asr_summary.jsonl").open("a", encoding="utf-8") as fh:
        for line in summary:
            fh.write(json.dumps({**line, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    return 0


# ----------------------------------------------------------------------------- mt (through the worker)
class Worker:
    def __init__(self, preload_asr: bool = True) -> None:
        env = dict(os.environ)
        env.setdefault("MEDIVOICE_MT_THREADS", "4")
        # ASR threads: the app's own defaults (asr.engines.<lang>.num_threads, else 4); an
        # explicit MEDIVOICE_ASR_THREADS in the environment still overrides them.
        if not preload_asr:
            env["MEDIVOICE_ASR_PRELOAD"] = "0"  # MT-only runs: keep RAM for the other agents
        self.proc = subprocess.Popen(
            [sys.executable, str(REPO / "medivoice_desktop_app.py"), "--worker"], cwd=REPO,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=(OUT / "worker_stderr.log").open("a", encoding="utf-8"),
            text=True, encoding="utf-8", bufsize=1, env=env)
        self.req = 0
        self.wait(lambda m: m.get("tier") == "vinai_ct2" and m.get("type") in ("ready", "error"))

    def send(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def wait(self, pred):
        assert self.proc.stdout is not None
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

    def translate(self, text: str, direction: str) -> dict[str, Any]:
        self.req += 1
        rid = 50000 + self.req
        self.send({"cmd": "translate", "req_id": rid, "text": text, "direction": direction, "tier": "vinai_ct2"})
        return self.wait(lambda m: m.get("type") == "result" and m.get("req_id") == rid)

    def transcribe(self, audio, lang: str) -> dict[str, Any]:
        self.req += 1
        rid = self.req
        self.send({"cmd": "transcribe", "req_id": rid, "lang": lang,
                   "audio_b64": base64.b64encode(audio.astype("<f4").tobytes()).decode("ascii")})
        return self.wait(lambda m: m.get("type") == "asr_result" and m.get("req_id") == rid)

    def close(self) -> None:
        try:
            self.send({"cmd": "quit"})
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


def score_bleu(hyps: list[str], refs: list[str]) -> tuple[float, float]:
    import sacrebleu

    h = [btc_form(x) for x in hyps]
    r = [btc_form(x) for x in refs]
    return sacrebleu.corpus_bleu(h, [r]).score, sacrebleu.corpus_chrf(h, [r], word_order=2).score


def _mt_cache() -> dict[tuple[str, str], str]:
    """Translations already made for identical (text, direction) in earlier runs: the same
    MT is deterministic, so identical transcripts are not translated twice."""
    cache: dict[tuple[str, str], str] = {}
    for path in OUT.glob("*.jsonl"):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line) if line.strip() else {}
                if "out" in r and "asr" in r and r.get("lang") in ("vi", "en") and not r.get("got_lang"):
                    cache[(r["asr"] or ".", "vi_to_en" if r["lang"] == "vi" else "en_to_vi")] = r["out"]
        except (OSError, ValueError, KeyError):
            continue
    return cache


def cmd_mt(args: argparse.Namespace) -> int:
    worker = Worker(preload_asr=False)
    cache = {} if args.force else _mt_cache()
    try:
        for run in args.runs:
            path = OUT / f"{run}.jsonl"
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            for r in rows:
                if "out" in r and not args.force:
                    continue
                direction = "vi_to_en" if r["lang"] == "vi" else "en_to_vi"
                key = (r["asr"] or ".", direction)
                if key in cache:
                    r["out"] = cache[key]
                    r["mt_ms"] = None
                    continue
                res = worker.translate(r["asr"] or ".", direction)
                r["out"] = res.get("normalized_output") or res.get("raw_output") or ""
                r["mt_ms"] = res.get("mt_ms")
                cache[key] = r["out"]
                if sum("out" in x for x in rows) % 10 == 0:  # resumable on a crash / OOM
                    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
                                    encoding="utf-8")
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            bleu, chrf = score_bleu([r["out"] for r in rows], [r["ref"] for r in rows])
            line = {"run": run, "lang": rows[0]["lang"], "n": len(rows), "bleu": round(bleu, 2), "chrf2": round(chrf, 2)}
            print(json.dumps(line), flush=True)
            with (OUT / "mt_summary.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({**line, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    finally:
        worker.close()
    return 0


def cmd_gold_mt(args: argparse.Namespace) -> int:
    """BLEU of the MT on the gold transcripts (upper bound for any ASR)."""
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ("vi", "en"):
        rows = load_rows(lang, args.limit)
        recs = [{"id": r["id"], "lang": lang, "gold": r[SETS[lang][2]], "asr": r[SETS[lang][2]],
                 "ref": r[SETS[lang][3]]} for r in rows]
        (OUT / f"gold-{lang}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    args.runs = ["gold-vi", "gold-en"]
    return cmd_mt(args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("asr")
    a.add_argument("--presets", nargs="+", required=True, choices=sorted(PRESETS))
    a.add_argument("--limit", type=int, default=100)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--app-trim", action="store_true",
                   help="trim/normalise each clip like eval mode and file upload do (prepare_recorded_audio)")
    a.add_argument("--mic-path", action="store_true",
                   help="treat each clip as a live microphone turn (gentle trim, per-engine lead-in)")
    m = sub.add_parser("mt")
    m.add_argument("--runs", nargs="+", required=True)
    m.add_argument("--force", action="store_true")
    g = sub.add_parser("gold-mt")
    g.add_argument("--limit", type=int, default=100)
    g.add_argument("--force", action="store_true")
    for name, fn in EXTRA_COMMANDS.items():
        fn[0](sub.add_parser(name))
    args = ap.parse_args()
    if args.cmd == "asr":
        return cmd_asr(args)
    if args.cmd == "mt":
        return cmd_mt(args)
    if args.cmd == "gold-mt":
        return cmd_gold_mt(args)
    return EXTRA_COMMANDS[args.cmd][1](args)


# ----------------------------------------------------------------------------- lid
def _read_wav16(path: Path):
    import numpy as np
    import soundfile as sf

    a, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != 16000:
        import librosa

        a = librosa.resample(a, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(a, dtype=np.float32)


def _lid_items(limit: int, with_ko: bool, with_synth: bool):
    """Yield (set, lang, id, loader) lazily (the machine is shared; keep RAM low)."""
    for lang in ("vi", "en"):
        for r in load_rows(lang, limit):
            yield (f"btc-{lang}", lang, r["id"], lambda lang=lang, r=r: load_audio(lang, r))
    if with_ko:
        base = REPO / "data/phase3_sample/vi_ko"
        for line in (base / "samples.jsonl").read_text(encoding="utf-8").splitlines()[:limit]:
            r = json.loads(line)
            if r.get("ko_audio"):
                yield ("btc-ko", "ko", r["id"], lambda r=r: _read_wav16(base / r["ko_audio"]))
    manifest = OUT / "synth" / "manifest.jsonl"
    if with_synth and manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                yield (m["set"], m["lang"], m["file"], lambda m=m: _read_wav16(OUT / "synth" / m["file"]))


def cmd_lid(args: argparse.Namespace) -> int:
    """Pair-restricted LID accuracy (full clips and their first N seconds) + optional
    dual-decode confidences of both pair engines (to calibrate the ambiguous band).
    Resumable: records are appended to the output file as they are made."""
    from src.pipeline.language_id import SpokenLanguageID

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / args.out_name
    if args.fresh and out_path.exists():
        out_path.unlink()
    done = set()
    records: list[dict[str, Any]] = []
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                records.append(r)
                done.add((r["set"], r["id"], r["cut"]))
    lid = SpokenLanguageID(REPO / "models/asr/ct2/whisper-tiny-lid", cpu_threads=args.threads,
                           window_seconds=args.window)
    lid.load()
    engines = {}
    if args.engines:
        for spec in args.engines:
            lang, preset = spec.split("=")
            engines[lang] = build_engine(preset, args.threads)
    times = []
    with out_path.open("a", encoding="utf-8") as fh:
        for set_name, lang, sid, loader in _lid_items(args.limit, args.ko, args.synth):
            cuts = [None] + (list(args.cuts) if set_name.startswith("btc") else [])
            todo = [c for c in cuts if (set_name, sid, c) not in done]
            if not todo:
                continue
            audio = loader()
            for cut in todo:
                clip = audio if cut is None else audio[: int(cut * 16000)]
                if args.app_trim:
                    # What language ID hears in the app: silence trimmed tightly (0.2 s lead
                    # kept), peak-normalised.
                    clip = app_audio(clip, "-")
                t0 = time.perf_counter()
                probs = lid.language_probs(clip)
                times.append((time.perf_counter() - t0) * 1000)
                rec = {"set": set_name, "id": sid, "lang": lang, "cut": cut, "dur": round(clip.size / 16000, 2),
                       "p": {k: round(probs.get(k, 0.0), 6) for k in ("vi", "en", "zh", "ko")}}
                if engines and cut in (None, *args.engine_cuts) and lang in ("vi", "en"):
                    for elang, eng in engines.items():
                        res = eng.transcribe(clip)
                        rec[f"conf_{elang}"] = round(res.confidence, 4)
                        rec[f"text_{elang}"] = res.text
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
    if times:
        print(f"LID p50 {statistics.median(times):.0f} ms, p90 {pct(times, 0.9):.0f} ms (window {args.window}s)")
    groups: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["set"], r["cut"]), []).append(r)
    for (set_name, cut), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or 99)):
        pair = ("vi", "ko") if rs[0]["lang"] == "ko" else ("vi", "en")
        decided = [(r, *lid.decide(r["p"], pair)) for r in rs]
        wrong = [(r["id"], round(share, 3)) for r, got, share in decided if got != r["lang"]]
        shares = sorted(share for _r, _g, share in decided)
        print(f"{set_name} cut={cut} pair={pair[0]}-{pair[1]}: {len(rs) - len(wrong)}/{len(rs)} correct; "
              f"share({pair[0]}) min {shares[0]:.3f} median {shares[len(shares) // 2]:.3f} max {shares[-1]:.3f}; "
              f"wrong={wrong[:6]}", flush=True)
    return 0


EXTRA_COMMANDS: dict[str, tuple[Any, Any]] = {}


def _lid_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--window", type=float, default=10.0)
    p.add_argument("--cuts", type=float, nargs="*", default=[1.0, 1.5, 2.0])
    p.add_argument("--ko", action="store_true", help="include the Korean samples (vi-ko pair)")
    p.add_argument("--engines", nargs="*", default=[], help="e.g. vi=gipformer en=parakeet-v2")
    p.add_argument("--engine-cuts", type=float, nargs="*", default=[1.5])
    p.add_argument("--synth", action="store_true", help="include data/reports/asr_eval/synth clips")
    p.add_argument("--out-name", default="lid.jsonl")
    p.add_argument("--fresh", action="store_true", help="discard earlier records instead of resuming")
    p.add_argument("--app-trim", action="store_true", help="trim/normalise clips like the app (prepare_recorded_audio)")


EXTRA_COMMANDS["lid"] = (_lid_args, cmd_lid)


# ----------------------------------------------------------------------------- stream segmentation
def _speech_bounds(audio, thr_db: float = -35.0) -> tuple[int, int]:
    """First/last 10 ms frame within thr_db of the clip's loudest frame."""
    import numpy as np

    f = 160
    n = audio.size // f
    if n == 0:
        return 0, audio.size
    rms = np.sqrt(np.mean(audio[: n * f].reshape(n, f) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms / rms.max())
    idx = np.where(db > thr_db)[0]
    if idx.size == 0:
        return 0, audio.size
    return int(idx[0] * f), int(min(audio.size, (idx[-1] + 1) * f))


def _insert_pause(audio, pause_s: float, rng, noise) -> tuple[Any, int]:
    """Stretch the quietest 10 ms frame in the middle 30-70 % of a clip into a pause
    (comma / hesitation stand-in). Returns (audio, insert position)."""
    import numpy as np

    f = 160
    n = audio.size // f
    lo, hi = int(n * 0.3), int(n * 0.7)
    if hi - lo < 3:
        return audio, -1
    rms = np.sqrt(np.mean(audio[lo * f : hi * f].reshape(hi - lo, f) ** 2, axis=1))
    k = (lo + int(np.argmin(rms))) * f
    gap = noise(int(pause_s * 16000))
    return np.concatenate([audio[:k], gap, audio[k:]]), k


def build_streams(n_streams: int, per_stream: int, seed: int, gap_range=(0.3, 1.5),
                  pause_prob: float = 0.5, pause_range=(0.3, 0.7), noise_dbfs: float = -55.0,
                  limit: int = 100):
    """Concatenate BTC sentences (VI and EN mixed, like a conversation) with silent gaps and
    synthetic intra-sentence pauses over a low noise floor. Each stream: (audio, truth) with
    truth = [{start, end, lang, gold, ref, id}] in samples."""
    import numpy as np

    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    amp = 10 ** (noise_dbfs / 20)

    def noise(n: int):
        return (amp * nrng.standard_normal(n)).astype(np.float32)

    pool = [(lang, r) for lang in ("vi", "en") for r in load_rows(lang, limit)]
    rng.shuffle(pool)
    streams = []
    for s in range(n_streams):
        pieces = [noise(int(0.8 * 16000))]
        pos = pieces[0].size
        truth = []
        for k in range(per_stream):
            lang, row = pool[(s * per_stream + k) % len(pool)]
            audio = load_audio(lang, row)
            a, b = _speech_bounds(audio)
            clip = audio[a:b]
            peak = float(np.abs(clip).max()) or 1.0
            clip = clip * (rng.uniform(0.25, 0.8) / peak) + noise(clip.size)
            pause_at = -1
            if rng.random() < pause_prob:
                clip, pause_at = _insert_pause(clip, rng.uniform(*pause_range), rng, noise)
            truth.append({"start": pos, "end": pos + clip.size, "lang": lang, "id": row["id"],
                          "gold": row[SETS[lang][2]], "ref": row[SETS[lang][3]], "pause": pause_at >= 0})
            pieces.append(clip.astype(np.float32))
            pos += clip.size
            gap = noise(int(rng.uniform(*gap_range) * 16000))
            truth[-1]["gap_after_s"] = round(gap.size / 16000, 2)
            pieces.append(gap)
            pos += gap.size
        streams.append((np.concatenate(pieces).astype(np.float32), truth))
    return streams


def match_segments(segs, truth) -> dict[str, Any]:
    """Map detected segments to true sentences (a sentence belongs to the segment covering
    most of it). correct = 1:1 match; merged = segment holding >= 2 sentences; split =
    sentence cut over >= 2 segments; missed = sentence in no segment."""
    owner: dict[int, list[int]] = {}
    sent_segments: dict[int, list[int]] = {i: [] for i in range(len(truth))}
    for j, seg in enumerate(segs):
        a, b = seg[0], seg[1]
        for i, t in enumerate(truth):
            ov = max(0, min(b, t["end"]) - max(a, t["start"]))
            if ov > 0.15 * (t["end"] - t["start"]) or ov > 0.4 * 16000:
                sent_segments[i].append(j)
    for i, js in sent_segments.items():
        if js:
            best = max(js, key=lambda j: min(segs[j][1], truth[i]["end"]) - max(segs[j][0], truth[i]["start"]))
            owner.setdefault(best, []).append(i)
    correct = [j for j, ii in owner.items() if len(ii) == 1 and len(sent_segments[ii[0]]) == 1]
    return {
        "segments": len(segs), "sentences": len(truth), "correct": len(correct),
        "merged": sum(1 for ii in owner.values() if len(ii) > 1),
        "split": sum(1 for js in sent_segments.values() if len(js) > 1),
        "missed": sum(1 for js in sent_segments.values() if not js),
        "spurious": sum(1 for j in range(len(segs)) if j not in owner),
        "owner": owner, "correct_ids": correct,
    }


def cmd_stream(args: argparse.Namespace) -> int:
    from src.pipeline.asr.endpoint import FRAME, EndpointConfig, load_vad, segment_offline

    class ReplayVAD:
        """Replays cached frame probabilities (the VAD runs once per stream)."""

        kind = "replay"

        def __init__(self, probs: list[float]) -> None:
            self.probs = probs
            self.i = 0

        def reset(self) -> None:
            self.i = 0

        def prob(self, _frame) -> float:
            p = self.probs[self.i] if self.i < len(self.probs) else 0.0
            self.i += 1
            return p

    OUT.mkdir(parents=True, exist_ok=True)
    streams = build_streams(args.streams, args.per_stream, args.seed, tuple(args.gaps), args.pause_prob,
                            tuple(args.pauses))
    total_s = sum(a.size for a, _ in streams) / 16000
    print(f"{len(streams)} streams, {sum(len(t) for _, t in streams)} sentences, {total_s / 60:.1f} min", flush=True)
    recognizer = worker = advisor = None
    if args.asr or args.semantic:
        import yaml

        from src.pipeline.asr.router import PairSpeechRecognizer

        cfg = yaml.safe_load((REPO / "configs/pipeline_config.yaml").read_text(encoding="utf-8")).get("asr", {})
        recognizer = PairSpeechRecognizer(cfg, REPO, threads=args.threads)
    if args.semantic:
        from src.pipeline.asr.completeness import looks_complete

        def advisor(piece):
            res = recognizer.transcribe(piece, "auto", pair=("vi", "en"))
            return looks_complete(res["text"] if res["lang"] == "en" else res.get("raw_text") or res["text"], res["lang"])
    if args.asr:
        worker = Worker(preload_asr=False)
    results = []
    prob_cache: dict[int, list[float]] = {}
    seg_ms: list[float] = []
    try:
        for end_ms in args.end_ms:
            cfg = EndpointConfig(end_silence_ms=end_ms, soft_max_s=args.soft_max, hard_max_s=args.hard_max,
                                 neg_threshold=args.neg_threshold, fast_end_silence_ms=args.fast_ms,
                                 max_end_silence_ms=args.max_ms)
            agg = {"segments": 0, "sentences": 0, "correct": 0, "merged": 0, "split": 0, "missed": 0, "spurious": 0}
            hyps, refs, lat, lid_ok, lid_n = [], [], [], 0, 0
            for k_stream, (audio, truth) in enumerate(streams):
                if k_stream not in prob_cache:
                    vad = load_vad(args.vad)
                    t0 = time.perf_counter()
                    prob_cache[k_stream] = [vad.prob(audio[i:i + FRAME]) for i in range(0, audio.size - FRAME + 1, FRAME)]
                    seg_ms.append((time.perf_counter() - t0) * 1000 / (audio.size / 16000))
                segs = segment_offline(audio, ReplayVAD(prob_cache[k_stream]), cfg, advisor=advisor)
                m = match_segments(segs, truth)
                for k in agg:
                    agg[k] += m[k]
                for j in m["correct_ids"]:
                    i = m["owner"][j][0]
                    # decision time - true end of the sentence (what the user waits)
                    lat.append((segs[j][3] - truth[i]["end"]) / 16)
                if worker is not None:
                    for j, seg in enumerate(segs):
                        a, b = seg[0], seg[1]
                        ii = m["owner"].get(j, [])
                        if not ii:
                            continue
                        res = recognizer.transcribe(audio[a:b], "auto", pair=("vi", "en"))
                        langs = {truth[i]["lang"] for i in ii}
                        lid_n += 1
                        lid_ok += int(res["lang"] in langs)
                        direction = "vi_to_en" if res["lang"] == "vi" else "en_to_vi"
                        out = worker.translate(res["text"] or ".", direction)
                        hyps.append(out.get("normalized_output") or out.get("raw_output") or "")
                        refs.append(" ".join(truth[i]["ref"] for i in ii))
            p = agg["correct"] / max(agg["segments"], 1)
            r = agg["correct"] / max(agg["sentences"], 1)
            line = {"vad": args.vad, "end_silence_ms": end_ms, "semantic": bool(args.semantic),
                    "fast_ms": cfg.fast_end_silence_ms if args.semantic else None,
                    "max_ms": cfg.max_end_silence_ms if args.semantic else None, **agg, "precision": round(p, 3), "recall": round(r, 3),
                    "endpoint_ms_p50": round(statistics.median(lat)) if lat else None,
                    "vad_ms_per_audio_s": round(statistics.mean(seg_ms), 2) if seg_ms else None}
            if hyps:
                bleu, chrf = score_bleu(hyps, refs)
                line.update(bleu_mixed=round(bleu, 2), chrf2=round(chrf, 2), lid_acc=f"{lid_ok}/{lid_n}")
            results.append(line)
            print(json.dumps(line), flush=True)
    finally:
        if worker is not None:
            worker.close()
    with (OUT / "stream_summary.jsonl").open("a", encoding="utf-8") as fh:
        for line in results:
            fh.write(json.dumps({**line, "streams": args.streams, "per_stream": args.per_stream, "seed": args.seed,
                                 "gaps": args.gaps, "pauses": args.pauses, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    return 0


def _stream_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--streams", type=int, default=6)
    p.add_argument("--per-stream", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--gaps", type=float, nargs=2, default=[0.3, 1.5])
    p.add_argument("--pauses", type=float, nargs=2, default=[0.3, 0.7])
    p.add_argument("--pause-prob", type=float, default=0.5)
    p.add_argument("--end-ms", type=float, nargs="+", default=[900.0])
    p.add_argument("--vad", default="silero", choices=["silero", "energy"])
    p.add_argument("--soft-max", type=float, default=12.0)
    p.add_argument("--hard-max", type=float, default=14.5)
    p.add_argument("--neg-threshold", type=float, default=0.35)
    p.add_argument("--asr", action="store_true", help="also transcribe + translate the segments (BLEU)")
    p.add_argument("--semantic", action="store_true", help="semantic endpointing (transcribe at pauses)")
    p.add_argument("--fast-ms", type=float, default=800.0)
    p.add_argument("--max-ms", type=float, default=1600.0)
    p.add_argument("--threads", type=int, default=4)


EXTRA_COMMANDS["stream"] = (_stream_args, cmd_stream)


# ----------------------------------------------------------------------------- e2e (real worker)
def cmd_e2e(args: argparse.Namespace) -> int:
    """The app's exact path: worker transcribe (lang=auto or fixed) -> worker translate.
    Worker behaviour follows the environment (MEDIVOICE_ASR_ENGINE=legacy|whisper, ...)."""
    OUT.mkdir(parents=True, exist_ok=True)
    worker = Worker()
    cache = _mt_cache()  # identical transcripts were already translated by the same MT
    records = []
    try:
        for lang in ("vi", "en"):
            for row in load_rows(lang, args.limit):
                audio = load_audio(lang, row)
                asr = worker.transcribe(audio, "auto" if args.auto_lang else lang)
                got = asr.get("lang") or lang
                key = (asr.get("text") or ".", "vi_to_en" if got == "vi" else "en_to_vi")
                out = {"normalized_output": cache[key], "mt_ms": None} if key in cache else worker.translate(*key)
                records.append({"id": row["id"], "lang": lang, "got_lang": got, "lid_dual": asr.get("lid_dual"),
                                "share": asr.get("lang_share"), "gold": row[SETS[lang][2]], "asr": asr.get("text", ""),
                                "engine": asr.get("engine"), "asr_ms": asr.get("asr_ms"), "lid_ms": asr.get("lid_ms"),
                                "out": out.get("normalized_output") or out.get("raw_output") or "",
                                "ref": row[SETS[lang][3]], "mt_ms": out.get("mt_ms")})
    finally:
        worker.close()
    (OUT / f"e2e-{args.tag}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                                              encoding="utf-8")
    for lang in ("vi", "en"):
        rs = [r for r in records if r["lang"] == lang]
        errs = sum(edit_distance(norm(r["gold"], lang), norm(r["asr"], lang)) for r in rs)
        words = sum(len(norm(r["gold"], lang)) for r in rs)
        bleu, chrf = score_bleu([r["out"] for r in rs], [r["ref"] for r in rs])
        line = {"tag": args.tag, "lang": lang, "n": len(rs), "auto_lang": args.auto_lang,
                "wer": round(100 * errs / max(words, 1), 2), "bleu": round(bleu, 2), "chrf2": round(chrf, 2),
                "lid_ok": sum(r["got_lang"] == lang for r in rs), "dual": sum(bool(r["lid_dual"]) for r in rs),
                "asr_ms_p50": round(statistics.median(r["asr_ms"] or 0 for r in rs)),
                "asr_ms_p90": round(pct([r["asr_ms"] or 0 for r in rs], 0.9)),
                "mt_ms_p50": round(statistics.median([r["mt_ms"] for r in rs if r["mt_ms"]] or [0]))}
        print(json.dumps(line), flush=True)
        with (OUT / "e2e_summary.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**line, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    return 0


def _e2e_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--auto-lang", action="store_true")
    p.add_argument("--tag", default="run")


EXTRA_COMMANDS["e2e"] = (_e2e_args, cmd_e2e)


# ----------------------------------------------------------------------------- synthetic LID stress clips
SHORT_PHRASES = {
    "vi": ["Vâng ạ.", "Cảm ơn.", "Không.", "Có.", "Được rồi.", "Đau lắm.", "Ở đây.", "Bao nhiêu?",
           "Tôi hiểu rồi.", "Chào bác sĩ.", "Hai ngày.", "Không sao."],
    "en": ["Yes.", "Thank you.", "No.", "Okay.", "I see.", "It hurts.", "Right here.", "How much?",
           "Two days.", "Hello doctor.", "I get a rash.", "Not really."],
}


def cmd_synth(args: argparse.Namespace) -> int:
    """Synthesize LID stress clips with the app's own TTS voices (offline):
    * accented-en: BTC English sentences read by a Vietnamese VieNeu voice (a Vietnamese
      speaker reading English, the live-demo failure case);
    * short-vi / short-en: 1-3 word replies (VieNeu / Piper)."""
    import numpy as np
    import soundfile as sf

    out = OUT / "synth"
    out.mkdir(parents=True, exist_ok=True)
    tts_py = REPO / ".venv-tts" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    proc = subprocess.Popen([str(tts_py), str(REPO / "scripts/vieneu_tts_server.py")], cwd=REPO,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None and proc.stdout is not None

    def read_header():
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("TTS server exited")
            try:
                return json.loads(line.decode("utf-8"))
            except ValueError:
                continue

    ready = read_header()
    sr = int(ready["sample_rate"])

    def vieneu(text: str, voice: str):
        proc.stdin.write((json.dumps({"id": 1, "text": text, "voice": voice}) + "\n").encode("utf-8"))
        proc.stdin.flush()
        pieces = []
        while True:
            h = read_header()
            if h.get("type") == "chunk":
                pieces.append(np.frombuffer(proc.stdout.read(4 * int(h["samples"])), dtype="<f4"))
            elif h.get("type") in ("end", "error"):
                break
        return np.concatenate(pieces) if pieces else np.zeros(1, np.float32)

    import librosa

    manifest = []
    voices = args.voices
    rows = load_rows("en", args.limit)
    for k, row in enumerate(rows):
        voice = voices[k % len(voices)]
        audio = librosa.resample(vieneu(row["en"], voice), orig_sr=sr, target_sr=16000)
        name = f"accented-en/{row['id']}.wav"
        (out / "accented-en").mkdir(exist_ok=True)
        sf.write(str(out / name), audio, 16000)
        manifest.append({"set": "accented-en", "lang": "en", "file": name, "text": row["en"], "voice": voice})
    for k, text in enumerate(SHORT_PHRASES["vi"]):
        audio = librosa.resample(vieneu(text, voices[k % len(voices)]), orig_sr=sr, target_sr=16000)
        name = f"short-vi/{k:02d}.wav"
        (out / "short-vi").mkdir(exist_ok=True)
        sf.write(str(out / name), audio, 16000)
        manifest.append({"set": "short-vi", "lang": "vi", "file": name, "text": text})
    proc.stdin.close()
    proc.wait(timeout=30)
    from piper import PiperVoice

    for vk, model in enumerate(["models/tts/en_GB-cori-high.onnx", "models/tts/en_US-john-medium.onnx"]):
        if not (REPO / model).is_file():
            continue
        voice = PiperVoice.load(str(REPO / model))
        (out / "short-en").mkdir(exist_ok=True)
        for k, text in enumerate(SHORT_PHRASES["en"]):
            chunks = [c.audio_float_array for c in voice.synthesize(text)]
            audio = librosa.resample(np.concatenate(chunks), orig_sr=voice.config.sample_rate, target_sr=16000)
            name = f"short-en/{vk}_{k:02d}.wav"
            sf.write(str(out / name), audio, 16000)
            manifest.append({"set": "short-en", "lang": "en", "file": name, "text": text})
    (out / "manifest.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n",
                                        encoding="utf-8")
    print(f"wrote {len(manifest)} clips to {out}")
    return 0


def _synth_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--voices", nargs="+", default=["Ngọc Huyền", "Hải Đăng"])


EXTRA_COMMANDS["synth"] = (_synth_args, cmd_synth)


# ----------------------------------------------------------------------------- drug-name challenge set
def cmd_drugs(args: argparse.Namespace) -> int:
    """WER and drug-name recall on the terms agent's synthetic drug clips
    (data/challenge/drugs, TTS voices): a drug name of the hotword list that occurs in the
    gold sentence must occur in the final transcript (after correct_asr_terms)."""
    from src.pipeline.asr.postprocess import finalize_transcript
    from src.pipeline.asr.router import engine_is_punctuated

    base = REPO / "data/challenge/drugs"
    out_lines = []
    for preset in args.presets:
        spec = PRESETS[preset]
        lang = spec["language"]
        direction = "vi_to_en" if lang == "vi" else "en_to_vi"
        rows = [json.loads(l) for l in (base / f"{direction}_drugs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        raw_rows = []  # terms agent's format, scored by: eval_drug_terms.py asr-stats --asr-tag <preset>
        terms = [t.strip() for t in (REPO / f"configs/medical_terms/asr_hotwords_{lang}.txt").read_text(encoding="utf-8").splitlines()
                 if t.strip() and not t.startswith("#")]
        engine = build_engine(preset, args.threads)
        errs = words = hit = total = 0
        recs = []
        for row in rows[: args.limit]:
            wav = base / "audio" / direction / f"{row['id']}.wav"
            if not wav.is_file():
                continue
            res = engine.transcribe(_read_wav16(wav))
            text, hits = finalize_transcript(res.text, lang, punctuated=engine_is_punctuated(engine))
            raw_text, _ = finalize_transcript(res.text, lang, punctuated=engine_is_punctuated(engine), apply_terms=False)
            raw_rows.append({"id": row["id"], "direction": direction, "gold": row[lang], "asr": raw_text})
            gold = row[lang]
            ref = norm(gold, lang)
            errs += edit_distance(ref, norm(text, lang))
            words += len(ref)
            gl, hl = gold.casefold(), text.casefold()
            for t in {t for t in terms if re.search(rf"\b{re.escape(t.casefold())}\b", gl)}:
                total += 1
                hit += int(re.search(rf"\b{re.escape(t.casefold())}\b", hl) is not None)
            recs.append({"id": row["id"], "gold": gold, "asr": text, "raw": res.text, "term_hits": hits})
        drug_reports = REPO / "data" / "reports" / "drug_terms"
        drug_reports.mkdir(parents=True, exist_ok=True)
        (drug_reports / f"asr_{preset}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")
        (OUT / f"drugs-{preset}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
                                                  encoding="utf-8")
        line = {"preset": preset, "lang": lang, "n": len(recs), "wer": round(100 * errs / max(words, 1), 2),
                "drug_recall": f"{hit}/{total}"}
        print(json.dumps(line), flush=True)
        out_lines.append(line)
        del engine
    with (OUT / "drugs_summary.jsonl").open("a", encoding="utf-8") as fh:
        for line in out_lines:
            fh.write(json.dumps({**line, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    return 0


def _drugs_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--presets", nargs="+", default=["gipformer", "gipformer-hot", "phowhisper-small"],
                   choices=sorted(PRESETS))
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--threads", type=int, default=2)


EXTRA_COMMANDS["drugs"] = (_drugs_args, cmd_drugs)

# ----------------------------------------------------------------------------- question marks (text only)
def _qmark_sets() -> dict[str, list[tuple[str, str]]]:
    """Gold Vietnamese sentences with their own punctuation: organiser samples of the three
    pairs, the drug challenge set, the recording scripts and the phrasebook."""
    import csv

    def jl(path: Path) -> list[dict[str, Any]]:
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    sets: dict[str, list[tuple[str, str]]] = {"btc-vi": [(r["id"], r["vi"]) for r in load_rows("vi", 10 ** 6)]}
    for key, folder in (("vm-vi", "vi_zh"), ("vk-vi", "vi_ko")):
        path = REPO / "data/phase3_sample" / folder / "samples.jsonl"
        if path.is_file():
            sets[key] = [(r["id"], r["vi"]) for r in jl(path) if r.get("vi")]
    path = REPO / "data/challenge/drugs/vi_to_en_drugs.jsonl"
    if path.is_file():
        sets["drugs-vi"] = [(r["id"], r["vi"]) for r in jl(path)]
    for fname, key in (("script_30min.tsv", "script30"), ("script_inpatient_150.tsv", "inpatient150")):
        path = REPO / "data/user_recordings" / fname
        if path.is_file():
            with path.open(encoding="utf-8") as fh:
                sets[key] = [(r["id"], r["text"]) for r in csv.DictReader(fh, delimiter="\t") if r.get("lang") == "vi"]
    path = REPO / "data/phrasebook/phrasebook.json"
    if path.is_file():
        try:
            phrases = json.loads(path.read_text(encoding="utf-8")).get("phrases") or []
        except (ValueError, AttributeError):
            phrases = []
        sets["phrasebook"] = [(str(p.get("id", k)), p["vi"]) for k, p in enumerate(phrases)
                              if isinstance(p, dict) and isinstance(p.get("vi"), str)]
    return sets


def cmd_qmark(args: argparse.Namespace) -> int:
    """Question-mark restoration on gold sentences (no model): every sentence is lower-cased
    and stripped of punctuation (what gipformer emits), finalised like a transcript, and the
    restored end mark is compared with the gold one. DEV = even index of the vi-zh / vi-ko /
    drug sets (the rules of 28/11/2026 were derived there), TEST = the other half, the VI-EN
    organiser samples and the recording scripts; EXTRA = the phrasebook (still being edited,
    so it is kept out of the TEST total)."""
    from src.pipeline.asr.postprocess import finalize_transcript

    totals: dict[str, dict[str, int]] = {}
    for name, rows in _qmark_sets().items():
        for idx, (rid, gold) in enumerate(rows):
            split = "dev" if (name in ("vm-vi", "vk-vi", "drugs-vi") and idx % 2 == 0) else "test"
            if name == "phrasebook":
                split = "extra"
            hyp, _ = finalize_transcript(btc_form(gold), "vi", punctuated=False, apply_terms=False)
            gold_q, hyp_q = gold.strip().endswith("?"), hyp.endswith("?")
            for key in (f"{name}/{split}", split, "all"):
                t = totals.setdefault(key, {"n": 0, "q": 0, "tp": 0, "fn": 0, "fp": 0})
                t["n"] += 1
                t["q"] += gold_q
                t["tp"] += gold_q and hyp_q
                t["fn"] += gold_q and not hyp_q
                t["fp"] += hyp_q and not gold_q
            if gold_q != hyp_q and args.show in (split, "all"):
                print(f"{'FN' if gold_q else 'FP'} [{name}/{split}] {rid}: {gold}  ->  {hyp}")
    rules = os.environ.get("MEDIVOICE_VI_QUESTION_RULES", "").strip().lower() or "28/11"
    print(f"rules: {rules}")
    for key, t in sorted(totals.items()):
        precision = t["tp"] / max(1, t["tp"] + t["fp"])
        recall = t["tp"] / max(1, t["q"])
        print(f"{key:22s} n={t['n']:4d} questions={t['q']:4d} tp={t['tp']:4d} fn={t['fn']:3d} fp={t['fp']:3d} "
              f"P={precision:.3f} R={recall:.3f}")
    return 0


def _qmark_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--show", default="none", choices=["none", "dev", "test", "extra", "all"],
                   help="list the sentences whose end mark differs from the gold one")


EXTRA_COMMANDS["qmark"] = (_qmark_args, cmd_qmark)

if __name__ == "__main__":
    raise SystemExit(main())
