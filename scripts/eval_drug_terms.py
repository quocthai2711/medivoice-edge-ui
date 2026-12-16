"""Drug-term challenge set: synthesize audio, run ASR and MT through the real desktop
worker, and measure where drug names go wrong (ASR, MT on gold text, end to end).

  # 1. audio (VieNeu + Piper vi for Vietnamese, Piper en for English; voices vary)
  .venv\\Scripts\\python.exe scripts/eval_drug_terms.py synth
  # 2. ASR transcripts of the challenge clips (fixed language, like exp_e2e_score.py)
  .venv\\Scripts\\python.exe scripts/eval_drug_terms.py asr --tag base
  # 3. MT of gold text, raw ASR text and corrected ASR text + term accuracy per stage
  .venv\\Scripts\\python.exe scripts/eval_drug_terms.py mt --asr-tag base --tag after
  # 4. BTC samples: MT of the saved ASR transcripts / gold text (+ ASR correction)
  .venv\\Scripts\\python.exe scripts/eval_drug_terms.py btc --tag after

Reports go to data/reports/drug_terms/.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.pipeline.medical_terms import correct_asr_terms, load_lexicon  # noqa: E402

CHALLENGE = REPO / "data" / "challenge" / "drugs"
AUDIO = CHALLENGE / "audio"
REPORTS = REPO / "data" / "reports" / "drug_terms"
SETS = {
    "vi_to_en": (CHALLENGE / "vi_to_en_drugs.jsonl", "vi", "en_ref", "vi", "en"),
    "en_to_vi": (CHALLENGE / "en_to_vi_drugs.jsonl", "en", "vi_ref", "en", "vi"),
}
BTC_SETS = {
    "vi_to_en": ("vi", "en"),
    "en_to_vi": ("en", "vi"),
}


def btc_form(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Partial:
    """Append-as-you-go results so a killed run resumes where it stopped."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = read_jsonl(path) if path.exists() else []
        self.done = {(r["direction"], r["id"]) for r in self.rows}
        self.handle = path.open("a", encoding="utf-8")

    def add(self, row: dict) -> None:
        self.rows.append(row)
        self.handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- worker
class Worker:
    def __init__(self) -> None:
        REPORTS.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.setdefault("MEDIVOICE_MT_THREADS", "4")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, str(REPO / "medivoice_desktop_app.py"), "--worker"], cwd=REPO,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=(REPORTS / "worker_stderr.log").open("a", encoding="utf-8"),
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        self.req = 0
        self.wait(lambda m: m.get("tier") == "vinai_ct2" and m.get("type") in ("ready", "error"))

    def send(self, payload: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def wait(self, pred) -> dict:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("worker exited")
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if pred(message):
                return message

    def transcribe(self, audio, lang: str) -> dict:
        self.req += 1
        req = self.req
        self.send({"cmd": "transcribe", "req_id": req, "lang": lang,
                   "audio_b64": base64.b64encode(audio.astype("<f4").tobytes()).decode("ascii")})
        return self.wait(lambda m: m.get("type") == "asr_result" and m.get("req_id") == req)

    def translate(self, text: str, direction: str) -> dict:
        self.req += 1
        req = self.req
        self.send({"cmd": "translate", "req_id": req, "text": text, "direction": direction, "tier": "vinai_ct2"})
        return self.wait(lambda m: m.get("type") == "result" and m.get("req_id") == req)

    def close(self) -> None:
        try:
            self.send({"cmd": "quit"})
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


class DirectMT:
    """The worker's default VinAI path (flash cache, clause split, beam-5 n-best, clause
    post-processing, sentence normalisation, numbers as words, advisory safety gate)
    in-process, without the ASR/LID/Marian models: same text out, far less memory."""

    def __init__(self) -> None:
        from src.desktop import pipeline_client as pc
        from src.desktop.model_manifest import VINAI_CT2_DIRS
        from src.pipeline.ct2_translator import CT2Translator
        from src.pipeline.flash_cache import FlashCache
        from src.utils.text_similarity import TextSimilarityNormalizer

        self.pc = pc
        self.tr = CT2Translator("mbart_directional",
                                {d: str(REPO / "models/mt/ct2" / n) for d, n in VINAI_CT2_DIRS.items()},
                                cpu_threads=int(os.environ.get("MEDIVOICE_MT_THREADS", "3")))
        self.tr.load()
        self.normalizer = TextSimilarityNormalizer(pc.RUNTIME_NORMALIZATION)
        self.flash = FlashCache()
        self.flash.load()

    def translate(self, text: str, direction: str) -> dict:
        pc = self.pc
        src_lang, tgt_lang = direction.split("_to_")
        text = text.strip()
        cached = self.flash.lookup(text, src_lang)
        if cached is not None and cached.target_lang == tgt_lang:
            ok, codes = pc.evaluate_clinical_safety(text, cached.translated_text, src_lang, tgt_lang)
            return {"normalized_output": cached.translated_text, "safety_issue_codes": list(codes)}
        t0 = time.perf_counter()
        model_src = pc.space_year_ranges(text)
        clauses = pc.split_utterance_sentences(model_src) or [model_src]
        raw, norm = [], []
        for clause in clauses:
            tokens = self.tr.source_tokens(clause, direction)
            hyps = self.tr.translate(clause, direction, beam_size=pc.VINAI_NUM_BEAMS,
                                     num_hypotheses=pc.VINAI_NUM_BEAMS,
                                     max_decoding_length=max(96, 2 * len(tokens) + 16), source_tokens=tokens)
            raw_c = hyps[0].text if hyps else ""
            raw.append(raw_c)
            norm.append(pc.postprocess_clause(raw_c, clause, direction, self.normalizer))
        out = " ".join(c for c in norm if c).strip()
        if out:
            out = self.normalizer.normalize_surface(pc._DEFAULT_LEXICON.post_process(out, direction, text),
                                                    source_text=text, direction=direction)
        if out and pc.numbers_as_words():
            out = pc.verbalize_numbers(out, tgt_lang)
        ok, codes = pc.evaluate_clinical_safety(text, out, src_lang, tgt_lang, clause_pairs=list(zip(clauses, norm)))
        return {"normalized_output": out, "raw_output": " ".join(raw), "safety_issue_codes": list(codes),
                "mt_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def close(self) -> None:
        pass


def make_translator(args):
    return DirectMT() if getattr(args, "direct", False) else Worker()


# ----------------------------------------------------------------------------- terms
def expected_terms(lex, source: str, src_lang: str) -> tuple[list[str], list[str]]:
    drugs = [e.id for _, _, e, _ in lex.find(source, src_lang, langs=[src_lang, "en"])]
    phrases = [e.id for _, _, e, _ in lex.find(source, src_lang, phrases=True, prefix=src_lang == "en")]
    return drugs, phrases


def present(lex, text: str, term_id: str, langs: list[str], phrase: bool = False, prefix: bool = False) -> bool:
    found = lex.find(text, langs[0], langs=langs, phrases=phrase, prefix=prefix)
    return any(entry.id == term_id for _, _, entry, _ in found)


def term_score(lex, rows: list[dict], field: str, langs: list[str], phrase: bool = False, prefix: bool = False) -> tuple[int, int]:
    hit = total = 0
    key = "phrases" if phrase else "drugs"
    for row in rows:
        for term_id in row[key]:
            total += 1
            hit += present(lex, row.get(field) or "", term_id, langs, phrase, prefix)
    return hit, total


def pct(hit: int, total: int) -> str:
    return f"{hit}/{total} ({100.0 * hit / total:.1f}%)" if total else "n/a"


# ----------------------------------------------------------------------------- synth
def cmd_synth(args) -> int:
    import numpy as np
    import soundfile as sf
    import soxr

    from piper.voice import PiperVoice
    from src.pipeline.vieneu_client import VieNeuClient

    lex = load_lexicon()
    piper = {
        "vi": PiperVoice.load(str(REPO / "models/tts/vi_VN-vais1000-medium.onnx")),
        "en_cori": PiperVoice.load(str(REPO / "models/tts/en_GB-cori-high.onnx")),
        "en_john": PiperVoice.load(str(REPO / "models/tts/en_US-john-medium.onnx")),
    }
    vieneu = VieNeuClient()
    vieneu.start()
    vi_voices = [v for v in vieneu.voices][:6] or [None]
    print("VieNeu voices:", vi_voices, flush=True)
    manifest = []

    def piper_audio(voice, text):
        chunks = list(voice.synthesize(text))
        rate = chunks[0].sample_rate
        return np.concatenate([c.audio_float_array for c in chunks]), rate

    for direction, (path, src_key, _ref, src_lang, _tgt) in SETS.items():
        out_dir = AUDIO / direction
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(read_jsonl(path)):
            target = out_dir / f"{row['id']}.wav"
            text = row[src_key]
            spoken_variant = False
            if src_lang == "vi" and i % 2 == 1:
                # Vietnamese-style pronunciation: say the name as Vietnamese syllables.
                for start, end, entry, _surface in reversed(lex.find(text, "vi", langs=["vi", "en"])):
                    spoken = entry.spoken.get("vi")
                    if spoken:
                        text = text[:start] + spoken[0] + text[end:]
                        spoken_variant = True
            if src_lang == "vi":
                engine = "piper" if i % 3 == 2 else "vieneu"
                voice = "vi_VN-vais1000-medium" if engine == "piper" else vi_voices[i % len(vi_voices)]
            else:
                engine, voice = "piper", ("en_cori" if i % 2 == 0 else "en_john")
            if not target.exists() or args.force:
                t0 = time.perf_counter()
                if engine == "vieneu":
                    audio = np.concatenate(list(vieneu.stream(text, voice=voice)))
                    rate = vieneu.sample_rate
                else:
                    audio, rate = piper_audio(piper["vi" if src_lang == "vi" else voice], text)
                audio = soxr.resample(audio.astype(np.float32), rate, 16000)
                peak = float(np.max(np.abs(audio))) or 1.0
                audio = 0.9 * audio / peak
                sf.write(target, audio, 16000, subtype="PCM_16")
                print(f"{row['id']} {engine}:{voice} {len(audio)/16000:.1f}s ({time.perf_counter()-t0:.1f}s)", flush=True)
            manifest.append({"id": row["id"], "direction": direction, "engine": engine, "voice": voice,
                             "spoken_variant": spoken_variant, "tts_text": text})
    vieneu.close()
    write_jsonl(AUDIO / "manifest.jsonl", manifest)
    return 0


# ----------------------------------------------------------------------------- asr
def cmd_asr(args) -> int:
    import soundfile as sf

    worker = Worker()
    rows_out = []
    try:
        for direction, (path, src_key, _ref, src_lang, _tgt) in SETS.items():
            for row in read_jsonl(path):
                wav = AUDIO / direction / f"{row['id']}.wav"
                if not wav.exists():
                    continue
                audio, rate = sf.read(wav, dtype="float32")
                assert rate == 16000
                res = worker.transcribe(audio, src_lang)
                rows_out.append({"id": row["id"], "direction": direction, "gold": row[src_key],
                                 "asr": res.get("text", ""), "asr_ms": res.get("asr_ms")})
                print(row["id"], res.get("asr_ms"), res.get("text", "")[:90], flush=True)
    finally:
        worker.close()
    write_jsonl(REPORTS / f"asr_{args.tag}.jsonl", rows_out)
    return 0


def cmd_asr_direct(args) -> int:
    """Same decoding as the worker's default faster-whisper path, in-process and resumable
    (no LID/MT models loaded): beam 1, temperature 0, no timestamps, no VAD, 128 tokens,
    then question-mark restore, the fixed Vietnamese replacements and sentence casing."""
    import soundfile as sf
    from faster_whisper import WhisperModel

    from src.pipeline.asr_engine import _VI_ASR_REPLACEMENTS, restore_vi_question_mark

    dirs = {"vi": "phowhisper-small-int8", "en": "distil-small-en-int8"}
    models: dict = {}
    partial = Partial(REPORTS / f"asr_{args.tag}.partial.jsonl")
    try:
        for direction, (path, src_key, _ref, src_lang, _tgt) in SETS.items():
            for row in read_jsonl(path):
                wav = AUDIO / direction / f"{row['id']}.wav"
                if (direction, row["id"]) in partial.done or not wav.exists():
                    continue
                if src_lang not in models:
                    models[src_lang] = WhisperModel(str(REPO / "models/asr/ct2" / dirs[src_lang]), device="cpu",
                                                    compute_type="int8", cpu_threads=args.threads)
                audio, rate = sf.read(wav, dtype="float32")
                t0 = time.perf_counter()
                segs, _ = models[src_lang].transcribe(
                    audio, language=src_lang, task="transcribe", beam_size=1, temperature=0.0,
                    condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
                    max_new_tokens=128)
                text = " ".join(seg.text.strip() for seg in segs).strip()
                if src_lang == "vi" and text:
                    text = restore_vi_question_mark(text)
                    for pattern, replacement in _VI_ASR_REPLACEMENTS:
                        text = pattern.sub(replacement, text)
                    text = re.sub(r"(^|[.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(),
                                  " ".join(text.split()).strip())
                ms = round((time.perf_counter() - t0) * 1000, 1)
                partial.add({"id": row["id"], "direction": direction, "gold": row[src_key], "asr": text, "asr_ms": ms})
                print(row["id"], ms, text[:90], flush=True)
    finally:
        partial.close()
    write_jsonl(REPORTS / f"asr_{args.tag}.jsonl", partial.rows)
    return 0


def cmd_asr_stats(args) -> int:
    """ASR-stage drug-term accuracy, raw vs correct_asr_terms, by TTS engine / pronunciation,
    plus false corrections (a correction to a drug the sentence does not contain)."""
    lex = load_lexicon()
    rows = read_jsonl(REPORTS / f"asr_{args.asr_tag}.jsonl")
    manifest = {r["id"]: r for r in read_jsonl(AUDIO / "manifest.jsonl")}
    lines = [f"# ASR drug terms: asr_{args.asr_tag}"]
    for direction, (_p, _s, _r, src_lang, _t) in SETS.items():
        rs = [r for r in rows if r["direction"] == direction]
        langs = [src_lang, "en"] if src_lang == "vi" else ["en"]
        groups = {
            "all": lambda r: True,
            "VieNeu": lambda r: manifest[r["id"]]["engine"] == "vieneu",
            "Piper": lambda r: manifest[r["id"]]["engine"] == "piper",
            "Vietnamese-style pronunciation": lambda r: manifest[r["id"]]["spoken_variant"],
            "written name read by TTS": lambda r: not manifest[r["id"]]["spoken_variant"],
        }
        for name, keep in groups.items():
            sub = [r for r in rs if keep(r)]
            if not sub or (src_lang == "en" and name not in ("all",)):
                continue
            total = raw = fixed = changed = wrong = 0
            for r in sub:
                drugs, _ = expected_terms(lex, r["gold"], src_lang)
                out, corrections = correct_asr_terms(r["asr"], src_lang)
                changed += bool(corrections)
                wrong += sum(1 for c in corrections if c["term_id"] not in drugs)
                for term in drugs:
                    total += 1
                    raw += present(lex, r["asr"], term, langs)
                    fixed += present(lex, out, term, langs)
            lines.append(f"{direction} {name:32s} n={len(sub):3d} ASR {pct(raw, total):18s} "
                         f"ASR+correct_asr_terms {pct(fixed, total):18s} changed {changed} false {wrong}")
        gold_changed = sum(bool(correct_asr_terms(r["gold"], src_lang)[1]) for r in rs)
        lines.append(f"{direction} correct_asr_terms on the gold source text: changed {gold_changed}/{len(rs)}")
    text = "\n".join(lines)
    print(text)
    (REPORTS / f"asr_stats_{args.asr_tag}.txt").write_text(text + "\n", encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------- mt
def _bleu(rows, field, ref_field):
    import sacrebleu

    hyps = [btc_form(r.get(field) or "") for r in rows]
    refs = [btc_form(r[ref_field]) for r in rows]
    return sacrebleu.corpus_bleu(hyps, [refs]).score, sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score


def cmd_mt(args) -> int:
    lex = load_lexicon()
    asr_rows = {}
    if args.asr_tag:
        asr_rows = {(r["direction"], r["id"]): r for r in read_jsonl(REPORTS / f"asr_{args.asr_tag}.jsonl")}
    partial = Partial(REPORTS / f"mt_{args.tag}.partial.jsonl")
    worker = make_translator(args)
    try:
        for direction, (path, src_key, ref_key, src_lang, tgt_lang) in SETS.items():
            for row in read_jsonl(path):
                if (direction, row["id"]) in partial.done:
                    continue
                drugs, phrases = expected_terms(lex, row[src_key], src_lang)
                rec = {"id": row["id"], "direction": direction, "src": row[src_key], "ref": row[ref_key],
                       "drugs": drugs, "phrases": phrases}
                res = worker.translate(row[src_key], direction)
                rec["mt_gold"] = res.get("normalized_output") or res.get("raw_output") or ""
                rec["gold_issues"] = res.get("safety_issue_codes")
                rec["mt_ms"] = res.get("mt_ms")
                asr = asr_rows.get((direction, row["id"]))
                if asr is not None:
                    rec["asr"] = asr["asr"]
                    t0 = time.perf_counter()
                    rec["asr_fix"], rec["asr_corrections"] = correct_asr_terms(asr["asr"], src_lang)
                    rec["fix_ms"] = (time.perf_counter() - t0) * 1000
                    for field in ("asr", "asr_fix") if not args.no_fix else ("asr",):
                        if field == "asr_fix" and rec["asr_fix"] == rec["asr"]:
                            rec["mt_asr_fix"] = rec["mt_asr"]
                            continue
                        out = worker.translate(rec[field], direction) if rec[field].strip() else {}
                        rec["mt_" + field] = out.get("normalized_output") or out.get("raw_output") or ""
                partial.add(rec)
                print(row["id"], "|", rec["mt_gold"][:100], flush=True)
    finally:
        worker.close()
        partial.close()
    records = partial.rows
    write_jsonl(REPORTS / f"mt_{args.tag}.jsonl", records)
    summarize(lex, records, args.tag)
    return 0


def summarize(lex, records, tag) -> None:
    lines = [f"# drug-term challenge: {tag}"]
    for direction, (_path, _src_key, _ref, src_lang, tgt_lang) in SETS.items():
        rows = [r for r in records if r["direction"] == direction]
        if not rows:
            continue
        tgt_langs = ["en"] if tgt_lang == "en" else ["vi", "en"]
        src_langs = [src_lang, "en"] if src_lang == "vi" else ["en"]
        lines.append(f"## {direction} (n={len(rows)})")
        stages = [("MT(gold text)", "mt_gold")]
        if "asr" in rows[0]:
            lines.append(f"ASR drug terms        : {pct(*term_score(lex, rows, 'asr', src_langs))}")
            lines.append(f"ASR+correction terms  : {pct(*term_score(lex, rows, 'asr_fix', src_langs))}")
            stages += [("E2E(raw ASR)", "mt_asr"), ("E2E(ASR+correction)", "mt_asr_fix")]
        for label, field in stages:
            if field not in rows[0]:
                continue
            bleu, chrf = _bleu(rows, field, "ref")
            drug = pct(*term_score(lex, rows, field, tgt_langs))
            phrase = pct(*term_score(lex, rows, field, [tgt_lang], phrase=True, prefix=tgt_lang == "en"))
            lines.append(f"{label:22s}: drugs {drug:18s} phrases {phrase:18s} BLEU {bleu:5.2f} chrF2 {chrf:5.2f}")
        if "fix_ms" in rows[0]:
            ms = sorted(r["fix_ms"] for r in rows)
            changed = sum(1 for r in rows if r["asr_fix"] != r["asr"])
            lines.append(f"correct_asr_terms: changed {changed}/{len(rows)} p50 {statistics.median(ms):.2f} ms max {ms[-1]:.2f} ms")
    text = "\n".join(lines)
    print(text)
    (REPORTS / f"summary_{tag}.txt").write_text(text + "\n", encoding="utf-8")


def cmd_summary(args) -> int:
    summarize(load_lexicon(), read_jsonl(REPORTS / f"mt_{args.tag}.jsonl"), args.tag)
    return 0


# ----------------------------------------------------------------------------- btc
def cmd_btc(args) -> int:
    import sacrebleu

    cached = read_jsonl(REPO / args.cached)
    partial = Partial(REPORTS / f"btc_{args.tag}.partial.jsonl")
    worker = make_translator(args)
    try:
        for r in cached:
            direction = r["direction"]
            if (direction, r["id"]) in partial.done:
                continue
            src_lang = BTC_SETS[direction][0]
            rec = {"id": r["id"], "direction": direction, "gold": r["gold"], "asr": r["asr"], "ref": r["ref"]}
            t0 = time.perf_counter()
            rec["asr_fix"], rec["corrections"] = correct_asr_terms(r["asr"], src_lang)
            rec["fix_ms"] = (time.perf_counter() - t0) * 1000
            for field in ("gold", "asr", "asr_fix"):
                if field == "asr_fix" and rec["asr_fix"] == rec["asr"]:
                    rec["mt_asr_fix"] = rec["mt_asr"]
                    continue
                res = worker.translate(rec[field], direction) if rec[field].strip() else {}
                rec["mt_" + field] = res.get("normalized_output") or res.get("raw_output") or ""
            partial.add(rec)
    finally:
        worker.close()
        partial.close()
    out = partial.rows
    write_jsonl(REPORTS / f"btc_{args.tag}.jsonl", out)
    lines = [f"# BTC samples ({args.cached}): {args.tag}"]
    for direction in BTC_SETS:
        rows = [r for r in out if r["direction"] == direction]
        refs = [btc_form(r["ref"]) for r in rows]
        for field in ("mt_gold", "mt_asr", "mt_asr_fix"):
            hyps = [btc_form(r[field]) for r in rows]
            lines.append(f"{direction} {field:11s} BLEU {sacrebleu.corpus_bleu(hyps, [refs]).score:6.2f} "
                         f"chrF2 {sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score:6.2f}")
        changed = [r for r in rows if r["asr_fix"] != r["asr"]]
        lines.append(f"{direction} correct_asr_terms changed {len(changed)}/{len(rows)} transcripts "
                     f"(max {max(r['fix_ms'] for r in rows):.2f} ms)")
        for r in changed:
            lines.append(f"   {r['id']}: {r['corrections']}")
    text = "\n".join(lines)
    print(text)
    (REPORTS / f"btc_summary_{args.tag}.txt").write_text(text + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--force", action="store_true")
    a = sub.add_parser("asr")
    a.add_argument("--tag", default="base")
    ad = sub.add_parser("asr-direct")
    ad.add_argument("--tag", default="base")
    ad.add_argument("--threads", type=int, default=4)
    st = sub.add_parser("asr-stats")
    st.add_argument("--asr-tag", default="final")
    m = sub.add_parser("mt")
    m.add_argument("--tag", default="run")
    m.add_argument("--asr-tag", default="")
    m.add_argument("--no-fix", action="store_true")
    m.add_argument("--direct", action="store_true", help="in-process VinAI path instead of the worker")
    su = sub.add_parser("summary")
    su.add_argument("--tag", default="run")
    b = sub.add_parser("btc")
    b.add_argument("--tag", default="run")
    b.add_argument("--cached", default="data/reports/exp_e2e/final_all.jsonl")
    b.add_argument("--direct", action="store_true", help="in-process VinAI path instead of the worker")
    args = ap.parse_args()
    return {"synth": cmd_synth, "asr": cmd_asr, "asr-direct": cmd_asr_direct, "asr-stats": cmd_asr_stats, "mt": cmd_mt, "summary": cmd_summary, "btc": cmd_btc}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
