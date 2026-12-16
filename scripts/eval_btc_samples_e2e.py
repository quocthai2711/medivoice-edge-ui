"""Text-overlap benchmark on the organizers' (BTC) 2 x 100 sample sentences.

Stages, each run as its own process to keep peak RAM to one model:

  asr --lang vi|en          transcribe data/phase3_sample/audio/<dir>/*.wav
  mt  --system <name> --input gold|asr
                            translate gold transcripts or ASR output
  score                     score every saved translation

All outputs land in ``--out-dir`` (default data/reports/btc_samples_e2e/).
Scores are computed on raw model output, never on lexicon/normalizer rewrites.
Each translation is scored twice:

- ``cased``: sacreBLEU/chrF2 against the reference exactly as BTC ships it.
- ``btc_form``: hypothesis and reference both lowercased, punctuation removed,
  whitespace collapsed. The updated EN->VI sheet (29/10/2026) ships references
  in this normalized form, so cased scoring would mostly measure casing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SETS = {
    "vi_to_en": {
        "manifest": REPO / "data" / "phase3_sample" / "vi_to_en_samples_100.jsonl",
        "audio_dir": REPO / "data" / "phase3_sample" / "audio" / "vi_to_en",
        "src": "vi",
        "ref": "en_ref",
        "asr_lang": "vi",
    },
    "en_to_vi": {
        "manifest": REPO / "data" / "phase3_sample" / "en_to_vi_samples_100_official.jsonl",
        "audio_dir": REPO / "data" / "phase3_sample" / "audio" / "en_to_vi",
        "src": "en",
        "ref": "vi_ref",
        "asr_lang": "en",
    },
}
ASR_MODELS = {
    "vi": ("vinai/PhoWhisper-small", "a86b604c346caf7148c37512eafe783a16420adb"),
    "en": ("distil-whisper/distil-small.en", "9e4a67ca4569c30be43a3fe7fba1621e504f0093"),
}
NLLB = "facebook/nllb-200-distilled-600M"
MT_SYSTEMS: dict[str, dict[str, Any]] = {
    "nllb_zero_shot": {"family": "nllb", "adapter": None, "directions": ("vi_to_en", "en_to_vi")},
    "nllb_winner": {
        "family": "nllb",
        "adapter": "models/mt/nllb_wiseft_general_clinical_winner",
        "directions": ("vi_to_en", "en_to_vi"),
    },
    "nllb_expanded": {
        "family": "nllb",
        "adapter": "models/mt/nllb_bidirectional_expanded_winner",
        "directions": ("vi_to_en", "en_to_vi"),
    },
    "vinai_vi2en_v2": {"family": "vinai", "model": "vinai/vinai-translate-vi2en-v2", "directions": ("vi_to_en",)},
    # CTranslate2 int8 exports (scripts/convert_ct2_models.py): the runtime the app ships.
    "ct2_nllb_base": {"family": "ct2_nllb", "path": "models/mt/ct2/nllb-base-int8", "beam": 1,
                      "directions": ("vi_to_en", "en_to_vi")},
    "ct2_nllb_winner": {"family": "ct2_nllb", "path": "models/mt/ct2/nllb-winner-int8", "beam": 1,
                        "directions": ("vi_to_en", "en_to_vi")},
    "ct2_nllb_winner_b4": {"family": "ct2_nllb", "path": "models/mt/ct2/nllb-winner-int8", "beam": 4,
                           "directions": ("vi_to_en", "en_to_vi")},
    "ct2_vinai_vi2en": {"family": "ct2_vinai", "path": "models/mt/ct2/vinai-vi2en-v2-int8", "beam": 1,
                        "tokenizer": "vinai/vinai-translate-vi2en-v2", "directions": ("vi_to_en",)},
    "ct2_vinai_vi2en_b5": {"family": "ct2_vinai", "path": "models/mt/ct2/vinai-vi2en-v2-int8", "beam": 5,
                           "tokenizer": "vinai/vinai-translate-vi2en-v2", "directions": ("vi_to_en",)},
    "ct2_vinai_en2vi": {"family": "ct2_vinai", "path": "models/mt/ct2/vinai-en2vi-v2-int8", "beam": 1,
                        "tokenizer": "models/mt/ct2/vinai-en2vi-v2-int8/tokenizer", "directions": ("en_to_vi",)},
    "ct2_vinai_en2vi_b5": {"family": "ct2_vinai", "path": "models/mt/ct2/vinai-en2vi-v2-int8", "beam": 5,
                           "tokenizer": "models/mt/ct2/vinai-en2vi-v2-int8/tokenizer", "directions": ("en_to_vi",)},
}
CT2_ASR = {"vi": "models/asr/ct2/phowhisper-small-int8", "en": "models/asr/ct2/distil-small-en-int8"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def btc_form(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


def run_asr_ct2(lang: str, out_dir: Path) -> None:
    import librosa
    from faster_whisper import WhisperModel

    spec = SETS["vi_to_en" if lang == "vi" else "en_to_vi"]
    model = WhisperModel(str(REPO / CT2_ASR[lang]), device="cpu", compute_type="int8")
    rows = []
    for row in read_jsonl(spec["manifest"]):
        audio, _ = librosa.load(spec["audio_dir"] / row["audio_filename"], sr=16000, mono=True)
        start = time.perf_counter()
        segments, _ = model.transcribe(
            audio, language=lang, task="transcribe", beam_size=1, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "id": row["id"],
                "gold_transcript": row[spec["src"]],
                "asr_transcript": text,
                "audio_seconds": round(len(audio) / 16000, 3),
                "asr_seconds": round(elapsed, 3),
            }
        )
        print(row["id"], f"{elapsed:.2f}s", text, flush=True)
    write_jsonl(out_dir / f"asr_ct2_{lang}.jsonl", rows)


def run_asr(lang: str, out_dir: Path) -> None:
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    direction = "vi_to_en" if lang == "vi" else "en_to_vi"
    spec = SETS[direction]
    model_id, revision = ASR_MODELS[lang]
    processor = WhisperProcessor.from_pretrained(model_id, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, revision=revision).eval()
    gen_kwargs: dict[str, Any] = {"max_new_tokens": 200, "num_beams": 1}
    if lang == "vi":
        gen_kwargs.update(language="vi", task="transcribe")
    rows = []
    for row in read_jsonl(spec["manifest"]):
        audio, _ = librosa.load(spec["audio_dir"] / row["audio_filename"], sr=16000, mono=True)
        feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        start = time.perf_counter()
        with torch.inference_mode():
            ids = model.generate(feats, **gen_kwargs)
        elapsed = time.perf_counter() - start
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        rows.append(
            {
                "id": row["id"],
                "gold_transcript": row[spec["src"]],
                "asr_transcript": text,
                "audio_seconds": round(len(audio) / 16000, 3),
                "asr_seconds": round(elapsed, 3),
            }
        )
        print(row["id"], f"{elapsed:.2f}s", text, flush=True)
    write_jsonl(out_dir / f"asr_{lang}.jsonl", rows)


def load_ct2_translator(spec: dict[str, Any], direction: str):
    import ctranslate2
    from transformers import AutoTokenizer

    path = REPO / spec["path"]
    translator = ctranslate2.Translator(str(path), device="cpu", compute_type="int8")
    if spec["family"] == "ct2_nllb":
        src, tgt = ("vie_Latn", "eng_Latn") if direction == "vi_to_en" else ("eng_Latn", "vie_Latn")
        tok = AutoTokenizer.from_pretrained(str(path), src_lang=src)
    else:
        src, tgt = ("vi_VN", "en_XX") if direction == "vi_to_en" else ("en_XX", "vi_VN")
        local = REPO / spec["tokenizer"]
        tok = AutoTokenizer.from_pretrained(str(local) if local.is_dir() else spec["tokenizer"], src_lang=src)

    def translate(texts: list[str]) -> list[str]:
        batch = [tok.convert_ids_to_tokens(tok.encode(t)) for t in texts]
        results = translator.translate_batch(
            batch, target_prefix=[[tgt]] * len(batch), beam_size=spec["beam"], max_decoding_length=256
        )
        out = []
        for res in results:
            tokens = [t for t in res.hypotheses[0] if t != tgt]
            out.append(tok.decode(tok.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip())
        return out

    return translate


def load_translator(system: str, direction: str):
    spec = MT_SYSTEMS[system]
    if spec["family"].startswith("ct2_"):
        return load_ct2_translator(spec, direction)

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if spec["family"] == "nllb":
        src, tgt = ("vie_Latn", "eng_Latn") if direction == "vi_to_en" else ("eng_Latn", "vie_Latn")
        tok = AutoTokenizer.from_pretrained(NLLB, src_lang=src)
        model = AutoModelForSeq2SeqLM.from_pretrained(NLLB, low_cpu_mem_usage=True)
        if spec["adapter"]:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(REPO / spec["adapter"]))
        model.eval()
        kwargs = {"forced_bos_token_id": tok.convert_tokens_to_ids(tgt), "num_beams": 1}
    else:
        src_code = "vi_VN" if direction == "vi_to_en" else "en_XX"
        tgt_code = "en_XX" if direction == "vi_to_en" else "vi_VN"
        tok = AutoTokenizer.from_pretrained(spec["model"], src_lang=src_code)
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["model"], low_cpu_mem_usage=True).eval()
        kwargs = {"decoder_start_token_id": tok.lang_code_to_id[tgt_code], "num_beams": 5, "early_stopping": True}

    def translate(texts: list[str]) -> list[str]:
        out: list[str] = []
        for text in texts:
            enc = tok([text], return_tensors="pt")
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=256, **kwargs)
            out.append(tok.batch_decode(gen, skip_special_tokens=True)[0].strip())
        return out

    return translate


def run_mt(system: str, source: str, out_dir: Path) -> None:
    for direction in MT_SYSTEMS[system]["directions"]:
        spec = SETS[direction]
        rows = read_jsonl(spec["manifest"])
        if source == "gold":
            inputs = [r[spec["src"]] for r in rows]
        else:
            asr = {r["id"]: r["asr_transcript"] for r in read_jsonl(out_dir / f"{source}_{spec['asr_lang']}.jsonl")}
            inputs = [asr[r["id"]] for r in rows]
        translate = load_translator(system, direction)
        preds = []
        for row, text in zip(rows, inputs):
            start = time.perf_counter()
            hyp = translate([text])[0]
            preds.append(
                {
                    "id": row["id"],
                    "source": text,
                    "reference": row[spec["ref"]],
                    "raw_prediction": hyp,
                    "mt_seconds": round(time.perf_counter() - start, 3),
                }
            )
        write_jsonl(out_dir / f"mt_{system}_{direction}_{source}.jsonl", preds)
        print(f"wrote {system} {direction} {source}", flush=True)


def score(out_dir: Path) -> None:
    import jiwer
    import sacrebleu

    def metrics(hyps: list[str], refs: list[str]) -> dict[str, float]:
        return {
            "chrf2": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
            "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        }

    report: dict[str, Any] = {"asr": {}, "mt": {}}
    for prefix, lang in [(p, l) for p in ("asr", "asr_ct2") for l in ("vi", "en")]:
        path = out_dir / f"{prefix}_{lang}.jsonl"
        if path.exists():
            rows = read_jsonl(path)
            hyps = [btc_form(r["asr_transcript"]) for r in rows]
            refs = [btc_form(r["gold_transcript"]) for r in rows]
            report["asr"][f"{prefix}_{lang}"] = {
                "model": CT2_ASR[lang] if prefix == "asr_ct2" else ASR_MODELS[lang][0],
                "wer_btc_form": round(100 * jiwer.wer(refs, hyps), 2),
                "rtf": round(sum(r["asr_seconds"] for r in rows) / sum(r["audio_seconds"] for r in rows), 3),
                "samples": len(rows),
            }
    for path in sorted(out_dir.glob("mt_*.jsonl")):
        rows = read_jsonl(path)
        hyps = [r["raw_prediction"] for r in rows]
        refs = [r["reference"] for r in rows]
        report["mt"][path.stem] = {
            "samples": len(rows),
            "cased": metrics(hyps, refs),
            "btc_form": metrics([btc_form(h) for h in hyps], [btc_form(r) for r in refs]),
            "mean_mt_seconds": round(sum(r["mt_seconds"] for r in rows) / len(rows), 3),
        }
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["asr", "mt", "score"])
    parser.add_argument("--lang", choices=["vi", "en"])
    parser.add_argument("--system", choices=sorted(MT_SYSTEMS))
    parser.add_argument("--input", choices=["gold", "asr", "asr_ct2"], default="gold")
    parser.add_argument("--backend", choices=["hf", "ct2"], default="hf", help="ASR runtime for the asr stage.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "reports" / "btc_samples_e2e")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "asr":
        (run_asr_ct2 if args.backend == "ct2" else run_asr)(args.lang, args.out_dir)
    elif args.stage == "mt":
        run_mt(args.system, args.input, args.out_dir)
    else:
        score(args.out_dir)


if __name__ == "__main__":
    main()
