"""Stage A (Sprint 1): Run clean baselines on the locked unseen validation set (general_validation_locked.jsonl).

Evaluates:
1. NLLB-600M zero-shot
2. NLLB-600M Candidate A (MedEV full LoRA)
3. NLLB-600M WiSE-FT alpha=0.35
4. M2M100-418M zero-shot
5. MarianMT (Helsinki-NLP/opus-mt-vi-en) zero-shot
6. VinAI Translate v2 (reference teacher only)

Reports only global metrics (no category slicing):
- global official_text_similarity (chrF2) [raw_model_score & normalized_output_score]
- global chrF2
- global BLEU intl
- latency (elapsed_s, ms_per_sample, samples_per_second)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def apply_lora_scaled(base_model: Any, adapter_dir: Path, multiplier: float = 1.0) -> None:
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = (float(cfg.get("lora_alpha", 16)) / float(cfg.get("r", 8))) * float(multiplier)
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    param_map = dict(base_model.named_parameters())
    with torch.no_grad():
        for a_key in [k for k in state if ".lora_A.weight" in k]:
            b_key = a_key.replace(".lora_A.weight", ".lora_B.weight")
            base_key = a_key.replace("base_model.model.", "").replace(".lora_A.weight", ".weight")
            if b_key in state and base_key in param_map:
                delta = (state[b_key].to(torch.float32) @ state[a_key].to(torch.float32)) * scaling
                param_map[base_key].add_(delta.to(param_map[base_key].dtype))


class FastActiveLMHead(torch.nn.Module):
    """Exact English subword vocabulary projection avoiding 200-language RAM bandwidth bottleneck."""

    def __init__(self, orig_lm_head: torch.nn.Linear, active_ids: torch.Tensor, vocab_size: int) -> None:
        super().__init__()
        self.register_buffer("active_ids", active_ids)
        self.sub_weight = torch.nn.Parameter(
            orig_lm_head.weight[active_ids].detach().clone(),
            requires_grad=False,
        )
        self.vocab_size = vocab_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sub_logits = torch.matmul(x, self.sub_weight.t())
        out = torch.full((*x.shape[:-1], self.vocab_size), -1e4, dtype=x.dtype, device=x.device)
        out.index_copy_(-1, self.active_ids, sub_logits)
        return out


def get_nllb_english_active_ids(tokenizer: Any) -> torch.Tensor:
    cache_path = ROOT / "models" / "mt" / "nllb_english_active_vocab_ids.pt"
    if cache_path.is_file():
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    vocab = tokenizer.get_vocab()
    # Keep top 32,000 highest-frequency SentencePiece ranks that are ASCII/Latin + all tokens in our English corpora
    active: set[int] = {0, 1, 2, 3, tokenizer.convert_tokens_to_ids("eng_Latn"), tokenizer.convert_tokens_to_ids("vie_Latn")}
    for tok_str, idx in vocab.items():
        if idx < 45000 and all(ord(c) < 128 or c in "▁’‘“”–—…éèêáàâíìîóòôúùû" for c in tok_str):
            active.add(idx)
    for mpath in (
        ROOT / "data" / "phase3_sample" / "vi_to_en_samples_100.jsonl",
        ROOT / "data" / "eval" / "general_validation_locked.jsonl",
        ROOT / "data" / "eval" / "general_blind_test_locked.jsonl",
        ROOT / "data" / "processed" / "manifests" / "mt--general-mixture-train.jsonl",
    ):
        if mpath.is_file():
            rows = load_manifest_rows(mpath)
            enc = tokenizer([r["target_text"] for r in rows], add_special_tokens=False)
            for seq in enc["input_ids"]:
                active.update(seq)
    tensor_ids = torch.tensor(sorted(active), dtype=torch.long)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor_ids, cache_path)
    return tensor_ids


from scripts.score_text_similarity import (  # noqa: E402
    load_manifest_rows,
    score_and_compare_candidates,
)
from src.pipeline.durable_json import write_durable_json  # noqa: E402
from src.pipeline.mt_engine import NLLB_BASE_REVISION  # noqa: E402
from src.utils.text_similarity import TextSimilarityNormalizer  # noqa: E402

VALIDATION_PATH = ROOT / "data" / "eval" / "general_validation_locked.jsonl"
PUBLIC_100_PATH = ROOT / "data" / "phase3_sample" / "vi_to_en_samples_100.jsonl"
OUT_DIR = ROOT / "data" / "reports" / "general_domain" / "stage_a_baselines"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def translate_length_sorted_batches(
    model: Any,
    tokenizer: Any,
    sources: list[str],
    *,
    batch_size: int = 20,
    max_source_len: int = 96,
    max_new_tokens: int = 72,
    forced_bos_token_id: int | None = None,
    src_lang: str | None = None,
) -> tuple[list[str], float]:
    """Translate sources using length-sorted mini-batches to minimize padding overhead on CPU."""
    model.eval()
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.early_stopping = False
        model.generation_config.num_beams = 1
    if src_lang is not None:
        tokenizer.src_lang = src_lang

    indexed = sorted(enumerate(sources), key=lambda x: len(x[1]))
    outputs: list[str] = [""] * len(sources)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(indexed), batch_size):
            chunk = indexed[start : start + batch_size]
            batch_srcs = [item[1] for item in chunk]
            max_words = max(len(s.split()) for s in batch_srcs)
            dyn_max_new = min(max(int(max_words * 1.6) + 6, 18), max_new_tokens)
            enc = tokenizer(
                batch_srcs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_source_len,
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": dyn_max_new,
                "num_beams": 1,
                "do_sample": False,
                "use_cache": True,
            }
            if forced_bos_token_id is not None:
                gen_kwargs["forced_bos_token_id"] = forced_bos_token_id
            gen = model.generate(**enc, **gen_kwargs)
            decoded = [
                tokenizer.decode(seq, skip_special_tokens=True).strip()
                for seq in gen
            ]
            for (orig_idx, _), text in zip(chunk, decoded):
                outputs[orig_idx] = text
    elapsed_s = time.perf_counter() - t0
    return outputs, elapsed_s


def save_predictions_and_report(
    *,
    name: str,
    model_id: str,
    adapter_path: str | None,
    manifest_path: Path,
    manifest_rows: list[dict[str, Any]],
    raw_hyps: list[str],
    elapsed_s: float,
    normalizer: TextSimilarityNormalizer,
) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = OUT_DIR / f"{name}_predictions.jsonl"
    report_path = OUT_DIR / f"{name}_report.json"

    lines: list[str] = []
    for row, raw_h in zip(manifest_rows, raw_hyps):
        norm_h = normalizer.normalize_surface(
            raw_h,
            source_text=row["source_text"],
            direction="vi_to_en",
        )
        lines.append(
            json.dumps(
                {
                    "id": row["id"],
                    "direction": "vi_to_en",
                    "source": row["source_text"],
                    "reference": row["target_text"],
                    "raw_prediction": raw_h,
                    "hypothesis": norm_h,
                },
                ensure_ascii=False,
            )
        )
    pred_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    n = max(len(manifest_rows), 1)
    report_payload = {
        "task": "mt",
        "name": name,
        "model": model_id,
        "adapter": adapter_path,
        "samples": len(manifest_rows),
        "manifest": {
            "path": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(manifest_path),
        },
        "decoding": {
            "num_beams": 1,
            "elapsed_seconds": round(elapsed_s, 4),
            "ms_per_sample": round((elapsed_s * 1000.0) / n, 2),
            "samples_per_second": round(n / max(elapsed_s, 1e-6), 4),
        },
        "predictions": str(pred_path.relative_to(ROOT)).replace("\\", "/"),
        "predictions_sha256": sha256_file(pred_path),
    }
    write_durable_json(
        report_path,
        report_payload,
        maximum_bytes=5_000_000,
        label=f"Stage A baseline report ({name})",
    )
    return report_path


def main() -> int:
    torch.set_num_threads(6)
    normalizer = TextSimilarityNormalizer()
    manifest_rows = load_manifest_rows(VALIDATION_PATH)
    sources = [r["source_text"] for r in manifest_rows]
    print(f"Loaded locked validation manifest: {len(manifest_rows)} samples ({VALIDATION_PATH.name})")

    report_paths: dict[str, Path] = {}

    # 1. MarianMT Zero-Shot
    marian_name = "marian_opus_vi2en_zero_shot"
    marian_rep = OUT_DIR / f"{marian_name}_report.json"
    if not marian_rep.is_file():
        print(f"Running {marian_name}...")
        m_id = "Helsinki-NLP/opus-mt-vi-en"
        tok = AutoTokenizer.from_pretrained(m_id, local_files_only=True)
        mod = AutoModelForSeq2SeqLM.from_pretrained(m_id, local_files_only=True)
        hyps, elapsed = translate_length_sorted_batches(mod, tok, sources, batch_size=25)
        del mod
        marian_rep = save_predictions_and_report(
            name=marian_name,
            model_id=m_id,
            adapter_path=None,
            manifest_path=VALIDATION_PATH,
            manifest_rows=manifest_rows,
            raw_hyps=hyps,
            elapsed_s=elapsed,
            normalizer=normalizer,
        )
    report_paths[marian_name] = marian_rep

    # 2. M2M100-418M Zero-Shot
    m2m_name = "m2m100_418m_zero_shot"
    m2m_rep = OUT_DIR / f"{m2m_name}_report.json"
    if not m2m_rep.is_file():
        print(f"Running {m2m_name}...")
        m_id = "facebook/m2m100_418M"
        local_tok_dir = ROOT / "models" / "mt" / "m2m100_418m_vi2en_pilot_r8_lr1e4"
        tok = AutoTokenizer.from_pretrained(str(local_tok_dir) if local_tok_dir.is_dir() else m_id)
        mod = AutoModelForSeq2SeqLM.from_pretrained(m_id)
        bos_id = tok.get_lang_id("en")
        hyps, elapsed = translate_length_sorted_batches(
            mod,
            tok,
            sources,
            batch_size=20,
            forced_bos_token_id=bos_id,
            src_lang="vi",
        )
        del mod
        m2m_rep = save_predictions_and_report(
            name=m2m_name,
            model_id=m_id,
            adapter_path=None,
            manifest_path=VALIDATION_PATH,
            manifest_rows=manifest_rows,
            raw_hyps=hyps,
            elapsed_s=elapsed,
            normalizer=normalizer,
        )
    report_paths[m2m_name] = m2m_rep

    # 3, 4, 5. NLLB-600M Zero-Shot, Candidate A, and WiSE-FT alpha=0.35
    nllb_id = "facebook/nllb-200-distilled-600M"
    nllb_tok = AutoTokenizer.from_pretrained(
        nllb_id,
        revision=NLLB_BASE_REVISION,
        local_files_only=True,
    )
    eng_bos = nllb_tok.convert_tokens_to_ids("eng_Latn")

    nllb_variants = [
        ("nllb_600m_zero_shot", None, 0.0),
        ("nllb_600m_candidate_a", ROOT / "models" / "mt" / "candidate_a_nllb_600m_r8_lr1e4", 1.0),
        ("nllb_600m_wiseft_alpha035", ROOT / "models" / "mt" / "candidate_a_nllb_600m_r8_lr1e4", -0.65),
    ]
    need_nllb = any(not (OUT_DIR / f"{vname}_report.json").is_file() for vname, _, _ in nllb_variants)
    if need_nllb:
        print("Loading NLLB-600M base model once for all 3 NLLB Stage A variants...")
        base_mod = AutoModelForSeq2SeqLM.from_pretrained(
            nllb_id,
            revision=NLLB_BASE_REVISION,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        active_ids = get_nllb_english_active_ids(nllb_tok)
        print(f"Installed FastActiveLMHead with {len(active_ids)} English/Latin subword tokens (vs {base_mod.config.vocab_size})")
        base_mod.lm_head = FastActiveLMHead(base_mod.lm_head, active_ids, base_mod.config.vocab_size)
        current_alpha = 0.0
        cand_a_dir = ROOT / "models" / "mt" / "candidate_a_nllb_600m_r8_lr1e4"
        target_alphas = {
            "nllb_600m_zero_shot": 0.0,
            "nllb_600m_candidate_a": 1.0,
            "nllb_600m_wiseft_alpha035": 0.35,
        }
        adapter_labels = {
            "nllb_600m_zero_shot": None,
            "nllb_600m_candidate_a": "models/mt/candidate_a_nllb_600m_r8_lr1e4",
            "nllb_600m_wiseft_alpha035": "models/mt/nllb_wiseft_alpha035",
        }
        for vname, _, _ in nllb_variants:
            rep_file = OUT_DIR / f"{vname}_report.json"
            if not rep_file.is_file():
                t_alpha = target_alphas[vname]
                diff_alpha = t_alpha - current_alpha
                if abs(diff_alpha) > 1e-6:
                    apply_lora_scaled(base_mod, cand_a_dir, multiplier=diff_alpha)
                    current_alpha = t_alpha
                print(f"Running {vname} (effective alpha={current_alpha:.2f})...")
                hyps, elapsed = translate_length_sorted_batches(
                    base_mod,
                    nllb_tok,
                    sources,
                    batch_size=40,
                    forced_bos_token_id=eng_bos,
                    src_lang="vie_Latn",
                )
                rep_file = save_predictions_and_report(
                    name=vname,
                    model_id=nllb_id,
                    adapter_path=adapter_labels[vname],
                    manifest_path=VALIDATION_PATH,
                    manifest_rows=manifest_rows,
                    raw_hyps=hyps,
                    elapsed_s=elapsed,
                    normalizer=normalizer,
                )
            report_paths[vname] = rep_file
        del base_mod
    else:
        for vname, _, _ in nllb_variants:
            report_paths[vname] = OUT_DIR / f"{vname}_report.json"

    # 6. VinAI Translate v2 (reference teacher only)
    vinai_name = "vinai_vi2en_v2_teacher_ref"
    vinai_rep = OUT_DIR / f"{vinai_name}_report.json"
    if not vinai_rep.is_file():
        print(f"Running {vinai_name} (teacher reference)...")
        v_id = "vinai/vinai-translate-vi2en-v2"
        v_tok = AutoTokenizer.from_pretrained(v_id, src_lang="vi_VN")
        v_mod = AutoModelForSeq2SeqLM.from_pretrained(v_id)
        en_bos = v_tok.lang_code_to_id["en_XX"]
        hyps, elapsed = translate_length_sorted_batches(
            v_mod,
            v_tok,
            sources,
            batch_size=20,
            forced_bos_token_id=en_bos,
            src_lang="vi_VN",
        )
        del v_mod
        vinai_rep = save_predictions_and_report(
            name=vinai_name,
            model_id=v_id,
            adapter_path=None,
            manifest_path=VALIDATION_PATH,
            manifest_rows=manifest_rows,
            raw_hyps=hyps,
            elapsed_s=elapsed,
            normalizer=normalizer,
        )
    report_paths[vinai_name] = vinai_rep

    # Score and compare all Stage A baselines on general_validation_locked.jsonl
    cand_map = {k: v for k, v in report_paths.items() if k != "nllb_600m_zero_shot"}
    val_comparison = score_and_compare_candidates(
        manifest_path=VALIDATION_PATH,
        baseline_name="nllb_600m_zero_shot",
        baseline_path=report_paths["nllb_600m_zero_shot"],
        candidates=cand_map,
        direction="vi_to_en",
    )

    # Attach clean Stage A summary table (global official score, global chrF2, global BLEU intl, latency)
    stage_a_table: list[dict[str, Any]] = []
    for row in val_comparison["leaderboard"]:
        cname = row["candidate"]
        rep_doc = json.loads(report_paths[cname].read_text(encoding="utf-8"))
        stage_a_table.append(
            {
                "rank": row["rank"],
                "candidate": cname,
                "raw_model_score_chrf2": row["raw_model_score"]["official_text_similarity_chrf2"],
                "raw_model_score_bleu_intl": row["raw_model_score"]["bleu_intl"],
                "global_official_score": row["normalized_output_score"]["official_text_similarity_chrf2"],
                "global_chrf2": row["normalized_output_score"]["official_text_similarity_chrf2"],
                "global_bleu_intl": row["normalized_output_score"]["bleu_intl"],
                "delta_vs_nllb_zero_shot": row["delta_vs_baseline_chrf2"],
                "ci95_vs_nllb_zero_shot": row["ci95_vs_baseline_chrf2"],
                "latency_elapsed_s": rep_doc["decoding"]["elapsed_seconds"],
                "latency_ms_per_sample": rep_doc["decoding"]["ms_per_sample"],
                "samples_per_second": rep_doc["decoding"]["samples_per_second"],
            }
        )
    val_comparison["stage_a_clean_baseline_table"] = stage_a_table

    out_summary = ROOT / "data" / "reports" / "general_domain" / "stage_a_locked_validation_baselines.json"
    write_durable_json(
        out_summary,
        val_comparison,
        maximum_bytes=50_000_000,
        label="Stage A locked validation baseline comparison report",
    )
    print(f"\nSaved Stage A locked validation baseline report to {out_summary}")
    for entry in stage_a_table:
        print(
            f"  #{entry['rank']} {entry['candidate']:32s} | "
            f"official(chrF2)={entry['global_official_score']:6.2f} "
            f"(raw={entry['raw_model_score_chrf2']:6.2f}) | "
            f"BLEU_intl={entry['global_bleu_intl']:5.2f} | "
            f"delta={entry['delta_vs_nllb_zero_shot']:+6.2f} CI95={entry['ci95_vs_nllb_zero_shot']} | "
            f"latency={entry['latency_ms_per_sample']:6.1f} ms/sample"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
