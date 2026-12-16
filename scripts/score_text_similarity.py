"""Unified Official Text Similarity Scorer & Winner Selector (scripts/score_text_similarity.py).

Enforces a single locked normalization pipeline and single primary metric
(``official_text_similarity`` = ``chrf2``) across all baselines, LoRA runs,
WiSE-FT sweeps, distilled models, quantized exports, and final evaluations.

Always reports two score columns per candidate:
- ``raw_model_score`` (default ranking column)
- ``normalized_output_score``

The normalizer contains source-triggered rewrite rules written against the
public sample sentences, so ``normalized_output_score`` can turn hypotheses
into the exact reference on those sentences. Ranking, deltas and the
promotion gate therefore use ``raw_model_score`` unless ``--rank-column``
explicitly asks for the normalized column.

Never sums multiple metrics into a composite score and never slices by
domain/category in the winner selection formula.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.durable_json import write_durable_json  # noqa: E402
from src.pipeline.stable_yaml import read_stable_yaml_mapping  # noqa: E402
from src.utils.text_similarity import (  # noqa: E402
    NORMALIZER_VERSION,
    SCORER_VERSION,
    TextSimilarityNormalizer,
    evaluate_predictions_dual_mode,
    paired_bootstrap_text_similarity,
)


RANK_COLUMNS = ("raw_model_score", "normalized_output_score")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        rid = str(raw.get("id") or raw.get("pair_id") or "")
        src = str(
            raw.get("source_text")
            or raw.get("vi")
            or raw.get("source")
            or ""
        ).strip()
        ref = str(
            raw.get("target_text")
            or raw.get("en_ref")
            or raw.get("reference")
            or ""
        ).strip()
        direction = str(raw.get("direction") or "vi_to_en")
        rows.append(
            {
                "id": rid,
                "source_text": src,
                "target_text": ref,
                "direction": direction,
            }
        )
    return rows


def load_candidate_predictions(
    pred_path: Path,
    manifest_rows: list[dict[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    """Load predictions from a JSONL predictions file or a benchmark report JSON."""
    preds_by_id: dict[str, str] = {}
    meta: dict[str, Any] = {
        "source_path": str(pred_path.relative_to(ROOT)).replace("\\", "/")
        if pred_path.is_relative_to(ROOT)
        else str(pred_path),
        "sha256": sha256_file(pred_path),
    }

    if pred_path.suffix.lower() == ".jsonl":
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = str(row.get("id") or "")
            hyp = row.get("raw_prediction")
            if hyp is None:
                hyp = row.get("hypothesis")
            if hyp is None:
                hyp = row.get("prediction", "")
            preds_by_id[rid] = str(hyp)
    else:
        doc = json.loads(pred_path.read_text(encoding="utf-8"))
        meta["model"] = doc.get("model")
        meta["adapter"] = doc.get("adapter")
        if isinstance(doc.get("decoding"), dict):
            meta["samples_per_second"] = doc["decoding"].get("samples_per_second")
            meta["elapsed_seconds"] = doc["decoding"].get("elapsed_seconds")
            meta["num_beams"] = doc["decoding"].get("num_beams")
        pred_rel = doc.get("predictions")
        if isinstance(pred_rel, str):
            pfile = (ROOT / pred_rel).resolve() if not Path(pred_rel).is_absolute() else Path(pred_rel)
            if pfile.is_file():
                meta["predictions_path"] = str(pfile.relative_to(ROOT)).replace("\\", "/")
                meta["predictions_sha256"] = sha256_file(pfile)
                for line in pfile.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rid = str(row.get("id") or "")
                    hyp = row.get("raw_prediction")
                    if hyp is None:
                        hyp = row.get("hypothesis")
                    if hyp is None:
                        hyp = row.get("prediction", "")
                    preds_by_id[rid] = str(hyp)
        elif isinstance(doc.get("records"), list):
            for row in doc["records"]:
                rid = str(row.get("id") or "")
                hyp = row.get("raw_prediction") or row.get("hypothesis") or row.get("prediction") or ""
                preds_by_id[rid] = str(hyp)

    ordered_hyps: list[str] = []
    missing_ids: list[str] = []
    for mrow in manifest_rows:
        rid = mrow["id"]
        if rid not in preds_by_id:
            missing_ids.append(rid)
            ordered_hyps.append("")
        else:
            ordered_hyps.append(preds_by_id[rid])

    meta["missing_ids"] = missing_ids
    meta["complete_coverage"] = len(missing_ids) == 0
    return ordered_hyps, meta


def score_and_compare_candidates(
    *,
    manifest_path: Path,
    baseline_name: str,
    baseline_path: Path,
    candidates: dict[str, Path],
    direction: str = "vi_to_en",
    bootstrap_repeats: int = 2000,
    bootstrap_seed: int = 20261024,
    program_config_path: Path | None = None,
    rank_column: str = "raw_model_score",
) -> dict[str, Any]:
    """Score baseline and all candidates under the locked normalizer and select the winner."""
    if rank_column not in RANK_COLUMNS:
        raise ValueError(f"rank_column must be one of {RANK_COLUMNS}, got {rank_column!r}")
    if program_config_path is None:
        program_config_path = ROOT / "configs" / "text_similarity_program.yaml"
    prog_doc = read_stable_yaml_mapping(
        program_config_path,
        label="Text similarity program config",
        maximum_bytes=1_000_000,
    )

    manifest_rows = load_manifest_rows(manifest_path)
    ids = [r["id"] for r in manifest_rows]
    sources = [r["source_text"] for r in manifest_rows]
    references = [r["target_text"] for r in manifest_rows]

    normalizer = TextSimilarityNormalizer()

    base_hyps, base_meta = load_candidate_predictions(baseline_path, manifest_rows)
    base_eval = evaluate_predictions_dual_mode(
        ids=ids,
        sources=sources,
        references=references,
        raw_hypotheses=base_hyps,
        direction=direction,
        normalizer=normalizer,
    )
    base_norm_hyps = base_eval.pop("normalized_hypotheses")

    scored_entries: dict[str, Any] = {
        baseline_name: {
            "role": "baseline",
            "metadata": base_meta,
            "raw_model_score": base_eval["raw_model_score"],
            "normalized_output_score": base_eval["normalized_output_score"],
            "canonical_both_normalized_score": base_eval["canonical_both_normalized_score"],
            "paired_bootstrap_vs_baseline": None,
            "promotion_eligible": False,
        }
    }

    norm_refs = [
        normalizer.normalize_surface(r, source_text=s, direction=direction)
        for r, s in zip(references, sources)
    ]

    for cand_name, cand_path in candidates.items():
        cand_hyps, cand_meta = load_candidate_predictions(cand_path, manifest_rows)
        cand_eval = evaluate_predictions_dual_mode(
            ids=ids,
            sources=sources,
            references=references,
            raw_hypotheses=cand_hyps,
            direction=direction,
            normalizer=normalizer,
        )
        cand_norm_hyps = cand_eval.pop("normalized_hypotheses")

        boot_raw = paired_bootstrap_text_similarity(
            references=references,
            baseline_hypotheses=base_hyps,
            candidate_hypotheses=cand_hyps,
            repeats=bootstrap_repeats,
            seed=bootstrap_seed,
        )
        boot_norm = paired_bootstrap_text_similarity(
            references=references,
            baseline_hypotheses=base_norm_hyps,
            candidate_hypotheses=cand_norm_hyps,
            repeats=bootstrap_repeats,
            seed=bootstrap_seed,
        )
        boot_canon = paired_bootstrap_text_similarity(
            references=norm_refs,
            baseline_hypotheses=base_norm_hyps,
            candidate_hypotheses=cand_norm_hyps,
            repeats=bootstrap_repeats,
            seed=bootstrap_seed,
        )

        empty_cnt = cand_eval["normalized_output_score"]["diagnostics"]["empty_or_dropped_count"]
        complete = bool(cand_meta["complete_coverage"]) and empty_cnt == 0
        gate = (boot_raw if rank_column == "raw_model_score" else boot_norm)["promotion_gate_check"]
        eligible = (
            complete
            and gate["delta_at_least_1_0"]
            and gate["ci95_lower_bound_non_negative"]
        )

        scored_entries[cand_name] = {
            "role": "candidate",
            "metadata": cand_meta,
            "raw_model_score": cand_eval["raw_model_score"],
            "normalized_output_score": cand_eval["normalized_output_score"],
            "canonical_both_normalized_score": cand_eval["canonical_both_normalized_score"],
            "paired_bootstrap_vs_baseline": {
                "raw_model_score": boot_raw,
                "normalized_output_score": boot_norm,
                "canonical_both_normalized_score": boot_canon,
            },
            "promotion_eligible": eligible,
        }

    # Rank all models strictly by <rank_column>.official_text_similarity (chrF2)
    leaderboard: list[dict[str, Any]] = []
    for name, data in scored_entries.items():
        raw_s = data["raw_model_score"]
        norm_s = data["normalized_output_score"]
        canon_s = data["canonical_both_normalized_score"]
        boot_n = (
            data["paired_bootstrap_vs_baseline"][rank_column]["official_text_similarity_chrf2"]
            if data["paired_bootstrap_vs_baseline"]
            else None
        )
        leaderboard.append(
            {
                "candidate": name,
                "role": data["role"],
                "complete_coverage": data["metadata"]["complete_coverage"],
                "empty_or_dropped_count": norm_s["diagnostics"]["empty_or_dropped_count"],
                "raw_model_score": {
                    "official_text_similarity_chrf2": raw_s["official_text_similarity"],
                    "bleu_intl": raw_s["bleu_intl"],
                    "chrf_word_order_0": raw_s["diagnostics"]["chrf_word_order_0"],
                },
                "normalized_output_score": {
                    "official_text_similarity_chrf2": norm_s["official_text_similarity"],
                    "bleu_intl": norm_s["bleu_intl"],
                    "chrf_word_order_0": norm_s["diagnostics"]["chrf_word_order_0"],
                    "levenshtein_similarity": norm_s["diagnostics"]["levenshtein_similarity"],
                    "cer": norm_s["diagnostics"]["cer"],
                    "exact_match_rate": norm_s["diagnostics"]["exact_match_rate"],
                },
                "canonical_both_normalized_score": {
                    "official_text_similarity_chrf2": canon_s["official_text_similarity"],
                    "bleu_intl": canon_s["bleu_intl"],
                },
                "delta_vs_baseline_chrf2": boot_n["delta"] if boot_n else 0.0,
                "ci95_vs_baseline_chrf2": boot_n["ci95"] if boot_n else [0.0, 0.0],
                "prob_improve_vs_baseline": boot_n["prob_candidate_improves"] if boot_n else None,
                "promotion_eligible": data["promotion_eligible"],
                "samples_per_second": data["metadata"].get("samples_per_second"),
            }
        )

    leaderboard.sort(
        key=lambda x: (
            1 if x["complete_coverage"] and x["empty_or_dropped_count"] == 0 else 0,
            x[rank_column]["official_text_similarity_chrf2"],
            x[rank_column]["bleu_intl"],
        ),
        reverse=True,
    )
    for rank_idx, row in enumerate(leaderboard, start=1):
        row["rank"] = rank_idx

    winner = leaderboard[0] if leaderboard else None

    return {
        "schema_version": 1,
        "scorer_version": SCORER_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "program_config": {
            "path": str(program_config_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": prog_doc.sha256,
        },
        "manifest": {
            "path": str(manifest_path.relative_to(ROOT)).replace("\\", "/")
            if manifest_path.is_relative_to(ROOT)
            else str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "num_samples": len(manifest_rows),
        },
        "winner_selection_policy": {
            "primary_metric": f"{rank_column}.official_text_similarity_chrf2",
            "secondary_metric": f"{rank_column}.bleu_intl",
            "category_slicing_used": False,
            "composite_metric_sum_used": False,
            "min_delta_vs_baseline": 1.0,
            "min_ci95_lower_bound": 0.0,
        },
        "selected_winner": winner,
        "leaderboard": leaderboard,
        "detailed_results": scored_entries,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "phase3_sample" / "vi_to_en_samples_100.jsonl",
        help="Evaluation manifest JSONL.",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        required=True,
        help="Baseline specification as name=path_to_report_or_jsonl.",
    )
    parser.add_argument(
        "--candidate",
        type=str,
        action="append",
        default=[],
        help="Candidate specification as name=path_to_report_or_jsonl (repeatable).",
    )
    parser.add_argument(
        "--direction",
        type=str,
        default="vi_to_en",
        choices=["vi_to_en", "en_to_vi"],
    )
    parser.add_argument(
        "--rank-column",
        choices=RANK_COLUMNS,
        default="raw_model_score",
        help="Score column used for ranking, deltas and the promotion gate.",
    )
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _split_name_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        p = Path(spec)
        return p.stem, (ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    name, raw_path = spec.split("=", 1)
    p = Path(raw_path.strip())
    resolved = (ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    return name.strip(), resolved


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = (
        (ROOT / args.manifest).resolve()
        if not args.manifest.is_absolute()
        else args.manifest.resolve()
    )
    base_name, base_path = _split_name_path(args.baseline)
    cand_map: dict[str, Path] = {}
    for cspec in args.candidate:
        cname, cpath = _split_name_path(cspec)
        cand_map[cname] = cpath

    report = score_and_compare_candidates(
        manifest_path=manifest_path,
        baseline_name=base_name,
        baseline_path=base_path,
        candidates=cand_map,
        direction=args.direction,
        bootstrap_repeats=args.bootstrap_repeats,
        bootstrap_seed=args.seed,
        rank_column=args.rank_column,
    )
    out_path = (
        (ROOT / args.output).resolve()
        if not args.output.is_absolute()
        else args.output.resolve()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_durable_json(
        out_path,
        report,
        maximum_bytes=50_000_000,
        label="Official text similarity comparison report",
    )
    print(f"Wrote official text similarity report to {out_path}")
    for row in report["leaderboard"]:
        print(
            f"  #{row['rank']} {row['candidate']:36s} | "
            f"raw chrF2={row['raw_model_score']['official_text_similarity_chrf2']:6.2f} "
            f"(BLEU={row['raw_model_score']['bleu_intl']:5.2f}) | "
            f"norm chrF2={row['normalized_output_score']['official_text_similarity_chrf2']:6.2f} "
            f"(BLEU={row['normalized_output_score']['bleu_intl']:5.2f}, "
            f"chrF0={row['normalized_output_score']['chrf_word_order_0']:5.2f}) | "
            f"delta={row['delta_vs_baseline_chrf2']:+6.2f} "
            f"CI95={row['ci95_vs_baseline_chrf2']} "
            f"eligible={row['promotion_eligible']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
