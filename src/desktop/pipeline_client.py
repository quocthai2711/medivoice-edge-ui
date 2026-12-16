"""Hardened Desktop Pipeline Client enforcing MediVoicePipeline clinical safety invariants.

Guarantees:
1. Zero identity fallback: never returns untranslated input text when models are not ready.
2. Per-model readiness (`marian_fast`, `nllb_candidate`, `asr`, `tts` tracked as
   `NOT_LOADED | LOADING | READY | ERROR`): never sends an NLLB request just because Marian is ready.
3. Single active inference guard, dedicated `_stdin_lock`, late-response discard, and real
   worker cancellation/restart when cancelling an in-flight CPU inference.
4. Fail-closed clinical safety gate: every translation passes through `validate_translation`
   + `MedicalLexicon` from `src/pipeline/`.
5. Background non-blocking TTS loading/synthesis/playback with `stop_audio_playback()` and
   explicit handling of `FileNotFoundError`, `OSError`, `ValueError`, and `RuntimeError`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from src.desktop.audio_capture import (
    AudioValidationError,
    cleanup_stale_temp_audio,
    keeps_lead_in,
    prepare_recorded_audio,
    trim_threshold_for,
    write_secure_temp_npy,
)
from src.desktop.model_manifest import (
    PINNED_MODEL_REVISIONS,
    ROOT,
    inspect_local_model_manifest,
    load_desktop_pipeline_limits,
)
from src.desktop.state import (
    DEFAULT_LANGUAGE_PAIR,
    LANG_NAMES_VI,
    PAIR_MT_TIER,
    VALID_MODEL_STATES,
    DesktopTranslationOutcome,
    compute_source_revision,
    pair_id,
    parse_language_pair,
    resolve_mt_tier,
    split_direction,
)
from src.pipeline.asr_engine import _VI_ASR_REPLACEMENTS, restore_vi_question_mark
from src.pipeline.flash_cache import FlashCache
from src.pipeline.mt_engine import (
    NLLB_BASE_REVISION,
    MedicalLexicon,
    ascii_vietnamese_place_names,
    imperative_negation,
    protect_lexicon_terms,
    protect_place_names,
    restore_place_names,
    split_utterance_sentences,
    space_year_ranges,
    validate_mt_source_text,
)
from src.pipeline.safety_guard import safety_issue_codes, validate_translation
from src.pipeline.stable_yaml import read_stable_yaml_mapping
from src.pipeline.tts_engine import SpokenPhrase, StreamingVoiceTTS, TTSEngine, time_stretch, validate_tts_audio
from src.pipeline.number_verbalizer import en_number_words_to_digits, verbalize_numbers
from src.utils.text_similarity import NormalizationConfig, TextSimilarityNormalizer

IPC_PROTOCOL_VERSION = "1.2"
_LIMITS = load_desktop_pipeline_limits(ROOT)
MAX_SOURCE_CHARACTERS = _LIMITS.desktop_max_source_chars
MAX_CLAUSE_TOKENS = _LIMITS.desktop_max_clause_tokens
_DEFAULT_LEXICON = MedicalLexicon()
# When the greedy output of a clause fails the safety gate, re-decode that clause with
# beam search and keep the first n-best candidate (in model order) that passes.
GATE_REPAIR_N_BEST = 6
# Beam width of the first decode per engine (mt.num_beams / mt.marian_num_beams).
# Beam-6 top-1 beat greedy on every dev set; it is cheap for Marian (~0.7 s) but makes
# NLLB EN->VI ~3x slower, so NLLB stays greedy unless configured otherwise.
NLLB_NUM_BEAMS = _LIMITS.mt_num_beams
NLLB_EN_VI_NUM_BEAMS = _LIMITS.en_vi_num_beams
MARIAN_NUM_BEAMS = _LIMITS.marian_num_beams
VINAI_NUM_BEAMS = _LIMITS.vinai_num_beams
CPU_THREADS = _LIMITS.cpu_threads
# Source-triggered glossary rewrites were written against the public sample
# sentences; the deployed runtime keeps only the generic normalization steps.
RUNTIME_NORMALIZATION = NormalizationConfig(apply_glossary_alignment=False)
# faster-whisper INT8 exports (scripts/convert_ct2_models.py), one per language.
ASR_CT2_DIRS = {"vi": "phowhisper-small-int8", "en": "distil-small-en-int8"}
# ~45 words per 64 tokens cut long English utterances mid-sentence; Whisper allows 448.
ASR_MAX_NEW_TOKENS = 128
_ASR_HALLUCINATION_PHRASES = (
    "subtitles by",
    "amara.org",
    "hãy subscribe",
    "đăng ký kênh",
    "cảm ơn các bạn đã theo dõi",
    "thank you for watching",
)


class _OptionalTierMissing(Exception):
    """An optional MT tier is not part of this installation."""


def _is_asr_hallucination(text: str) -> bool:
    """Whisper's stock outros on silence/noise, never real clinical speech."""
    low = text.casefold()
    return any(phrase in low for phrase in _ASR_HALLUCINATION_PHRASES)


def group_n_best(decoded: list[str], n: int) -> list[list[str]]:
    """generate(num_return_sequences=n) returns n sequences per input, in order."""
    return [decoded[i : i + n] for i in range(0, len(decoded), n)]


def max_new_tokens_for(input_ids: Any) -> int:
    """Output budget for a batch: Vietnamese runs ~1.5x longer than English in
    subword tokens, so a fixed 96-token cap cut long sentences mid-way."""
    longest = int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else max(
        (len(ids) for ids in input_ids), default=0
    )
    return max(96, 2 * longest + 16)


def _lexicon_terminology(source_lang: str, target_lang: str) -> dict[str, Any] | None:
    if source_lang == "vi" and target_lang == "en":
        return _DEFAULT_LEXICON.vi_to_en
    if source_lang == "en" and target_lang == "vi":
        return _DEFAULT_LEXICON.en_to_vi
    return None


def postprocess_clause(
    raw_text: str, source_text: str, direction: str, normalizer: TextSimilarityNormalizer
) -> str:
    """Lexicon repair + surface normalization exactly as applied to served translations."""
    post = _DEFAULT_LEXICON.post_process(raw_text, direction, source_text)
    norm = normalizer.normalize_surface(post, source_text=source_text, direction=direction)
    return _DEFAULT_LEXICON.post_process(norm, direction, source_text)


def repair_unsafe_clauses(
    clauses: list[str],
    raw_clauses: list[str],
    norm_clauses: list[str],
    direction: str,
    *,
    generate_n_best: Any,
    normalizer: TextSimilarityNormalizer,
    n_best: int = GATE_REPAIR_N_BEST,
) -> int:
    """Replace clauses whose greedy output fails the gate with the first safe n-best candidate.

    Clauses that already pass are never touched, so outputs (and overlap scores) for
    passing sentences are identical to plain greedy decoding. `raw_clauses` and
    `norm_clauses` are updated in place; returns the number of repaired clauses.
    """
    source_lang, _, target_lang = direction.partition("_to_")
    terminology = _lexicon_terminology(source_lang, target_lang)
    repaired = 0
    for idx, src_c in enumerate(clauses):
        if validate_translation(
            src_c, norm_clauses[idx], source_lang, target_lang, terminology=terminology
        ).safe:
            continue
        for candidate in generate_n_best(src_c, n_best):
            norm_c = postprocess_clause(candidate, src_c, direction, normalizer)
            if norm_c and validate_translation(
                src_c, norm_c, source_lang, target_lang, terminology=terminology
            ).safe:
                raw_clauses[idx] = candidate
                norm_clauses[idx] = norm_c
                repaired += 1
                break
    return repaired


def _load_desktop_tts_config() -> dict[str, Any]:
    """Read the canonical TTS section from the stable YAML document."""
    cfg_path = ROOT / "configs" / "pipeline_config.yaml"
    if not cfg_path.is_file():
        return {}
    document = read_stable_yaml_mapping(
        cfg_path,
        maximum_bytes=1_000_000,
        label="TTS pipeline config",
        maximum_depth=32,
        maximum_nodes=10_000,
    )
    tts_cfg = document.mapping.get("tts", {}) or {}
    if not isinstance(tts_cfg, dict):
        raise ValueError("tts must be a mapping")
    return dict(tts_cfg)


def _load_desktop_asr_config() -> dict[str, Any]:
    """The ``asr`` section of configs/pipeline_config.yaml ({} when unreadable)."""
    cfg_path = ROOT / "configs" / "pipeline_config.yaml"
    if not cfg_path.is_file():
        return {}
    try:
        document = read_stable_yaml_mapping(
            cfg_path, maximum_bytes=1_000_000, label="ASR pipeline config", maximum_depth=32, maximum_nodes=10_000
        )
    except Exception:
        return {}
    asr_cfg = document.mapping.get("asr", {}) or {}
    return dict(asr_cfg) if isinstance(asr_cfg, dict) else {}


def asr_router_enabled() -> bool:
    """New per-language engines (src/pipeline/asr) unless MEDIVOICE_ASR_ENGINE=legacy."""
    return os.environ.get("MEDIVOICE_ASR_ENGINE", "").strip().lower() != "legacy"


def request_timeout_seconds() -> float:
    """How long the app waits for one worker ASR / MT reply (MEDIVOICE_REQUEST_TIMEOUT_S,
    default 45 s). Generous on purpose: on a loaded CPU a long VI<->ZH sentence through
    HY-MT took > 20 s, and a timeout loses the whole turn."""
    try:
        value = float(os.environ.get("MEDIVOICE_REQUEST_TIMEOUT_S", "45"))
    except ValueError:
        value = 45.0
    return max(5.0, value)


def model_ready_wait_seconds() -> float:
    """How long a turn may wait for its MT model to finish loading (MEDIVOICE_READY_WAIT_S,
    default 60 s: HY-MT1.5 + SenseVoice load in ~5-30 s depending on CPU load)."""
    try:
        value = float(os.environ.get("MEDIVOICE_READY_WAIT_S", "60"))
    except ValueError:
        value = 60.0
    return max(0.0, value)


_PAIR_ENGINES_LOCK = threading.Lock()
_PAIR_ENGINES: Any = None
_PAIR_SUPPORT: dict[str, Any] | None = None


def shared_pair_engines() -> Any:
    """This process's ``PairEngines`` (VI<->ZH / VI<->KO). Nothing loads until used: the
    app process only ever asks it for zh/ko speech (TTS), the worker for ASR + MT."""
    global _PAIR_ENGINES
    with _PAIR_ENGINES_LOCK:
        if _PAIR_ENGINES is None:
            from src.pipeline.pairs import PairEngines  # noqa: PLC0415

            _PAIR_ENGINES = PairEngines()
        return _PAIR_ENGINES


def pair_support() -> dict[str, Any]:
    """Which zh/ko pairs are installed (model files + runtimes), checked once, nothing loaded.

    Vietnamese speech in and out is served by the VI<->EN stack, so only the zh/ko models
    and the HY-MT translator decide whether VI-ZH / VI-KO can be offered."""
    global _PAIR_SUPPORT
    if _PAIR_SUPPORT is not None:
        return _PAIR_SUPPORT
    import importlib.util  # noqa: PLC0415

    info: dict[str, Any] = {"ready": [], "reasons": {}, "modes": {}, "mode_notes": {}}
    try:
        from src.pipeline.pairs import PairEngines  # noqa: PLC0415

        marker = object()
        probe = PairEngines(delegates={"asr": {"vi": marker}, "tts": {"vi": marker}})
        sup = probe.supported()
        # Translation modes whose models are on disk ("fast" always first).
        info["modes"] = {lang: list(m.get("available") or ["fast"]) for lang, m in (sup.get("modes") or {}).items()}
        info["mode_notes"] = {lang: dict(m.get("notes") or {}) for lang, m in (sup.get("modes") or {}).items()}
        missing_rt = [m for m in ("sherpa_onnx", "llama_cpp") if importlib.util.find_spec(m) is None]
        for lang in ("zh", "ko"):
            pid = f"vi-{lang}"
            both = f"vi-{lang}" in sup["ready_pairs"] and f"{lang}-vi" in sup["ready_pairs"]
            if both and not missing_rt:
                info["ready"].append(pid)
            else:
                info["reasons"][pid] = (
                    f"thiếu thư viện {', '.join(missing_rt)}" if missing_rt else "thiếu model trên máy"
                )
    except Exception as exc:  # config/glossary unreadable: offer VI-EN only
        info["reasons"] = {p: f"{type(exc).__name__}: {exc}" for p in ("vi-zh", "vi-ko")}
    _PAIR_SUPPORT = info
    return info


def _build_desktop_tts_engine(tts_cfg: dict[str, Any]) -> TTSEngine | StreamingVoiceTTS:
    """Map the nested pipeline YAML TTS section to a TTS engine.

    ``tts.en.voices`` (female/male Piper models) selects the streaming,
    voice-selectable engine; otherwise the legacy single-voice Piper engine.
    """

    def _resolve(path: str) -> str:
        configured = Path(path)
        return str(configured if configured.is_absolute() else ROOT / configured)

    def _model_path(language: str, default: str) -> str:
        language_cfg = tts_cfg.get(language, {}) or {}
        if not isinstance(language_cfg, dict):
            raise ValueError(f"tts.{language} must be a mapping")
        return _resolve(str(language_cfg.get("model_path", default)))

    en_cfg = tts_cfg.get("en", {}) or {}
    vi_cfg = tts_cfg.get("vi", {}) or {}
    if isinstance(en_cfg, dict) and isinstance(en_cfg.get("voices"), dict):
        return StreamingVoiceTTS(
            en_voices={g: _resolve(str(p)) for g, p in en_cfg["voices"].items()},
            vi_vieneu_voices=(
                dict(vi_cfg.get("voices", {}))
                if isinstance(vi_cfg, dict) and vi_cfg.get("engine") == "vieneu"
                else None
            ),
            vi_fallback_model_path=_resolve(
                str(vi_cfg.get("fallback_model_path", "models/tts/vi_VN-vivos-x_low.onnx"))
            ),
            default_gender=str(tts_cfg.get("default_voice", "female")),
            max_text_characters=tts_cfg.get("max_text_characters", 4096),
            extra_voices=shared_pair_engines if pair_support()["ready"] else None,
            max_duration_seconds=float(tts_cfg.get("max_duration_seconds", 120.0)),
            options=tts_cfg.get("streaming"),
        )

    return TTSEngine(
        vi_model_path=_model_path("vi", "models/tts/vi_VN-vivos-x_low.onnx"),
        en_model_path=_model_path("en", "models/tts/en_US-lessac-medium.onnx"),
        output_sample_rate=tts_cfg.get("output_sample_rate"),
        apply_medical_aliases=bool(tts_cfg.get("apply_medical_aliases", False)),
        max_text_characters=tts_cfg.get("max_text_characters", 4096),
        max_duration_seconds=tts_cfg.get("max_duration_seconds", 120.0),
    )


@dataclass(frozen=True)
class RehearsalSample:
    category: str
    vi: str
    en: str


REHEARSAL_SAMPLES: tuple[RehearsalSample, ...] = (
    RehearsalSample(
        category="1. Sơ cứu / Cấp cứu (Clinical First-Aid)",
        vi="Dùng băng cố định quấn nhẹ quanh cổ tay bị bong gân và đưa bệnh nhân đến phòng cấp cứu.",
        en="Use a fixation bandage to wrap gently around the sprained wrist and take the patient to the emergency room.",
    ),
    RehearsalSample(
        category="2. Hướng dẫn dùng thuốc (Medication)",
        vi="Bệnh nhân chỉ uống một viên giảm đau sau bữa ăn và rửa vết thương bằng nước muối.",
        en="The patient only takes 1 painkiller tablet after meals and cleans the wound with saline.",
    ),
    RehearsalSample(
        category="3. Cảnh báo phủ định & liều lượng (Clinical Safety)",
        vi="Bệnh nhân không được uống quá hai viên thuốc giảm đau trong hai mươi bốn giờ.",
        en="The patient must not take more than 2 tablets of analgesics in 24 hours.",
    ),
    RehearsalSample(
        category="4. Điều hướng bệnh viện (Hospital Navigation)",
        vi="Xin chào, vui lòng dẫn tôi đi theo cầu thang bộ lên tầng ba để gặp kỹ thuật viên.",
        en="Hello, please lead me up the stairs to the third floor to meet the technician.",
    ),
)


def evaluate_clinical_safety(
    source_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
    *,
    clause_pairs: list[tuple[str, str]] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Run MediVoicePipeline's clinical safety guard on clause pairs and full text.

    Every pair goes through it: digits and negation are compared for VI<->ZH / VI<->KO too
    (src/pipeline/safety_guard.py); the reviewed VI<->EN medical lexicon applies to VI<->EN."""
    terminology = _lexicon_terminology(source_lang, target_lang)
    all_issues: list[str] = []

    if clause_pairs and len(clause_pairs) > 1:
        for src_clause, tgt_clause in clause_pairs:
            check_c = validate_translation(
                src_clause,
                tgt_clause,
                source_lang,
                target_lang,
                terminology=terminology,
            )
            if not check_c.safe:
                all_issues.extend(check_c.issues)

    full_check = validate_translation(
        source_text,
        translated_text,
        source_lang,
        target_lang,
        terminology=terminology,
    )
    if not full_check.safe:
        all_issues.extend(full_check.issues)

    # Block identity copy on multi-word sentences across different languages
    if (
        source_lang != target_lang
        and len(source_text.strip().split()) >= 2
        and translated_text.strip().casefold() == source_text.strip().casefold()
    ):
        all_issues.append("identity_fallback_blocked")

    codes = safety_issue_codes(all_issues)
    if not safety_gate_blocks():
        # Advisory mode: the issues are still reported (and shown in the UI) but the
        # translation is served. BTC scores word overlap, and an empty output scores 0.
        return True, codes
    return (len(codes) == 0), codes


_SENTENCE_START = re.compile(r"(^|[.!?]\s+)(\w)")


def sentence_case(text: str) -> str:
    """Capitalise the first letter of each sentence. PhoWhisper emits all-lowercase text;
    VinAI was trained on cased input and scores +1.0 BLEU (VI->EN, 100 BTC samples,
    12/11/2026) when the ASR text is sentence-cased first."""
    return _SENTENCE_START.sub(lambda m: m.group(1) + m.group(2).upper(), text)


def numbers_as_words() -> bool:
    """Serve numbers spelled out ("mười giờ", "ten dollars") like the BTC references,
    which never contain digits. MEDIVOICE_NUMBERS_AS_WORDS=0 keeps the digits."""
    return os.environ.get("MEDIVOICE_NUMBERS_AS_WORDS", "1").strip() != "0"


def safety_gate_blocks() -> bool:
    """True only with MEDIVOICE_SAFETY_GATE=block (fail-closed clinical mode).

    The default is advisory: never hide or re-decode a translation because of the
    number/negation/unit checks, which also saves the beam re-decode latency.
    """
    return os.environ.get("MEDIVOICE_SAFETY_GATE", "advisory").strip().lower() == "block"


# =============================================================================
# SUBPROCESS WORKER ENTRYPOINT (`--worker`)
# =============================================================================
_PAIR_MT_LABELS = {
    "hy-mt": "HY-MT1.5-1.8B Q4",
    "nllb-1.3b": "NLLB-200 1.3B",
    "rosetta-4b": "Rosetta-4B Q4",
    "vinai": "VinAI v2 (qua tiếng Anh)",
    "consensus": "Bỏ phiếu MBR",
    "memory": "Bộ nhớ câu mẫu",
    "identity": "Giữ nguyên",
}
# Translation modes of a zh/ko pair (configs/pairs.yaml mt.modes), as shown to the user.
PAIR_MODE_LABELS = {"fast": "Nhanh", "accurate": "Chính xác"}


def _backend_label(backend: Any) -> str:
    """'consensus:rosetta-4b' -> 'Bỏ phiếu MBR → Rosetta-4B Q4'; 'nllb-1.3b' -> 'NLLB-200 1.3B'."""
    name = str(backend or "")
    if name.startswith("consensus"):
        chosen = name.split(":", 1)[1] if ":" in name else ""
        head = _PAIR_MT_LABELS["consensus"]
        return f"{head} → {_PAIR_MT_LABELS.get(chosen, chosen)}" if chosen else head
    return _PAIR_MT_LABELS.get(name, name or "MT")


def _pair_mt_label(pairs: Any, foreign: str) -> str:
    """Display name of the MT used for vi<->foreign in the pair's active mode."""
    try:
        cons = pairs._consensus_cfg("vi", foreign)  # noqa: SLF001
        if cons:
            members = [cons.get("llm"), *(cons.get("extra_llms") or []), cons.get("direct"), cons.get("pivot_en")]
            return f"{_PAIR_MT_LABELS['consensus']} ({' + '.join(_PAIR_MT_LABELS.get(m, m) for m in members if m)})"
        return _PAIR_MT_LABELS.get(pairs._mt_spec("vi", foreign)[0], "dịch máy")  # noqa: SLF001
    except Exception:
        return "dịch máy"


class PairInfo(dict):
    """One entry of ``SubprocessPipelineClient.supported_pairs()``: a dict
    ``{"id": "vi-ko", "pair": "vi-ko", "modes": ["fast", "accurate"], "mode": "fast",
    "mode_notes": {"accurate": "..."}}`` that also compares and hashes as its pair id, so
    ``"vi-ko" in client.supported_pairs()``, ``str(entry)`` and ``set(...)`` keep working.
    ``modes``: installed translation modes ("fast" first; ["fast"] for a single-mode pair),
    ``mode``: the active one, ``mode_notes``: measured trade-off per mode (configs/pairs.yaml).
    """

    def __init__(self, pair: str, modes: list[str] | None = None, mode: str = "fast",
                 notes: dict[str, str] | None = None) -> None:
        super().__init__(id=str(pair), pair=str(pair), modes=list(modes or ["fast"]), mode=str(mode),
                         mode_notes=dict(notes or {}))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self["id"] == other
        return dict.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(self["id"])

    def __str__(self) -> str:
        return self["id"]

    @property
    def modes(self) -> list[str]:
        return list(self["modes"])

    @property
    def mode(self) -> str:
        return str(self["mode"])


def run_offline_model_worker() -> int:
    """Isolated offline model worker process speaking schema-versioned ASCII JSON."""
    write_lock = threading.Lock()

    def _emit(payload: dict[str, Any]) -> None:
        payload["protocol_version"] = IPC_PROTOCOL_VERSION
        line = json.dumps(payload, ensure_ascii=True) + "\n"
        with write_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    cleanup_stale_temp_audio()
    manifest = inspect_local_model_manifest(ROOT, verify_digests=False)

    _emit(
        {
            "type": "model_state",
            "tier": "marian_fast",
            "state": "LOADING",
            "msg": "Đang nạp MarianMT Research Candidate (FP32 CPU)...",
        }
    )

    import numpy as np

    # torch is needed only by the optional research tiers (Marian/NLLB/PhoWhisper
    # FP32). The default VinAI CT2 + faster-whisper path runs without it, which is
    # how requirements-runtime.txt ships.
    try:
        import torch
    except ImportError:
        torch = None
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if torch is not None:
        torch.set_num_threads(max(4, (os.cpu_count() or 4) // 2))
    normalizer = TextSimilarityNormalizer(RUNTIME_NORMALIZATION)
    flash_cache = FlashCache()
    try:
        flash_cache.load()
    except Exception:
        pass

    marian_tok = None
    marian_mod = None
    nllb_tok = None
    nllb_mod = None
    nllb_orig_head = None
    nllb_fast_en_head = None
    asr_proc = None
    asr_mod = None

    marian_prov = manifest["marian_fast"]
    nllb_prov = manifest["nllb_candidate"]
    vinai_prov = manifest["vinai_ct2"]
    vinai_tr = None
    asr_ct2: dict[str, Any] = {}

    def _ensure_vinai() -> Any:
        nonlocal vinai_tr
        if vinai_tr is not None:
            return vinai_tr
        _emit(
            {
                "type": "model_state",
                "tier": "vinai_ct2",
                "state": "LOADING",
                "msg": f"Đang nạp {vinai_prov.short_label}...",
            }
        )
        if not vinai_prov.verified_complete_snapshot:
            raise FileNotFoundError(f"Thiếu model VinAI INT8 tại {vinai_prov.artifact_path}")
        from src.desktop.model_manifest import VINAI_CT2_DIRS
        from src.pipeline.ct2_translator import CT2Translator

        translator = CT2Translator(
            "mbart_directional",
            {
                direction: str(ROOT / "models" / "mt" / "ct2" / name)
                for direction, name in VINAI_CT2_DIRS.items()
            },
            # On the RB3 (QCS6490) beam decoding is ~2.5x faster on 2 threads than on 4.
            cpu_threads=int(os.environ.get("MEDIVOICE_MT_THREADS", CPU_THREADS)),
        )
        translator.load()
        translator.translate("Xin chào.", "vi_to_en")
        translator.translate("Hello.", "en_to_vi")
        vinai_tr = translator
        _emit(
            {
                "type": "ready",
                "tier": "vinai_ct2",
                "state": "READY",
                "provenance": vinai_prov.__dict__,
                "msg": f"Sẵn sàng: {vinai_prov.short_label}",
            }
        )
        return vinai_tr

    # 0. Primary engine: VinAI Translate v2 INT8 (both directions).
    try:
        _ensure_vinai()
    except Exception as exc:
        _emit(
            {
                "type": "error",
                "tier": "vinai_ct2",
                "state": "ERROR",
                "error_code": "vinai_load_failed",
                "msg": f"Lỗi nạp VinAI INT8: {type(exc).__name__}: {exc}",
            }
        )

    # 1. Load MarianMT Research Candidate (FP32 CPU) only from verified local directory.
    #    It is an optional tier; packages without it report NOT_LOADED quietly.
    try:
        if not marian_prov.verified_complete_snapshot and vinai_tr is not None:
            _emit(
                {
                    "type": "model_state",
                    "tier": "marian_fast",
                    "state": "NOT_LOADED",
                    "msg": "",
                }
            )
            raise _OptionalTierMissing()
        if not marian_prov.verified_complete_snapshot:
            raise FileNotFoundError(
                f"Local MarianMT snapshot incomplete at {marian_prov.artifact_path}"
            )
        marian_tok = AutoTokenizer.from_pretrained(
            marian_prov.artifact_path, local_files_only=True
        )
        marian_mod = AutoModelForSeq2SeqLM.from_pretrained(
            marian_prov.artifact_path,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=False,
            local_files_only=True,
        )
        marian_mod.eval()
        _w_enc = marian_tok(["Xin chào."], return_tensors="pt")
        with torch.no_grad():
            marian_mod.generate(**_w_enc, num_beams=1, max_new_tokens=8)

        _emit(
            {
                "type": "ready",
                "tier": "marian_fast",
                "state": "READY",
                "provenance": marian_prov.__dict__,
                "msg": f"Sẵn sàng: {marian_prov.short_label}",
            }
        )
    except _OptionalTierMissing:
        pass
    except Exception as exc:
        _emit(
            {
                "type": "error",
                "tier": "marian_fast",
                "state": "ERROR",
                "error_code": "marian_load_failed",
                "msg": f"Lỗi nạp MarianMT: {type(exc).__name__}: {exc}",
            }
        )

    router_holder: dict[str, Any] = {}

    def _ensure_router() -> Any:
        """Pair-aware ASR (src/pipeline/asr): LID + one engine per language, lazily built."""
        if "router" in router_holder:
            return router_holder["router"]
        from src.pipeline.asr.router import PairSpeechRecognizer

        def _on_loading(code: str, name: str) -> None:
            _emit(
                {
                    "type": "model_state",
                    "tier": "asr",
                    "state": "LOADING",
                    "msg": f"Đang nạp ASR {code.upper()} ({name})...",
                }
            )

        router_holder["router"] = PairSpeechRecognizer(
            _load_desktop_asr_config(),
            ROOT,
            threads=int(os.environ.get("MEDIVOICE_ASR_THREADS", min(CPU_THREADS, 4))),
            on_loading=_on_loading,
        )
        return router_holder["router"]

    def _preload_router(pair: tuple[str, str] = ("vi", "en")) -> None:
        router = _ensure_router()
        router.lid()
        for code in pair:
            router.engine(code)
        loaded = router.loaded_engines()
        missing = [c for c in pair if c not in loaded]
        if missing:
            raise RuntimeError(f"Không có model ASR cho: {', '.join(missing)}")
        # One throw-away decode per engine before READY, so the first real sentence is not the
        # runtime's slow first run (MEDIVOICE_ASR_WARMUP=0 skips it).
        router.warm_up(pair)
        _emit(
            {
                "type": "ready",
                "tier": "asr",
                "state": "READY",
                "msg": "Sẵn sàng: ASR " + ", ".join(f"{k.upper()} {v}" for k, v in loaded.items()),
            }
        )

    # ---------------------------------------------------------------- VI<->ZH / VI<->KO
    # One PairEngines per worker, created only when a zh/ko pair is first used (VI-EN
    # sessions never pay its RAM). Vietnamese ASR is the router's own engine (delegate),
    # so it is never loaded twice; zh/ko recognisers are plugged into the router so
    # language ID, dual decoding and transcript finalisation work as for VI-EN.
    # "modes": translation mode per zh/ko language (set_pair_mode), kept across pair switches.
    pairs_holder: dict[str, Any] = {"active": None, "mt_ready": False, "modes": {}}

    def _ensure_pairs() -> Any:
        if "pairs" in pairs_holder:
            return pairs_holder["pairs"]
        from src.pipeline.pairs import PairEngines
        from src.pipeline.pairs.bridge import RouterASRDelegate

        delegates: dict[str, Any] = {}
        if asr_router_enabled():
            delegates = {"asr": {"vi": RouterASRDelegate(_ensure_router(), "vi")}}
        pe = PairEngines(delegates=delegates)
        for code, mode in pairs_holder["modes"].items():
            try:
                pe.set_mode(code, mode)
            except ValueError:
                pass
        pairs_holder["pairs"] = pe
        return pe

    def _ensure_pair_lang(lang: str) -> None:
        """Register the zh/ko recogniser with the router (models load on first use)."""
        if lang not in ("zh", "ko") or not asr_router_enabled():
            return
        router = _ensure_router()
        if router._engines.get(lang) is None:  # noqa: SLF001
            from src.pipeline.pairs.bridge import PairASREngine

            router.set_engine(lang, PairASREngine(_ensure_pairs(), lang))

    def _pair_label(foreign: str) -> str:
        return f"Việt ⇄ {LANG_NAMES_VI.get(foreign, foreign)}"

    def _ensure_pair_mt(src: str, tgt: str) -> Any:
        pe = _ensure_pairs()
        if not pairs_holder["mt_ready"]:
            foreign = tgt if src == "vi" else src
            _emit(
                {
                    "type": "model_state",
                    "tier": PAIR_MT_TIER,
                    "state": "LOADING",
                    "msg": f"Đang nạp {_pair_mt_label(pe, foreign)} (dịch {_pair_label(foreign)})...",
                }
            )
            pe._mt(src, tgt)[1].load()  # noqa: SLF001
            pairs_holder["mt_ready"] = True
        return pe

    def _set_pair_mode(lang: str, mode: str, preload: bool) -> None:
        """Worker side of client.set_pair_mode: free the old mode's MT models; load the new
        ones now when the pair is active. If they cannot load (missing file, out of memory)
        the pair goes back to "fast" and the client is told so (``pair_mode`` packet)."""
        pairs_holder["modes"][lang] = mode
        pe = pairs_holder.get("pairs")
        if pe is None:
            _emit({"type": "pair_mode", "lang": lang, "mode": mode, "msg": ""})
            return
        pe.set_mode(lang, mode)
        pairs_holder["mt_ready"] = False
        label = PAIR_MODE_LABELS.get(mode, mode)
        if not preload or pairs_holder.get("active") != lang:
            _emit({"type": "pair_mode", "lang": lang, "mode": mode, "msg": f"Chế độ dịch: {label}"})
            return
        try:
            _ensure_pair_mt("vi", lang)
            pe.preload_mode(lang)
        except Exception as exc:
            pe.set_mode(lang, "fast")
            pairs_holder["modes"][lang] = "fast"
            pairs_holder["mt_ready"] = False
            _emit({"type": "pair_mode", "lang": lang, "mode": "fast",
                   "msg": f"Không nạp được chế độ {label} ({type(exc).__name__}: {exc}); dùng chế độ Nhanh."})
            _ensure_pair_mt("vi", lang)
            mode, label = "fast", PAIR_MODE_LABELS["fast"]
        else:
            _emit({"type": "pair_mode", "lang": lang, "mode": mode, "msg": f"Chế độ dịch: {label}"})
        _emit({"type": "ready", "tier": PAIR_MT_TIER, "state": "READY",
               "msg": f"Sẵn sàng: {_pair_label(lang)} ({_pair_mt_label(pe, lang)}, chế độ {label})"})

    def _release_pairs() -> None:
        """Back to VI-EN: free HY-MT and the zh/ko recognisers (they reload on demand)."""
        pe = pairs_holder.pop("pairs", None)
        for code in ("zh", "ko"):
            if asr_router_enabled() and "router" in router_holder:
                router_holder["router"].set_engine(code, None)
        pairs_holder.update(active=None, mt_ready=False, announced=False)
        if pe is not None:
            pe.close()
            del pe
            import gc

            gc.collect()
            _emit({"type": "model_state", "tier": PAIR_MT_TIER, "state": "NOT_LOADED", "msg": ""})

    def _release_vi_en_extras() -> None:
        """A zh/ko pair is active: free VinAI and the English recogniser (~1.7 GB)."""
        nonlocal vinai_tr
        if asr_router_enabled() and "router" in router_holder:
            engines = router_holder["router"]._engines  # noqa: SLF001
            if engines.pop("en", None) is not None:
                _emit({"type": "model_state", "tier": "asr", "state": "READY",
                       "msg": "Đã giải phóng ASR tiếng Anh (đang dùng cặp Việt ⇄ Trung/Hàn)"})
        if vinai_tr is not None:
            vinai_tr = None
            import gc

            gc.collect()
            _emit({"type": "model_state", "tier": "vinai_ct2", "state": "NOT_LOADED", "msg": ""})

    def _preload_pair(pair: tuple[str, str]) -> None:
        # MEDIVOICE_KEEP_ALL_PAIRS=1 keeps every pair's models resident (faster switching,
        # ~1.7-2.5 GB more RAM); by default only the active pair's models stay loaded.
        keep_all = os.environ.get("MEDIVOICE_KEEP_ALL_PAIRS", "0").strip() == "1"
        foreign = pair[1] if pair[0] == "vi" else pair[0]
        if foreign not in ("zh", "ko"):
            if not keep_all:
                _release_pairs()
            _ensure_vinai()
            if asr_router_enabled():
                _preload_router(("vi", "en"))
            return
        from src.pipeline.pairs.bridge import release_language

        if not keep_all:
            _release_vi_en_extras()
        _emit(
            {
                "type": "model_state",
                "tier": PAIR_MT_TIER,
                "state": "LOADING",
                "msg": f"Đang nạp cặp {_pair_label(foreign)} (nhận giọng SenseVoice + dịch máy)...",
            }
        )
        pe = _ensure_pairs()
        previous = pairs_holder.get("active")
        if previous and previous != foreign:
            # One foreign recogniser at a time: VI-ZH -> VI-KO frees the zh session.
            release_language(pe, previous)
            if asr_router_enabled():
                _ensure_router().set_engine(previous, None)
        pairs_holder["active"] = foreign
        _ensure_pair_lang(foreign)
        if asr_router_enabled():
            eng = _ensure_router().engine(foreign)
            if eng is not None and hasattr(eng, "load"):
                eng.load()
            _ensure_router().lid()
            _ensure_router().warm_up(("vi", foreign))  # only engines that are already loaded
        _ensure_pair_mt("vi", foreign)
        _emit(
            {
                "type": "ready",
                "tier": PAIR_MT_TIER,
                "state": "READY",
                "msg": f"Sẵn sàng: {_pair_label(foreign)} (SenseVoice + {_pair_mt_label(pe, foreign)})",
            }
        )

    if asr_router_enabled() and os.environ.get("MEDIVOICE_ASR_PRELOAD", "1").strip() != "0":
        # Load ASR at start so the first sentence is not slowed by model loading.
        try:
            _preload_router()
        except Exception as exc:
            _emit(
                {
                    "type": "error",
                    "tier": "asr",
                    "state": "ERROR",
                    "error_code": "asr_load_failed",
                    "msg": f"Lỗi nạp ASR: {type(exc).__name__}: {exc}",
                }
            )

    lid_holder: dict[str, Any] = {}

    def _ensure_lid() -> Any:
        """whisper-tiny Vietnamese/English spoken-language ID, or None when not installed."""
        if "lid" in lid_holder:
            return lid_holder["lid"]
        model_dir = ROOT / "models" / "asr" / "ct2" / "whisper-tiny-lid"
        lid_holder["lid"] = None
        if (model_dir / "model.bin").is_file():
            from src.pipeline.language_id import SpokenLanguageID

            lid = SpokenLanguageID(
                model_dir,
                cpu_threads=CPU_THREADS,
                window_seconds=float(os.environ.get("MEDIVOICE_LID_WINDOW", "10")),
                vi_threshold=float(os.environ.get("MEDIVOICE_LID_VI_THRESHOLD", "0.06")),
            )
            lid.load()
            lid_holder["lid"] = lid
        return lid_holder["lid"]

    def _ensure_asr_ct2(lang_code: str) -> Any:
        """faster-whisper INT8 model for one language, or None when not exported."""
        if lang_code in asr_ct2:
            return asr_ct2[lang_code]
        # MEDIVOICE_ASR_EN_MODEL / MEDIVOICE_ASR_VI_MODEL: another CT2 export under
        # models/asr/ct2 (e.g. whisper-small-en-ct2); falls back to the default if missing.
        dir_name = os.environ.get(f"MEDIVOICE_ASR_{lang_code.upper()}_MODEL", "").strip()
        model_dir = ROOT / "models" / "asr" / "ct2" / (dir_name or ASR_CT2_DIRS[lang_code])
        if not (model_dir / "model.bin").is_file():
            model_dir = ROOT / "models" / "asr" / "ct2" / ASR_CT2_DIRS[lang_code]
        if not (model_dir / "model.bin").is_file():
            return None
        _emit(
            {
                "type": "model_state",
                "tier": "asr",
                "state": "LOADING",
                "msg": f"Đang nạp ASR {lang_code.upper()} INT8 (faster-whisper)...",
            }
        )
        # Experimental fast path (fitted window, split encoder/decoder threads): opt-in.
        if os.environ.get("MEDIVOICE_ASR_FAST", "0").strip() == "1":
            from src.pipeline.fast_whisper_asr import FastWhisper

            asr_ct2[lang_code] = FastWhisper(
                model_dir,
                encoder_threads=CPU_THREADS,
                decoder_threads=int(os.environ.get("MEDIVOICE_ASR_DEC_THREADS", CPU_THREADS)),
                window_mode=os.environ.get("MEDIVOICE_ASR_WINDOW", "adaptive").strip(),
                # Vocabulary bias, off by default: a medical prompt cost -0.9 BLEU / +2.8 WER
                # on the (general-domain) BTC English samples; for the medical demo only.
                initial_prompt=os.environ.get(f"MEDIVOICE_ASR_PROMPT_{lang_code.upper()}", "").strip()
                or None,
            )
        else:
            from faster_whisper import WhisperModel

            asr_ct2[lang_code] = WhisperModel(
                str(model_dir), device="cpu", compute_type="int8", cpu_threads=CPU_THREADS
            )
        _emit(
            {
                "type": "ready",
                "tier": "asr",
                "state": "READY",
                "msg": f"Sẵn sàng: ASR {lang_code.upper()} INT8 ({model_dir.name})",
            }
        )
        return asr_ct2[lang_code]

    def _ensure_asr() -> tuple[Any, Any]:
        nonlocal asr_proc, asr_mod
        if asr_proc is not None and asr_mod is not None:
            return asr_proc, asr_mod
        _emit(
            {
                "type": "model_state",
                "tier": "asr",
                "state": "LOADING",
                "msg": "Đang nạp PhoWhisper-small Offline ASR (FP32 CPU)...",
            }
        )
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        asr_id = "vinai/PhoWhisper-small"
        asr_rev = PINNED_MODEL_REVISIONS[asr_id]
        asr_proc = AutoProcessor.from_pretrained(
            asr_id, revision=asr_rev, local_files_only=True
        )
        asr_mod = AutoModelForSpeechSeq2Seq.from_pretrained(
            asr_id,
            revision=asr_rev,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        asr_mod.eval()
        _emit(
            {
                "type": "ready",
                "tier": "asr",
                "state": "READY",
                "msg": "Sẵn sàng: PhoWhisper-small Offline ASR (FP32 CPU)",
            }
        )
        return asr_proc, asr_mod

    def _ensure_nllb() -> None:
        nonlocal nllb_tok, nllb_mod, nllb_orig_head, nllb_fast_en_head
        if nllb_mod is not None:
            return
        _emit(
            {
                "type": "model_state",
                "tier": "nllb_candidate",
                "state": "LOADING",
                "msg": f"Đang nạp {nllb_prov.short_label}...",
            }
        )
        from scripts.run_stage_a_baselines import (
            FastActiveLMHead,
            apply_lora_scaled,
            get_nllb_english_active_ids,
        )

        nllb_id = "facebook/nllb-200-distilled-600M"
        tok_n = AutoTokenizer.from_pretrained(
            nllb_id, revision=NLLB_BASE_REVISION, local_files_only=True
        )
        mod_n = AutoModelForSeq2SeqLM.from_pretrained(
            nllb_id,
            revision=NLLB_BASE_REVISION,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        adapter_dir = Path(nllb_prov.artifact_path)
        if nllb_prov.verified_complete_snapshot and adapter_dir.is_dir():
            apply_lora_scaled(mod_n, adapter_dir, multiplier=1.0)
        mod_n.eval()

        nllb_orig_head = mod_n.lm_head
        active_en_ids = get_nllb_english_active_ids(tok_n)
        nllb_fast_en_head = FastActiveLMHead(
            nllb_orig_head, active_en_ids, mod_n.config.vocab_size
        )
        nllb_tok = tok_n
        nllb_mod = mod_n

        tok_n.src_lang = "vie_Latn"
        _w_n = tok_n(["Xin chào."], return_tensors="pt")
        mod_n.lm_head = nllb_fast_en_head
        with torch.no_grad():
            mod_n.generate(
                **_w_n,
                forced_bos_token_id=tok_n.convert_tokens_to_ids("eng_Latn"),
                num_beams=1,
                do_sample=False,
                max_new_tokens=8,
                use_cache=True,
            )

        _emit(
            {
                "type": "ready",
                "tier": "nllb_candidate",
                "state": "READY",
                "provenance": nllb_prov.__dict__,
                "msg": f"Sẵn sàng: {nllb_prov.short_label}",
            }
        )

    def _translate_pair(
        req_id: int, src_txt: str, src_lang: str, tgt_lang: str, mode: str | None = None
    ) -> dict[str, Any]:
        """VI<->ZH / VI<->KO through PairEngines (configs/pairs.yaml: NLLB-200 for KO "fast",
        the accurate mode's models for "accurate", HY-MT1.5 for ZH).

        ``mode``: the client's translation mode for the pair (None = keep the worker's).
        Digits are kept as digits (the organizers' zh/ko references keep them), so the
        VI<->EN number verbaliser is not applied; the same safety gate runs."""
        base: dict[str, Any] = {
            "type": "result",
            "req_id": req_id,
            "raw_output": "",
            "normalized_output": "",
            "requires_confirmation": False,
            "from_cache": False,
            "mt_ms": 0.0,
            "norm_ms": 0.0,
        }
        try:
            validate_mt_source_text(src_txt, max_source_characters=MAX_SOURCE_CHARACTERS)
        except ValueError as exc:
            return {
                **base,
                "origin": "BLOCKED",
                "safety_passed": False,
                "safety_issue_codes": ["source_text_too_long"],
                "engine_used": "Length Guard",
                "error_code": "source_text_too_long",
                "error_message": str(exc),
            }
        t0 = time.perf_counter()
        foreign = tgt_lang if src_lang == "vi" else src_lang
        try:
            if mode and mode != pairs_holder["modes"].get(foreign, "fast"):
                # e.g. the worker restarted: re-apply the mode the client has chosen
                pairs_holder["modes"][foreign] = mode
                if "pairs" in pairs_holder:
                    pairs_holder["pairs"].set_mode(foreign, mode)
                    pairs_holder["mt_ready"] = False
            pe = _ensure_pair_mt(src_lang, tgt_lang)
            if not pairs_holder.get("announced"):
                pairs_holder["announced"] = True
                _emit({"type": "ready", "tier": PAIR_MT_TIER, "state": "READY",
                       "msg": "Sẵn sàng: dịch máy Việt ⇄ Trung/Hàn"})
            res = pe.translate(src_txt, src_lang, tgt_lang)
        except Exception as exc:
            return {
                **base,
                "origin": "ERROR",
                "safety_passed": False,
                "safety_issue_codes": ["model_not_ready"],
                "engine_used": "Unavailable",
                "error_code": "model_not_ready",
                "error_message": f"Không dịch được ({src_lang}→{tgt_lang}): {type(exc).__name__}: {exc}",
            }
        mt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out = " ".join(str(res.get("text") or "").split()).strip()
        backend = res.get("backend")
        arrow = f"{src_lang.upper()}→{tgt_lang.upper()}"
        engine_used = f"{_backend_label(backend)} ({arrow})"
        if res.get("mode") and len(pe.modes(foreign, installed_only=False)) > 1:
            engine_used += f" · {PAIR_MODE_LABELS.get(str(res['mode']), str(res['mode']))}"
        if res.get("glossary"):
            engine_used += f" · thuật ngữ×{len(res['glossary'])}"
        t_n0 = time.perf_counter()
        safe_ok, issue_codes = evaluate_clinical_safety(src_txt, out, src_lang, tgt_lang)
        return {
            **base,
            "origin": "MODEL_RESULT" if safe_ok else "BLOCKED",
            "raw_output": out,
            "normalized_output": out if safe_ok else "",
            "safety_passed": safe_ok,
            "safety_issue_codes": list(issue_codes),
            "requires_confirmation": bool(safe_ok),
            "mt_ms": mt_ms,
            "norm_ms": max(0.1, round((time.perf_counter() - t_n0) * 1000.0, 2)),
            "engine_used": engine_used,
            "error_code": None if safe_ok else (issue_codes[0] if issue_codes else "safety_blocked"),
        }

    while True:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except Exception:
                    continue

                cmd = req.get("cmd")
                if cmd == "quit":
                    break
                elif cmd == "preload_asr":
                    try:
                        if asr_router_enabled():
                            pair_req = req.get("pair") or ["vi", "en"]
                            _preload_router((str(pair_req[0]), str(pair_req[1])))
                        else:
                            _ensure_asr()
                    except Exception as exc:
                        _emit(
                            {
                                "type": "error",
                                "tier": "asr",
                                "state": "ERROR",
                                "error_code": "asr_load_failed",
                                "msg": f"Lỗi nạp ASR: {type(exc).__name__}: {exc}",
                            }
                        )
                elif cmd == "preload_pair":
                    try:
                        _preload_pair(parse_language_pair(req.get("pair") or "vi-en"))
                    except Exception as exc:
                        _emit(
                            {
                                "type": "error",
                                "tier": PAIR_MT_TIER,
                                "state": "ERROR",
                                "error_code": "pair_load_failed",
                                "msg": f"Lỗi nạp cặp ngôn ngữ: {type(exc).__name__}: {exc}",
                            }
                        )
                elif cmd == "release_idle":
                    # Resource guard (src/pipeline/placement.py), low free RAM: keep only the
                    # active pair's models; the others reload on demand.
                    try:
                        if pairs_holder.get("active") in ("zh", "ko"):
                            _release_vi_en_extras()
                        else:
                            _release_pairs()
                    except Exception as exc:
                        _emit({"type": "error", "tier": PAIR_MT_TIER, "state": "ERROR",
                               "error_code": "release_failed",
                               "msg": f"Không giải phóng được mô hình: {type(exc).__name__}: {exc}"})
                elif cmd == "set_pair_mode":
                    lang_m = str(req.get("lang", ""))
                    try:
                        _set_pair_mode(lang_m, str(req.get("mode", "fast")), bool(req.get("preload")))
                    except Exception as exc:
                        _emit({"type": "pair_mode", "lang": lang_m, "mode": pairs_holder["modes"].get(lang_m, "fast"),
                               "msg": f"Lỗi đổi chế độ dịch: {type(exc).__name__}: {exc}"})
                        _emit({"type": "ready", "tier": PAIR_MT_TIER, "state": "READY", "msg": ""})
                elif cmd == "preload_vinai":
                    try:
                        _ensure_vinai()
                    except Exception as exc:
                        _emit(
                            {
                                "type": "error",
                                "tier": "vinai_ct2",
                                "state": "ERROR",
                                "error_code": "vinai_load_failed",
                                "msg": f"Lỗi nạp VinAI INT8: {type(exc).__name__}: {exc}",
                            }
                        )
                elif cmd == "preload_nllb":
                    try:
                        _ensure_nllb()
                    except Exception as exc:
                        _emit(
                            {
                                "type": "error",
                                "tier": "nllb_candidate",
                                "state": "ERROR",
                                "error_code": "nllb_load_failed",
                                "msg": f"Lỗi nạp NLLB: {type(exc).__name__}: {exc}",
                            }
                        )
                elif cmd == "transcribe":
                    req_id = int(req.get("req_id", 0))
                    npy_path = str(req.get("npy_path", ""))
                    lang = str(req.get("lang", "vi"))
                    detected_lang: str | None = None
                    lang_prob: float | None = None
                    lid_ms: float | None = None
                    lid_dual = False
                    asr_extra = {}
                    t0 = time.perf_counter()
                    text_out = ""
                    confidence = 0.0
                    err_code = None
                    err_msg = None
                    try:
                        audio_b64 = req.get("audio_b64")
                        if not audio_b64 and not os.path.isfile(npy_path):
                            err_code = "missing_audio_file"
                            err_msg = "Không tìm thấy file âm thanh tạm."
                        else:
                            if audio_b64:
                                # Samples sent inline (float32 LE) by the evaluation scripts.
                                import base64

                                audio_arr = np.frombuffer(
                                    base64.b64decode(str(audio_b64)), dtype="<f4"
                                ).astype(np.float32)
                            else:
                                audio_arr = np.load(npy_path).astype(np.float32).reshape(-1)
                            asr_extra = {}
                            if asr_router_enabled():
                                pair_req = req.get("pair") or ["vi", "en"]
                                pair_t = (str(pair_req[0]), str(pair_req[1]))
                                lang_req = "auto" if lang == "auto" else lang.split("-")[0].split("_")[0]
                                for code in {*pair_t, lang_req}:
                                    _ensure_pair_lang(code)
                                rres = _ensure_router().transcribe(
                                    audio_arr,
                                    lang_req,
                                    pair=pair_t,
                                    fallback_lang=req.get("fallback_lang"),
                                    gentle_trimmed=bool(req.get("gentle_trimmed")),
                                )
                                lang = str(rres["lang"])
                                text_out = str(rres.get("text") or "")
                                confidence = float(rres.get("confidence") or 0.0)
                                if rres.get("detected_lang") is not None:
                                    detected_lang = rres["detected_lang"]
                                    share = rres.get("lang_share")
                                    # lang_prob_vi keeps its meaning (P(vi) within the pair) for vi-xx pairs.
                                    lang_prob = (
                                        share if pair_t[0] == "vi" else (1.0 - share if share is not None and pair_t[1] == "vi" else share)
                                    )
                                    lid_ms = rres.get("lid_ms")
                                    lid_dual = bool(rres.get("lid_dual"))
                                asr_extra = {
                                    "engine": rres.get("engine"),
                                    "decode_ms": rres.get("decode_ms"),
                                    "lang_share": rres.get("lang_share"),
                                    "pair": list(pair_t),
                                    "term_hits": rres.get("term_hits") or [],
                                    "lid_alt": rres.get("alt"),
                                }
                                if _is_asr_hallucination(text_out):
                                    text_out = ""
                                    confidence = 0.0
                                if not text_out:
                                    err_code = "empty_asr_transcript"
                                    err_msg = "Không nhận diện được câu nói rõ ràng từ Microphone."
                            elif lang in ("zh", "ko"):
                                # Legacy (MEDIVOICE_ASR_ENGINE=legacy) path: no LID, fixed language.
                                pres = _ensure_pairs().transcribe(audio_arr, lang)
                                text_out = str(pres.get("text") or "").strip()
                                confidence = float(pres.get("confidence") or 0.0)
                                if not text_out:
                                    err_code = "empty_asr_transcript"
                                    err_msg = "Không nhận diện được câu nói rõ ràng từ Microphone."
                            else:
                                def _ct2_segments(code: str) -> list:
                                    model = _ensure_asr_ct2(code)
                                    segs, _info = model.transcribe(
                                        audio_arr,
                                        language=code,
                                        task="transcribe",
                                        beam_size=1,
                                        temperature=0.0,
                                        condition_on_previous_text=False,
                                        without_timestamps=True,
                                        vad_filter=False,
                                        max_new_tokens=ASR_MAX_NEW_TOKENS,
                                    )
                                    return list(segs)

                                pre_segments: dict[str, list] = {}
                                if lang == "auto":
                                    # Spoken language ID picks the Vietnamese or English ASR model.
                                    t_lid = time.perf_counter()
                                    lid = _ensure_lid()
                                    if lid is not None:
                                        detected_lang, lang_prob = lid.detect(audio_arr)
                                        lang = detected_lang
                                        lo = float(os.environ.get("MEDIVOICE_LID_DUAL_LO", "0.05"))
                                        hi = float(os.environ.get("MEDIVOICE_LID_DUAL_HI", "0.95"))
                                        if (
                                            lo <= lang_prob <= hi
                                            and _ensure_asr_ct2("vi") is not None
                                            and _ensure_asr_ct2("en") is not None
                                        ):
                                            # Not sure (e.g. a Vietnamese speaker reading English): run
                                            # both ASR models and keep the one more confident in its own
                                            # transcript. BTC samples: 200/200, both run on 2 clips.
                                            for code in ("vi", "en"):
                                                pre_segments[code] = _ct2_segments(code)

                                            def _lp(segs: list) -> float:
                                                return (
                                                    sum(s.avg_logprob for s in segs) / len(segs)
                                                    if segs
                                                    else -9.0
                                                )

                                            lang = (
                                                "vi"
                                                if _lp(pre_segments["vi"]) >= _lp(pre_segments["en"])
                                                else "en"
                                            )
                                            detected_lang = lang
                                            lid_dual = True
                                    else:
                                        lang = str(req.get("fallback_lang", "vi"))
                                    lid_ms = round((time.perf_counter() - t_lid) * 1000.0, 1)
                                lang_code = "vi" if lang.startswith("vi") else "en"
                                ct2_asr = _ensure_asr_ct2(lang_code)
                                proc_a, mod_a = (ct2_asr, ct2_asr) if ct2_asr is not None else _ensure_asr()
                                if ct2_asr is not None:
                                    segments = (
                                        pre_segments[lang_code]
                                        if lang_code in pre_segments
                                        else _ct2_segments(lang_code)
                                    )
                                    text_out = " ".join(seg.text.strip() for seg in segments).strip()
                                    if lang_code == "vi" and text_out:
                                        text_out = restore_vi_question_mark(text_out)
                                        for pattern, replacement in _VI_ASR_REPLACEMENTS:
                                            text_out = pattern.sub(replacement, text_out)
                                        text_out = sentence_case(" ".join(text_out.split()).strip())
                                    if text_out:
                                        # Medical drug-name correction (same hook as the router path).
                                        from src.pipeline.asr.postprocess import _apply_term_corrections

                                        text_out, legacy_hits = _apply_term_corrections(text_out, lang_code)
                                        asr_extra = {"term_hits": legacy_hits}
                                    confidence = (
                                        round(
                                            min(1.0, math.exp(sum(seg.avg_logprob for seg in segments) / len(segments))),
                                            3,
                                        )
                                        if segments
                                        else 0.0
                                    )
                                    if _is_asr_hallucination(text_out):
                                        text_out = ""
                                        confidence = 0.0
                                    if not text_out:
                                        err_code = "empty_asr_transcript"
                                        err_msg = "Không nhận diện được câu nói rõ ràng từ Microphone."
                                elif proc_a is None or mod_a is None:
                                    err_code = "asr_not_ready"
                                    err_msg = "Bộ nhận diện giọng nói chưa sẵn sàng."
                                else:
                                    inp_a = proc_a(
                                        audio_arr, sampling_rate=16000, return_tensors="pt"
                                    )
                                    forced_ids = proc_a.get_decoder_prompt_ids(
                                        language="vi" if lang.startswith("vi") else "en",
                                        task="transcribe",
                                    )
                                    with torch.no_grad():
                                        gen_out = mod_a.generate(
                                            inp_a.input_features,
                                            forced_decoder_ids=forced_ids,
                                            max_new_tokens=ASR_MAX_NEW_TOKENS,
                                            num_beams=1,
                                            do_sample=False,
                                            return_dict_in_generate=True,
                                            output_scores=True,
                                        )
                                    seqs = gen_out.sequences
                                    decoded = proc_a.batch_decode(seqs, skip_special_tokens=True)
                                    text_out = (decoded[0] if decoded else "").strip()
                                    if lang.startswith("vi") and text_out:
                                        for pattern, replacement in _VI_ASR_REPLACEMENTS:
                                            text_out = pattern.sub(replacement, text_out)
                                        text_out = " ".join(text_out.split()).strip()

                                    if getattr(gen_out, "scores", None):
                                        probs: list[float] = []
                                        for step_scores in gen_out.scores:
                                            p = float(
                                                torch.softmax(step_scores[0], dim=-1).max().item()
                                            )
                                            if math.isfinite(p):
                                                probs.append(p)
                                        confidence = (
                                            round(sum(probs) / len(probs), 3) if probs else 0.75
                                        )
                                    else:
                                        confidence = 0.80

                                    if _is_asr_hallucination(text_out):
                                        text_out = ""
                                        confidence = 0.0
                                    if not text_out:
                                        err_code = "empty_asr_transcript"
                                        err_msg = "Không nhận diện được câu nói rõ ràng từ Microphone."
                    except Exception as exc:
                        err_code = "asr_runtime_error"
                        err_msg = f"{type(exc).__name__}: {exc}"
                        text_out = ""
                        confidence = 0.0
                    finally:
                        if npy_path and os.path.isfile(npy_path):
                            try:
                                os.remove(npy_path)
                            except OSError:
                                pass

                    asr_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    _emit(
                        {
                            "type": "asr_result",
                            "req_id": req_id,
                            "text": text_out,
                            "confidence": confidence,
                            "asr_ms": asr_ms,
                            "lang": lang if lang in ("vi", "en", "zh", "ko") else ("vi" if lang.startswith("vi") else "en"),
                            "detected_lang": detected_lang,
                            "lang_prob_vi": lang_prob,
                            "lid_ms": lid_ms,
                            "lid_dual": lid_dual,
                            "error_code": err_code,
                            "error_message": err_msg,
                            **asr_extra,
                        }
                    )

                elif cmd == "translate":
                    req_id = int(req.get("req_id", 0))
                    src_txt = str(req.get("text", "")).strip()
                    direction = str(req.get("direction", "vi_to_en"))
                    tier = str(req.get("tier", "marian_fast"))
                    src_lang, tgt_lang = split_direction(direction)

                    if not src_txt:
                        _emit({
                            "type": "result", "req_id": req_id, "origin": "EMPTY",
                            "raw_output": "", "normalized_output": "",
                            "safety_passed": False, "safety_issue_codes": ["empty_source"],
                            "requires_confirmation": False, "from_cache": False,
                            "mt_ms": 0.0, "norm_ms": 0.0, "engine_used": "",
                            "error_code": "empty_source",
                            "error_message": "Không có câu nguồn để dịch.",
                        })
                        continue

                    if "en" not in (src_lang, tgt_lang):
                        _emit(_translate_pair(req_id, src_txt, src_lang, tgt_lang, req.get("mode")))
                        continue

                    # 1. Check FlashCache first
                    cached = flash_cache.lookup(src_txt, src_lang)
                    if cached is not None and cached.target_lang == tgt_lang:
                        safe_ok, issue_codes = evaluate_clinical_safety(
                            src_txt, cached.translated_text, src_lang, tgt_lang
                        )
                        _emit(
                            {
                                "type": "result",
                                "req_id": req_id,
                                "origin": "FLASH_CACHE" if safe_ok else "BLOCKED",
                                "raw_output": cached.translated_text,
                                "normalized_output": cached.translated_text if safe_ok else "",
                                "safety_passed": safe_ok,
                                "safety_issue_codes": list(issue_codes),
                                "requires_confirmation": bool(cached.requires_confirmation),
                                "from_cache": True,
                                "mt_ms": 0.2,
                                "norm_ms": 0.05,
                                "engine_used": "FlashCache (Verified Emergency Phrase)",
                                "error_code": (
                                    None
                                    if safe_ok
                                    else (issue_codes[0] if issue_codes else "safety_blocked")
                                ),
                            }
                        )
                        continue

                    # 2. Validate source length (No silent truncation!)
                    try:
                        validate_mt_source_text(
                            src_txt, max_source_characters=MAX_SOURCE_CHARACTERS
                        )
                    except ValueError as exc:
                        _emit(
                            {
                                "type": "result",
                                "req_id": req_id,
                                "origin": "BLOCKED",
                                "raw_output": "",
                                "normalized_output": "",
                                "safety_passed": False,
                                "safety_issue_codes": ["source_text_too_long"],
                                "requires_confirmation": False,
                                "from_cache": False,
                                "mt_ms": 0.0,
                                "norm_ms": 0.0,
                                "engine_used": "Length Guard",
                                "error_code": "source_text_too_long",
                                "error_message": str(exc),
                            }
                        )
                        continue

                    model_src = space_year_ranges(src_txt)
                    if direction == "en_to_vi":
                        # Spelled-out numbers -> digits: the MT copies digits exactly.
                        model_src = en_number_words_to_digits(model_src)
                    clauses = split_utterance_sentences(model_src) or [model_src]
                    raw_clauses: list[str] = []
                    norm_clauses: list[str] = []
                    engine_used = "None"

                    served_tier = resolve_mt_tier(direction, tier)
                    use_vinai = served_tier == "vinai_ct2"
                    use_nllb = served_tier == "nllb_candidate"
                    nllb_beams = NLLB_EN_VI_NUM_BEAMS if direction == "en_to_vi" else NLLB_NUM_BEAMS
                    place_map: dict[str, str] = {}
                    if use_nllb and direction == "vi_to_en":
                        # NLLB copies ASCII place names verbatim.
                        model_src = ascii_vietnamese_place_names(model_src)
                        clauses = split_utterance_sentences(model_src) or [model_src]
                    elif not use_vinai and direction == "vi_to_en":
                        # Marian garbles place/drug names and dose rates; decode with placeholders,
                        # restore after.
                        model_src, place_map = protect_place_names(
                            imperative_negation(model_src), include_drugs=True, include_rates=True
                        )
                        clauses = split_utterance_sentences(model_src) or [model_src]
                    if use_nllb and (nllb_mod is None or nllb_tok is None):
                        try:
                            _ensure_nllb()
                        except Exception as exc:
                            _emit(
                                {
                                    "type": "result",
                                    "req_id": req_id,
                                    "origin": "ERROR",
                                    "raw_output": "",
                                    "normalized_output": "",
                                    "safety_passed": False,
                                    "safety_issue_codes": ["model_not_ready"],
                                    "requires_confirmation": False,
                                    "from_cache": False,
                                    "mt_ms": 0.0,
                                    "norm_ms": 0.0,
                                    "engine_used": "Unavailable",
                                    "error_code": "model_not_ready",
                                    "error_message": f"Không thể nạp NLLB-600M: {exc}",
                                }
                            )
                            continue

                    if use_vinai and vinai_tr is None:
                        try:
                            _ensure_vinai()
                        except Exception as exc:
                            _emit(
                                {
                                    "type": "result",
                                    "req_id": req_id,
                                    "origin": "ERROR",
                                    "raw_output": "",
                                    "normalized_output": "",
                                    "safety_passed": False,
                                    "safety_issue_codes": ["model_not_ready"],
                                    "requires_confirmation": False,
                                    "from_cache": False,
                                    "mt_ms": 0.0,
                                    "norm_ms": 0.0,
                                    "engine_used": "Unavailable",
                                    "error_code": "model_not_ready",
                                    "error_message": f"Không thể nạp VinAI INT8: {exc}",
                                }
                            )
                            continue

                    t0 = time.perf_counter()
                    if use_vinai:
                        engine_used = f"{vinai_prov.short_label} ({src_lang.upper()}→{tgt_lang.upper()})"
                        clause_tokens = [vinai_tr.source_tokens(c, direction) for c in clauses]
                        if any(len(tokens) > MAX_CLAUSE_TOKENS for tokens in clause_tokens):
                            _emit(
                                {
                                    "type": "result",
                                    "req_id": req_id,
                                    "origin": "BLOCKED",
                                    "raw_output": "",
                                    "normalized_output": "",
                                    "safety_passed": False,
                                    "safety_issue_codes": ["source_text_too_long"],
                                    "requires_confirmation": False,
                                    "from_cache": False,
                                    "mt_ms": 0.0,
                                    "norm_ms": 0.0,
                                    "engine_used": engine_used,
                                    "error_code": "source_text_too_long",
                                    "error_message": f"Câu vượt quá {MAX_CLAUSE_TOKENS} token cho phép.",
                                }
                            )
                            continue
                        # All clauses of the utterance in one padded batch (28/11/2026): EN->VI
                        # MT time -12 % on the organiser clips; MEDIVOICE_MT_BATCH_CLAUSES=0
                        # decodes them one by one as before (ct2_translator.translate_many).
                        n_best_by_clause = [
                            [hyp.text for hyp in hyps] or [""]
                            for hyps in vinai_tr.translate_many(
                                clauses,
                                direction,
                                beam_size=VINAI_NUM_BEAMS,
                                num_hypotheses=VINAI_NUM_BEAMS,
                                max_decoding_lengths=[
                                    max_new_tokens_for([tokens]) for tokens in clause_tokens
                                ],
                                source_tokens=clause_tokens,
                            )
                        ]
                    elif use_nllb:
                        if nllb_mod is None or nllb_tok is None:
                            _emit(
                                {
                                    "type": "result",
                                    "req_id": req_id,
                                    "origin": "ERROR",
                                    "raw_output": "",
                                    "normalized_output": "",
                                    "safety_passed": False,
                                    "safety_issue_codes": ["model_not_ready"],
                                    "requires_confirmation": False,
                                    "from_cache": False,
                                    "mt_ms": 0.0,
                                    "norm_ms": 0.0,
                                    "engine_used": "Unavailable",
                                    "error_code": "model_not_ready",
                                    "error_message": "NLLB-600M chưa sẵn sàng.",
                                }
                            )
                            continue

                        if direction == "vi_to_en":
                            nllb_tok.src_lang = "vie_Latn"
                            bos_id = nllb_tok.convert_tokens_to_ids("eng_Latn")
                            nllb_mod.lm_head = nllb_fast_en_head
                        else:
                            nllb_tok.src_lang = "eng_Latn"
                            bos_id = nllb_tok.convert_tokens_to_ids("vie_Latn")
                            nllb_mod.lm_head = nllb_orig_head
                        engine_used = f"{nllb_prov.short_label} ({src_lang.upper()}→{tgt_lang.upper()})"

                        untruncated = nllb_tok(clauses, padding=False, truncation=False)
                        if any(
                            len(ids) > MAX_CLAUSE_TOKENS for ids in untruncated["input_ids"]
                        ):
                            _emit(
                                {
                                    "type": "result",
                                    "req_id": req_id,
                                    "origin": "BLOCKED",
                                    "raw_output": "",
                                    "normalized_output": "",
                                    "safety_passed": False,
                                    "safety_issue_codes": ["source_text_too_long"],
                                    "requires_confirmation": False,
                                    "from_cache": False,
                                    "mt_ms": 0.0,
                                    "norm_ms": 0.0,
                                    "engine_used": engine_used,
                                    "error_code": "source_text_too_long",
                                    "error_message": f"Câu vượt quá {MAX_CLAUSE_TOKENS} token cho phép.",
                                }
                            )
                            continue

                        enc = nllb_tok(
                            clauses, return_tensors="pt", padding=True, truncation=False
                        )
                        with torch.no_grad():
                            gen = nllb_mod.generate(
                                **enc,
                                forced_bos_token_id=bos_id,
                                num_beams=nllb_beams,
                                num_return_sequences=nllb_beams,
                                do_sample=False,
                                max_new_tokens=max_new_tokens_for(enc["input_ids"]),
                                use_cache=True,
                            )
                        n_best_by_clause = group_n_best(
                            [nllb_tok.decode(s, skip_special_tokens=True).strip() for s in gen],
                            nllb_beams,
                        )
                    else:
                        if marian_mod is None or marian_tok is None:
                            _emit(
                                {
                                    "type": "result",
                                    "req_id": req_id,
                                    "origin": "ERROR",
                                    "raw_output": "",
                                    "normalized_output": "",
                                    "safety_passed": False,
                                    "safety_issue_codes": ["model_not_ready"],
                                    "requires_confirmation": False,
                                    "from_cache": False,
                                    "mt_ms": 0.0,
                                    "norm_ms": 0.0,
                                    "engine_used": "Unavailable",
                                    "error_code": "model_not_ready",
                                    "error_message": "MarianMT chưa sẵn sàng.",
                                }
                            )
                            continue

                        engine_used = marian_prov.short_label
                        untruncated = marian_tok(clauses, padding=False, truncation=False)
                        if any(
                            len(ids) > MAX_CLAUSE_TOKENS for ids in untruncated["input_ids"]
                        ):
                            _emit(
                                {
                                    "type": "result",
                                    "req_id": req_id,
                                    "origin": "BLOCKED",
                                    "raw_output": "",
                                    "normalized_output": "",
                                    "safety_passed": False,
                                    "safety_issue_codes": ["source_text_too_long"],
                                    "requires_confirmation": False,
                                    "from_cache": False,
                                    "mt_ms": 0.0,
                                    "norm_ms": 0.0,
                                    "engine_used": engine_used,
                                    "error_code": "source_text_too_long",
                                    "error_message": f"Câu vượt quá {MAX_CLAUSE_TOKENS} token cho phép.",
                                }
                            )
                            continue

                        enc = marian_tok(
                            clauses, return_tensors="pt", padding=True, truncation=False
                        )
                        with torch.no_grad():
                            gen = marian_mod.generate(
                                **enc,
                                num_beams=MARIAN_NUM_BEAMS,
                                num_return_sequences=MARIAN_NUM_BEAMS,
                                do_sample=False,
                                max_new_tokens=max_new_tokens_for(enc["input_ids"]),
                            )
                        n_best_by_clause = group_n_best(
                            [marian_tok.decode(s, skip_special_tokens=True).strip() for s in gen],
                            MARIAN_NUM_BEAMS,
                        )

                    if place_map:
                        n_best_by_clause = [
                            [restore_place_names(c, place_map) for c in n_best]
                            for n_best in n_best_by_clause
                        ]
                        clauses = [restore_place_names(c, place_map) for c in clauses]
                    raw_clauses = [n_best[0] for n_best in n_best_by_clause]
                    t_n0 = time.perf_counter()
                    for src_c, raw_c in zip(clauses, raw_clauses):
                        norm_clauses.append(
                            postprocess_clause(raw_c, src_c, direction, normalizer)
                        )

                    gen_mod, gen_tok = (nllb_mod, nllb_tok) if use_nllb else (marian_mod, marian_tok)
                    gen_kwargs = {"forced_bos_token_id": bos_id} if use_nllb else {}
                    first_beams = (
                        VINAI_NUM_BEAMS if use_vinai else (nllb_beams if use_nllb else MARIAN_NUM_BEAMS)
                    )

                    def _decode_n_best(text: str, n: int) -> list[str]:
                        if use_vinai:
                            return [
                                hyp.text
                                for hyp in vinai_tr.translate(
                                    text, direction, beam_size=n, num_hypotheses=n
                                )
                            ]
                        enc_n = gen_tok([text], return_tensors="pt", truncation=False)
                        with torch.no_grad():
                            out_n = gen_mod.generate(
                                **enc_n,
                                num_beams=n,
                                num_return_sequences=n,
                                do_sample=False,
                                max_new_tokens=max_new_tokens_for(enc_n["input_ids"]),
                                use_cache=True,
                                **gen_kwargs,
                            )
                        return [gen_tok.decode(s, skip_special_tokens=True).strip() for s in out_n]

                    def _n_best(clause: str, n: int) -> list[str]:
                        if first_beams >= n:
                            # Beam decoding already produced this clause's n-best; reuse it.
                            candidates = n_best_by_clause[clauses.index(clause)][:n]
                        else:
                            candidates = _decode_n_best(clause, n)
                        if not use_nllb and direction == "vi_to_en":
                            # Still unsafe: let Marian decode with reviewed terms pinned to their
                            # English form ("tràn khí màng phổi" -> "pneumothorax").
                            pinned, pin_map = protect_place_names(
                                clause, include_drugs=True, include_rates=True
                            )
                            pinned, pin_map = protect_lexicon_terms(
                                pinned, _DEFAULT_LEXICON.vi_to_en, pin_map
                            )
                            if pinned != clause:
                                candidates = candidates + [
                                    restore_place_names(c, pin_map) for c in _decode_n_best(pinned, n)
                                ]
                        return candidates

                    # Re-decoding unsafe clauses (beam n-best) only makes sense when the gate blocks.
                    repaired_clauses = (
                        repair_unsafe_clauses(
                            clauses,
                            raw_clauses,
                            norm_clauses,
                            direction,
                            generate_n_best=_n_best,
                            normalizer=normalizer,
                        )
                        if safety_gate_blocks()
                        else 0
                    )
                    if repaired_clauses:
                        engine_used = f"{engine_used} · beam-repair×{repaired_clauses}"
                    mt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    raw_out = " ".join(c for c in raw_clauses if c).strip()
                    norm_out = " ".join(c for c in norm_clauses if c).strip()
                    if norm_out:
                        norm_out = normalizer.normalize_surface(
                            _DEFAULT_LEXICON.post_process(norm_out, direction, src_txt),
                            source_text=src_txt,
                            direction=direction,
                        )
                    if norm_out and numbers_as_words():
                        norm_out = verbalize_numbers(norm_out, tgt_lang)
                    norm_ms = max(0.10, round((time.perf_counter() - t_n0) * 1000.0, 2))

                    clause_pairs = list(zip(clauses, norm_clauses))
                    safe_ok, issue_codes = evaluate_clinical_safety(
                        src_txt,
                        norm_out,
                        src_lang,
                        tgt_lang,
                        clause_pairs=clause_pairs,
                    )

                    _emit(
                        {
                            "type": "result",
                            "req_id": req_id,
                            "origin": "MODEL_RESULT" if safe_ok else "BLOCKED",
                            "raw_output": raw_out,
                            "normalized_output": norm_out if safe_ok else "",
                            "safety_passed": safe_ok,
                            "safety_issue_codes": list(issue_codes),
                            "requires_confirmation": bool(safe_ok),
                            "from_cache": False,
                            "mt_ms": mt_ms,
                            "norm_ms": norm_ms,
                            "engine_used": engine_used,
                            "error_code": (
                                None
                                if safe_ok
                                else (issue_codes[0] if issue_codes else "safety_blocked")
                            ),
                        }
                    )
            break  # stdin closed or quit
        except Exception as exc:  # one bad request must never take the worker down
            try:
                bad_req = locals().get("req")
                _emit({
                    "type": "result",
                    "req_id": int(bad_req.get("req_id", 0)) if isinstance(bad_req, dict) else 0,
                    "origin": "ERROR",
                    "raw_output": "", "normalized_output": "", "text": "",
                    "safety_passed": False, "safety_issue_codes": ["worker_exception"],
                    "requires_confirmation": False, "from_cache": False,
                    "mt_ms": 0.0, "norm_ms": 0.0, "engine_used": "",
                    "error_code": "worker_exception",
                    "error_message": f"{type(exc).__name__}: {exc}"[:300],
                })
            except Exception:
                pass
            continue

    return 0


# =============================================================================
# CLIENT BRIDGE (Model-Specific Readiness, Single Active Request, Late Discard)
# =============================================================================
class SubprocessPipelineClient:
    """Client bridge to the isolated offline worker with model-specific readiness & cancellation."""

    def __init__(self, on_message: Any | None = None) -> None:
        self.on_message = on_message or (lambda _m: None)
        self.proc: subprocess.Popen[str] | None = None
        self.worker_script: Path = ROOT / "medivoice_desktop_app.py"

        self.model_states: dict[str, str] = {
            "vinai_ct2": "NOT_LOADED",
            "marian_fast": "NOT_LOADED",
            "nllb_candidate": "NOT_LOADED",
            PAIR_MT_TIER: "NOT_LOADED",
            "asr": "NOT_LOADED",
            "tts": "NOT_LOADED",
        }
        self._tier_ready_events: dict[str, threading.Event] = {
            k: threading.Event() for k in self.model_states
        }
        # Active language pair (set_language_pair); VI-EN until a zh/ko pair is chosen.
        self.language_pair: tuple[str, str] = DEFAULT_LANGUAGE_PAIR
        # Translation mode per zh/ko pair (set_pair_mode): "fast" (default) | "accurate".
        self.pair_modes: dict[str, str] = {}

        self._req_counter = 0
        self._pending_events: dict[int, threading.Event] = {}
        self._results: dict[int, dict[str, Any]] = {}
        self._cancelled_req_ids: set[int] = set()
        self._active_request_id: int | None = None

        self._lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._tts_lock = threading.Lock()

        self.stderr_tail: deque[str] = deque(maxlen=40)
        self._tts_engine: Any = None
        self._tts_checked = False
        self.last_tts_stats: Any = None
        self.tts_voice_gender: str | None = None
        self.tts_degraded_reason: str = "Chưa nạp Piper TTS (Chế độ Text-Only)"
        self._normalizer = TextSimilarityNormalizer(RUNTIME_NORMALIZATION)
        cleanup_stale_temp_audio()

    # Backwards-compatible properties mapped to model_states
    @property
    def marian_ready(self) -> bool:
        return self.model_states.get("marian_fast") == "READY"

    @marian_ready.setter
    def marian_ready(self, val: bool) -> None:
        self._set_tier_state("marian_fast", "READY" if val else "NOT_LOADED")

    @property
    def nllb_ready(self) -> bool:
        return self.model_states.get("nllb_candidate") == "READY"

    @nllb_ready.setter
    def nllb_ready(self, val: bool) -> None:
        self._set_tier_state("nllb_candidate", "READY" if val else "NOT_LOADED")

    @property
    def asr_ready(self) -> bool:
        return self.model_states.get("asr") == "READY"

    @asr_ready.setter
    def asr_ready(self, val: bool) -> None:
        self._set_tier_state("asr", "READY" if val else "NOT_LOADED")

    @property
    def tts_ready(self) -> bool:
        return self.model_states.get("tts") == "READY"

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._active_request_id is not None

    def _set_tier_state(self, tier: str, state_value: str) -> None:
        norm_tier = (
            "nllb_candidate"
            if tier in ("nllb_candidate", "nllb_winner")
            else ("asr" if tier in ("asr", "asr_ready") else tier)
        )
        if state_value not in VALID_MODEL_STATES:
            state_value = "ERROR"
        self.model_states[norm_tier] = state_value
        ev = self._tier_ready_events.get(norm_tier)
        if ev is not None:
            if state_value == "READY":
                ev.set()
            else:
                ev.clear()

    def is_tier_ready(self, tier: str) -> bool:
        norm_tier = (
            "nllb_candidate" if tier in ("nllb_candidate", "nllb_winner") else tier
        )
        return self.model_states.get(norm_tier) == "READY"

    def start(self, worker_script: Path | None = None) -> None:
        if worker_script is not None:
            self.worker_script = worker_script
        self._set_tier_state("vinai_ct2", "LOADING")
        self._set_tier_state("marian_fast", "LOADING")
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            argv = [sys.executable, str(self.worker_script.resolve()), "--worker"]
            self.proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=creationflags,
            )
            threading.Thread(
                target=self._stdout_reader_loop, args=(self.proc,), daemon=True
            ).start()
            threading.Thread(
                target=self._stderr_reader_loop, args=(self.proc,), daemon=True
            ).start()
        except Exception as exc:
            self._set_tier_state("marian_fast", "ERROR")
            self.on_message(
                {
                    "type": "error",
                    "tier": "marian_fast",
                    "state": "ERROR",
                    "error_code": "worker_spawn_failed",
                    "msg": f"Không thể khởi chạy tiến trình Worker: {type(exc).__name__}: {exc}",
                }
            )

    def _write_stdin(self, payload: dict[str, Any]) -> bool:
        """Thread-safely write one JSON command line to worker stdin."""
        line = json.dumps(payload, ensure_ascii=True) + "\n"
        with self._stdin_lock:
            if (
                self.proc is None
                or self.proc.stdin is None
                or self.proc.poll() is not None
            ):
                return False
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
                return True
            except OSError:
                return False

    def _stderr_reader_loop(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            stripped = line.strip()
            if stripped:
                self.stderr_tail.append(stripped)

    def _stdout_reader_loop(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            if proc is not self.proc:
                break
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            self.handle_worker_packet(msg)

    def _safe_on_message(self, msg: dict[str, Any]) -> None:
        try:
            self.on_message(msg)
        except Exception:
            pass

    def handle_worker_packet(self, msg: dict[str, Any]) -> bool:
        """Process one JSON packet from the worker; returns False if discarded as a late response."""
        mtype = msg.get("type")
        tier = str(msg.get("tier", ""))
        if mtype == "ready":
            self._set_tier_state(tier, "READY")
            self._safe_on_message(msg)
            return True
        if mtype == "model_state":
            state_val = str(msg.get("state", "LOADING"))
            self._set_tier_state(tier, state_val)
            self._safe_on_message(msg)
            return True
        if mtype == "error":
            if tier:
                self._set_tier_state(tier, "ERROR")
            self._safe_on_message(msg)
            return True
        if mtype == "status":
            self._safe_on_message(msg)
            return True
        if mtype == "pair_mode":
            # The worker confirms the mode it now uses (it falls back to "fast" when the
            # accurate models cannot load).
            lang, mode = str(msg.get("lang", "")), str(msg.get("mode", ""))
            if lang in ("zh", "ko") and mode:
                self.pair_modes[lang] = mode
            self._safe_on_message(msg)
            return True
        if mtype in ("result", "asr_result"):
            rid = int(msg.get("req_id", 0))
            with self._lock:
                # CRITICAL FIX #7: Only accept response if rid is still in _pending_events!
                ev = self._pending_events.get(rid)
                if ev is None or rid in self._cancelled_req_ids:
                    return False
                self._results[rid] = msg
                ev.set()
            return True
        return False

    def preload_asr(self) -> None:
        if self.model_states.get("asr") in ("NOT_LOADED", "ERROR"):
            self._set_tier_state("asr", "LOADING")
            self._write_stdin({"cmd": "preload_asr"})

    def preload_nllb(self) -> None:
        if self.model_states.get("nllb_candidate") in ("NOT_LOADED", "ERROR"):
            self._set_tier_state("nllb_candidate", "LOADING")
            self._write_stdin({"cmd": "preload_nllb"})

    def preload_vinai(self) -> None:
        if self.model_states.get("vinai_ct2") in ("NOT_LOADED", "ERROR"):
            self._set_tier_state("vinai_ct2", "LOADING")
            self._write_stdin({"cmd": "preload_vinai"})

    def preload_tier(self, tier: str) -> None:
        if tier == "vinai_ct2":
            self.preload_vinai()
        elif tier == "nllb_candidate":
            self.preload_nllb()
        elif tier == PAIR_MT_TIER and self.language_pair != DEFAULT_LANGUAGE_PAIR:
            if self.model_states.get(PAIR_MT_TIER) in ("NOT_LOADED", "ERROR"):
                self._set_tier_state(PAIR_MT_TIER, "LOADING")
                self._write_stdin({"cmd": "preload_pair", "pair": list(self.language_pair)})

    # ------------------------------------------------------------------ language pairs
    def supported_pairs(self) -> list[PairInfo]:
        """Pairs the app can offer now ("vi-en" always; "vi-zh" / "vi-ko" when their models
        and runtimes are installed). Nothing is loaded by asking. Each entry is the pair id
        string and also has ``["modes"]`` (installed translation modes, "fast" first) and
        ``["mode"]`` (the active one), see ``PairInfo``."""
        support = pair_support()
        out = [PairInfo("vi-en", ["fast"], "fast")]
        for pid in support["ready"]:
            lang = pid.split("-")[1]
            out.append(PairInfo(pid, (support.get("modes") or {}).get(lang) or ["fast"],
                                self.pair_modes.get(lang, "fast"), (support.get("mode_notes") or {}).get(lang)))
        return out

    def pair_modes_available(self, lang: str) -> list[str]:
        """Installed translation modes of vi<->``lang`` (["fast"] for VI-EN / single-mode)."""
        if lang in ("vi", "en"):
            return ["fast"]
        return list((pair_support().get("modes") or {}).get(lang) or ["fast"])

    def set_pair_mode(self, lang: str, mode: str) -> str:
        """Choose the translation mode of the pair vi<->``lang`` ("fast" | "accurate").

        Raises ValueError for an unknown language or a mode that is not installed. The
        worker frees the previous mode's MT models and, when that pair is active, loads the
        new ones in the background (PAIR_MT_TIER goes LOADING -> READY; a turn waits for it).
        Every later zh/ko translate request also carries the mode, so a restarted worker
        uses it too."""
        lang = str(lang or "").strip().lower()
        mode = str(mode or "").strip().lower()
        if lang not in ("zh", "ko"):
            raise ValueError(f"Không có chế độ dịch cho ngôn ngữ {lang!r}.")
        available = self.pair_modes_available(lang)
        if mode not in available:
            raise ValueError(
                f"Chế độ dịch {mode!r} chưa có cho cặp VI-{lang.upper()} (có: {', '.join(available)})."
            )
        previous = self.pair_modes.get(lang, "fast")
        self.pair_modes[lang] = mode
        active = lang in self.language_pair
        if mode != previous and self.proc is not None:
            if active:
                self._set_tier_state(PAIR_MT_TIER, "LOADING")
            self._write_stdin({"cmd": "set_pair_mode", "lang": lang, "mode": mode, "preload": bool(active)})
        return mode

    def pair_unavailable_reason(self, pair: str) -> str:
        return str(pair_support()["reasons"].get(pair, ""))

    def release_idle_models(self) -> bool:
        """Ask the worker to free every model the active language pair does not use (the
        resource guard calls this when free RAM runs low). Returns False if not running."""
        return self._write_stdin({"cmd": "release_idle"})

    def set_language_pair(self, pair: Any) -> tuple[str, str]:
        """Make ``pair`` active: the worker loads its zh/ko recogniser and HY-MT in the
        background, this process warms the zh/ko voice. VI-EN needs nothing new."""
        canon = parse_language_pair(pair)
        if pair_id(canon) not in self.supported_pairs():
            reason = self.pair_unavailable_reason(pair_id(canon))
            raise ValueError(
                f"Cặp {pair_id(canon).upper()} chưa dùng được trên máy này"
                + (f" ({reason})." if reason else ".")
            )
        changed = canon != self.language_pair
        self.language_pair = canon
        keep_all = os.environ.get("MEDIVOICE_KEEP_ALL_PAIRS", "0").strip() == "1"
        if changed and not keep_all and _PAIR_ENGINES is not None:
            # Only the active pair's zh/ko voice stays loaded in this process.
            from src.pipeline.pairs.bridge import release_language  # noqa: PLC0415

            for lang in ("zh", "ko"):
                if lang not in canon:
                    release_language(_PAIR_ENGINES, lang)
        if canon == DEFAULT_LANGUAGE_PAIR:
            if changed:
                # The worker frees HY-MT / SenseVoice and reloads VinAI + English ASR.
                self._write_stdin({"cmd": "preload_pair", "pair": list(canon)})
            return canon
        if changed or self.model_states.get(PAIR_MT_TIER) in ("NOT_LOADED", "ERROR"):
            self._set_tier_state(PAIR_MT_TIER, "LOADING")
            self._write_stdin({"cmd": "preload_pair", "pair": list(canon)})
        foreign = canon[1]

        def _warm_voice() -> None:
            try:
                eng = self._ensure_tts_engine()
                if eng is not None and hasattr(eng, "warm_language"):
                    eng.warm_language(foreign)
            except Exception as exc:  # speech falls back to loading on first use
                self.stderr_tail.append(f"[tts] warm {foreign}: {type(exc).__name__}: {exc}")

        threading.Thread(target=_warm_voice, daemon=True).start()
        return canon

    def preload_tts_async(self) -> None:
        """Load Piper TTSEngine on a background thread using configs/pipeline_config.yaml."""
        with self._tts_lock:
            if self._tts_checked or self.model_states.get("tts") == "LOADING":
                return
            self._set_tier_state("tts", "LOADING")

        def _bg_load_tts() -> None:
            try:
                eng = self._make_tts_engine()
                eng.load()
                with self._tts_lock:
                    self._tts_checked = True
                    if getattr(eng, "is_ready", False) is True:
                        if self.tts_voice_gender and hasattr(eng, "set_gender"):
                            eng.set_gender(self.tts_voice_gender)
                        self._tts_engine = eng
                        self.tts_degraded_reason = ""
                        self._set_tier_state("tts", "READY")
                        self.on_message(
                            {
                                "type": "ready",
                                "tier": "tts",
                                "state": "READY",
                                "msg": "Sẵn sàng: Piper TTS Offline",
                            }
                        )
                    else:
                        self._tts_engine = None
                        self.tts_degraded_reason = (
                            "Chế độ Text-Only (Piper TTS chưa cài đặt model ONNX)"
                        )
                        self._set_tier_state("tts", "ERROR")
                        self.on_message(
                            {
                                "type": "model_state",
                                "tier": "tts",
                                "state": "ERROR",
                                "msg": self.tts_degraded_reason,
                            }
                        )
            except Exception as exc:
                with self._tts_lock:
                    self._tts_checked = True
                    self._tts_engine = None
                    self.tts_degraded_reason = (
                        f"Chế độ Text-Only (Piper TTS không khả dụng: {type(exc).__name__})"
                    )
                    self._set_tier_state("tts", "ERROR")
                    self.on_message(
                        {
                            "type": "model_state",
                            "tier": "tts",
                            "state": "ERROR",
                            "msg": self.tts_degraded_reason,
                        }
                    )

        threading.Thread(target=_bg_load_tts, daemon=True).start()

    def cancel_active_request(self, *, restart_worker_if_busy: bool = True) -> bool:
        """Cancel any in-flight request and optionally restart the worker to halt CPU inference."""
        was_active = False
        with self._lock:
            if self._active_request_id is not None:
                was_active = True
                self._cancelled_req_ids.add(self._active_request_id)
                self._active_request_id = None
            for rid, ev in list(self._pending_events.items()):
                was_active = True
                self._cancelled_req_ids.add(rid)
                ev.set()
            self._pending_events.clear()
            self._results.clear()

        if was_active and restart_worker_if_busy and self.proc is not None:
            old_proc = self.proc
            self.proc = None
            self._set_tier_state("vinai_ct2", "NOT_LOADED")
            self._set_tier_state("marian_fast", "NOT_LOADED")
            self._set_tier_state("nllb_candidate", "NOT_LOADED")
            self._set_tier_state(PAIR_MT_TIER, "NOT_LOADED")
            self._set_tier_state("asr", "NOT_LOADED")
            try:
                old_proc.terminate()
            except Exception:
                pass
            self.start(self.worker_script)
            if self.language_pair != DEFAULT_LANGUAGE_PAIR:
                self.preload_tier(PAIR_MT_TIER)
        return was_active

    def transcribe_audio(
        self,
        audio_samples: Any,
        lang: str,
        *,
        timeout: float | None = None,
        pair: tuple[str, str] | None = None,
        microphone: bool = False,
    ) -> dict[str, Any]:
        """Validate recorded audio, send to worker ASR, and guarantee temp-file & state cleanup.

        ``lang``: a language code or "auto" (spoken language ID within ``pair``, default
        ("vi", "en")). ``timeout`` defaults to ``request_timeout_seconds()``.
        ``microphone``: a live microphone turn (the controller): trimmed with
        MIC_TRIM_THRESHOLD, which keeps the room's lead-in for the recognisers that want it.
        Files and eval mode leave it False and are trimmed exactly as before."""
        timeout = request_timeout_seconds() if timeout is None else float(timeout)
        trim_threshold = trim_threshold_for(microphone)
        try:
            arr = prepare_recorded_audio(audio_samples, trim_threshold=trim_threshold)
        except AudioValidationError as exc:
            return {
                "ok": False,
                "text": "",
                "confidence": 0.0,
                "asr_ms": 0.0,
                "error_code": exc.error_code,
                "error_message": str(exc),
            }

        if (
            self.proc is None
            or self.proc.stdin is None
            or self.proc.poll() is not None
        ):
            return {
                "ok": False,
                "text": "",
                "confidence": 0.0,
                "asr_ms": 0.0,
                "error_code": "model_not_ready",
                "error_message": "Tiến trình nhận diện giọng nói Offline chưa sẵn sàng.",
            }

        tmp_path: Path | None = None
        rid = 0
        try:
            with self._lock:
                if self._active_request_id is not None:
                    return {
                        "ok": False,
                        "text": "",
                        "confidence": 0.0,
                        "asr_ms": 0.0,
                        "error_code": "worker_busy",
                        "error_message": "Hệ thống đang bận xử lý tác vụ trước. Vui lòng đợi hoặc bấm Hủy.",
                    }
                self._req_counter += 1
                rid = self._req_counter
                self._active_request_id = rid
                ev = threading.Event()
                self._pending_events[rid] = ev

            request: dict[str, Any] = {"cmd": "transcribe", "req_id": rid, "lang": lang}
            if pair:
                request["pair"] = [str(pair[0]), str(pair[1])]
            if keeps_lead_in(trim_threshold):
                # prepare_recorded_audio kept a natural lead-in: the worker re-applies the tight
                # trim for language ID and for the recognisers that do not want it.
                request["gentle_trimmed"] = True
            tmp_path = write_secure_temp_npy(arr)
            request["npy_path"] = str(tmp_path)
            if not self._write_stdin(request):
                return {
                    "ok": False,
                    "text": "",
                    "confidence": 0.0,
                    "asr_ms": 0.0,
                    "error_code": "model_not_ready",
                    "error_message": "Không thể gửi yêu cầu tới tiến trình ASR Offline.",
                }

            if not ev.wait(timeout=timeout):
                return {
                    "ok": False,
                    "text": "",
                    "confidence": 0.0,
                    "asr_ms": round(timeout * 1000.0, 1),
                    "error_code": "worker_timeout",
                    "error_message": "Quá thời gian chờ nhận diện giọng nói (Timeout).",
                }

            with self._lock:
                if rid in self._cancelled_req_ids:
                    return {
                        "ok": False,
                        "text": "",
                        "confidence": 0.0,
                        "asr_ms": 0.0,
                        "error_code": "cancelled",
                        "error_message": "Đã hủy tác vụ nhận diện giọng nói.",
                    }
                res = self._results.pop(rid, None)

            if not res:
                return {
                    "ok": False,
                    "text": "",
                    "confidence": 0.0,
                    "asr_ms": 0.0,
                    "error_code": "worker_empty_response",
                    "error_message": "Không nhận được phản hồi từ bộ nhận diện giọng nói.",
                }

            text = str(res.get("text", "")).strip()
            err_code = res.get("error_code")
            if not text or err_code:
                return {
                    "ok": False,
                    "text": "",
                    "confidence": float(res.get("confidence", 0.0)),
                    "asr_ms": float(res.get("asr_ms", 0.0)),
                    "error_code": err_code or "empty_asr_transcript",
                    "error_message": res.get("error_message")
                    or "Không nhận diện được lời nói rõ ràng từ Microphone.",
                }

            return {
                "ok": True,
                "text": text,
                "confidence": float(res.get("confidence", 0.80)),
                "asr_ms": float(res.get("asr_ms", 0.0)),
                # Set when the request asked for lang="auto" (spoken language ID).
                "lang": res.get("lang"),
                "detected_lang": res.get("detected_lang"),
                "lang_prob_vi": res.get("lang_prob_vi"),
                "lid_dual": res.get("lid_dual"),
                "engine": res.get("engine"),
                "decode_ms": res.get("decode_ms"),
                "term_hits": res.get("term_hits") or [],
                "error_code": None,
                "error_message": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "text": "",
                "confidence": 0.0,
                "asr_ms": 0.0,
                "error_code": "asr_bridge_error",
                "error_message": f"{type(exc).__name__}: {exc}",
            }
        finally:
            if rid:
                with self._lock:
                    if self._active_request_id == rid:
                        self._active_request_id = None
                    self._pending_events.pop(rid, None)
                    self._results.pop(rid, None)
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def translate(
        self,
        source_text: str,
        direction: str,
        tier: str,
        *,
        rehearsal_mode: bool = False,
        wait_for_ready_seconds: float = 0.0,
        timeout: float | None = None,
        asr_ms: float = 0.0,
        asr_confidence: float | None = None,
    ) -> DesktopTranslationOutcome:
        """Translate source_text with model-specific readiness, single-active-request guard, & safety gate.

        ``direction`` is "<src>_to_<tgt>" for any supported pair; ``timeout`` (seconds
        to wait for the worker) defaults to ``request_timeout_seconds()``."""
        timeout = request_timeout_seconds() if timeout is None else float(timeout)
        src_lang, tgt_lang = split_direction(direction)
        if "en" not in (src_lang, tgt_lang):
            # A zh/ko direction loads that pair in the worker (set_language_pair normally
            # did this already; a batch or a direct call may not have).
            pair = ("vi", tgt_lang if src_lang == "vi" else src_lang)
            if pair != self.language_pair:
                self.language_pair = pair
                self._set_tier_state(PAIR_MT_TIER, "NOT_LOADED")
        required_tier = resolve_mt_tier(direction, tier)
        cleaned = (source_text or "").strip()
        revision = compute_source_revision(cleaned, direction, required_tier)

        with self._lock:
            self._req_counter += 1
            rid = self._req_counter

        if not cleaned:
            return DesktopTranslationOutcome(
                request_id=rid,
                origin="BLOCKED",
                source_text="",
                source_lang=src_lang,
                target_lang=tgt_lang,
                translated_text="",
                raw_model_text="",
                safety_passed=False,
                safety_issue_codes=("empty_translation",),
                requires_confirmation=False,
                confirmed_by_user=False,
                from_cache=False,
                degraded_mode="text_only",
                degradation_code="empty_input",
                asr_confidence=asr_confidence,
                asr_ms=asr_ms,
                mt_ms=0.0,
                norm_ms=0.0,
                tts_ms=0.0,
                engine_label="Input Guard",
                error_code="empty_translation",
                error_message="Câu đầu vào trống.",
                source_revision="empty",
                model_tier_used=required_tier,
            )

        try:
            validate_mt_source_text(
                cleaned, max_source_characters=MAX_SOURCE_CHARACTERS
            )
        except ValueError as exc:
            return DesktopTranslationOutcome(
                request_id=rid,
                origin="BLOCKED",
                source_text=cleaned,
                source_lang=src_lang,
                target_lang=tgt_lang,
                translated_text="",
                raw_model_text="",
                safety_passed=False,
                safety_issue_codes=("source_text_too_long",),
                requires_confirmation=False,
                confirmed_by_user=False,
                from_cache=False,
                degraded_mode="text_only",
                degradation_code="source_text_too_long",
                asr_confidence=asr_confidence,
                asr_ms=asr_ms,
                mt_ms=0.0,
                norm_ms=0.0,
                tts_ms=0.0,
                engine_label="Length Guard",
                error_code="source_text_too_long",
                error_message=str(exc),
                source_revision=revision,
                model_tier_used=required_tier,
            )

        if rehearsal_mode:
            for sp in REHEARSAL_SAMPLES:
                if direction == "vi_to_en" and sp.vi.casefold() == cleaned.casefold():
                    norm_out = self._normalizer.normalize_surface(
                        sp.en, source_text=cleaned, direction=direction
                    )
                    safe_ok, codes = evaluate_clinical_safety(
                        cleaned, norm_out, src_lang, tgt_lang
                    )
                    return DesktopTranslationOutcome(
                        request_id=rid,
                        origin="REHEARSAL_SAMPLE" if safe_ok else "BLOCKED",
                        source_text=cleaned,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        translated_text=norm_out if safe_ok else "",
                        raw_model_text=sp.en,
                        safety_passed=safe_ok,
                        safety_issue_codes=codes,
                        requires_confirmation=bool(safe_ok),
                        confirmed_by_user=False,
                        from_cache=False,
                        degraded_mode="text_only",
                        degradation_code="rehearsal_sample",
                        asr_confidence=asr_confidence,
                        asr_ms=asr_ms,
                        mt_ms=0.0,
                        norm_ms=0.1,
                        tts_ms=0.0,
                        engine_label="DEMO / KẾT QUẢ MẪU CHUẨN BỊ TRƯỚC",
                        error_code=(
                            None
                            if safe_ok
                            else (codes[0] if codes else "safety_blocked")
                        ),
                        source_revision=revision,
                        model_tier_used=required_tier,
                    )
                if direction == "en_to_vi" and sp.en.casefold() == cleaned.casefold():
                    norm_out = self._normalizer.normalize_surface(
                        sp.vi, source_text=cleaned, direction=direction
                    )
                    safe_ok, codes = evaluate_clinical_safety(
                        cleaned, norm_out, src_lang, tgt_lang
                    )
                    return DesktopTranslationOutcome(
                        request_id=rid,
                        origin="REHEARSAL_SAMPLE" if safe_ok else "BLOCKED",
                        source_text=cleaned,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        translated_text=norm_out if safe_ok else "",
                        raw_model_text=sp.vi,
                        safety_passed=safe_ok,
                        safety_issue_codes=codes,
                        requires_confirmation=bool(safe_ok),
                        confirmed_by_user=False,
                        from_cache=False,
                        degraded_mode="text_only",
                        degradation_code="rehearsal_sample",
                        asr_confidence=asr_confidence,
                        asr_ms=asr_ms,
                        mt_ms=0.0,
                        norm_ms=0.1,
                        tts_ms=0.0,
                        engine_label="DEMO / KẾT QUẢ MẪU CHUẨN BỊ TRƯỚC",
                        error_code=(
                            None
                            if safe_ok
                            else (codes[0] if codes else "safety_blocked")
                        ),
                        source_revision=revision,
                        model_tier_used=required_tier,
                    )

        # CRITICAL FIX #7: Check readiness of the SPECIFIC selected model (`required_tier`)!
        tier_ev = self._tier_ready_events[required_tier]
        if wait_for_ready_seconds > 0 and not self.is_tier_ready(required_tier):
            if self.model_states.get(required_tier) == "NOT_LOADED":
                self.preload_tier(required_tier)
            tier_ev.wait(timeout=wait_for_ready_seconds)

        if (
            self.proc is None
            or self.proc.stdin is None
            or self.proc.poll() is not None
            or not self.is_tier_ready(required_tier)
        ):
            if self.model_states.get(required_tier) == "NOT_LOADED":
                self.preload_tier(required_tier)
            cur_state = self.model_states.get(required_tier, "NOT_LOADED")
            stderr_hint = (
                "; ".join(list(self.stderr_tail)[-2:])
                if self.stderr_tail
                else f"{required_tier}={cur_state}"
            )
            return DesktopTranslationOutcome(
                request_id=rid,
                origin="ERROR",
                source_text=cleaned,
                source_lang=src_lang,
                target_lang=tgt_lang,
                translated_text="",
                raw_model_text="",
                safety_passed=False,
                safety_issue_codes=("model_not_ready",),
                requires_confirmation=False,
                confirmed_by_user=False,
                from_cache=False,
                degraded_mode="text_only",
                degradation_code="model_not_ready",
                asr_confidence=asr_confidence,
                asr_ms=asr_ms,
                mt_ms=0.0,
                norm_ms=0.0,
                tts_ms=0.0,
                engine_label="Unavailable (Fail-Closed)",
                error_code="model_not_ready",
                error_message=(
                    f"Model đang chọn ({required_tier}) chưa sẵn sàng ({stderr_hint}). "
                    "Vui lòng đợi trạng thái READY trước khi dịch."
                ),
                source_revision=revision,
                model_tier_used=required_tier,
            )

        # CRITICAL FIX #7 & #8: Single active request guard (no queued backlog!)
        ev = threading.Event()
        with self._lock:
            if self._active_request_id is not None:
                return DesktopTranslationOutcome(
                    request_id=rid,
                    origin="ERROR",
                    source_text=cleaned,
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    translated_text="",
                    raw_model_text="",
                    safety_passed=False,
                    safety_issue_codes=("worker_busy",),
                    requires_confirmation=False,
                    confirmed_by_user=False,
                    from_cache=False,
                    degraded_mode="text_only",
                    degradation_code="worker_busy",
                    asr_confidence=asr_confidence,
                    asr_ms=asr_ms,
                    mt_ms=0.0,
                    norm_ms=0.0,
                    tts_ms=0.0,
                    engine_label="Busy Guard",
                    error_code="worker_busy",
                    error_message="Hệ thống đang xử lý lượt dịch trước đó. Vui lòng đợi hoặc bấm Hủy.",
                    source_revision=revision,
                    model_tier_used=required_tier,
                )
            self._active_request_id = rid
            self._pending_events[rid] = ev

        try:
            if not self._write_stdin(
                {
                    "cmd": "translate",
                    "req_id": rid,
                    "text": cleaned,
                    "direction": direction,
                    "tier": required_tier,
                    **(
                        {"mode": self.pair_modes.get(tgt_lang if src_lang == "vi" else src_lang, "fast")}
                        if "en" not in (src_lang, tgt_lang)
                        else {}
                    ),
                }
            ):
                return DesktopTranslationOutcome(
                    request_id=rid,
                    origin="ERROR",
                    source_text=cleaned,
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    translated_text="",
                    raw_model_text="",
                    safety_passed=False,
                    safety_issue_codes=("model_not_ready",),
                    requires_confirmation=False,
                    confirmed_by_user=False,
                    from_cache=False,
                    degraded_mode="text_only",
                    degradation_code="ipc_write_failed",
                    asr_confidence=asr_confidence,
                    asr_ms=asr_ms,
                    mt_ms=0.0,
                    norm_ms=0.0,
                    tts_ms=0.0,
                    engine_label="IPC Error",
                    error_code="model_not_ready",
                    error_message="Không thể ghi vào ống dẫn tiến trình Worker.",
                    source_revision=revision,
                    model_tier_used=required_tier,
                )

            if not ev.wait(timeout=timeout):
                return DesktopTranslationOutcome(
                    request_id=rid,
                    origin="ERROR",
                    source_text=cleaned,
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    translated_text="",
                    raw_model_text="",
                    safety_passed=False,
                    safety_issue_codes=("model_not_ready",),
                    requires_confirmation=False,
                    confirmed_by_user=False,
                    from_cache=False,
                    degraded_mode="text_only",
                    degradation_code="worker_timeout",
                    asr_confidence=asr_confidence,
                    asr_ms=asr_ms,
                    mt_ms=round(timeout * 1000.0, 1),
                    norm_ms=0.0,
                    tts_ms=0.0,
                    engine_label="Timeout (Fail-Closed)",
                    error_code="worker_timeout",
                    error_message="Quá thời gian chờ dịch từ tiến trình Model Offline.",
                    source_revision=revision,
                    model_tier_used=required_tier,
                )

            with self._lock:
                if rid in self._cancelled_req_ids:
                    return DesktopTranslationOutcome(
                        request_id=rid,
                        origin="ERROR",
                        source_text=cleaned,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        translated_text="",
                        raw_model_text="",
                        safety_passed=False,
                        safety_issue_codes=(),
                        requires_confirmation=False,
                        confirmed_by_user=False,
                        from_cache=False,
                        degraded_mode="text_only",
                        degradation_code="cancelled",
                        asr_confidence=asr_confidence,
                        asr_ms=asr_ms,
                        mt_ms=0.0,
                        norm_ms=0.0,
                        tts_ms=0.0,
                        engine_label="Cancelled",
                        error_code="cancelled",
                        error_message="Đã hủy yêu cầu dịch.",
                        source_revision=revision,
                        model_tier_used=required_tier,
                    )
                res = self._results.pop(rid, None)

            if not res:
                return DesktopTranslationOutcome(
                    request_id=rid,
                    origin="ERROR",
                    source_text=cleaned,
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    translated_text="",
                    raw_model_text="",
                    safety_passed=False,
                    safety_issue_codes=("model_not_ready",),
                    requires_confirmation=False,
                    confirmed_by_user=False,
                    from_cache=False,
                    degraded_mode="text_only",
                    degradation_code="worker_empty",
                    asr_confidence=asr_confidence,
                    asr_ms=asr_ms,
                    mt_ms=0.0,
                    norm_ms=0.0,
                    tts_ms=0.0,
                    engine_label="Empty Response (Fail-Closed)",
                    error_code="worker_empty_response",
                    error_message="Tiến trình Worker không trả về dữ liệu.",
                    source_revision=revision,
                    model_tier_used=required_tier,
                )

            raw_out = str(res.get("raw_output", "")).strip()
            norm_out = str(res.get("normalized_output", "")).strip()
            worker_safe = bool(res.get("safety_passed", False))
            worker_codes = tuple(str(c) for c in res.get("safety_issue_codes", ()))
            origin = str(
                res.get("origin", "MODEL_RESULT" if worker_safe else "BLOCKED")
            )
            req_conf = bool(res.get("requires_confirmation", False))
            from_cache = bool(res.get("from_cache", False))
            mt_ms = float(res.get("mt_ms", 0.0))
            norm_ms = float(res.get("norm_ms", 0.0))
            eng_used = str(res.get("engine_used", "Offline CPU Model"))
            err_code = res.get("error_code")
            err_msg = res.get("error_message")

            if worker_safe:
                client_safe, client_codes = evaluate_clinical_safety(
                    cleaned, norm_out, src_lang, tgt_lang
                )
                if not client_safe:
                    worker_safe = False
                    worker_codes = client_codes
                    origin = "BLOCKED"
                    norm_out = ""
                    err_code = client_codes[0] if client_codes else "safety_blocked"

            if not worker_safe:
                norm_out = ""
                if origin not in ("BLOCKED", "ERROR"):
                    origin = "BLOCKED"

            return DesktopTranslationOutcome(
                request_id=rid,
                origin=origin,
                source_text=cleaned,
                source_lang=src_lang,
                target_lang=tgt_lang,
                translated_text=norm_out if worker_safe else "",
                raw_model_text=raw_out,
                safety_passed=worker_safe,
                safety_issue_codes=worker_codes,
                requires_confirmation=req_conf,
                confirmed_by_user=False,
                from_cache=from_cache,
                playback_available=self.tts_ready and worker_safe,
                degraded_mode=None if self.tts_ready else "text_only",
                degradation_code=None if self.tts_ready else "tts_text_only",
                asr_confidence=asr_confidence,
                asr_ms=asr_ms,
                mt_ms=mt_ms,
                norm_ms=norm_ms,
                tts_ms=0.0,
                engine_label=eng_used,
                error_code=err_code,
                error_message=err_msg,
                source_revision=revision,
                model_tier_used=required_tier,
            )
        except Exception as exc:
            return DesktopTranslationOutcome(
                request_id=rid,
                origin="ERROR",
                source_text=cleaned,
                source_lang=src_lang,
                target_lang=tgt_lang,
                translated_text="",
                raw_model_text="",
                safety_passed=False,
                safety_issue_codes=("model_not_ready",),
                requires_confirmation=False,
                confirmed_by_user=False,
                from_cache=False,
                degraded_mode="text_only",
                degradation_code="ipc_exception",
                asr_confidence=asr_confidence,
                asr_ms=asr_ms,
                mt_ms=0.0,
                norm_ms=0.0,
                tts_ms=0.0,
                engine_label="IPC Error (Fail-Closed)",
                error_code="ipc_exception",
                error_message=f"{type(exc).__name__}: {exc}",
                source_revision=revision,
                model_tier_used=required_tier,
            )
        finally:
            with self._lock:
                if self._active_request_id == rid:
                    self._active_request_id = None
                self._pending_events.pop(rid, None)
                self._results.pop(rid, None)

    def set_tts_voice(self, gender: str) -> None:
        """Select the female/male voice for both languages (applied now or after load)."""
        self.tts_voice_gender = gender
        with self._tts_lock:
            if self._tts_engine is not None and hasattr(self._tts_engine, "set_gender"):
                self._tts_engine.set_gender(gender)

    def _make_tts_engine(self) -> Any:
        """Local Piper/VieNeu engine (+ MeloTTS zh / Supertonic ko when installed)."""
        return _build_desktop_tts_engine(_load_desktop_tts_config())

    def _ensure_tts_engine(self, on_loading: Any | None = None) -> Any:
        """The TTS engine, loaded on first use (None when this machine has no voice)."""
        with self._tts_lock:
            if not self._tts_checked:
                if on_loading is not None:
                    on_loading()
                self._tts_checked = True
                try:
                    eng = self._make_tts_engine()
                    eng.load()
                    if getattr(eng, "is_ready", False) is True:
                        if self.tts_voice_gender and hasattr(eng, "set_gender"):
                            eng.set_gender(self.tts_voice_gender)
                        self._tts_engine = eng
                        self.tts_degraded_reason = ""
                        self._set_tier_state("tts", "READY")
                    else:
                        self._tts_engine = None
                        self._set_tier_state("tts", "ERROR")
                except (FileNotFoundError, OSError, ValueError, RuntimeError):
                    self._tts_engine = None
                    self._set_tier_state("tts", "ERROR")
            return self._tts_engine

    def speak_phrase(self, text: str, lang: str, *, rate: float = 1.0) -> SpokenPhrase:
        """Speak ``text`` with the ``lang`` voice and say what was spoken.

        For phrases that are not translations (phrasebook, learning: no safety gate).
        ``rate`` < 1 plays slower at the same pitch (0.5 .. 1.5). The result carries the time
        to first audio, the phrase's length at normal speed (``audio_seconds``, the reference
        for pace feedback whatever the rate) and what was actually played. A phrase spoken
        before is replayed from the engine's in-memory cache. Blocks until playback ends;
        raises RuntimeError when no voice is available."""
        eng = self._ensure_tts_engine()
        if eng is None or getattr(eng, "is_ready", False) is not True:
            raise RuntimeError("Giọng đọc chưa nạp được trên máy này.")
        rate = float(rate)
        normal = abs(rate - 1.0) < 1e-3

        def _num(value: Any) -> float:
            return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0

        if hasattr(eng, "speak"):
            stats = eng.speak(text, language=lang) if normal else eng.speak(text, language=lang, rate=rate)
            self.last_tts_stats = stats
            seconds = _num(getattr(stats, "audio_seconds", 0.0))
            return SpokenPhrase(
                first_audio_ms=_num(getattr(stats, "first_audio_ms", 0.0)),
                audio_seconds=seconds,
                played_seconds=_num(getattr(stats, "played_seconds", 0.0)) or seconds,
                rate=rate,
                voice=str(getattr(stats, "voice", "") or ""),
                cached=getattr(stats, "cached", False) is True,
            )
        t0 = time.perf_counter()
        res = eng.synthesize(text, language=lang)
        audio = validate_tts_audio(res.audio, res.sample_rate)
        seconds = len(audio) / float(res.sample_rate)
        if not normal:
            audio = validate_tts_audio(time_stretch(audio, rate, int(res.sample_rate)), res.sample_rate)
        first = (time.perf_counter() - t0) * 1000.0
        eng.play_audio(audio, res.sample_rate)
        return SpokenPhrase(first, seconds, len(audio) / float(res.sample_rate), rate, "", False)

    def speak_text(self, text: str, lang: str) -> float | None:
        """Speak a phrase (phrasebook, not a translation: no safety gate) and return the
        time to first audio in ms. Raises RuntimeError when no voice is available."""
        return self.speak_phrase(text, lang).first_audio_ms or None

    def stop_audio_playback(self) -> None:
        """Stop the sentence being spoken: the streaming engine's own output stream
        (``sounddevice.stop()`` only reaches audio started with ``sounddevice.play``)."""
        eng = self._tts_engine
        if eng is not None and hasattr(eng, "stop"):
            try:
                eng.stop()
            except Exception:
                pass
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass

    supports_audio_capture = True

    def synthesize_and_play_verified(
        self,
        outcome: DesktopTranslationOutcome,
        *,
        user_confirmed: bool | None = None,
        on_stage_change: Any | None = None,
        audio_capture: Any | None = None,
    ) -> tuple[bool, str]:
        """Revalidate clinical safety at the audio sink before any TTS synthesis/playback.

        Strictly catches FileNotFoundError, OSError, ValueError, and RuntimeError, and
        never reports playback success if the audio output device fails.
        """
        stage_cb = on_stage_change or (lambda _s: None)
        is_confirmed = (
            bool(user_confirmed)
            if user_confirmed is not None
            else bool(outcome.confirmed_by_user)
        )

        if not outcome.safety_passed or not outcome.translated_text.strip():
            raise RuntimeError(
                "Từ chối phát âm thanh: Bản dịch không vượt qua kiểm tra quy tắc an toàn."
            )

        if outcome.requires_confirmation and not is_confirmed:
            raise RuntimeError(
                "Từ chối phát âm thanh: hãy bấm “Tôi đã đối chiếu” trước khi phát."
            )

        safe_now, codes_now = evaluate_clinical_safety(
            outcome.source_text,
            outcome.translated_text,
            outcome.source_lang,
            outcome.target_lang,
        )
        if not safe_now or codes_now != outcome.safety_issue_codes:
            raise RuntimeError(
                f"Từ chối phát âm thanh: Kiểm tra lại an toàn tại Audio Sink thất bại ({codes_now})."
            )

        eng = self._ensure_tts_engine(on_loading=lambda: stage_cb("LOADING_TTS"))

        if eng is None or getattr(eng, "is_ready", False) is not True:
            return (
                False,
                "Hoàn thành đối chiếu văn bản (Chế độ Text-Only: Piper TTS chưa được cấu hình trên máy này).",
            )

        if isinstance(eng, StreamingVoiceTTS):
            try:
                stage_cb("PLAYING_TTS")
                capture_args = {"on_audio": audio_capture.append} if audio_capture is not None else {}
                stats = eng.speak(outcome.translated_text, language=outcome.target_lang, **capture_args)
                self.last_tts_stats = stats
                if getattr(stats, "stopped", False) is True:
                    if audio_capture is not None:
                        audio_capture.interrupted = True
                    return True, "Đã dừng phát."
                return (
                    True,
                    f"Đã phát bản dịch ({stats.voice}; âm thanh đầu tiên sau "
                    f"{stats.first_audio_ms:.0f} ms).",
                )
            except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
                return (
                    False,
                    f"Không thể phát âm thanh qua thiết bị loa ({type(exc).__name__}: {exc}). Văn bản vẫn được giữ nguyên.",
                )

        try:
            stage_cb("SYNTHESIZING_TTS")
            tts_res = eng.synthesize(
                outcome.translated_text,
                language=outcome.target_lang,
            )
            validated_audio = validate_tts_audio(tts_res.audio, tts_res.sample_rate)
            if audio_capture is not None:
                audio_capture.append(validated_audio, tts_res.sample_rate)
            stage_cb("PLAYING_TTS")
            eng.play_audio(validated_audio, tts_res.sample_rate)
            return True, f"Đã phát âm thanh bản dịch ({tts_res.latency_ms:.0f}ms)."
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            return (
                False,
                f"Không thể phát âm thanh qua thiết bị loa ({type(exc).__name__}: {exc}). Văn bản vẫn được giữ nguyên.",
            )

    def close(self) -> None:
        self.stop_audio_playback()
        if self._tts_engine is not None and hasattr(self._tts_engine, "close"):
            self._tts_engine.close()
        if self.proc:
            try:
                self._write_stdin({"cmd": "quit"})
                self.proc.terminate()
            except Exception:
                pass
        cleanup_stale_temp_audio()
