"""
MediVoice Edge — ASR Engine Module
Automatic Speech Recognition for Vietnamese and English medical speech.

Pipeline Stage 2: Clean Audio → Transcribed Text

Models:
- Vietnamese: PhoWhisper-small fine-tuned on audited VietMed + ViMedCSS train data
- English: Distil-Whisper-Small.en; Eka remains evaluation-only

This module currently performs utterance-level PyTorch inference. Streaming and
QNN deployment remain separate, measured milestones.
"""

import logging
import math
import os
import re
import time
import unicodedata
import numpy as np
from math import gcd
from numbers import Integral, Real
from typing import Optional, Dict
from dataclasses import dataclass

from .audio_frontend import validate_audio_input
from .generation_guard import require_completed_whisper_batch

logger = logging.getLogger(__name__)

BASE_MODEL_REVISIONS = {
    "vinai/PhoWhisper-small": "a86b604c346caf7148c37512eafe783a16420adb",
    "distil-whisper/distil-small.en": "9e4a67ca4569c30be43a3fe7fba1621e504f0093",
}
SUPPORTED_ASR_LANGUAGES = {"vi", "en"}
WHISPER_MAX_INPUT_DURATION_SECONDS = 30.0
DEFAULT_ASR_MAX_NEW_TOKENS = 225

# Generic clean-ups only. Sentence-specific rewrites fitted to the organizers' 100 sample
# clips and to old medical dev sets ("hẹn cuối là thứ sáu", "di jose" -> DiGeorge, ...) were
# removed on 13/11/2026: they cannot help unseen test sentences (BTC VI->EN BLEU before/after:
# docs/submission/ASR_RESULTS_2026-11.md). Drug names are corrected generically by
# src/pipeline/medical_terms (correct_asr_terms).
_VI_ASR_REPLACEMENTS = (
    (re.compile(r"(?i)\bunk\b"), ""),  # Whisper/transducer unknown-token marker
    (re.compile(r"(?i)\b(?:ờ+|à+)\b"), ""),  # hesitation fillers
)

_EN_ASR_REPLACEMENTS = (
    (re.compile(r"(?i)\b(\d+)\s*m\s*g\b"), r"\1mg"),  # "500 m g" -> "500mg"
)


_VI_QUESTION_END_PARTICLES = ("không", "chưa", "hả", "nhỉ", "chứ", "nào", "gì", "ai", "mấy", "sao", "à")
_VI_QUESTION_END_PHRASES = (
    "bao giờ", "bao lâu", "bao nhiêu", "ở đâu", "đi đâu", "đâu vậy",
    "phải không", "đúng không", "được không", "mấy giờ",
)
_VI_QUESTION_START_PHRASES = (
    "bao lâu", "bao nhiêu", "khi nào", "tại sao", "vì sao", "làm sao", "mấy giờ", "ở đâu", "có phải",
)
_VI_NOT_QUESTION_ENDINGS = ("không sao", "không có gì", "chẳng sao", "nào đó")
# 28/11/2026 rules (MEDIVOICE_VI_QUESTION_RULES=legacy switches them off). Measured on gold
# sentences with the punctuation removed, rules derived on a dev half and checked on the rest
# (docs/submission/ASR_RESULTS_2026-11.md, section 28/11).
# Trailing words that do not change the sentence type: "... không ạ", "... gì vậy", "... bao lâu rồi".
_VI_SOFTENERS = ("ạ", "vậy", "thế", "đây", "đấy", "rồi", "nữa")
# Words that may precede a bare "không" / "chưa" ANSWER: "Dạ không.", "Tôi thì chưa ạ.".
_VI_ANSWER_LEAD = frozenset(
    "dạ vâng thưa ừ ừm à ờ ồ ôi thì là chắc vẫn cũng tôi em cháu con mình bác sĩ anh chị ông bà cô chú".split()
)
_VI_WH_FINAL = ("gì", "ai", "nào", "đâu", "sao", "mấy")
_VI_FIRST_PERSON = ("tôi", "tớ", "mình", "tao")
_VI_FIRST_PERSON_PLURAL = ("chúng tôi", "chúng tớ", "chúng mình", "bọn tôi")
# After "mấy": "mấy hôm nay", "mấy cái này", "mấy người đó", "có mấy viên thôi" (= a few, these).
_VI_MAY_INDEFINITE_AFTER = frozenset("nay này đó kia ấy đấy nọ khi cũng thôi mà thì".split())


def _vi_negated(words: list[str], idx: int, window: int = 6) -> bool:
    """A negator within ``window`` words before ``idx``. "không" that closes a "có ... không"
    yes/no question ("bác có đau không đau ở chỗ nào") is a question particle, not a negator."""
    for k in range(max(0, idx - window), idx):
        word = words[k]
        if word in ("chẳng", "chả", "chưa", "đừng"):
            return True
        if word == "không" and "có" not in words[max(0, k - 4):k]:
            return True
    return False


def _vi_find(words: list[str], phrase: tuple[str, ...]) -> list[int]:
    n = len(phrase)
    return [i for i in range(len(words) - n + 1) if tuple(words[i:i + n]) == phrase]


def _vi_is_question_legacy(words: list[str]) -> bool:
    joined = " ".join(words)
    if any(joined.endswith(phrase) for phrase in _VI_NOT_QUESTION_ENDINGS):
        return False
    which_mid = "nào" in words[1:-1] and "cũng" not in words and words[0] not in ("không", "chẳng", "chưa")
    return bool(
        words[-1] in _VI_QUESTION_END_PARTICLES
        or any(joined.endswith(phrase) for phrase in _VI_QUESTION_END_PHRASES)
        or any(joined.startswith(phrase) for phrase in _VI_QUESTION_START_PHRASES)
        or which_mid
    )


def _vi_is_question(words: list[str]) -> bool:
    """Lexical question test on the normalised words of ONE sentence (see
    restore_vi_question_mark). On top of the legacy cues:

    * trailing softeners are ignored ("có được không ạ", "ai vậy", "bao lâu rồi");
    * a bare "không" / "chưa" is an answer, not a question ("Dạ không.", "Chưa ạ.");
    * negative polarity is a statement ("không ... gì / ai / nào / đâu", "chưa bao giờ");
    * quantity questions anywhere ("hết bao nhiêu tiền", "mất mấy tiếng", "học mấy năm rồi"),
      except first-person statements ("tôi đau mấy ngày rồi") and "mấy hôm nay" (= these days);
    * "A hay là B" alternatives.
    """
    joined = " ".join(words)
    if any(joined.endswith(phrase) for phrase in _VI_NOT_QUESTION_ENDINGS):
        return False
    n = len(words)
    while n > 1 and words[n - 1] in _VI_SOFTENERS:
        n -= 1
    core = words[:n]
    core_joined = " ".join(core)
    if n < len(words) and any(core_joined.endswith(phrase) for phrase in _VI_NOT_QUESTION_ENDINGS):
        return False
    last = core[-1]
    if last in ("không", "chưa"):
        bare_answer = all(w in _VI_ANSWER_LEAD for w in core[:-1]) or (len(core) >= 2 and core[-2] == "là")
        return not bare_answer
    if any(joined.startswith(phrase) for phrase in _VI_QUESTION_START_PHRASES):
        return True
    end_phrase = next(
        (p for p in _VI_QUESTION_END_PHRASES if core_joined.endswith(p) or joined.endswith(p)), None
    )
    if (last in _VI_WH_FINAL or end_phrase is not None) and core[0] != "sao":
        at = len(core) - (len(end_phrase.split()) if end_phrase and core_joined.endswith(end_phrase) else 1)
        if _vi_negated(core, at):
            return False
    if last in _VI_QUESTION_END_PARTICLES or end_phrase is not None:
        return True
    if "cũng" not in words and words[0] not in ("không", "chẳng", "chưa"):
        for i in range(1, len(words) - 1):
            if words[i] == "nào" and not _vi_negated(words, i) and words[i + 1] != "đó":
                return True
    for phrase in (("bao", "nhiêu"), ("bao", "lâu")):
        for i in _vi_find(core, phrase):
            after = core[i + 2] if i + 2 < len(core) else ""
            if _vi_negated(core, i, 3) or (i > 0 and core[i - 1] == "biết") or after in ("cũng", "nay"):
                continue
            if "bấy nhiêu" not in core_joined:
                return True
    if core[0] not in _VI_FIRST_PERSON and not core_joined.startswith(_VI_FIRST_PERSON_PLURAL):
        for i in _vi_find(core, ("mấy",)):
            tail = core[i + 1:]
            if 1 <= len(tail) <= 4 and not (set(tail) & _VI_MAY_INDEFINITE_AFTER) and not _vi_negated(core, i, 3):
                return True
    for i in _vi_find(core, ("hay", "là")):
        if i >= 1 and not _vi_negated(core, i) and not ({"đều", "cũng"} & set(core[i:])):
            return True
    return False


def restore_vi_question_mark(text: str) -> str:
    """PhoWhisper ends every utterance with '.', and the transducers emit no punctuation at
    all, so questions reach MT as statements.

    Vietnamese marks questions lexically (final particles such as "không",
    "chưa", "à", question words "nào", "bao lâu", "mấy giờ"), which lets the
    terminal mark be restored without a punctuation model. Legacy rules: 33 of 35 questions
    of the organizers' 100 VI samples, no statement flipped. The 28/11/2026 rules
    (:func:`_vi_is_question`) keep that and, on 509 held-out gold sentences
    (``scripts/eval_asr.py qmark``), raise recall 0.856 -> 0.952 and precision 0.922 -> 0.937.
    "A hay B" without "là" is still left alone ("hay" is ambiguous).
    """
    stripped = text.rstrip()
    if not stripped or stripped.endswith("?"):
        return text
    core = stripped.rstrip(" .!").strip()
    legacy = os.environ.get("MEDIVOICE_VI_QUESTION_RULES", "").strip().lower() == "legacy"
    # Punctuated engines (Whisper) may return several sentences: only the last one decides.
    last_sentence = core if legacy else (re.split(r"[.!?…]+\s+", core)[-1] or core)
    words = re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", last_sentence).casefold()).split()
    if not words:
        return text
    if _vi_is_question_legacy(words) if legacy else _vi_is_question(words):
        return core + "?"
    return text


def post_process_asr_transcript(text: str, language: str) -> str:
    """Apply deterministic clinical phonetic & dosage normalization to ASR output."""
    if not text:
        return text
    # Before filler removal: the question particle "à" is also stripped as a filler.
    out = restore_vi_question_mark(text) if language == "vi" else text
    replacements = _VI_ASR_REPLACEMENTS if language == "vi" else _EN_ASR_REPLACEMENTS
    for pattern, target in replacements:
        out = pattern.sub(target, out)
    return re.sub(r"\s+", " ", out).strip()


def validate_asr_audio_window(
    audio: np.ndarray,
    sample_rate: int,
    max_duration_seconds: float,
) -> np.ndarray:
    """Validate audio and reject input beyond one Whisper feature window."""
    value = validate_audio_input(audio, sample_rate)
    duration_seconds = len(value) / sample_rate
    if duration_seconds > max_duration_seconds:
        raise ValueError(
            f"ASR audio has {len(value)} samples ({duration_seconds:.3f}s); "
            f"limit is {max_duration_seconds:.3f}s. "
            "Refusing silent Whisper truncation."
        )
    return value


@dataclass
class ASRResult:
    """Result from ASR inference."""
    text: str
    language: str           # "vi" or "en"
    confidence: float       # uncalibrated sequence token probability proxy
    latency_ms: float       # Inference time in milliseconds
    is_code_switched: bool  # Contains mixed VI/EN


class ASREngine:
    """
    Automatic Speech Recognition engine with dual-language support.

    Vietnamese uses multilingual PhoWhisper; English uses Distil-Whisper.en.
    The returned confidence is explicitly not a calibrated clinical score.
    """

    def __init__(
        self,
        vi_model_path: str = "models/asr/phowhisper-small-medical",
        en_model_path: str = "models/asr/distil-whisper-en",
        device: str = "auto",
        use_onnx: bool = False,
        languages: tuple[str, ...] = ("vi", "en"),
        allow_base_fallback: bool = False,
        max_input_duration_seconds: float = WHISPER_MAX_INPUT_DURATION_SECONDS,
        max_new_tokens: int = DEFAULT_ASR_MAX_NEW_TOKENS,
        backend: str = "transformers",
        cpu_threads: int = 0,
    ):
        if backend not in ("transformers", "ct2"):
            raise ValueError("backend must be 'transformers' or 'ct2'")
        if (
            isinstance(max_input_duration_seconds, bool)
            or not isinstance(max_input_duration_seconds, Real)
            or not math.isfinite(float(max_input_duration_seconds))
            or not (
                0.0
                < float(max_input_duration_seconds)
                <= WHISPER_MAX_INPUT_DURATION_SECONDS
            )
        ):
            raise ValueError(
                "max_input_duration_seconds must be finite and in "
                f"(0, {WHISPER_MAX_INPUT_DURATION_SECONDS}]"
            )
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, Integral)
            or int(max_new_tokens) <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer")
        if (
            not isinstance(languages, (tuple, list))
            or not languages
            or any(
                not isinstance(language, str)
                or language not in SUPPORTED_ASR_LANGUAGES
                for language in languages
            )
            or len(set(languages)) != len(languages)
        ):
            raise ValueError("languages must be unique values from {'vi', 'en'}")
        self.vi_model_path = vi_model_path
        self.en_model_path = en_model_path
        self.device = device
        self.use_onnx = use_onnx
        self.languages = tuple(languages)
        self.allow_base_fallback = allow_base_fallback
        self.max_input_duration_seconds = float(max_input_duration_seconds)
        self.max_new_tokens = int(max_new_tokens)
        self.backend = backend
        self.cpu_threads = int(cpu_threads)
        self.models: Dict[str, object] = {}
        self.processors: Dict[str, object] = {}
        self.loaded_model_paths: Dict[str, str] = {}
        self._is_loaded = False

    @property
    def is_ready(self) -> bool:
        required = set(self.languages)
        return (
            self._is_loaded
            and required.issubset(self.models)
            and required.issubset(self.processors)
            and required.issubset(self.loaded_model_paths)
            and all(self.models[language] is not None for language in required)
            and all(
                self.processors[language] is not None
                for language in required
            )
            and all(
                isinstance(self.loaded_model_paths[language], str)
                and bool(self.loaded_model_paths[language])
                for language in required
            )
        )

    def _require_ready(self) -> None:
        if not self.is_ready:
            raise RuntimeError(
                "ASR engine is not ready; call load() and verify all "
                "configured language models"
            )

    @staticmethod
    def _to_whisper_rate(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
        """Whisper feature extractors require mono 16 kHz input."""
        value = validate_audio_input(audio, sample_rate)
        if sample_rate == 16000:
            return value, sample_rate
        from scipy.signal import resample_poly

        common = gcd(int(sample_rate), 16000)
        return resample_poly(value, 16000 // common, int(sample_rate) // common).astype(np.float32), 16000

    def _validated_whisper_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> tuple[np.ndarray, int]:
        value = validate_asr_audio_window(
            audio,
            sample_rate,
            self.max_input_duration_seconds,
        )
        if sample_rate == 16000:
            return value, sample_rate
        from scipy.signal import resample_poly

        common = gcd(int(sample_rate), 16000)
        resampled = resample_poly(
            value,
            16000 // common,
            int(sample_rate) // common,
        ).astype(np.float32)
        return resampled, 16000

    def load(self):
        """Load ASR models for both languages."""
        if self.is_ready:
            logger.info("ASR engines already ready; skipping reload")
            return
        self._is_loaded = False
        if self.backend == "ct2":
            self._load_ct2()
            return
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        resolved_device = self.device
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading ASR models on device: {resolved_device}")
        staged_processors: Dict[str, object] = {}
        staged_models: Dict[str, object] = {}
        staged_model_paths: Dict[str, str] = {}

        def load_candidate(path: str, revision: Optional[str]):
            processor = AutoProcessor.from_pretrained(
                path,
                revision=revision,
            )
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                path,
                revision=revision,
                torch_dtype=(
                    torch.float16
                    if resolved_device == "cuda"
                    else torch.float32
                ),
                low_cpu_mem_usage=True,
            ).to(resolved_device)
            model.eval()
            return processor, model

        # Try loading fine-tuned models, fall back to base models
        for lang, model_path, fallback in [
            ("vi", self.vi_model_path, "vinai/PhoWhisper-small"),
            ("en", self.en_model_path, "distil-whisper/distil-small.en"),
        ]:
            if lang not in self.languages:
                continue
            try:
                logger.info(f"Loading ASR [{lang}] from: {model_path}")
                revision = BASE_MODEL_REVISIONS.get(model_path)
                processor, model = load_candidate(
                    model_path,
                    revision,
                )
                loaded_path = model_path
            except Exception as e:
                if not self.allow_base_fallback:
                    raise RuntimeError(
                        f"Failed to load configured ASR checkpoint for {lang}: {model_path}. "
                        "Base fallback is disabled to prevent silently evaluating the wrong model."
                    ) from e
                logger.warning(
                    f"Failed to load fine-tuned ASR [{lang}]: {e}. "
                    f"Falling back to: {fallback}"
                )
                revision = BASE_MODEL_REVISIONS[fallback]
                processor, model = load_candidate(
                    fallback,
                    revision,
                )
                loaded_path = fallback

            staged_processors[lang] = processor
            staged_models[lang] = model
            staged_model_paths[lang] = loaded_path

        self.device = resolved_device
        self.processors = staged_processors
        self.models = staged_models
        self.loaded_model_paths = staged_model_paths
        self._is_loaded = True
        logger.info("ASR engines loaded successfully (VI + EN)")

    def _load_ct2(self) -> None:
        """Load CTranslate2 int8 Whisper exports through faster-whisper."""
        from pathlib import Path

        from faster_whisper import WhisperModel

        staged: Dict[str, object] = {}
        paths: Dict[str, str] = {}
        for lang, model_path in (("vi", self.vi_model_path), ("en", self.en_model_path)):
            if lang not in self.languages:
                continue
            if not (Path(model_path) / "model.bin").is_file():
                raise RuntimeError(
                    f"Missing CTranslate2 ASR model for {lang}: {model_path}. "
                    "Run scripts/convert_ct2_models.py first."
                )
            logger.info(f"Loading ASR [{lang}] (CTranslate2 int8) from: {model_path}")
            staged[lang] = WhisperModel(
                model_path, device="cpu", compute_type="int8", cpu_threads=self.cpu_threads
            )
            paths[lang] = model_path
        self.device = "cpu"
        self.models = staged
        # faster-whisper bundles feature extraction and tokenization.
        self.processors = dict(staged)
        self.loaded_model_paths = paths
        self._is_loaded = True
        logger.info("ASR engines loaded successfully (CTranslate2 int8)")

    def _transcribe_ct2(self, audio: np.ndarray, language: str) -> tuple[str, float]:
        segments, _ = self.models[language].transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
            max_new_tokens=self.max_new_tokens,
        )
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not segments:
            return text, 0.0
        mean_logprob = sum(segment.avg_logprob for segment in segments) / len(segments)
        return text, min(1.0, max(0.0, math.exp(mean_logprob)))

    def quantize_for_cpu_int8(self) -> bool:
        """Apply dynamic INT8 linear quantization to loaded CPU ASR models."""
        if not self.is_ready or self.device != "cpu" or self.backend == "ct2":
            return False
        import warnings
        import torch

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for lang, model in list(self.models.items()):
                self.models[lang] = torch.ao.quantization.quantize_dynamic(
                    model, {torch.nn.Linear}, dtype=torch.qint8
                )
        logger.info("Applied dynamic INT8 linear quantization to ASR models on CPU")
        return True

    def detect_language(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Detect whether the audio contains Vietnamese or English speech.

        Uses Whisper's built-in language detection capability.
        Fails closed if detection cannot be completed reliably.

        Args:
            audio: Audio signal (float32, normalized)
            sample_rate: Sample rate in Hz

        Returns:
            Language code: "vi" or "en"
        """
        self._require_ready()
        audio, sample_rate = self._validated_whisper_audio(audio, sample_rate)

        if self.backend == "ct2":
            try:
                model = self.models.get("vi", list(self.models.values())[0])
                _, _, probs = model.detect_language(audio)
                scores = dict(probs)
                vi_p, en_p = float(scores.get("vi", 0.0)), float(scores.get("en", 0.0))
                if not (math.isfinite(vi_p) and math.isfinite(en_p)) or vi_p == en_p:
                    raise RuntimeError("Whisper language detection is ambiguous")
                return "vi" if vi_p > en_p else "en"
            except Exception as exc:
                raise RuntimeError(
                    "Language detection failed; refusing implicit fallback"
                ) from exc

        try:
            import torch
            # Language detection requires a multilingual Whisper checkpoint;
            # the English-only Distil-Whisper model cannot provide VI logits.
            processor = self.processors.get("vi", list(self.processors.values())[0])
            model = self.models.get("vi", list(self.models.values())[0])

            processed = processor(
                audio,
                sampling_rate=sample_rate,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_features = processed.input_features.to(self.device)

            with torch.no_grad():
                # Use Whisper's language detection
                decoder_input_ids = torch.tensor(
                    [[model.config.decoder_start_token_id]]
                ).to(self.device)
                outputs = model(
                    input_features=input_features,
                    decoder_input_ids=decoder_input_ids
                )
                # Get language token probabilities
                logits = outputs.logits[0, 0]

            # Check if Vietnamese or English has higher probability
            # Whisper language tokens: <|vi|> and <|en|>
            tokenizer = processor.tokenizer
            vi_token = tokenizer.convert_tokens_to_ids("<|vi|>")
            en_token = tokenizer.convert_tokens_to_ids("<|en|>")

            if vi_token is None or en_token is None or vi_token == en_token:
                raise RuntimeError(
                    "Whisper tokenizer lacks distinct VI/EN language tokens"
                )
            vi_logit = float(logits[vi_token].item())
            en_logit = float(logits[en_token].item())
            if not math.isfinite(vi_logit) or not math.isfinite(en_logit):
                raise RuntimeError("Whisper returned non-finite language logits")
            if vi_logit == en_logit:
                raise RuntimeError("Whisper language detection is ambiguous")
            detected = "vi" if vi_logit > en_logit else "en"
            logger.debug(
                "Language detection: VI=%.3f, EN=%.3f → %s",
                vi_logit,
                en_logit,
                detected,
            )
            return detected
        except Exception as exc:
            raise RuntimeError(
                "Language detection failed; refusing implicit fallback"
            ) from exc

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        sample_rate: int = 16000
    ) -> ASRResult:
        """
        Transcribe audio to text.

        Args:
            audio: Audio signal (float32, normalized to [-1, 1])
            language: Force language ("vi" or "en"). Auto-detect if None.
            sample_rate: Sample rate in Hz

        Returns:
            ASRResult with transcribed text and metadata
        """
        self._require_ready()

        start_time = time.perf_counter()

        audio, sample_rate = self._validated_whisper_audio(audio, sample_rate)

        # Step 1: Detect language if not specified
        if language is None:
            language = self.detect_language(audio, sample_rate)
        if (
            language not in self.languages
            or language not in self.models
            or language not in self.processors
        ):
            raise ValueError(f"Unsupported ASR language: {language}")

        if self.backend == "ct2":
            transcription, confidence = self._transcribe_ct2(audio, language)
            transcription = post_process_asr_transcript(transcription, language)
            latency_ms = (time.perf_counter() - start_time) * 1000
            is_code_switched = self._detect_code_switching(transcription, language)
            logger.info(
                "ASR complete language=%s transcript_chars=%d "
                "confidence=%.2f latency_ms=%.0f code_switched=%s",
                language,
                len(transcription),
                confidence,
                latency_ms,
                is_code_switched,
            )
            return ASRResult(
                text=transcription,
                language=language,
                confidence=confidence,
                latency_ms=latency_ms,
                is_code_switched=is_code_switched,
            )

        # Step 2: Select appropriate model
        model = self.models[language]
        processor = self.processors[language]

        # Step 3: Preprocess audio
        import torch
        processed = processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_features = processed.input_features.to(self.device)

        # Step 4: Generate transcription
        grad_ctx = getattr(torch, "inference_mode", torch.no_grad)
        with grad_ctx():
            generate_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "num_beams": 1,           # Greedy for speed
                "do_sample": False,
                "use_cache": True,
                "return_dict_in_generate": True,
                "output_scores": True,
            }
            if "attention_mask" in processed:
                generate_kwargs["attention_mask"] = processed.attention_mask.to(self.device)

            # Set language for Whisper
            if hasattr(processor, 'tokenizer'):
                forced_decoder_ids = processor.get_decoder_prompt_ids(
                    language=language, task="transcribe"
                )
                if forced_decoder_ids:
                    generate_kwargs["forced_decoder_ids"] = forced_decoder_ids

            outputs = model.generate(input_features, **generate_kwargs)

        # Step 5: Decode tokens to text
        require_completed_whisper_batch(
            outputs.sequences[:1],
            processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
            generation_steps=len(outputs.scores) if getattr(outputs, "scores", None) else None,
            max_new_tokens=self.max_new_tokens,
            max_target_positions=getattr(
                getattr(model, "config", None), "max_target_positions", None
            ),
            contexts=["ASR generation"],
        )
        transcription = processor.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )[0].strip()
        transcription = post_process_asr_transcript(transcription, language)

        # Step 6: Calculate confidence (average token probability)
        confidence = 0.0
        if hasattr(outputs, 'scores') and outputs.scores:
            transitions = model.compute_transition_scores(
                outputs.sequences,
                outputs.scores,
                normalize_logits=True,
            )
            if transitions.numel():
                confidence = float(transitions.mean().exp().item())
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise RuntimeError(
                "ASR confidence proxy must be finite and in [0, 1]"
            )

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Step 7: Detect code-switching
        is_code_switched = self._detect_code_switching(transcription, language)

        result = ASRResult(
            text=transcription,
            language=language,
            confidence=confidence,
            latency_ms=latency_ms,
            is_code_switched=is_code_switched
        )

        logger.info(
            "ASR complete language=%s transcript_chars=%d "
            "confidence=%.2f latency_ms=%.0f code_switched=%s",
            language,
            len(transcription),
            confidence,
            latency_ms,
            is_code_switched,
        )
        return result

    def _detect_code_switching(self, text: str, primary_language: str) -> bool:
        """
        Detect if transcribed text contains code-switching.
        E.g., Vietnamese text with English medical terms mixed in.
        """
        if primary_language == "vi":
            # Check for English words in Vietnamese text
            english_medical_terms = [
                "test", "PCR", "CT", "MRI", "ECG", "ICU", "shock",
                "virus", "COVID", "vaccine", "paracetamol", "aspirin",
                "intubation", "ventilator", "monitor", "catheter",
                "stent", "bypass", "dialysis", "biopsy"
            ]
            text_lower = text.lower()
            return any(term.lower() in text_lower for term in english_medical_terms)
        return False
