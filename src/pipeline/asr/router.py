"""Pair-aware speech recognition: language ID restricted to the active pair, then the
monolingual engine of the detected language, then transcript finalisation.

Engines are built lazily from ``asr.engines.<lang>`` in ``configs/pipeline_config.yaml``;
when an engine cannot be built (model missing, sherpa-onnx not installed) the
``asr.fallback.<lang>`` spec (faster-whisper) is used instead, so the app always runs.

A zh/ko engine from ``src/pipeline/pairs`` plugs in either through config
(``register_engine_type`` + ``asr.engines.zh``) or at runtime::

    recognizer.set_engine("zh", my_engine)   # any object with .transcribe(audio) -> ASRResult
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.pipeline.asr.base import ASREngine, ASRResult, create_engine
from src.pipeline.asr.postprocess import finalize_transcript

DEFAULT_ENGINES: dict[str, dict[str, Any]] = {
    "vi": {"type": "sherpa_transducer", "model_dir": "models/asr/onnx/gipformer-65m-rnnt-int8"},
    "en": {"type": "sherpa_transducer", "model_type": "nemo_transducer",
           "model_dir": "models/asr/onnx/parakeet-tdt-0.6b-v2-int8", "natural_lead_in": True},
}
DEFAULT_FALLBACK: dict[str, dict[str, Any]] = {
    "vi": {"type": "whisper_ct2", "model_dir": "models/asr/ct2/phowhisper-small-int8"},
    "en": {"type": "whisper_ct2", "model_dir": "models/asr/ct2/distil-small-en-int8"},
}
DEFAULT_DUAL_WEIGHTS = {"vi-en": (1.0, 16.0, 0.0)}
DEFAULT_DUAL_BAND = {"vi-en": (0.05, 0.995), "vi-zh": (0.01, 0.99), "vi-ko": (0.02, 0.98)}


_SCRIPT_RANGES = {"ko": (("\uac00", "\ud7a3"), ("\u1100", "\u11ff"), ("\u3131", "\u318e")),
                  "zh": (("\u4e00", "\u9fff"), ("\u3400", "\u4dbf"))}


def script_matches(text: str, lang: str) -> bool:
    """Every letter of ``text`` is in ``lang``'s script (Hangul for ko, Han for zh): SenseVoice
    run on Vietnamese sometimes "detects" Korean but mixes in Latin or Han letters."""
    ranges = _SCRIPT_RANGES.get(lang)
    letters = [c for c in str(text or "") if c.isalpha()]
    if not ranges:
        return True
    return bool(letters) and all(any(lo <= c <= hi for lo, hi in ranges) for c in letters)


def tight_trim(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """The trim every recogniser received until 28/11/2026: edge of speech at 8 % of the
    peak, 0.2 s kept before and 0.25 s after. A no-op on audio already trimmed that way, and
    on gently trimmed audio it returns exactly the samples the old rule produced."""
    from src.pipeline.audio_frontend import speech_trim_bounds

    bounds = speech_trim_bounds(audio, sample_rate)
    if bounds is None or bounds[1] - bounds[0] < int(0.2 * sample_rate):
        return audio
    return audio[bounds[0]:bounds[1]]


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def engine_is_punctuated(engine: Any) -> bool:
    """Whisper, Parakeet and Moonshine emit casing and punctuation; Zipformer transducers
    do not."""
    explicit = getattr(engine, "punctuated", None)
    if explicit is not None:
        return bool(explicit)
    model_type = getattr(engine, "model_type", None)
    if model_type is None:
        return True
    return model_type != "transducer"


class PairSpeechRecognizer:
    def __init__(
        self,
        asr_cfg: dict[str, Any] | None,
        root: Path,
        *,
        threads: int = 4,
        on_loading: Callable[[str, str], None] | None = None,
    ) -> None:
        cfg = dict(asr_cfg or {})
        self.root = Path(root)
        self.threads = int(threads)
        self.engine_specs: dict[str, dict[str, Any]] = {**DEFAULT_ENGINES, **(cfg.get("engines") or {})}
        self.fallback_specs: dict[str, dict[str, Any]] = {**DEFAULT_FALLBACK, **(cfg.get("fallback") or {})}
        # MEDIVOICE_ASR_ENGINE=whisper: serve every language from its fallback (old behaviour).
        if os.environ.get("MEDIVOICE_ASR_ENGINE", "").strip().lower() in ("whisper", "fallback"):
            self.engine_specs = {}
        lid_cfg = dict(cfg.get("lid") or {})
        self.lid_model_dir = self.root / str(lid_cfg.get("model_dir", "models/asr/ct2/whisper-tiny-lid"))
        self.lid_window = float(os.environ.get("MEDIVOICE_LID_WINDOW", lid_cfg.get("window_seconds", 10)))
        self.lid_thresholds: dict[str, float] = {str(k): float(v) for k, v in (lid_cfg.get("thresholds") or {}).items()}
        if os.environ.get("MEDIVOICE_LID_VI_THRESHOLD"):
            self.lid_thresholds["vi-en"] = float(os.environ["MEDIVOICE_LID_VI_THRESHOLD"])
        bands = dict(DEFAULT_DUAL_BAND)
        for k, v in (lid_cfg.get("dual_decode_band") or {}).items():
            bands[str(k)] = (float(v[0]), float(v[1]))
        self.dual_bands = bands
        weights = dict(DEFAULT_DUAL_WEIGHTS)
        for k, v in (lid_cfg.get("dual_decode_weights") or {}).items():
            weights[str(k)] = (float(v[0]), float(v[1]), float(v[2]))
        self.dual_weights = weights
        # Utterances up to this long are always decoded in both languages of the pair
        # (a number for every pair, or a mapping {"vi-en": 2.5, "vi-zh": 0, ...}).
        max_s = lid_cfg.get("dual_decode_max_seconds", 2.5)
        if isinstance(max_s, dict):
            self.dual_max_by_pair = {str(k): float(v) for k, v in max_s.items()}
            self.dual_max_seconds = float(self.dual_max_by_pair.get("default", 2.5))
        else:
            self.dual_max_by_pair = {}
            self.dual_max_seconds = float(max_s)
        # Second opinion for a pair whose LID is weak on short clips (vi-ko, 13/11/2026): the
        # engine of ``lang`` reports its own language ID (SenseVoice auto mode). Saying ``lang``
        # (in its script) keeps ``lang`` unless whisper-tiny's share of the other language is
        # >= ``hi``; saying anything else needs share < ``lo`` to pick ``lang``.
        self.lid_verify: dict[str, dict[str, Any]] = {
            str(k): {"lang": str(v.get("lang")), "hi": float(v.get("hi", 0.5)), "lo": float(v.get("lo", 0.02))}
            for k, v in (lid_cfg.get("verify") or {}).items() if isinstance(v, dict) and v.get("lang")
        }
        # Recognisers that hear the natural lead-in of gently trimmed audio (see transcribe):
        # ``asr.engines.<lang>.natural_lead_in: true``.
        self.natural_lead_in: frozenset[str] = frozenset(
            str(code) for code, spec in self.engine_specs.items()
            if isinstance(spec, dict) and spec.get("natural_lead_in")
        )
        self.on_loading = on_loading
        self._engines: dict[str, ASREngine | None] = {}
        self._warmed: set[str] = set()
        self._lid: Any = None
        self._lid_tried = False
        self.hotwords: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ engines
    def set_engine(self, lang: str, engine: ASREngine | None) -> None:
        """Plug in (or remove) the engine for one language code."""
        self._engines[lang] = engine
        self._warmed.discard(lang)

    def _build(self, lang: str, spec: dict[str, Any]) -> ASREngine:
        # Threads: the engine's own ``num_threads`` (small models are faster on fewer threads),
        # else the router default; an explicit MEDIVOICE_ASR_THREADS overrides both.
        full = {"language": lang, "num_threads": self.threads, **spec}
        if os.environ.get("MEDIVOICE_ASR_THREADS", "").strip():
            full["num_threads"] = self.threads
        if self.on_loading:
            self.on_loading(lang, str(full.get("name") or Path(str(full.get("model_dir", ""))).name))
        return create_engine(full, self.root)

    def engine(self, lang: str) -> ASREngine | None:
        if lang in self._engines:
            return self._engines[lang]
        built: ASREngine | None = None
        errors = []
        for spec in (self.engine_specs.get(lang), self.fallback_specs.get(lang)):
            if not spec:
                continue
            try:
                built = self._build(lang, spec)
                break
            except Exception as exc:  # missing model / package: try the fallback
                errors.append(f"{spec.get('type')}: {type(exc).__name__}: {exc}")
        self._engines[lang] = built
        self._warmed.discard(lang)  # a newly built engine has not decoded anything yet
        if built is None and errors:
            print(f"[asr] no engine for {lang}: {' | '.join(errors)}", flush=True)
        return built

    def loaded_engines(self) -> dict[str, str]:
        return {k: getattr(v, "name", "?") for k, v in self._engines.items() if v is not None}

    def warm_up(self, langs: Any = None, seconds: float = 3.0) -> dict[str, float]:
        """Decode a few seconds of quiet synthetic noise with every loaded engine in ``langs``
        (default: all loaded) so the first real utterance does not pay the runtime's first-run
        cost (docs/submission/ASR_RESULTS_2026-11.md, section 28/11). Returns the time spent
        per language in ms. Never raises; ``MEDIVOICE_ASR_WARMUP=0`` turns it off."""
        if os.environ.get("MEDIVOICE_ASR_WARMUP", "1").strip() == "0":
            return {}
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(int(max(0.5, float(seconds)) * 16000)) * 0.01).astype(np.float32)
        spent: dict[str, float] = {}
        for code, eng in list(self._engines.items()):
            if eng is None or (langs is not None and code not in langs) or code in self._warmed:
                continue
            t0 = time.perf_counter()
            try:
                eng.transcribe(noise)
                # the text side too: first call loads the drug lexicon and builds its index
                finalize_transcript("xin chào" if code == "vi" else "hello", code,
                                    punctuated=engine_is_punctuated(eng))
                detect = getattr(eng, "detect_language", None)
                if callable(detect) and any(v.get("lang") == code for v in self.lid_verify.values()):
                    detect(noise)  # the engine's own language-ID session (lid.verify second opinion)
            except Exception:  # a warm-up must never break start-up
                continue
            self._warmed.add(code)
            spent[code] = round((time.perf_counter() - t0) * 1000.0, 1)
        return spent

    # ------------------------------------------------------------------ language ID
    def lid(self) -> Any:
        if self._lid_tried:
            return self._lid
        self._lid_tried = True
        if (self.lid_model_dir / "model.bin").is_file():
            from src.pipeline.language_id import SpokenLanguageID

            lid = SpokenLanguageID(
                self.lid_model_dir,
                cpu_threads=self.threads,
                window_seconds=self.lid_window,
                thresholds=self.lid_thresholds,
            )
            lid.load()
            self._lid = lid
        return self._lid

    # ------------------------------------------------------------------ transcription
    def _run(self, lang: str, audio: np.ndarray) -> ASRResult | None:
        eng = self.engine(lang)
        if eng is None:
            return None
        hot = self.hotwords.get(lang)
        if hot and getattr(eng, "supports_hotwords", False) and hasattr(eng, "set_hotwords"):
            eng.set_hotwords(hot)
        res = eng.transcribe(audio)
        text, hits = finalize_transcript(res.text, lang, punctuated=engine_is_punctuated(eng))
        res.extra = {**(res.extra or {}), "raw_text": res.text, "term_hits": hits}
        res.text = text
        return res

    def transcribe(
        self,
        audio: np.ndarray,
        lang: str = "auto",
        *,
        pair: tuple[str, str] = ("vi", "en"),
        fallback_lang: str | None = None,
        gentle_trimmed: bool = False,
    ) -> dict[str, Any]:
        """Recognise one utterance. ``lang`` is a language code or ``"auto"`` (pick within
        ``pair`` by spoken language ID). Returns a dict with text, confidence, lang,
        detected_lang, lang_share (share of pair[0]), lid_ms, lid_dual, engine, decode_ms.

        ``gentle_trimmed``: the audio keeps a natural lead-in (live microphone turns since
        28/11/2026). Only recognisers configured with ``asr.engines.<lang>.natural_lead_in``
        hear it as it is; language ID and every other recogniser get the tight trim they always
        had (:func:`tight_trim`). Audio that was not prepared that way is passed through."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        tight = tight_trim(audio) if gentle_trimmed else audio

        def heard_by(code: str) -> np.ndarray:
            return audio if code in self.natural_lead_in else tight

        out: dict[str, Any] = {"detected_lang": None, "lang_share": None, "lid_ms": None, "lid_dual": False}
        pre: dict[str, ASRResult | None] = {}
        if lang == "auto":
            t0 = time.perf_counter()
            lid = self.lid()
            if lid is not None:
                lang, share = lid.detect_pair(tight, pair)
                out["lang_share"] = share
                lo, hi = self.dual_bands.get(f"{pair[0]}-{pair[1]}", (1.0, 0.0))
                max_s = self.dual_max_by_pair.get(f"{pair[0]}-{pair[1]}", self.dual_max_seconds)
                short = tight.size / 16000.0 <= max_s
                if (short or lo <= share <= hi) and all(self.engine(c) is not None for c in pair):
                    # Not sure (short utterance: whisper-tiny misreads ~1/3 of 1 s Vietnamese
                    # clips; ambiguous share: accented speech): decode with both engines and
                    # keep the better transcript. The language ID's own choice is decoded
                    # first; when its confidence already settles pick_dual whatever the other
                    # engine could say, the second decode is skipped (same decision, less work).
                    first = lang
                    second = pair[1] if first == pair[0] else pair[0]
                    pre[first] = self._run(first, heard_by(first))
                    if not self.dual_settled(first, pre[first], pair, share):
                        pre[second] = self._run(second, heard_by(second))
                    lid_choice = lang
                    lang = self.pick_dual(pre, pair, lang, share) if second in pre else first
                    out["lid_dual"] = True
                    out["dual_second_skipped"] = second not in pre
                    other = pair[1] if lang == pair[0] else pair[0]
                    alt = pre.get(other)
                    out["alt"] = {"lang": other, "text": alt.text if alt else "",
                                  "confidence": round(float(alt.confidence), 3) if alt else 0.0,
                                  "lid_choice": lid_choice}
                elif f"{pair[0]}-{pair[1]}" in self.lid_verify:
                    lang = self._verify_lid(tight, pair, lang, share, out)
            else:
                lang = fallback_lang or pair[0]
            out["detected_lang"] = lang
            out["lid_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        res = pre[lang] if lang in pre else self._run(lang, heard_by(lang))
        if res is None:
            raise RuntimeError(f"No ASR engine available for {lang!r}")
        out.update(
            text=res.text,
            confidence=round(float(res.confidence), 3),
            lang=lang,
            engine=res.engine,
            decode_ms=round(res.decode_ms, 1),
            term_hits=res.extra.get("term_hits", []),
            raw_text=res.extra.get("raw_text", ""),
        )
        return out

    def _verify_lid(self, audio: np.ndarray, pair: tuple[str, str], lid_choice: str, share: float,
                    out: dict[str, Any]) -> str:
        """``lid.verify`` second opinion (see __init__); keeps ``lid_choice`` if the engine
        cannot tell. ``share`` is whisper-tiny's share of ``pair[0]``."""
        ver = self.lid_verify[f"{pair[0]}-{pair[1]}"]
        target = ver["lang"]
        eng = self.engine(target)
        detect = getattr(eng, "detect_language", None)
        if not callable(detect):
            return lid_choice
        try:
            found, text = detect(audio)
        except Exception:
            return lid_choice
        says = found == target and script_matches(text, target)
        other_share = share if target == pair[1] else 1.0 - share
        choice = (target if other_share < ver["hi"] else lid_choice) if says else \
            (target if other_share < ver["lo"] else [c for c in pair if c != target][0])
        out["lid_verify"] = {"engine_lang": found, "agrees": bool(says), "lid_choice": lid_choice, "choice": choice}
        return choice

    def pick_dual(
        self, pre: dict[str, ASRResult | None], pair: tuple[str, str], lid_choice: str, share: float | None = None
    ) -> str:
        """Combine the language-ID evidence and both engines' own confidence:

            score = w * (logit(share) - logit(threshold)) + k * (conf_a - conf_b) + bias

        ``pair[0]`` wins when score >= 0. vi-en weights (1, 16, -3) were first fitted with
        scripts/eval_asr.py lid --engines ... on the BTC clips (200/200), their first 1 s
        (153/200 vs 139 for LID alone), 36 synthetic 1-3 word replies (35/36) and 60 English
        sentences read by a Vietnamese TTS voice (58/60 vs 38/60 for LID alone)."""
        a, b = pair
        ra, rb = pre.get(a), pre.get(b)
        if ra is None or not ra.text:
            return b if (rb is not None and rb.text) else lid_choice
        if rb is None or not rb.text:
            return a
        score = self._dual_score(pair, share, float(ra.confidence), float(rb.confidence))
        return a if score >= 0 else b

    def _dual_score(self, pair: tuple[str, str], share: float | None, conf_a: float, conf_b: float) -> float:
        a, b = pair
        w, k, bias = self.dual_weights.get(f"{a}-{b}", (1.0, 8.0, 0.0))
        lid_term = 0.0
        if share is not None and w:
            from src.pipeline.language_id import DEFAULT_THRESHOLDS

            thresholds = {**DEFAULT_THRESHOLDS, **self.lid_thresholds, **dict(getattr(self._lid, "thresholds", {}) or {})}
            thr = float(thresholds.get(f"{a}-{b}", 0.5))
            lid_term = w * (_logit(share) - _logit(thr))
        return lid_term + k * (conf_a - conf_b) + bias

    def dual_settled(self, first: str, res: ASRResult | None, pair: tuple[str, str], share: float | None) -> bool:
        """The transcript of ``first`` already decides a dual decode: it has text and
        :meth:`pick_dual` would still choose ``first`` if the other engine reported the highest
        confidence there is (1.0). Skipping the other decode then cannot change the result
        (confidences are mean token probabilities in [0, 1]). ``MEDIVOICE_DUAL_EARLY_EXIT=0``
        always decodes both."""
        if os.environ.get("MEDIVOICE_DUAL_EARLY_EXIT", "1").strip() == "0":
            return False
        if res is None or not res.text:
            return False
        a, b = pair
        if self.dual_weights.get(f"{a}-{b}", (1.0, 8.0, 0.0))[1] < 0:
            return False
        conf = min(1.0, max(0.0, float(res.confidence)))
        if first == a:
            return self._dual_score(pair, share, conf, 1.0) >= 0
        return self._dual_score(pair, share, 1.0, conf) < 0
