"""sherpa-onnx offline recognisers (Apache-2.0 runtime, no network, CPU).

* ``sherpa_transducer``: icefall Zipformer transducers (Vietnamese: gipformer-65M-rnnt, MIT;
  VietASR zipformer, Apache-2.0) and NeMo transducers (``model_type: nemo_transducer``,
  English: Parakeet-TDT-0.6B-v2, CC-BY-4.0).
* ``sherpa_moonshine``: Moonshine (MIT), English only.

Transducers process the whole utterance in one encoder pass, so a 3-5 s sentence costs
~0.1 s (Zipformer-65M) on the laptop instead of ~2 s for PhoWhisper-small.

Hotwords (contextual biasing) work with ``decoding_method: modified_beam_search``: the
recogniser is built with the hotword list from ``hotwords_file`` and can be re-biased per
utterance through :meth:`SherpaTransducerASR.set_hotwords`.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.pipeline.asr.base import (
    SAMPLE_RATE,
    ASRResult,
    mean_prob,
    normalize_gain,
    register_engine_type,
    resolve_path,
)


def _pick(model_dir: Path, explicit: str | None, prefix: str) -> Path:
    if explicit:
        return resolve_path(model_dir, explicit)
    candidates = sorted(model_dir.glob(f"{prefix}*.onnx"))
    # Prefer int8 for the encoder/joiner; any match otherwise.
    int8 = [c for c in candidates if ".int8." in c.name]
    if prefix != "decoder" and int8:
        return int8[0]
    fp = [c for c in candidates if ".int8." not in c.name]
    if fp:
        return fp[0]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No {prefix}*.onnx in {model_dir}")


def ensure_bpe_vocab(model_dir: Path) -> Path | None:
    """sherpa-onnx tokenises hotwords of BPE models with a ``bpe.vocab`` (piece<TAB>score)
    file; build it once from ``bpe.model``."""
    vocab = model_dir / "bpe.vocab"
    if vocab.is_file():
        return vocab
    model = model_dir / "bpe.model"
    if not model.is_file():
        # NeMo exports (Parakeet) ship only tokens.txt ("piece id"): a flat-score vocabulary
        # is enough for sherpa-onnx to tokenise the hotword phrases.
        tokens = model_dir / "tokens.txt"
        if not tokens.is_file():
            return None
        pieces = []
        for line in tokens.read_text(encoding="utf-8").splitlines():
            piece = line.rsplit(" ", 1)[0] if " " in line else line
            if piece and not piece.startswith("<"):
                pieces.append(f"{piece}\t-1.0")
        try:
            vocab.write_text("\n".join(pieces) + "\n", encoding="utf-8")
        except OSError:
            return None
        return vocab
    try:
        import sentencepiece as spm
    except ImportError:
        return None
    sp = spm.SentencePieceProcessor(model_file=str(model))
    lines = [f"{sp.id_to_piece(i)}\t{sp.get_score(i)}" for i in range(sp.get_piece_size())]
    try:
        vocab.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        return None
    return vocab


class SherpaTransducerASR:
    def __init__(self, spec: dict[str, Any], root: Path) -> None:
        import sherpa_onnx

        self.spec = dict(spec)
        self.language = str(spec.get("language", "vi"))
        self.model_dir = resolve_path(root, spec["model_dir"])
        self.name = str(spec.get("name") or self.model_dir.name)
        self.model_type = str(spec.get("model_type", "transducer"))
        self.decoding_method = str(spec.get("decoding_method", "greedy_search"))
        self.num_threads = int(spec.get("num_threads", 4))
        self.uppercase_vocab = bool(spec.get("uppercase_vocab", self.model_type == "transducer"))
        kwargs: dict[str, Any] = dict(
            encoder=str(_pick(self.model_dir, spec.get("encoder"), "encoder")),
            decoder=str(_pick(self.model_dir, spec.get("decoder"), "decoder")),
            joiner=str(_pick(self.model_dir, spec.get("joiner"), "joiner")),
            tokens=str(self.model_dir / "tokens.txt"),
            num_threads=self.num_threads,
            decoding_method=self.decoding_method,
            max_active_paths=int(spec.get("max_active_paths", 4)),
            model_type=self.model_type,
        )
        if spec.get("blank_penalty"):
            kwargs["blank_penalty"] = float(spec["blank_penalty"])
        self._hotwords_ok = False
        hotwords_file = spec.get("hotwords_file")
        if self.decoding_method == "modified_beam_search" and self.model_type in ("transducer", "nemo_transducer"):
            vocab = ensure_bpe_vocab(self.model_dir)
            if vocab is not None:
                kwargs.update(modeling_unit="bpe", bpe_vocab=str(vocab))
                self._hotwords_ok = True
                extra = self._lexicon_hotwords(root, spec)
                if hotwords_file or extra:
                    path = resolve_path(root, hotwords_file) if hotwords_file else None
                    prepared = self._prepared_hotwords(path if path and path.is_file() else None, extra)
                    if prepared is not None:
                        kwargs.update(
                            hotwords_file=str(prepared),
                            hotwords_score=float(spec.get("hotwords_score", 1.5)),
                        )
        # sherpa-onnx reads bpe.vocab / hotwords / tokens through narrow (ANSI) paths on Windows.
        from src.pipeline.native_path import native_path

        for key in ("encoder", "decoder", "joiner", "tokens", "bpe_vocab", "hotwords_file"):
            if key in kwargs:
                kwargs[key] = native_path(kwargs[key])
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)
        self._hotwords: str = ""
        self._lock = threading.Lock()

    @staticmethod
    def _lexicon_hotwords(root: Path, spec: dict[str, Any]) -> list[str]:
        """Extra phrases from the drug lexicon, e.g. ``hotwords_lexicon_keys: [vi_spoken]``
        adds how Vietnamese speakers say drug names ("a mốc xi xi lin"): the Vietnamese
        transducer can emit those syllables, and correct_asr_terms maps them to the name."""
        keys = [str(k) for k in (spec.get("hotwords_lexicon_keys") or [])]
        if not keys:
            return []
        path = resolve_path(root, spec.get("hotwords_lexicon", "configs/medical_terms/drug_lexicon.json"))
        try:
            import json

            entries = json.loads(path.read_text(encoding="utf-8")).get("entries", [])
        except (OSError, ValueError, AttributeError):
            return []
        out: list[str] = []
        for entry in entries:
            for key in keys:
                for form in entry.get(key) or []:
                    if isinstance(form, str) and form.strip():
                        out.append(form.strip())
        return out

    def _prepared_hotwords(self, path: Path | None, extra: list[str] | None = None) -> Path | None:
        """One hotword file: the configured list plus lexicon extras, upper-cased when this
        model's vocabulary is upper case (Zipformer); natural case otherwise (Parakeet)."""
        lines: list[str] = []
        if path is not None:
            lines += [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
        lines += list(extra or [])
        seen: set[str] = set()
        final: list[str] = []
        for line in lines:
            if not line or line.startswith("#"):
                continue
            line = line.upper() if self.uppercase_vocab else line
            if line.casefold() not in seen:
                seen.add(line.casefold())
                final.append(line)
        if not final:
            return None
        if path is not None and not extra and not self.uppercase_vocab:
            return path
        stem = path.stem if path is not None else "lexicon"
        out = self.model_dir / f"hotwords_{stem}{'_x' if extra else ''}.txt"
        out.write_text("\n".join(final) + "\n", encoding="utf-8")
        return out

    @property
    def supports_hotwords(self) -> bool:
        return self._hotwords_ok

    def set_hotwords(self, phrases: list[str]) -> None:
        """Bias the next utterances towards these phrases (empty list = file defaults only)."""
        words = [p.strip() for p in phrases if p and p.strip()]
        if self.uppercase_vocab:
            words = [w.upper() for w in words]
        self._hotwords = "/".join(words)

    def transcribe(self, audio: np.ndarray) -> ASRResult:
        samples = normalize_gain(audio)
        t0 = time.perf_counter()
        with self._lock:
            if self._hotwords and self._hotwords_ok:
                stream = self._recognizer.create_stream(hotwords=self._hotwords)
            else:
                stream = self._recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            self._recognizer.decode_stream(stream)
            res = stream.result
        text = str(res.text or "").strip()
        conf = mean_prob(getattr(res, "ys_log_probs", []) or [])
        if self.uppercase_vocab:
            text = text.lower()
        return ASRResult(
            text=text,
            confidence=conf if text else 0.0,
            lang=self.language,
            engine=self.name,
            decode_ms=(time.perf_counter() - t0) * 1000.0,
            extra={"tokens": len(getattr(res, "tokens", []) or [])},
        )


class SherpaMoonshineASR:
    def __init__(self, spec: dict[str, Any], root: Path) -> None:
        import sherpa_onnx

        self.language = str(spec.get("language", "en"))
        self.model_dir = resolve_path(root, spec["model_dir"])
        self.name = str(spec.get("name") or self.model_dir.name)
        d = self.model_dir
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(d / "preprocess.onnx"),
            encoder=str(next(d.glob("encode*.onnx"))),
            uncached_decoder=str(next(d.glob("uncached_decode*.onnx"))),
            cached_decoder=str(next(d.glob("cached_decode*.onnx"))),
            tokens=str(d / "tokens.txt"),
            num_threads=int(spec.get("num_threads", 4)),
        )
        self._lock = threading.Lock()

    @property
    def supports_hotwords(self) -> bool:
        return False

    def transcribe(self, audio: np.ndarray) -> ASRResult:
        samples = normalize_gain(audio)
        t0 = time.perf_counter()
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            self._recognizer.decode_stream(stream)
            res = stream.result
        text = str(res.text or "").strip()
        return ASRResult(
            text=text,
            confidence=0.8 if text else 0.0,  # Moonshine exposes no token scores here
            lang=self.language,
            engine=self.name,
            decode_ms=(time.perf_counter() - t0) * 1000.0,
        )


register_engine_type("sherpa_transducer", SherpaTransducerASR)
register_engine_type("sherpa_moonshine", SherpaMoonshineASR)
