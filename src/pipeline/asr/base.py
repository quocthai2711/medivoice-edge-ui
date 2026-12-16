"""Common types and the per-language engine registry for speech recognition.

Every ASR backend (sherpa-onnx transducers, faster-whisper/CTranslate2, the zh/ko engines of
``src/pipeline/pairs``) implements :class:`ASREngine`: one call, one utterance of 16 kHz mono
float32 audio in, one :class:`ASRResult` out. Engines are created by ``type`` through
:func:`register_engine_type`, so another package can add a backend without touching this one::

    from src.pipeline.asr import register_engine_type
    register_engine_type("my_zh_engine", lambda spec, root: MyZhASR(spec, root))

and select it per language in ``configs/pipeline_config.yaml`` (``asr.engines.zh.type``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class ASRResult:
    text: str
    # Mean per-token probability in [0, 1] (exp of the mean token log-probability).
    confidence: float
    lang: str
    engine: str
    decode_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ASREngine(Protocol):
    name: str
    language: str

    def transcribe(self, audio: np.ndarray) -> ASRResult:
        """Recognise one utterance (16 kHz mono float32)."""

    @property
    def supports_hotwords(self) -> bool:
        """True when ``set_hotwords`` biases decoding (contextual biasing)."""


EngineFactory = Callable[[dict[str, Any], Path], ASREngine]
_ENGINE_TYPES: dict[str, EngineFactory] = {}


def register_engine_type(type_name: str, factory: EngineFactory) -> None:
    """Make ``asr.engines.<lang>.type: <type_name>`` available."""
    _ENGINE_TYPES[str(type_name)] = factory


def _import_factory(spec: dict[str, Any], root: Path) -> ASREngine:
    """``type: "import"`` + ``factory: "package.module:function"``: build an engine from any
    module without registering it first (e.g. the zh/ko engines of src/pipeline/pairs)::

        asr:
          engines:
            zh: {type: "import", factory: "src.pipeline.pairs.zh_asr:build", model_dir: "..."}
    """
    import importlib

    target = str(spec.get("factory", ""))
    module_name, _, func_name = target.partition(":")
    if not module_name or not func_name:
        raise ValueError(f"asr engine factory must be 'module:function', got {target!r}")
    factory = getattr(importlib.import_module(module_name), func_name)
    return factory(spec, root)


def engine_types() -> list[str]:
    return sorted(_ENGINE_TYPES)


register_engine_type("import", _import_factory)


def create_engine(spec: dict[str, Any], root: Path) -> ASREngine:
    type_name = str(spec.get("type", ""))
    if type_name not in _ENGINE_TYPES:
        raise KeyError(f"Unknown ASR engine type {type_name!r}; known: {engine_types()}")
    return _ENGINE_TYPES[type_name](spec, root)


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def normalize_gain(audio: np.ndarray, target_peak: float = 0.9) -> np.ndarray:
    """Peak-normalise (no-op on digital silence). Parakeet returned an empty transcript on a
    BTC clip peaking at 0.007 (EV-2748); Whisper's log-mel is gain invariant, transducers'
    fbank features are not."""
    arr = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-4:
        return arr
    return np.ascontiguousarray(arr * (target_peak / peak), dtype=np.float32)


def mean_prob(log_probs: Any) -> float:
    """exp(mean log-prob) of a token sequence, 0.0 when empty / not finite."""
    try:
        values = np.asarray(list(log_probs), dtype=np.float64)
    except (TypeError, ValueError):
        return 0.0
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(min(1.0, np.exp(values.mean())))
