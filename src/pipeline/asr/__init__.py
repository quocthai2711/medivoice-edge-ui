"""Speech recognition package: per-language engines, pair-restricted language ID routing,
transcript finalisation and the endpointer used for sentence segmentation.

Importing the package registers the built-in engine types (``sherpa_transducer``,
``sherpa_moonshine``, ``whisper_ct2``). Extra languages (zh/ko from ``src/pipeline/pairs``)
plug in with :func:`register_engine_type` and an ``asr.engines.<lang>`` config entry, or at
runtime with :meth:`PairSpeechRecognizer.set_engine`.
"""

from src.pipeline.asr.base import ASREngine, ASRResult, create_engine, engine_types, register_engine_type
from src.pipeline.asr import sherpa_engines as _sherpa_engines  # noqa: F401  (registers types)
from src.pipeline.asr import whisper_engine as _whisper_engine  # noqa: F401  (registers types)

__all__ = [
    "ASREngine",
    "ASRResult",
    "create_engine",
    "engine_types",
    "register_engine_type",
]
