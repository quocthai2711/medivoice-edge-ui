"""MediVoice Desktop Application package.

Provides a fail-closed, clinical-safety-enforced desktop translation application
sharing core invariants with MediVoicePipeline.
"""

from src.desktop.audio_capture import (
    MAX_AUDIO_DURATION_SECONDS,
    MIN_AUDIO_DURATION_SECONDS,
    SAMPLE_RATE,
    AudioValidationError,
    MicrophoneRecorder,
    cleanup_stale_temp_audio,
    prepare_recorded_audio,
    write_secure_temp_npy,
)
from src.desktop.diagnostics import DiagnosticsSnapshot, build_diagnostics_snapshot
from src.desktop.model_manifest import (
    DesktopPipelineLimits,
    ModelProvenance,
    PINNED_MODEL_REVISIONS,
    get_system_release_summary,
    inspect_local_model_manifest,
    load_desktop_pipeline_limits,
)
from src.desktop.pipeline_client import (
    REHEARSAL_SAMPLES,
    RehearsalSample,
    SubprocessPipelineClient,
    evaluate_clinical_safety,
    run_offline_model_worker,
)
from src.desktop.state import (
    FRIENDLY_SAFETY_MESSAGES,
    VALID_MODEL_STATES,
    VALID_ORIGINS,
    VALID_STAGES,
    DesktopAppState,
    DesktopTranslationOutcome,
    PrivacySafeLogEntry,
    SessionHistoryItem,
    compute_source_revision,
    detect_language_mismatch_warning,
    format_safety_block_reason,
)

__all__ = [
    "AudioValidationError",
    "DesktopAppState",
    "DesktopPipelineLimits",
    "DesktopTranslationOutcome",
    "DiagnosticsSnapshot",
    "FRIENDLY_SAFETY_MESSAGES",
    "MAX_AUDIO_DURATION_SECONDS",
    "MIN_AUDIO_DURATION_SECONDS",
    "MicrophoneRecorder",
    "ModelProvenance",
    "PINNED_MODEL_REVISIONS",
    "PrivacySafeLogEntry",
    "REHEARSAL_SAMPLES",
    "RehearsalSample",
    "SAMPLE_RATE",
    "SessionHistoryItem",
    "SubprocessPipelineClient",
    "VALID_MODEL_STATES",
    "VALID_ORIGINS",
    "VALID_STAGES",
    "build_diagnostics_snapshot",
    "cleanup_stale_temp_audio",
    "compute_source_revision",
    "detect_language_mismatch_warning",
    "evaluate_clinical_safety",
    "format_safety_block_reason",
    "get_system_release_summary",
    "inspect_local_model_manifest",
    "load_desktop_pipeline_limits",
    "prepare_recorded_audio",
    "run_offline_model_worker",
    "write_secure_temp_npy",
]
