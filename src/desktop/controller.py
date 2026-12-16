"""Application Controller for MediVoice Desktop App.

Orchestrates the clinical workflow independently of the UI (src/web drives it):
  1. Thu âm (Record) -> Kiểm tra/Sửa Transcript (Review Transcript)
  2. Dịch (Translate) -> Kiểm tra quy tắc số/liều/phủ định (Safety Check)
  3. Đối chiếu nội dung (User Confirmation) -> Sao chép / Phát bản dịch (Play Audio)

Enforces all P0/P1 and second-round audit invariants:
  - Editing, pasting, clearing, or changing language/model immediately invalidates `last_outcome`
    and resets confirmation via `update_source_text()` and `source_revision`.
  - Single source of truth for confirmation (`outcome.confirmed_by_user`).
  - Zero disk hashing during controller init or UI render; manifest hashes run in background.
  - Per-model readiness (`marian_fast`, `nllb_candidate`, `asr`, `tts`).
  - Non-blocking background TTS synthesis/playback with `stop_audio()`.

Public API used by the web UI (src/web): toggle_recording, start_continuous,
stop_continuous, toggle_language_direction, translate_current_transcript, ... and state fields
(stage, continuous_active, continuous_started_at, live_segments, ...).

Language pairs (13/11/2026):

  - ``set_language_pair(pair)`` ("vi-en" | "vi-zh" | "vi-ko", or a tuple): makes the pair
    active for typed text, Từng câu and Hội thoại. ``state.direction`` is always
    "<src>_to_<tgt>" inside that pair ("vi_to_zh", "ko_to_vi", ...); F2 swaps it. The worker
    loads SenseVoice + HY-MT for zh/ko in the background (client.set_language_pair).
  - ``language_pair`` / ``asr_pair``: the active pair (tuple, Vietnamese first). Spoken
    language ID in Hội thoại chooses between its two languages.
  - ``client.supported_pairs()``: pair ids whose models are installed. Each entry is the
    pair id string ("vi-ko") and also answers ``entry["modes"]`` (installed translation
    modes, "fast" first: ["fast", "accurate"] for VI-KO, ["fast"] for VI-EN / VI-ZH) and
    ``entry["mode"]`` (the active one); ``controller.supported_pairs()`` returns the same.

Translation modes (13/11/2026, configs/pairs.yaml ``mt.modes``):

  - ``set_translation_mode(lang, mode) -> str``: ``lang`` "ko" (or "zh"), ``mode`` "fast"
    ("Nhanh", default, NLLB-200 1.3B for Korean, ~1 s) | "accurate" ("Chính xác":
    YanoljaNEXT-Rosetta-4B, ~2 s per sentence, +2.5 GB RAM, measured more accurate; see
    docs/submission/PAIRS_RESULTS_2026-11.md). Raises ValueError
    for an unknown language or a mode that is not installed. The worker frees the other
    mode's MT models and, if that pair is active, loads the new ones in the background
    (the pair's MT tier shows LOADING; a turn waits for READY). The current translation is
    invalidated when the pair is active. Returns the mode now in effect.
  - ``state.translation_modes``: {"zh": "fast", "ko": "fast"} - the mode per pair (the worker
    may fall back to "fast" if the accurate models cannot load; this dict follows it).
  - Turn labels (``engine_label`` / ``engine_used``) name the real backend, e.g.
    "NLLB-200 1.3B (VI→KO) · Nhanh" or "Rosetta-4B Q4 (KO→VI) · Chính xác".
  - ``request_timeout_s`` (MEDIVOICE_REQUEST_TIMEOUT_S, default 45 s): how long a live turn
    waits for the worker's ASR / MT reply; ``ready_wait_s`` (MEDIVOICE_READY_WAIT_S, 60 s):
    how long a turn waits for its MT model to finish loading.
  - ``worker_lock`` (RLock): hold it around any direct ``client`` call (batch, practice) so
    requests never collide in the single-request worker. ``speaking`` (Event): set while a
    translation is being spoken.
  - ``live_segments`` phases: listening -> queued -> transcribing -> translating ->
    speaking -> done, or blocked / error (final phases; each segment also carries
    request_id and direction once translated).

ASR-side options (all optional, defaults keep the old behaviour of the API):

  - ``half_duplex`` (bool, default True) and ``half_duplex_tail_s`` (float, default 0.4):
    while a translation is being spoken, and for the tail after it, the microphone does not
    start a new sentence, so the app never translates its own loudspeaker output. A sentence
    that had already started is finished. (Replaces the old transcript-similarity echo filter,
    removed at the user's request.)
  - ``semantic_endpointing`` (bool, default True): at a 250 ms pause the sentence so far is
    transcribed; an unfinished-looking one ("... and", "... của") waits up to 1.6 s instead
    of 0.9 s (fewer mid-sentence cuts; MEDIVOICE_FAST_END_MS can also shorten finished
    ones). The transcript is reused when the sentence ends there, so ASR is not run twice
    and is off the latency critical path.
"""

from __future__ import annotations

from pathlib import Path
import os
import queue
import re
import threading
import time
from typing import Any, Callable
import unicodedata
from uuid import uuid4

import numpy as np

from src.desktop.translation_audio import begin_turn, bind_outcome, current_session, play_logged, update_turn
from src.desktop.audio_capture import (
    AudioValidationError,
    MicrophoneRecorder,
    cleanup_stale_temp_audio,
    prepare_recorded_audio,
    trim_threshold_for,
)
from src.desktop.model_manifest import (
    ROOT,
    ModelProvenance,
    get_system_release_summary,
    inspect_local_model_manifest,
)
from src.desktop.pipeline_client import (
    REHEARSAL_SAMPLES,
    SubprocessPipelineClient,
    model_ready_wait_seconds,
    request_timeout_seconds,
)
from src.desktop.benchmark_log import TurnBenchmarkLog
from src.desktop.state import (
    DEFAULT_LANGUAGE_PAIR,
    LANG_NAMES_VI,
    MT_TIERS,
    DesktopAppState,
    DesktopTranslationOutcome,
    compute_source_revision,
    detect_language_mismatch_warning,
    format_safety_block_reason,
    make_direction,
    pair_id,
    parse_language_pair,
    split_direction,
)


class DesktopController:
    """Testable controller managing clinical state transitions, revisions, and worker calls."""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        client: SubprocessPipelineClient | None = None,
        recorder: MicrophoneRecorder | None = None,
        on_state_changed: Callable[[DesktopAppState], None] | None = None,
        start_worker: bool = True,
    ) -> None:
        self.project_root = project_root or ROOT
        cleanup_stale_temp_audio()

        # Fast non-blocking metadata inspection (< 2ms, zero disk hashing!)
        self.manifest: dict[str, ModelProvenance] = inspect_local_model_manifest(
            self.project_root, verify_digests=False
        )
        self.release_summary: dict[str, Any] = get_system_release_summary(
            self.project_root, manifest=self.manifest, verify_digests=False
        )
        self.manifest_verifying: bool = False

        self.state = DesktopAppState(redact_logs=True)
        self.turn_log = TurnBenchmarkLog(self.project_root)
        self.transcript_text: str = ""
        self.last_asr_ms: float = 0.0
        self.worker_status_text: str = "Đang khởi động tiến trình Model Offline..."
        self.status_banner_text: str = (
            "Sẵn sàng. Bấm Thu âm (F1) để nói, hoặc gõ câu cần dịch rồi bấm Dịch (F3)."
        )

        self._on_state_changed = on_state_changed
        self.recorder = recorder or MicrophoneRecorder(
            on_auto_stop=self._on_recorder_auto_stopped
        )
        self.translation_audio = None
        self._review_audio_turn = ""
        self._recording_log_session = None
        if getattr(self.recorder, "on_auto_stop", None) is None:
            self.recorder.on_auto_stop = self._on_recorder_auto_stopped

        self.client = client or SubprocessPipelineClient(
            on_message=self._handle_worker_message
        )
        self._sample_index = 0
        # Set while a translation is being spoken (or about to be): the continuous-listening
        # loop never reopens the mic then, so the speaker cannot leak into the next sentence.
        self._speaking = threading.Event()
        self._continuous_stop = threading.Event()
        self.state.continuous_active = False
        self.state.continuous_started_at = None
        self.state.live_segments = []
        # Continuous mode keeps listening while earlier sentences are processed: finished
        # sentences wait here (audio, live segment, speculative ASR result or None), and the
        # segment being processed is _proc_seg.
        self._segments: "queue.Queue[tuple[np.ndarray, dict[str, Any] | None, Any]]" = queue.Queue()
        self._proc_seg: dict[str, Any] | None = None
        # Seconds a live turn waits for the worker / for its model to load (module docstring).
        self.request_timeout_s: float = request_timeout_seconds()
        self.ready_wait_s: float = model_ready_wait_seconds()
        # MEDIVOICE_HALF_DUPLEX=0 / MEDIVOICE_HALF_DUPLEX_TAIL_S / MEDIVOICE_SEMANTIC_ENDPOINT=0 override.
        self.half_duplex: bool = os.environ.get("MEDIVOICE_HALF_DUPLEX", "1").strip() != "0"
        self.half_duplex_tail_s: float = float(os.environ.get("MEDIVOICE_HALF_DUPLEX_TAIL_S", "0.4"))
        self.semantic_endpointing: bool = os.environ.get("MEDIVOICE_SEMANTIC_ENDPOINT", "1").strip() != "0"
        self._speak_tail_until = 0.0
        # One controller call at a time into the single-request worker; the endpoint probe
        # only runs when it can take this lock without waiting.
        self._worker_lock = threading.RLock()
        try:
            self.recorder.endpoint_advisor = self._endpoint_advice
        except Exception:
            pass

        if start_worker:
            self.client.start()
            self.client.preload_tts_async()
            self.reverify_models_async()

    # ------------------------------------------------------------------
    # Public handles for other front-ends (batch, practice, snapshots)
    # ------------------------------------------------------------------
    @property
    def worker_lock(self) -> threading.RLock:
        """Serialises calls into the single-request worker (hold it for direct client use)."""
        return self._worker_lock

    @property
    def speaking(self) -> threading.Event:
        """Set while a translation is being spoken (or about to be)."""
        return self._speaking

    @property
    def language_pair(self) -> tuple[str, str]:
        return tuple(self.state.language_pair)  # type: ignore[return-value]

    @property
    def asr_pair(self) -> tuple[str, str]:
        """The pair spoken-language ID chooses from in Hội thoại (= the active pair)."""
        return self.language_pair

    @asr_pair.setter
    def asr_pair(self, value: tuple[str, str]) -> None:
        self.state.language_pair = parse_language_pair(value)

    def supported_pairs(self) -> list[str]:
        fn = getattr(self.client, "supported_pairs", None)
        if callable(fn):
            try:
                return list(fn())
            except Exception:
                pass
        return [pair_id(DEFAULT_LANGUAGE_PAIR)]

    def set_language_pair(self, pair: Any) -> str:
        """Make ``pair`` ("vi-en" | "vi-zh" | "vi-ko") the active pair for every mode.

        Keeps the speaking side (Vietnamese stays the source if it was), invalidates the
        current translation, and asks the client to load the pair's models in the
        background. Raises ValueError when the pair is unknown or not installed."""
        canon = parse_language_pair(pair)
        pid = pair_id(canon)
        if pid not in self.supported_pairs():
            raise ValueError(f"Cặp {pid.upper()} chưa sẵn sàng trên máy này.")
        if self.state.stage in ("RECORDING_MIC", "TRANSCRIBING_ASR", "TRANSLATING_MT"):
            self.cancel_active_job(restart_worker=False)
        if hasattr(self.client, "set_language_pair"):
            self.client.set_language_pair(canon)
        changed = canon != self.language_pair
        self.state.language_pair = canon
        src_vi = self.state.source_lang == "vi"
        self.state.direction = make_direction(*(canon if src_vi else canon[::-1]))
        if changed:
            self.state.last_outcome = None
        self.state.current_source_revision = compute_source_revision(
            self.transcript_text, self.state.direction, self.state.effective_mt_tier
        )
        self.state.language_mismatch_warning = detect_language_mismatch_warning(
            self.transcript_text, self.state.direction
        )
        if self.state.stage not in ("PLAYING_TTS", "SYNTHESIZING_TTS", "LOADING_TTS"):
            self.state.stage = "REVIEWING_TRANSCRIPT" if self.transcript_text.strip() else "IDLE"
        if canon == DEFAULT_LANGUAGE_PAIR:
            self._preload_effective_tier()
        self._sync_model_states_from_client()
        loading = self.state.model_states.get(self.state.effective_mt_tier) != "READY"
        self.status_banner_text = (
            f"Cặp ngôn ngữ: Việt ⇄ {LANG_NAMES_VI[canon[1]]}. "
            f"Chiều dịch: {self._direction_label()}."
            + (" Đang nạp model, lượt đầu có thể chậm hơn." if loading else "")
        )
        self.notify_ui()
        return pid

    def set_translation_mode(self, lang: str, mode: str) -> str:
        """Select the translation mode ("fast" | "accurate") of the pair vi<->``lang``.

        Raises ValueError when the language has no such mode (unknown, or not installed on
        this machine). See the module docstring."""
        lang = str(lang or "").strip().lower()
        mode = str(mode or "").strip().lower()
        if lang not in ("zh", "ko"):
            raise ValueError(f"Không có chế độ dịch cho ngôn ngữ {lang!r}.")
        info = next((p for p in self.supported_pairs() if str(p) == f"vi-{lang}"), None)
        if info is None:
            raise ValueError(f"Cặp VI-{lang.upper()} chưa sẵn sàng trên máy này.")
        fn = getattr(self.client, "set_pair_mode", None)
        modes = list(info.get("modes") or []) if isinstance(info, dict) else []
        if not modes:
            # A client that lists bare pair ids: ask it, or (no mode support at all, e.g. a
            # test double) record the choice for the UI only.
            avail = getattr(self.client, "pair_modes_available", None)
            modes = list(avail(lang)) if callable(avail) else (["fast"] if callable(fn) else ["fast", "accurate"])
        if mode not in modes:
            raise ValueError(
                f"Chế độ dịch {mode!r} chưa có cho cặp VI-{lang.upper()} (có: {', '.join(modes)})."
            )
        previous = self.state.translation_modes.get(lang, "fast")
        if callable(fn):
            mode = str(fn(lang, mode) or mode)
        elif isinstance(getattr(self.client, "translation_modes", None), dict):
            self.client.translation_modes[lang] = mode
        self.state.translation_modes = {**self.state.translation_modes, lang: mode}
        if mode != previous and lang in self.language_pair:
            self.state.last_outcome = None
            self._sync_model_states_from_client()
            label = {"fast": "Nhanh", "accurate": "Chính xác"}.get(mode, mode)
            self.status_banner_text = (
                f"Chế độ dịch Việt ⇄ {LANG_NAMES_VI[lang]}: {label}."
                + (" Đang nạp model, lượt đầu sẽ chậm hơn." if mode == "accurate" else "")
            )
        self.notify_ui()
        return mode

    def _direction_label(self) -> str:
        src, tgt = split_direction(self.state.direction)
        return f"{LANG_NAMES_VI[src]} → {LANG_NAMES_VI[tgt]}"

    @property
    def user_confirmed_current(self) -> bool:
        """Read-only property delegating to the single source of truth on `state.last_outcome`."""
        outcome = self.state.last_outcome
        if outcome is None:
            return False
        return bool(
            outcome.confirmed_by_user
            and outcome.is_current_for(self.state.current_source_revision)
        )

    def notify_ui(self) -> None:
        """Invoke UI observer callback if registered."""
        if self._on_state_changed is not None:
            self._on_state_changed(self.state)

    def reverify_models_async(self) -> None:
        """Compute canonical SHA-256 tree digests on a background thread without blocking UI."""
        if self.manifest_verifying:
            return
        self.manifest_verifying = True

        def _bg_verify() -> None:
            try:
                verified_manifest = inspect_local_model_manifest(
                    self.project_root, verify_digests=True
                )
                verified_summary = get_system_release_summary(
                    self.project_root,
                    manifest=verified_manifest,
                    verify_digests=False,
                )
                self.manifest = verified_manifest
                self.release_summary = verified_summary
            finally:
                self.manifest_verifying = False
                self.notify_ui()

        threading.Thread(target=_bg_verify, daemon=True).start()

    def _sync_model_states_from_client(self) -> None:
        client_states = getattr(self.client, "model_states", None)
        if isinstance(client_states, dict):
            for k, v in client_states.items():
                if k in self.state.model_states:
                    self.state.model_states[k] = v
        degraded = getattr(self.client, "tts_degraded_reason", None)
        if isinstance(degraded, str):
            self.state.tts_degraded_reason = degraded

    def _handle_worker_message(self, msg: dict[str, Any]) -> None:
        self._sync_model_states_from_client()
        mtype = msg.get("type")
        if mtype == "pair_mode":
            lang, mode = str(msg.get("lang", "")), str(msg.get("mode", ""))
            if lang in ("zh", "ko") and mode:
                self.state.translation_modes = {**self.state.translation_modes, lang: mode}
            if str(msg.get("msg", "")).strip():
                self.worker_status_text = str(msg["msg"]).strip()
            self.notify_ui()
            return
        tier = str(msg.get("tier", ""))
        state_val = str(
            msg.get("state", "READY" if mtype == "ready" else "LOADING")
        )
        text_msg = str(msg.get("msg", "")).strip()

        norm_tier = (
            "nllb_candidate"
            if tier in ("nllb_candidate", "nllb_winner")
            else ("asr" if tier in ("asr", "asr_ready") else tier)
        )
        if norm_tier in self.state.model_states and state_val in (
            "NOT_LOADED",
            "LOADING",
            "READY",
            "ERROR",
        ):
            self.state.set_component_state(norm_tier, state_val)

        if text_msg and norm_tier in (
            self.state.effective_mt_tier,
            "asr",
            "vinai_ct2",
            "marian_fast",
            "nllb_candidate",
        ):
            self.worker_status_text = text_msg
        self.notify_ui()

    def _record_privacy_safe_log(
        self, event: str, outcome: DesktopTranslationOutcome
    ) -> None:
        """Append redacted telemetry log entry; never print clinical text to console."""
        entry = self.state.record_audit_event(
            request_id=outcome.request_id,
            event=event,
            stage=self.state.stage,
            origin=outcome.origin,
            source_text=outcome.source_text,
            translated_text=outcome.translated_text,
            safety_passed=outcome.safety_passed,
            safety_issue_codes=outcome.safety_issue_codes,
            latency_ms=outcome.asr_ms + outcome.mt_ms + outcome.norm_ms,
            error_code=outcome.error_code,
        )
        self.state.add_session_history(outcome)
        print(entry.format_line(), flush=True)
        self.turn_log.write(
            event,
            request_id=outcome.request_id,
            direction=f"{outcome.source_lang}_to_{outcome.target_lang}",
            engine=outcome.engine_label,
            origin=outcome.origin,
            asr_ms=round(outcome.asr_ms, 1),
            mt_ms=round(outcome.mt_ms, 1),
            norm_ms=round(outcome.norm_ms, 1),
            safety_passed=outcome.safety_passed,
            safety_issue_codes=list(outcome.safety_issue_codes),
            source_chars=len(outcome.source_text),
            output_chars=len(outcome.translated_text),
            texts={"source_text": outcome.source_text, "translated_text": outcome.translated_text},
        )

    # ------------------------------------------------------------------
    # Single Entrypoint for Source Text Mutations (Audit Issue #1)
    # ------------------------------------------------------------------
    def update_source_text(
        self,
        text: str,
        *,
        source: str = "manual",
    ) -> str:
        """Update source transcript and immediately invalidate any stale translation/confirmation."""
        new_text = text or ""
        new_stripped = new_text.strip()
        old_stripped = self.transcript_text.strip()
        new_rev = compute_source_revision(
            new_stripped, self.state.direction, self.state.effective_mt_tier
        )
        content_changed = (
            new_stripped != old_stripped
            or new_rev != self.state.current_source_revision
        )

        self.transcript_text = new_text
        if not new_stripped or source in ("paste", "clear"):
            self._review_audio_turn = ""
        if not content_changed and source == "manual":
            return self.state.current_source_revision

        # Cancel any in-flight ASR/MT inference if user edits/pastes while busy
        if self.state.stage in (
            "RECORDING_MIC",
            "TRANSCRIBING_ASR",
            "TRANSLATING_MT",
        ):
            self.cancel_active_job(restart_worker=False)

        had_previous_outcome = self.state.last_outcome is not None
        self.state.current_source_revision = new_rev
        self.state.last_outcome = None
        if source in ("manual", "paste", "clear"):
            self.state.last_asr_confidence = None
            self.last_asr_ms = 0.0

        self.state.language_mismatch_warning = detect_language_mismatch_warning(
            new_stripped, self.state.direction
        )

        if not new_stripped:
            self.state.stage = "IDLE"
            self.status_banner_text = (
                "Đã xóa câu nguồn. Bấm Thu âm (F1) hoặc gõ câu mới."
            )
        else:
            self.state.stage = "REVIEWING_TRANSCRIPT"
            if source == "paste":
                base_msg = "Đã dán câu mới. Kiểm tra lại rồi bấm Dịch (F3)."
            elif had_previous_outcome:
                base_msg = "Câu nguồn đã thay đổi — bản dịch cũ đã bị hủy. Bấm Dịch (F3) để dịch lại."
            else:
                base_msg = "Kiểm tra câu nguồn rồi bấm Dịch (F3) hoặc Enter."
            if self.state.language_mismatch_warning:
                base_msg = f"{base_msg}\n{self.state.language_mismatch_warning}"
            self.status_banner_text = base_msg

        self.notify_ui()
        return self.state.current_source_revision

    # ------------------------------------------------------------------
    # Button 2: Language Direction & Engine Mode (Invalidates Stale Output)
    # ------------------------------------------------------------------
    def toggle_language_direction(self) -> str:
        """Swap the direction inside the active pair (vi_to_en <-> en_to_vi, vi_to_zh <->
        zh_to_vi, ...), invalidating any stale outcome."""
        if getattr(self.state, "continuous_active", False):
            # Hội thoại recognises both languages by itself; F2 does nothing there.
            other = LANG_NAMES_VI[self.language_pair[1]]
            self.status_banner_text = f"Hội thoại tự nhận tiếng Việt và tiếng {other}, không cần đổi chiều."
            self.notify_ui()
            return self.state.direction
        if self.state.stage in (
            "RECORDING_MIC",
            "TRANSCRIBING_ASR",
            "TRANSLATING_MT",
        ):
            self.cancel_active_job()

        src, tgt = split_direction(self.state.direction)
        self.state.direction = make_direction(tgt, src)
        if self.state.direction != "vi_to_en":
            self._preload_effective_tier()
        dir_label = self._direction_label()

        # Invalidate previous outcome & recompute source_revision
        self.state.last_outcome = None
        self.state.current_source_revision = compute_source_revision(
            self.transcript_text, self.state.direction, self.state.effective_mt_tier
        )
        self.state.language_mismatch_warning = detect_language_mismatch_warning(
            self.transcript_text, self.state.direction
        )
        self.state.stage = (
            "REVIEWING_TRANSCRIPT" if self.transcript_text.strip() else "IDLE"
        )
        msg = f"Đã đổi chiều dịch: {dir_label}."
        if self.state.language_mismatch_warning:
            msg = f"{msg}\n{self.state.language_mismatch_warning}"
        self.status_banner_text = msg
        self.notify_ui()
        return self.state.direction

    def set_tts_voice(self, gender: str) -> str:
        """Select the female/male voice used for both target languages."""
        if gender not in ("female", "male"):
            raise ValueError(f"Unsupported TTS voice: {gender}")
        self.state.tts_voice = gender
        if hasattr(self.client, "set_tts_voice"):
            self.client.set_tts_voice(gender)
        # The choice shows in Cài đặt itself; the Dịch screen's status line is for the work.
        self.notify_ui()
        return gender

    def _preload_effective_tier(self) -> None:
        """Warm the engine that will serve the current direction (Marian is VI->EN only)."""
        tier = self.state.effective_mt_tier
        if hasattr(self.client, "preload_tier"):
            self.client.preload_tier(tier)
        elif tier == "nllb_candidate" and hasattr(self.client, "preload_nllb"):
            self.client.preload_nllb()
        self._sync_model_states_from_client()

    def set_model_tier(self, tier: str) -> str:
        """Switch MT engine (one of MT_TIERS), invalidating stale output."""
        if tier not in MT_TIERS:
            raise ValueError(f"Unsupported model_tier: {tier}")

        if self.state.stage in (
            "RECORDING_MIC",
            "TRANSCRIBING_ASR",
            "TRANSLATING_MT",
        ):
            self.cancel_active_job()

        if tier == "marian_fast" and self.state.direction == "en_to_vi":
            self.state.model_tier = "nllb_candidate"
            self.status_banner_text = (
                "Chiều Anh → Việt chỉ chạy bằng NLLB-600M (MarianMT chỉ dịch Việt → Anh)."
            )
            self.notify_ui()
            return self.state.model_tier

        changed = self.state.model_tier != tier
        self.state.model_tier = tier
        self._preload_effective_tier()

        if changed:
            self.state.last_outcome = None
            self.state.current_source_revision = compute_source_revision(
                self.transcript_text, self.state.direction, self.state.effective_mt_tier
            )
            self.state.stage = (
                "REVIEWING_TRANSCRIPT" if self.transcript_text.strip() else "IDLE"
            )

        prov = self.manifest[tier]
        m_state = self.state.model_states.get(tier, "NOT_LOADED")
        loading_note = (
            "" if m_state == "READY" else " Model đang được nạp, lượt dịch đầu có thể chậm."
        )
        self.status_banner_text = (
            f"Đã chọn {prov.short_label}.{loading_note} Bấm Dịch (F3) để dịch."
        )
        self.notify_ui()
        return self.state.model_tier

    # ------------------------------------------------------------------
    # Button 1: Recording (Press 1 = Start Recording, Press 2 / 15s = Stop & Transcribe)
    # ------------------------------------------------------------------
    def toggle_recording(self) -> str:
        """Press 1 to start mic capture; Press 2 to stop capture and transcribe."""
        if self.state.stage == "RECORDING_MIC" or self.recorder.is_recording:
            return self.stop_recording_and_transcribe(run_async=True)
        return self.start_recording()

    def start_recording(self) -> str:
        """Start capturing microphone audio."""
        self.cancel_active_job(restart_worker=False)
        self._review_audio_turn = ""
        self._recording_log_session = current_session(self)
        self.state.last_outcome = None

        if hasattr(self.client, "preload_asr"):
            self.client.preload_asr()
        self._sync_model_states_from_client()

        ok, err_msg = self.recorder.start()
        if not ok:
            self.state.stage = "MIC_ERROR"
            self.status_banner_text = (
                f"Không mở được micro: {err_msg}"
            )
            self.notify_ui()
            return self.state.stage

        self.state.stage = "RECORDING_MIC"
        self.status_banner_text = (
            "Đang thu âm… Nói vào micro. App tự dừng khi bạn ngừng nói (hoặc bấm F1)."
        )
        self.notify_ui()
        return self.state.stage

    def _on_recorder_auto_stopped(self) -> None:
        """Invoked by MicrophoneRecorder at the 15 s limit or when the speaker stops talking."""
        if getattr(self.state, "continuous_active", False):
            return  # the continuous capture loop collects the sentence itself
        if self.state.stage == "RECORDING_MIC":
            self.stop_recording_and_transcribe(
                run_async=True, auto_stopped=True
            )

    # ------------------------------------------------------------------
    # Continuous listening ("Hội thoại"): one Start, sentences are cut on silence
    # ------------------------------------------------------------------
    _CONTINUOUS_IDLE_STAGES = frozenset(
        {
            "IDLE",
            "READY_TO_PLAY",
            "AWAITING_CONFIRMATION",
            "SAFETY_BLOCKED",
            "MIC_ERROR",
            "PIPELINE_ERROR",
            "REVIEWING_TRANSCRIPT",
        }
    )
    def start_continuous(self) -> bool:
        """Listen until stop_continuous(). The mic never waits for the pipeline: as soon as
        a sentence is cut the next one is being recorded (one open input stream, no reopen
        gap), so the other speaker can answer straight away, in either language of
        ``asr_pair``. Finished sentences queue up and are transcribed (language detected per
        sentence), translated and spoken one after another. Half-duplex: no new sentence
        starts while a translation is playing (``half_duplex``)."""
        if getattr(self.state, "continuous_active", False):
            return True
        self._continuous_stop = threading.Event()
        self._segments = queue.Queue()
        self._proc_seg = None
        self.state.continuous_active = True
        self.state.continuous_started_at = time.monotonic()
        self.state.live_segments = []
        self.status_banner_text = (
            "Đang nghe liên tục. Cứ nói, app tự tách câu, dịch và phát. Bấm Dừng để kết thúc."
        )
        self.notify_ui()
        threading.Thread(
            target=self._continuous_loop, args=(self._continuous_stop,), daemon=True
        ).start()
        threading.Thread(
            target=self._segment_worker,
            args=(self._continuous_stop, self._segments, current_session(self)),
            daemon=True,
        ).start()
        return True

    def stop_continuous(self) -> None:
        """End continuous listening; a sentence still being listened to (or waiting in the
        queue) is discarded, the one being translated finishes."""
        if not getattr(self.state, "continuous_active", False):
            return
        self.state.continuous_active = False
        self._continuous_stop.set()
        if self.recorder.is_recording:
            self.recorder.stop()
        self._release_recorder()
        while True:
            try:
                self._segments.get_nowait()
            except queue.Empty:
                break
        if self.state.stage == "RECORDING_MIC":
            self.state.stage = "IDLE"
        self.status_banner_text = "Đã dừng nghe liên tục."
        self.notify_ui()

    def _live(self, phase: str, source_text: str | None = None) -> dict[str, Any] | None:
        """Continuous mode only: describe a sentence for the UI (state.live_segments,
        dicts {"phase", "source_text"}). "listening" opens a new sentence; other phases
        update the sentence being processed (or the newest one)."""
        if not getattr(self.state, "continuous_active", False):
            return None
        segs = self.state.live_segments
        if phase == "listening" or not segs:
            seg = {"phase": phase, "source_text": source_text or ""}
            segs.append(seg)
            del segs[:-20]
            return seg
        target = self._proc_seg if self._proc_seg is not None else segs[-1]
        target["phase"] = phase
        if source_text:
            target["source_text"] = source_text
        return target

    def _live_drop(self, seg: dict[str, Any] | None = None) -> None:
        """Remove a sentence that turned out to be noise or echo from the live list."""
        seg = seg if seg is not None else self._proc_seg
        if seg is None:
            return
        try:
            self.state.live_segments.remove(seg)
        except ValueError:
            pass

    def mic_open_for_new_sentence(self) -> bool:
        """Half-duplex gate: False while a translation is playing and for
        ``half_duplex_tail_s`` after it (room echo, speaker run-down)."""
        if not self.half_duplex:
            return True
        return not self._speaking.is_set() and time.monotonic() >= self._speak_tail_until

    def _end_speaking(self) -> None:
        self._speak_tail_until = time.monotonic() + max(0.0, float(self.half_duplex_tail_s))
        self._speaking.clear()

    def _prepare_recorder_for_continuous(self) -> None:
        rec = self.recorder
        for name, value in (
            ("keep_stream_open", True),
            ("trim_leading_silence", True),
            ("input_gate", self.mic_open_for_new_sentence),
        ):
            try:
                setattr(rec, name, value)
            except Exception:
                pass

    def _release_recorder(self) -> None:
        rec = self.recorder
        for name, value in (("keep_stream_open", False), ("trim_leading_silence", False), ("input_gate", None)):
            try:
                setattr(rec, name, value)
            except Exception:
                pass
        close = getattr(rec, "close_stream", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _endpoint_advice(self, audio: np.ndarray, _token: int) -> tuple[str | None, Any]:
        """Semantic endpointing probe (called by the recorder on a background thread at a
        pause): transcribe the sentence so far; return (verdict, ASR response to reuse)."""
        if not self.semantic_endpointing or getattr(self.client, "is_busy", False):
            return None, None
        if not self._worker_lock.acquire(blocking=False):
            return None, None
        continuous = bool(getattr(self.state, "continuous_active", False))
        lang = "auto" if continuous else self.state.source_lang
        try:
            kwargs: dict[str, Any] = {"pair": tuple(self.asr_pair)} if continuous else {}
            resp = self.client.transcribe_audio(
                audio, lang=lang, timeout=self.request_timeout_s, microphone=True, **kwargs
            )
        except Exception:
            return None, None
        finally:
            self._worker_lock.release()
        if not isinstance(resp, dict) or not resp.get("ok"):
            return None, None
        from src.pipeline.asr.completeness import looks_complete

        got = str(resp.get("lang") or (lang if lang != "auto" else self.asr_pair[0]))
        payload = dict(resp)
        payload["_lang_req"] = lang
        return looks_complete(str(resp.get("text", "")), got), payload

    @staticmethod
    def _words(text: str) -> list[str]:
        text = unicodedata.normalize("NFC", text).casefold()
        return re.findall(r"\w+", text)

    # Letters that only Vietnamese uses (base letters with breve/circumflex/horn/stroke and
    # the five tone marks). A real PhoWhisper transcript of Vietnamese has them on most words.
    _VI_MARKS = re.compile(
        r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]"
    )
    VI_MARKED_SHARE = 0.35

    def _looks_vietnamese(self, text: str) -> bool:
        words = self._words(text)
        if len(words) < 4:
            return True  # too short to judge; keep the language ID's choice
        marked = sum(1 for w in words if self._VI_MARKS.search(w))
        return marked / len(words) >= self.VI_MARKED_SHARE

    SHORT_SENTENCE_WORDS = 4
    SAME_SPEAKER_GAP_S = 3.0
    CONTINUITY_BONUS = 0.05

    def _recheck_language(self, audio: np.ndarray, resp: dict[str, Any]) -> dict[str, Any]:
        """Second opinion on the spoken-language ID, seen failing in the live demo:

        * LID said Vietnamese but the transcript has few Vietnamese letters (a Vietnamese
          speaker reading English: "Hai harper guinea park ben in my store…");
        * very short sentences (< 4 words), where LID is unreliable ("I get a rash" came
          out as "Vì thất ban").

        The other language is transcribed too and the more confident result is kept; a
        short sentence arriving right after another one leans to that sentence's language
        (usually the same speaker continuing)."""
        if not isinstance(resp, dict) or not resp.get("ok"):
            return resp
        detected = resp.get("detected_lang")
        if detected not in ("vi", "en") or self.language_pair != ("vi", "en"):
            # VI-ZH / VI-KO: the router's pair-restricted LID decides (60/60 BTC clips);
            # these Vietnamese-letter / short-sentence rules were fitted on VI-EN only.
            return resp
        text = str(resp.get("text", "")).strip()
        if not text:
            return resp
        # The ASR router (src/pipeline/asr, worker side) already decodes short and ambiguous
        # utterances with both engines of the pair and keeps the better one; repeating that
        # here would compare uncalibrated confidences of two different engines.
        router_lid = bool(resp.get("engine")) and resp.get("lid_dual") is not None
        short = (not router_lid) and len(self._words(text)) < self.SHORT_SENTENCE_WORDS
        suspicious_vi = detected == "vi" and not short and not self._looks_vietnamese(text)
        if not (short or suspicious_vi):
            self._note_language(detected)
            return resp
        other = "en" if detected == "vi" else "vi"
        alt = self.client.transcribe_audio(
            audio, lang=other, timeout=self.request_timeout_s, microphone=True
        )
        if not isinstance(alt, dict) or not alt.get("ok") or not str(alt.get("text", "")).strip():
            self._note_language(detected)
            return resp
        conf = float(resp.get("confidence") or 0.0)
        alt_conf = float(alt.get("confidence") or 0.0)
        if suspicious_vi:
            # PhoWhisper is confidently wrong on English speech (live demo 13:24:18: the
            # Vietnamese gibberish beat the English reading). Few Vietnamese letters is
            # strong evidence on its own, so English wins unless it is clearly worse.
            take_alt = alt_conf >= 0.5 or alt_conf >= conf - 0.2
        else:
            recent = getattr(self, "_last_lang", None)
            recent_ok = time.monotonic() - getattr(self, "_last_lang_t", 0.0) <= self.SAME_SPEAKER_GAP_S
            bonus_alt = self.CONTINUITY_BONUS if (recent_ok and recent == other) else 0.0
            bonus_det = self.CONTINUITY_BONUS if (recent_ok and recent == detected) else 0.0
            take_alt = alt_conf + bonus_alt > conf + bonus_det
        print(
            f"[lang] {'suspicious-vi' if suspicious_vi else 'short'}: {detected} conf={conf:.2f} "
            f"{text[:40]!r} | {other} conf={alt_conf:.2f} {str(alt.get('text', ''))[:40]!r} "
            f"-> {other if take_alt else detected}",
            flush=True,
        )
        if take_alt:
            alt = dict(alt)
            alt["detected_lang"] = other
            alt["asr_ms"] = float(resp.get("asr_ms", 0.0)) + float(alt.get("asr_ms", 0.0))
            self._note_language(other)
            return alt
        self._note_language(detected)
        return resp

    def _note_language(self, lang: str) -> None:
        self._last_lang = lang
        self._last_lang_t = time.monotonic()

    _FILLERS = frozenset(
        {"oh", "uh", "um", "umm", "ah", "eh", "hmm", "mm", "hm", "ồ", "à", "ừ", "ờ", "ơ", "ừm", "hả", "ạ"}
    )

    def _is_filler(self, transcript: str) -> bool:
        words = self._words(transcript)
        return bool(words) and all(w in self._FILLERS for w in words)

    def _pipeline_idle(self) -> bool:
        return (
            self.state.stage in self._CONTINUOUS_IDLE_STAGES
            and not self.recorder.is_recording
            and not self._speaking.is_set()
            and not getattr(self.client, "is_busy", False)
        )

    def _continuous_loop(self, stop: threading.Event) -> None:
        """Capture side: record sentence after sentence without waiting for the pipeline."""
        failures = 0
        self._prepare_recorder_for_continuous()
        while not stop.is_set():
            ok, err_msg = self.recorder.start()
            if not ok:
                failures += 1
                self.status_banner_text = f"Không mở được micro: {err_msg}"
                self.notify_ui()
                if failures >= 5:
                    break
                stop.wait(1.0)  # mic problem: retry slowly instead of spinning
                continue
            failures = 0
            seg = self._live("listening")
            if self._proc_seg is None and self._segments.empty():
                self.status_banner_text = "Đang nghe… nói câu tiếp theo."
            self.notify_ui()
            # The recorder stops itself at the end of the sentence (or at 15 s).
            while not stop.is_set() and self.recorder.is_recording:
                stop.wait(0.02)
            speculative = getattr(self.recorder, "speculative_result", None)
            chunks, _dur = self.recorder.stop()
            if stop.is_set():
                break
            if not chunks or not getattr(self.recorder, "_speech_started", True):
                self._live_drop(seg)  # 15 s of room noise without speech is not a sentence
                continue
            audio = np.concatenate(chunks) if len(chunks) > 1 else np.asarray(chunks[0], dtype=np.float32)
            if seg is not None:
                seg["phase"] = "queued"
            self._segments.put((audio, seg, speculative))
            self.notify_ui()
        self._release_recorder()
        self.state.continuous_active = False
        self.notify_ui()

    def _segment_worker(
        self,
        stop: threading.Event,
        segments: "queue.Queue[tuple[np.ndarray, dict[str, Any] | None, Any]]",
        log_session: str | None = None,
    ) -> None:
        """Processing side: one sentence at a time (the board worker serves one request)."""
        run_id = uuid4().hex
        while not stop.is_set():
            try:
                audio, seg, speculative = segments.get(timeout=0.1)
            except queue.Empty:
                continue
            # Let the previous translation finish speaking first: TTS (VieNeu especially)
            # saturates the CPU, and MT run alongside it took 8-35 s instead of 1-3 s
            # (mic-replay test, 13/11/2026). The microphone keeps recording meanwhile.
            while self._speaking.is_set() and not stop.is_set():
                stop.wait(0.05)
            if stop.is_set():
                break
            self._proc_seg = seg
            audio_turn = begin_turn(self, "microphone", self.state.direction, audio,
                                    session=log_session, mode="conversation", run_id=run_id)
            try:
                try:
                    # microphone turn: keep the room's lead-in (see MIC_TRIM_THRESHOLD)
                    validated = prepare_recorded_audio(audio, trim_threshold=trim_threshold_for(True))
                except AudioValidationError as exc:
                    update_turn(self, audio_turn, status="error", error=str(exc))
                    self._live_drop(seg)
                    continue
                self._transcribe_validated(
                    validated,
                    run_async=False,
                    auto_prefix="Đã tách câu. ",
                    precomputed=speculative,
                    audio_turn=audio_turn,
                )
            except Exception as exc:  # keep listening whatever one sentence did
                update_turn(self, audio_turn, status="error", error=str(exc))
                self.status_banner_text = f"Lỗi khi xử lý câu: {type(exc).__name__}: {exc}"
                self.notify_ui()
            finally:
                self._proc_seg = None

    def stop_recording_and_transcribe(
        self,
        *,
        run_async: bool = False,
        auto_stopped: bool = False,
    ) -> str:
        """Stop microphone recording, validate audio, and run offline ASR."""
        speculative = (
            getattr(self.recorder, "speculative_result", None)
            if getattr(self.recorder, "auto_stopped_due_to_silence", False) is True
            else None
        )
        chunks, _dur = self.recorder.stop()
        if not chunks:
            self.state.stage = "MIC_ERROR"
            self.status_banner_text = (
                "Không thu được âm thanh từ micro. "
                "Bấm Thu âm (F1) để thử lại hoặc gõ câu trực tiếp."
            )
            self.notify_ui()
            return self.state.stage

        raw_audio = (
            np.concatenate(chunks)
            if len(chunks) > 1
            else np.asarray(chunks[0], dtype=np.float32)
        )
        audio_turn = begin_turn(self, "microphone", self.state.direction, raw_audio, session=self._recording_log_session)
        try:
            # microphone turn: keep the room's lead-in (see MIC_TRIM_THRESHOLD)
            validated_audio = prepare_recorded_audio(raw_audio, trim_threshold=trim_threshold_for(True))
        except AudioValidationError as exc:
            update_turn(self, audio_turn, status="error", error=str(exc))
            self.state.stage = "MIC_ERROR"
            self.status_banner_text = (
                f"Bản thu không dùng được: {exc}"
            )
            self.notify_ui()
            return self.state.stage

        if getattr(self.recorder, "auto_stopped_due_to_silence", False) is True:
            auto_prefix = "Đã tự dừng khi bạn ngừng nói. "
        elif auto_stopped or getattr(self.recorder, "auto_stopped_due_to_limit", False):
            auto_prefix = "Đã đủ 15 giây, tự dừng thu. "
        else:
            auto_prefix = ""
        return self._transcribe_validated(
            validated_audio, run_async=run_async, auto_prefix=auto_prefix, precomputed=speculative,
            audio_turn=audio_turn,
        )

    def _transcribe_validated(
        self,
        validated_audio: np.ndarray,
        *,
        run_async: bool,
        auto_prefix: str = "",
        precomputed: Any = None,
        audio_turn: str = "",
    ) -> str:
        """ASR -> (auto) MT -> (auto) TTS for one recorded sentence.

        ``precomputed``: the ASR response the endpoint probe already computed for exactly
        this speech (semantic endpointing); used instead of transcribing again when it was
        made for the same language request."""
        job_id = self.state.next_job_id()
        self.state.stage = "TRANSCRIBING_ASR"
        self._live("transcribing")
        dur_sec = float(validated_audio.size) / 16000.0
        self.status_banner_text = (
            f"{auto_prefix}Đang nhận dạng giọng nói ({dur_sec:.1f} giây âm thanh)…"
        )
        self.notify_ui()

        def _asr_body() -> None:
            # Language ID only in Hội thoại (continuous); in Từng câu the user picks the
            # direction with F2 and it is never overridden (user request 12/11/2026).
            # Hội thoại always recognises both languages (fixed, not a setting): user request
            # "nếu là chế độ dịch hội thoại thì để chế độ là cố định và phải nhận diện 2 loại".
            use_auto = bool(getattr(self.state, "continuous_active", False))
            lang = "auto" if use_auto else self.state.source_lang
            if (
                isinstance(precomputed, dict)
                and precomputed.get("ok")
                and precomputed.get("_lang_req") == lang
            ):
                resp = {k: v for k, v in precomputed.items() if k != "_lang_req"}
                resp["speculative"] = True
            else:
                kwargs: dict[str, Any] = {"pair": tuple(self.asr_pair)} if use_auto else {}
                with self._worker_lock:
                    resp = self.client.transcribe_audio(
                        validated_audio, lang=lang, timeout=self.request_timeout_s, microphone=True, **kwargs
                    )
            if not self.state.is_job_active(job_id):
                update_turn(self, audio_turn, status="error", error="cancelled")
                return
            if use_auto:
                with self._worker_lock:
                    resp = self._recheck_language(validated_audio, resp)
                if not self.state.is_job_active(job_id):
                    update_turn(self, audio_turn, status="error", error="cancelled")
                    return

            ok = bool(resp.get("ok", False))
            err_code = resp.get("error_code")
            transcript = str(resp.get("text", "")).strip()
            asr_conf = resp.get("confidence")
            asr_ms = float(resp.get("asr_ms", 0.0))

            continuous = bool(getattr(self.state, "continuous_active", False))
            if not ok or err_code or not transcript:
                update_turn(self, audio_turn, status="error" if err_code or not ok else "empty",
                            error=str(resp.get("error_message") or err_code or "empty ASR"))
            if continuous and (not ok or err_code or not transcript):
                # Continuous listening: a cough or a mumble is not worth an error card.
                self._live_drop()
                self.state.stage = "IDLE"
                self.status_banner_text = "Không nghe rõ câu vừa rồi. Đang nghe tiếp…"
                self.notify_ui()
                return
            if continuous and self._is_filler(transcript):
                update_turn(self, audio_turn, status="empty", asr_text=transcript, error="filler")
                # "Oh", "Uh", "Ồ": a breath, cough or click cut out as a sentence.
                self._live_drop()
                self.state.stage = "IDLE"
                self.status_banner_text = "Đang nghe tiếp…"
                self.notify_ui()
                return
            if not ok or err_code or not transcript:
                self.state.stage = "MIC_ERROR"
                msg = resp.get("error_message") or (
                    "Không nhận diện được lời nói từ micro."
                )
                self.status_banner_text = (
                    f"Không nhận dạng được giọng nói: {msg} "
                    "Hãy thu lại hoặc gõ câu trực tiếp."
                )
                self.notify_ui()
                return

            self.transcript_text = transcript
            self._live("translating", transcript)
            auto_switched_note = ""
            detected = resp.get("detected_lang") if isinstance(resp, dict) else None
            pair = self.language_pair
            if detected in pair:
                # Spoken language ID already chose the ASR model; follow it.
                other = pair[1] if detected == pair[0] else pair[0]
                wanted = make_direction(detected, other)
                if self.state.direction != wanted:
                    self.state.direction = wanted
                    self._preload_effective_tier()
                auto_switched_note = f" · nhận ra tiếng {LANG_NAMES_VI[detected]}"
            mismatch_warn = detect_language_mismatch_warning(
                transcript, self.state.direction
            )
            if mismatch_warn is not None and detected not in pair:
                src, tgt = split_direction(self.state.direction)
                self.state.direction = make_direction(tgt, src)
                self._preload_effective_tier()
                auto_switched_note = f" · tự chuyển sang {self._direction_label()}"
                mismatch_warn = detect_language_mismatch_warning(
                    transcript, self.state.direction
                )

            self.state.current_source_revision = compute_source_revision(
                transcript, self.state.direction, self.state.effective_mt_tier
            )
            self.state.language_mismatch_warning = mismatch_warn
            update_turn(self, audio_turn, direction=self.state.direction, asr_text=transcript)
            self.state.last_asr_confidence = (
                float(asr_conf) if asr_conf is not None else None
            )
            self.last_asr_ms = asr_ms
            self.state.last_outcome = None

            low_conf = (
                self.state.last_asr_confidence is not None
                and self.state.last_asr_confidence < 0.72
            )
            if self.state.auto_translate_after_asr:
                self.status_banner_text = (
                    f"Đã nhận dạng giọng nói{auto_switched_note}. Đang dịch và kiểm tra an toàn…"
                )
                self.notify_ui()
                self._run_translation_sync(
                    transcript,
                    job_id=job_id,
                    expected_revision=self.state.current_source_revision,
                    wait_for_ready_seconds=self.ready_wait_s if run_async else 0.0,
                    audio_turn=audio_turn,
                )
            else:
                self._review_audio_turn = audio_turn
                self.state.stage = "REVIEWING_TRANSCRIPT"
                conf_pct = (
                    f"{self.state.last_asr_confidence * 100:.0f}%"
                    if self.state.last_asr_confidence is not None
                    else "N/A"
                )
                warn = " Độ tin cậy thấp — hãy đọc lại thật kỹ." if low_conf else ""
                self.status_banner_text = (
                    f"Đã nhận dạng (tin cậy {conf_pct}){auto_switched_note}.{warn} "
                    "Sửa câu nguồn nếu cần rồi bấm Dịch (F3)."
                )
                self.notify_ui()

        def _asr_task() -> None:
            try:
                _asr_body()
            except Exception as exc:
                update_turn(self, audio_turn, status="error", error=str(exc))
                raise

        if run_async:
            threading.Thread(target=_asr_task, daemon=True).start()
        else:
            _asr_task()
        return self.state.stage

    # ------------------------------------------------------------------
    # Button 3: Translation with Mandatory Safety Gate & Revision Binding
    # ------------------------------------------------------------------
    def translate_current_transcript(
        self,
        source_text: str | None = None,
        *,
        run_async: bool = False,
    ) -> str:
        """Translate the current transcript text through the clinical safety gate."""
        if self.state.stage == "RECORDING_MIC" or self.recorder.is_recording:
            return self.stop_recording_and_transcribe(run_async=run_async)

        if self.state.stage == "TRANSLATING_MT" or getattr(
            self.client, "is_busy", False
        ):
            self.status_banner_text = (
                "Đang dịch câu trước. Đợi xong hoặc bấm Hủy (Esc)."
            )
            self.notify_ui()
            return self.state.stage

        text_to_translate = (
            source_text if source_text is not None else self.transcript_text
        ).strip()
        self.transcript_text = text_to_translate
        expected_revision = compute_source_revision(
            text_to_translate, self.state.direction, self.state.effective_mt_tier
        )
        self.state.current_source_revision = expected_revision
        self.state.language_mismatch_warning = detect_language_mismatch_warning(
            text_to_translate, self.state.direction
        )

        if not text_to_translate:
            self.state.stage = "IDLE"
            self.state.last_outcome = None
            self.status_banner_text = (
                "Chưa có câu để dịch. Bấm Thu âm (F1) hoặc gõ câu vào ô Câu nguồn."
            )
            self.notify_ui()
            return self.state.stage

        job_id = self.state.next_job_id()
        audio_turn = self._review_audio_turn or begin_turn(self, "typed", self.state.direction)
        self._review_audio_turn = ""
        self.state.stage = "TRANSLATING_MT"
        self.state.last_outcome = None
        self.status_banner_text = (
            "Đang dịch và kiểm tra số · liều · đơn vị · phủ định…"
        )
        self.notify_ui()

        if run_async:
            threading.Thread(
                target=self._run_translation_sync,
                args=(text_to_translate, job_id, expected_revision, self.ready_wait_s, audio_turn),
                daemon=True,
            ).start()
        else:
            self._run_translation_sync(
                text_to_translate,
                job_id=job_id,
                expected_revision=expected_revision,
                wait_for_ready_seconds=0.0,
                audio_turn=audio_turn,
            )
        return self.state.stage

    def _run_translation_sync(
        self,
        source_text: str,
        job_id: int,
        expected_revision: str | None = None,
        wait_for_ready_seconds: float = 0.0,
        audio_turn: str = "",
    ) -> DesktopTranslationOutcome | None:
        req_rev = expected_revision or compute_source_revision(
            source_text, self.state.direction, self.state.effective_mt_tier
        )
        # Continuous mode: the sentence this translation belongs to (live_segments).
        seg = self._proc_seg if getattr(self.state, "continuous_active", False) else None
        try:
            with self._worker_lock:
                outcome = self.client.translate(
                    source_text,
                    direction=self.state.direction,
                    tier=self.state.model_tier,
                    rehearsal_mode=self.state.rehearsal_mode,
                    wait_for_ready_seconds=wait_for_ready_seconds,
                    timeout=self.request_timeout_s,
                    asr_ms=self.last_asr_ms,
                    asr_confidence=self.state.last_asr_confidence,
                )
        except Exception as exc:
            update_turn(self, audio_turn, status="error", asr_text=source_text, error=str(exc))
            raise

        # CRITICAL FIX #1: Discard late/stale outcome if job was cancelled OR source_revision changed!
        if (
            not self.state.is_job_active(job_id)
            or self.state.current_source_revision != req_rev
            or not outcome.is_current_for(self.state.current_source_revision)
        ):
            update_turn(self, audio_turn, status="error", error="cancelled or stale translation")
            self._finish_segment(seg, "error")
            return None

        outcome = bind_outcome(self, audio_turn, outcome)
        self.state.last_outcome = outcome
        auto_play = False

        if outcome.origin == "ERROR":
            self.state.stage = "PIPELINE_ERROR"
            self.status_banner_text = (
                f"Không dịch được: {outcome.error_message or outcome.error_code}"
            )
        elif not outcome.safety_passed or outcome.origin == "BLOCKED":
            self.state.stage = "SAFETY_BLOCKED"
            reasons = format_safety_block_reason(outcome.safety_issue_codes)
            mismatch_hint = (
                f"\n{self.state.language_mismatch_warning}"
                if self.state.language_mismatch_warning
                else ""
            )
            self.status_banner_text = (
                "Đã chặn bản dịch tự động. Sửa câu nguồn hoặc nói lại rõ hơn.\n"
                f"{reasons}{mismatch_hint}"
            )
        elif self.state.auto_play_after_translate and outcome.translated_text.strip():
            # Speed-first mode: the safety gate passed, so speak at once. Opting into
            # this mode stands in for the per-turn "Tôi đã đối chiếu" click; the audio
            # sink still re-checks the gate before anything is played.
            outcome = outcome.with_confirmation(True)
            self.state.last_outcome = outcome
            self.state.stage = "READY_TO_PLAY"
            self.status_banner_text = "Đã dịch, đạt kiểm tra an toàn. Đang phát qua loa…"
            auto_play = True
        elif outcome.requires_confirmation:
            self.state.stage = "AWAITING_CONFIRMATION"
            self.status_banner_text = (
                "Đọc lại bản dịch, so với câu nguồn rồi bấm “Tôi đã đối chiếu” "
                "để phát hoặc sao chép."
            )
        else:
            self.state.stage = "READY_TO_PLAY"
            self.status_banner_text = (
                "Đã dịch xong. Hãy đối chiếu với câu nguồn trước khi sử dụng."
            )

        if seg is not None:
            seg["request_id"] = outcome.request_id
            seg["direction"] = f"{outcome.source_lang}_to_{outcome.target_lang}"
            if outcome.origin == "ERROR":
                self._finish_segment(seg, "error")
            elif not outcome.safety_passed or outcome.origin == "BLOCKED":
                self._finish_segment(seg, "blocked")
            elif not auto_play:
                self._finish_segment(seg, "done")
        if auto_play:
            self._speaking.set()  # before the UI sees READY_TO_PLAY
        self._record_privacy_safe_log("translate", outcome)
        self.notify_ui()
        if auto_play:
            extra = {"segment": seg} if seg is not None else {}
            started, _msg = self.play_verified_audio(run_async=True, **extra)
            if not started:
                self._speaking.clear()
                self._finish_segment(seg, "done")
        return outcome

    def _finish_segment(self, seg: dict[str, Any] | None, phase: str) -> None:
        """Give a continuous-mode sentence its final phase: done | blocked | error."""
        if seg is not None and seg.get("phase") not in ("done", "blocked", "error"):
            seg["phase"] = phase
            self.notify_ui()

    # ------------------------------------------------------------------
    # Separated Confirmation vs Non-Blocking Audio Playback (Issues #5, #6)
    # ------------------------------------------------------------------
    def confirm_translation(self) -> tuple[bool, str]:
        """Mark the current translation outcome as confirmed by the user (single source of truth)."""
        outcome = self.state.last_outcome
        if outcome is None:
            return False, "Chưa có kết quả dịch để đối chiếu."
        if not outcome.is_current_for(self.state.current_source_revision):
            self.state.last_outcome = None
            self.state.stage = "REVIEWING_TRANSCRIPT"
            msg = "Bản dịch không còn khớp với văn bản nguồn hiện tại. Vui lòng dịch lại."
            self.status_banner_text = msg
            self.notify_ui()
            return False, msg
        if not outcome.safety_passed or not outcome.translated_text.strip():
            return False, "Không thể xác nhận bản dịch đã bị chặn bởi cổng an toàn."

        confirmed_outcome = outcome.with_confirmation(True)
        self.state.last_outcome = confirmed_outcome
        self.state.stage = "READY_TO_PLAY"
        self.status_banner_text = (
            "Đã đối chiếu. Có thể phát âm hoặc sao chép bản dịch."
        )
        self.notify_ui()
        return True, self.status_banner_text

    def play_verified_audio(
        self, *, run_async: bool = False, segment: dict[str, Any] | None = None
    ) -> tuple[bool, str]:
        """Synthesize and play TTS audio on a worker thread without freezing the UI.

        ``segment``: the continuous-mode sentence being spoken (phase speaking -> done)."""
        outcome = self.state.last_outcome
        if outcome is None:
            return False, "Chưa có bản dịch để phát âm thanh."
        if not outcome.is_current_for(self.state.current_source_revision):
            self.state.last_outcome = None
            return False, "Văn bản nguồn đã thay đổi, vui lòng dịch lại trước khi phát."
        if outcome.requires_confirmation and not outcome.confirmed_by_user:
            msg = "Bấm “Tôi đã đối chiếu” trước khi phát bản dịch."
            self.status_banner_text = msg
            self.notify_ui()
            return False, msg

        job_id = self.state.active_job_id

        def _on_tts_stage(new_stage: str) -> None:
            if not self.state.is_job_active(job_id):
                return
            self.state.stage = new_stage
            if new_stage == "PLAYING_TTS" and segment is not None:
                segment["phase"] = "speaking"
            stage_labels = {
                "LOADING_TTS": "Đang nạp giọng đọc…",
                "SYNTHESIZING_TTS": "Đang tạo âm thanh bản dịch…",
                "PLAYING_TTS": "Đang phát bản dịch qua loa. Bấm Dừng để ngắt.",
            }
            if new_stage in stage_labels:
                self.status_banner_text = stage_labels[new_stage]
            self._sync_model_states_from_client()
            self.notify_ui()

        self._speaking.set()

        def _tts_worker() -> tuple[bool, str]:
            try:
                return _tts_body()
            finally:
                self._end_speaking()
                self._finish_segment(segment, "done")

        def _tts_body() -> tuple[bool, str]:
            try:
                played, msg = play_logged(
                    self, outcome,
                    user_confirmed=outcome.confirmed_by_user,
                    on_stage_change=_on_tts_stage,
                )
            except RuntimeError as exc:
                self.state.stage = "SAFETY_BLOCKED"
                self.status_banner_text = str(exc)
                self._sync_model_states_from_client()
                self.notify_ui()
                return False, str(exc)

            stats = getattr(self.client, "last_tts_stats", None)
            if played and stats is not None:
                self.turn_log.write(
                    "tts",
                    request_id=outcome.request_id,
                    direction=f"{outcome.source_lang}_to_{outcome.target_lang}",
                    voice=stats.voice,
                    first_audio_ms=round(stats.first_audio_ms, 1),
                    tts_total_ms=round(stats.total_ms, 1),
                    audio_seconds=round(stats.audio_seconds, 2),
                    machine_turn_ms=round(
                        outcome.asr_ms + outcome.mt_ms + outcome.norm_ms + stats.first_audio_ms, 1
                    ),
                    # Where the time to first audio went (streaming engine only): first chunk
                    # synthesized, output device opened, waits for synthesis between chunks.
                    **{
                        key: round(float(value), 1)
                        for key in ("synth_first_ms", "device_open_ms", "gap_ms")
                        if isinstance(value := getattr(stats, key, None), (int, float))
                        and not isinstance(value, bool)
                    },
                    **({"tts_cached": True} if getattr(stats, "cached", False) is True else {}),
                )
            self._sync_model_states_from_client()
            if self.state.is_job_active(job_id):
                self.state.stage = "READY_TO_PLAY"
                self.status_banner_text = msg
                self.notify_ui()
            return played, msg

        if run_async:
            threading.Thread(target=_tts_worker, daemon=True).start()
            return True, "Đang chuẩn bị phát âm thanh..."
        return _tts_worker()

    def confirm_and_play_audio(
        self, *, run_async: bool = False
    ) -> tuple[bool, str]:
        """Confirm clinical translation and invoke verified audio playback."""
        ok_conf, msg_conf = self.confirm_translation()
        if not ok_conf:
            return False, msg_conf
        return self.play_verified_audio(run_async=run_async)

    def stop_audio(self) -> None:
        """Immediately stop active TTS playback."""
        if hasattr(self.client, "stop_audio_playback"):
            self.client.stop_audio_playback()
        if self.state.stage in ("LOADING_TTS", "SYNTHESIZING_TTS", "PLAYING_TTS"):
            self.state.stage = "READY_TO_PLAY"
            self.status_banner_text = "Đã dừng phát."
            self.notify_ui()

    # ------------------------------------------------------------------
    # Rehearsal Sample Loading
    # ------------------------------------------------------------------
    def load_next_rehearsal_sample(self, *, auto_translate: bool = False) -> str:
        """Load a clinical rehearsal sentence into the transcript box via update_source_text."""
        sample = REHEARSAL_SAMPLES[self._sample_index % len(REHEARSAL_SAMPLES)]
        self._sample_index += 1

        if self.state.source_lang not in ("vi", "en"):
            # Rehearsal sentences exist in Vietnamese and English only.
            self.toggle_language_direction()
        src = sample.vi if self.state.source_lang == "vi" else sample.en
        self.update_source_text(src, source="sample")
        self.status_banner_text = "Đã nạp câu mẫu diễn tập. Bấm Dịch (F3)."
        self.notify_ui()
        if auto_translate:
            self.translate_current_transcript(src, run_async=True)
        return src

    # ------------------------------------------------------------------
    # Cancel & Reset
    # ------------------------------------------------------------------
    def cancel_active_job(self, *, restart_worker: bool = True) -> None:
        """Cancel any in-flight recording, ASR, MT, or TTS task."""
        was_busy = self.state.stage in (
            "RECORDING_MIC",
            "TRANSCRIBING_ASR",
            "TRANSLATING_MT",
            "LOADING_TTS",
            "SYNTHESIZING_TTS",
            "PLAYING_TTS",
        ) or getattr(self.client, "is_busy", False)
        self.state.cancel_active_job()
        if self.recorder.is_recording:
            self.recorder.stop()
        if hasattr(self.client, "stop_audio_playback"):
            self.client.stop_audio_playback()
        if hasattr(self.client, "cancel_active_request"):
            self.client.cancel_active_request(
                restart_worker_if_busy=restart_worker
            )
        self._sync_model_states_from_client()
        if was_busy:
            self.state.stage = (
                "REVIEWING_TRANSCRIPT"
                if self.transcript_text.strip()
                else "IDLE"
            )
            self.status_banner_text = (
                "Đã hủy tác vụ đang chạy."
            )
            self.notify_ui()

    def reset_session(self) -> None:
        """Clear current transcript, translation, confirmation, and session history back to IDLE."""
        self.stop_continuous()
        self.cancel_active_job(restart_worker=False)
        self._review_audio_turn = ""
        if self.translation_audio is not None:
            self.translation_audio.new_session()
        self.transcript_text = ""
        self.state.current_source_revision = "empty"
        self.state.language_mismatch_warning = None
        self.state.last_outcome = None
        self.state.last_asr_confidence = None
        self.last_asr_ms = 0.0
        self.state.clear_session_history()
        self.state.stage = "IDLE"
        self.status_banner_text = (
            "Đã bắt đầu phiên mới. Bấm Thu âm (F1) hoặc gõ câu cần dịch."
        )
        self.notify_ui()

    def shutdown(self) -> None:
        """Cleanly stop recorder, worker process, and temporary audio files."""
        self.stop_continuous()
        self.cancel_active_job(restart_worker=False)
        self.client.close()
        cleanup_stale_temp_audio()
