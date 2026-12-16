"""Thin adapter between the web server and DesktopController (Tk-free).

* Builds the DesktopController (or, with MEDIVOICE_WEB_FAKE=1, one with the fake client and
  recorder from src/web/fake.py).
* Converts controller state into JSON snapshots for the browser.
* Records per-turn measured timings by wrapping the client instance's ``translate`` and
  ``synthesize_and_play_verified`` (instance attributes only; the controller and client source
  files are not modified).
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from src.desktop.controller import DesktopController
from src.desktop.pipeline_client import asr_router_enabled
from src.desktop.model_manifest import ROOT
from src.desktop.state import FRIENDLY_SAFETY_MESSAGES, MT_TIERS, PAIR_MT_TIER, pair_id

from src.clinical.emergency import match_turn as emergency_match
from src.web.batch import BatchJob
from src.web.health_adapter import HealthAdapter
from src.web.learn_adapter import ActivityGuard, Busy, LearnAdapter

def asr_preload_expected() -> bool:
    """True when the worker loads ASR at start (pipeline_client: MEDIVOICE_ASR_PRELOAD)."""
    return asr_router_enabled() and os.environ.get("MEDIVOICE_ASR_PRELOAD", "1").strip() != "0"


def audio_log_enabled() -> bool:
    """True only for evaluation runs that must keep every turn's input and output WAV."""
    return os.environ.get("MEDIVOICE_AUDIO_LOG", "0").strip() == "1"


BUSY_STAGES = ("RECORDING_MIC", "TRANSCRIBING_ASR", "TRANSLATING_MT")
PLAY_STAGES = ("LOADING_TTS", "SYNTHESIZING_TTS", "PLAYING_TTS")
TIER_LABELS = {
    "vinai_ct2": "VinAI Translate v2 (INT8)",
    "marian_fast": "MarianMT (chỉ Việt → Anh)",
    "nllb_candidate": "NLLB-200 600M",
}
PAIR_LABELS = {"vi-en": "Việt ⇄ Anh", "vi-zh": "Việt ⇄ Trung", "vi-ko": "Việt ⇄ Hàn"}
# Translation quality/speed modes (contract with the pipeline: controller.set_translation_mode,
# controller.state.translation_modes, supported_pairs() items with "modes"). Korean first.
MODE_LANGS = ("ko",)  # always shown; another language appears once it offers two modes
MODE_LANGS_ALL = ("ko", "zh")
TRANSLATION_MODES = ("fast", "accurate")
MODE_NOTES_DEFAULT = {"fast": "Nhanh hơn", "accurate": "Chậm hơn, chính xác hơn"}


def _pair_item_id(item: Any) -> str:
    """supported_pairs() items are pair ids ("vi-ko") or dicts carrying one ("id"/"pair")."""
    if isinstance(item, dict):
        return str(item.get("id") or item.get("pair") or "")
    return str(item)


def friendly_codes(codes: Any) -> list[str]:
    return [FRIENDLY_SAFETY_MESSAGES.get(c, f"Quy tắc an toàn: {c}") for c in (codes or ())]


def outcome_kind(outcome: Any) -> str:
    if outcome.origin == "ERROR":
        return "error"
    if not outcome.safety_passed or outcome.origin == "BLOCKED":
        return "blocked"
    if outcome.safety_issue_codes:
        return "advisory"
    return "ok"


class WebBackend:
    def __init__(
        self,
        *,
        fake: bool = False,
        project_root: Path | None = None,
        start_worker: bool = True,
        replay_dir: str | None = None,
    ) -> None:
        self.fake = fake
        # Real models, but the "microphone" replays WAV files (testing Hội thoại hands-free).
        self.mic_replay = None if fake else (replay_dir or None)
        self.project_root = project_root or ROOT
        self.dirty = threading.Event()
        self.version = 0
        self._turns: "OrderedDict[int, dict[str, Any]]" = OrderedDict()
        self._turn_lock = threading.Lock()
        self.started_at = time.time()
        # Emergency check per turn (src/clinical/emergency.py), cached by id + texts.
        self._emergency_cache: dict[tuple[int, str, str], Any] = {}
        # The latest Hội thoại run: turns with request_id > after belong to it (visit summary).
        self.conv_run: dict[str, Any] | None = None
        # Emergency alert sound (browser-generated beeps), off by default; saved with the settings.
        self.alert_sound = False

        if fake:
            from src.web.fake import FakePipelineClient, FakeRecorder  # noqa: PLC0415

            client: Any = FakePipelineClient()
            recorder: Any = FakeRecorder()
            self.controller = DesktopController(
                project_root=self.project_root,
                client=client,
                recorder=recorder,
                on_state_changed=self._on_state,
                start_worker=False,
            )
            client.on_message = self.controller._handle_worker_message  # noqa: SLF001
        else:
            recorder = None
            if self.mic_replay:
                from src.web.fake import WavReplayRecorder  # noqa: PLC0415

                recorder = WavReplayRecorder(self.mic_replay)
            self.controller = DesktopController(
                project_root=self.project_root,
                recorder=recorder,
                on_state_changed=self._on_state,
                start_worker=False,
            )
        # The per-turn audio log (input + spoken WAV of every turn) was only for the organisers'
        # field-test evidence. It is off in the product: a 24/7 session must not fill the disk.
        # MEDIVOICE_AUDIO_LOG=1 brings it back for an evaluation run.
        self.translation_audio = None
        if audio_log_enabled():
            from src.web.translation_audio import TranslationAudioStore

            source = "simulated" if fake else "replay" if self.mic_replay else "microphone"
            self.translation_audio = TranslationAudioStore(self.project_root / "logs" / "translation_audio", source)
        self.controller.translation_audio = self.translation_audio
        self._wrap_client(self.controller.client)
        if fake:
            from src.web.fake import install_translation_modes  # noqa: PLC0415

            install_translation_modes(self.controller)
        self.guard = ActivityGuard(self.controller)
        # turn_source: the learn module reads finished turns ("Câu của tôi") through history(),
        # a read-only copy of the session history; the Translate screen's state is not touched.
        self.learn = LearnAdapter(self.controller, self.guard, fake=fake, turn_source=self.history)
        store_path = (self.project_root / "logs" / "health" / "fake_station") if fake else None
        self.health = HealthAdapter(fake=fake, store_path=store_path)
        if fake:
            _seed_fake_health(self.health)
        self.batches: dict[int, BatchJob] = {}
        self.active_batch: BatchJob | None = None
        self.worker_started = False
        if start_worker:
            self.start_worker()
        self._restore_settings()

    # ------------------------------------------------------------------
    # Saved settings (pair, voice, auto-play, translation modes) in logs/web/
    # ------------------------------------------------------------------
    @property
    def settings_path(self) -> Path:
        override = os.environ.get("MEDIVOICE_WEB_SETTINGS")
        if override:  # screenshot tools start from a clean file
            return Path(override)
        name = "settings_fake.json" if self.fake else "settings.json"
        return self.project_root / "logs" / "web" / name

    def _save_settings(self) -> None:
        st = self.controller.state
        data = {
            "pair": pair_id(self.controller.language_pair),
            "auto_play": bool(st.auto_play_after_translate),
            "voice": st.tts_voice,
            "alert_sound": bool(self.alert_sound),
            "translation_modes": dict(getattr(st, "translation_modes", None) or {}),
        }
        try:
            path = self.settings_path
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass  # settings still apply for this run

    def _restore_settings(self) -> None:
        """Apply the settings saved by the last run; anything unknown or no longer
        available is skipped (the default stays)."""
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        c = self.controller
        if isinstance(data.get("auto_play"), bool):
            c.state.auto_play_after_translate = data["auto_play"]
        if isinstance(data.get("alert_sound"), bool):
            self.alert_sound = data["alert_sound"]
        if data.get("voice") in ("female", "male"):
            try:
                c.set_tts_voice(data["voice"])
            except Exception:
                pass
        modes = data.get("translation_modes")
        if isinstance(modes, dict) and self.translation_modes_available():
            for lang, mode in modes.items():
                if lang in MODE_LANGS_ALL and mode in TRANSLATION_MODES:
                    try:
                        c.set_translation_mode(lang, mode)
                    except Exception:
                        pass
        pid = data.get("pair")
        if isinstance(pid, str) and pid != pair_id(c.language_pair):
            try:
                c.set_language_pair(pid)
            except Exception:
                pass  # pair no longer installed: stay on the default
        self.mark_dirty()

    # ------------------------------------------------------------------
    def start_worker(self) -> None:
        """Start the model worker, warm the TTS engine and verify model digests (background)."""
        if self.worker_started:
            return
        self.worker_started = True
        c = self.controller
        c.client.start()
        c.client.preload_tts_async()
        if not self.fake:
            c.reverify_models_async()
            self._start_resource_guard()
        self.mark_dirty()

    def _start_resource_guard(self) -> None:
        """Every 5 s: temperatures and free RAM (src/pipeline/placement.py). Low RAM frees the
        idle language pairs' models; heat turns voice prefetch off until it cools down."""
        from src.pipeline import placement  # noqa: PLC0415

        self.governor = placement.Governor(release_idle=getattr(self.controller.client, "release_idle_models", None))

        def _loop() -> None:
            while not getattr(self, "_guard_stop", False):
                try:
                    if self.governor.step(placement.guard_cached(max_age_s=4.0)):
                        self.mark_dirty()
                except Exception:  # noqa: BLE001 - a sensor read must never stop the app
                    pass
                time.sleep(5.0)

        threading.Thread(target=_loop, name="resource-guard", daemon=True).start()

    def shutdown(self) -> None:
        self._guard_stop = True
        if self.active_batch is not None:
            self.active_batch.cancel.set()
        try:
            self.controller.shutdown()
        except Exception:
            pass
        if self.translation_audio is not None:
            self.translation_audio.close()

    def mark_dirty(self) -> None:
        self.version += 1
        self.dirty.set()

    def _on_state(self, _state: Any) -> None:
        self.mark_dirty()

    # ------------------------------------------------------------------
    # Measured timings per request id
    # ------------------------------------------------------------------
    def _wrap_client(self, client: Any) -> None:
        orig_translate = client.translate
        orig_play = client.synthesize_and_play_verified

        def translate(*args: Any, **kwargs: Any) -> Any:
            outcome = orig_translate(*args, **kwargs)
            try:
                with self._turn_lock:
                    self._turns[int(outcome.request_id)] = {
                        "asr_ms": round(float(outcome.asr_ms), 1),
                        "mt_ms": round(float(outcome.mt_ms) + float(outcome.norm_ms), 1),
                        "source_lang": outcome.source_lang,
                        "target_lang": outcome.target_lang,
                        "engine": outcome.engine_label,
                        "tts_first_ms": None,
                        "origin": outcome.origin,
                        "asr_confidence": (
                            round(float(outcome.asr_confidence), 4)
                            if outcome.asr_confidence is not None
                            else None
                        ),
                    }
                    while len(self._turns) > 1200:
                        self._turns.popitem(last=False)
            except Exception:
                pass
            return outcome

        def synthesize_and_play_verified(outcome: Any, *args: Any, **kwargs: Any) -> Any:
            before = getattr(client, "last_tts_stats", None)
            t0 = time.perf_counter()
            first_seen: list[float] = []
            user_cb = kwargs.get("on_stage_change")

            def _stage(s: str) -> None:
                if s == "PLAYING_TTS" and not first_seen:
                    first_seen.append((time.perf_counter() - t0) * 1000.0)
                if user_cb is not None:
                    user_cb(s)

            kwargs["on_stage_change"] = _stage
            result = orig_play(outcome, *args, **kwargs)
            stats = getattr(client, "last_tts_stats", None)
            first = None
            if stats is not None and stats is not before:
                first = float(getattr(stats, "first_audio_ms", 0.0)) or None
            if first is None and first_seen and isinstance(result, tuple) and result and result[0]:
                first = first_seen[0]
            with self._turn_lock:
                turn = self._turns.get(int(outcome.request_id))
                if turn is not None and first is not None:
                    turn["tts_first_ms"] = round(first, 1)
            self.mark_dirty()
            return result

        client.translate = translate
        client.synthesize_and_play_verified = synthesize_and_play_verified

    def _timing(self, rid: int, fallback_ms: float = 0.0) -> dict[str, Any]:
        with self._turn_lock:
            t = dict(self._turns.get(int(rid), {}))
        if not t:
            return {"asr_ms": None, "mt_ms": round(fallback_ms, 1), "tts_first_ms": None, "total_ms": None}
        total = None
        if t.get("tts_first_ms") is not None:
            total = round((t.get("asr_ms") or 0) + (t.get("mt_ms") or 0) + t["tts_first_ms"], 1)
        t["total_ms"] = total
        return t

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------
    def _outcome_json(self, outcome: Any, current_rev: str) -> dict[str, Any]:
        timing = self._timing(outcome.request_id)
        kind = outcome_kind(outcome)
        return {
            "request_id": outcome.request_id,
            "kind": kind,
            "origin": outcome.origin,
            "source_text": outcome.source_text,
            "translated_text": outcome.translated_text if kind in ("ok", "advisory") else "",
            "source_lang": outcome.source_lang,
            "target_lang": outcome.target_lang,
            "codes": list(outcome.safety_issue_codes),
            "reasons": friendly_codes(outcome.safety_issue_codes),
            "error": outcome.error_message or outcome.error_code or "",
            "engine": outcome.engine_label,
            "asr_confidence": outcome.asr_confidence,
            "asr_ms": timing.get("asr_ms") if timing.get("asr_ms") is not None else round(outcome.asr_ms, 1),
            "mt_ms": timing.get("mt_ms") if timing.get("mt_ms") is not None else round(outcome.mt_ms + outcome.norm_ms, 1),
            "tts_first_ms": timing.get("tts_first_ms"),
            "total_ms": timing.get("total_ms"),
            "is_current": outcome.is_current_for(current_rev),
            "confirmed": outcome.confirmed_by_user,
            "needs_confirm": bool(
                kind in ("ok", "advisory") and outcome.requires_confirmation and not outcome.confirmed_by_user
            ),
            "emergency": self._emergency(
                outcome.request_id,
                outcome.source_text,
                outcome.translated_text if kind in ("ok", "advisory") else "",
                outcome.source_lang,
                outcome.target_lang,
            ),
        }

    def _emergency(self, rid: int, source: str, translated: str, src: str, tgt: str) -> Any:
        """Emergency phrases in the spoken sentence and in the shown translation (a blocked
        translation is never read: only the spoken sentence counts then)."""
        key = (int(rid), source or "", translated or "")
        if key in self._emergency_cache:
            return self._emergency_cache[key]
        try:
            res = emergency_match(source or "", translated or "", src, tgt)
        except Exception:  # never let the matcher break the state stream
            res = None
        if len(self._emergency_cache) > 2000:
            self._emergency_cache.clear()
        self._emergency_cache[key] = res
        return res

    def _history_item(self, h: Any) -> dict[str, Any]:
        t = self._timing(h.request_id, fallback_ms=h.latency_ms)
        src, _, tgt = h.direction.partition("→")
        if not h.safety_passed or h.origin == "BLOCKED":
            kind = "blocked"
        elif h.origin == "ERROR":
            kind = "error"
        elif h.safety_issue_codes:
            kind = "advisory"
        else:
            kind = "ok"
        return {
            "request_id": h.request_id,
            "time": h.timestamp,
            "source_lang": src.lower(),
            "target_lang": tgt.lower(),
            "source_text": h.source_text,
            "translated_text": h.translated_text if kind in ("ok", "advisory") else "",
            "kind": kind,
            "codes": list(h.safety_issue_codes),
            "reasons": friendly_codes(h.safety_issue_codes),
            "origin": h.origin,
            "engine": t.get("engine") or "",
            "asr_confidence": t.get("asr_confidence"),
            "asr_ms": t.get("asr_ms"),
            "mt_ms": t.get("mt_ms"),
            "tts_first_ms": t.get("tts_first_ms"),
            "total_ms": t.get("total_ms"),
            "emergency": self._emergency(
                h.request_id,
                h.source_text,
                h.translated_text if kind in ("ok", "advisory") else "",
                src.lower(),
                tgt.lower(),
            ),
        }

    def history(self, after: int = 0) -> list[dict[str, Any]]:
        with self.controller.state.lock:
            items = list(self.controller.state.session_history)
        return [self._history_item(h) for h in items if h.request_id > after]

    def pairs(self) -> list[dict[str, Any]]:
        """Pair chips: status ready | loading | preparing (not installed) | error, plus
        which one is active. A ready or loading pair can be selected (set_pair)."""
        c = self.controller
        ms = c.state.model_states
        active = pair_id(c.language_pair)
        supported = {_pair_item_id(p) for p in c.supported_pairs()}
        asr = ms.get("asr", "NOT_LOADED")
        vinai = ms.get("vinai_ct2" if c.state.model_tier == "vinai_ct2" else c.state.model_tier, "NOT_LOADED")
        # The worker preloads ASR and the TTS voice at start (VieNeu alone takes ~11 s). Until
        # both are up the first sentence stalls ~10 s, so the pair is not "ready" before then.
        # TTS "ERROR" means text-only mode, which is usable.
        warming = ms.get("tts", "NOT_LOADED") in ("LOADING", "NOT_LOADED") or (
            asr_preload_expected() and asr != "READY"
        )
        if "ERROR" in (asr, vinai):
            vi_en = "error"
        elif vinai == "READY" and not warming:
            vi_en = "ready"
        else:
            vi_en = "loading"
        out = [{"id": "vi-en", "label": PAIR_LABELS["vi-en"], "status": vi_en, "active": active == "vi-en", "note": ""}]
        reason_fn = getattr(c.client, "pair_unavailable_reason", None)
        for lang in ("zh", "ko"):
            pid = f"vi-{lang}"
            if pid not in supported:
                status = "preparing"
            elif active == pid:
                hy = ms.get(PAIR_MT_TIER, "NOT_LOADED")
                status = {"READY": "ready", "ERROR": "error"}.get(hy, "loading")
                if status == "ready" and warming:
                    status = "loading"
            else:
                status = "ready"  # installed; models load when the pair is chosen
            note = ""
            if status == "preparing" and callable(reason_fn):
                try:
                    note = str(reason_fn(pid))
                except Exception:
                    note = ""
            out.append({"id": pid, "label": PAIR_LABELS[pid], "status": status, "active": active == pid, "note": note})
        return out

    def set_pair(self, pair: str) -> str:
        """Select the active language pair (all modes). Refused while a batch runs or
        another activity holds the pipeline."""
        self._refuse_if_batch()
        if getattr(self.controller.state, "continuous_active", False):
            raise Busy("Đang nghe hội thoại. Dừng lại trước khi đổi cặp ngôn ngữ.")
        pid = self.controller.set_language_pair(pair)
        self._save_settings()
        self.mark_dirty()
        return pid

    # -- translation modes (Nhanh / Chính xác) ---------------------------------
    def translation_modes_available(self) -> bool:
        return callable(getattr(self.controller, "set_translation_mode", None))

    def _pair_items(self) -> dict[str, dict[str, Any]]:
        """Dict items of client.supported_pairs() by the pair's foreign language."""
        fn = getattr(self.controller.client, "supported_pairs", None)
        out: dict[str, dict[str, Any]] = {}
        if not callable(fn):
            return out
        try:
            items = list(fn())
        except Exception:
            return out
        for item in items:
            if isinstance(item, dict):
                pid = _pair_item_id(item)
                lang = pid.split("-")[-1] if "-" in pid else ""
                if lang:
                    out[lang] = item
        return out

    def translation_modes(self) -> dict[str, Any]:
        """Per language with a mode choice (Korean always; Chinese once it has two modes):
        the active mode, the modes installed on this machine, whether switching works yet
        (and why not), and the trade-off text per mode (the pipeline's measured notes from
        supported_pairs()[i]["mode_notes"], else a neutral one)."""
        has_method = self.translation_modes_available()
        current = dict(getattr(self.controller.state, "translation_modes", None) or {})
        items = self._pair_items()
        supported = {_pair_item_id(p) for p in self.controller.supported_pairs()}
        langs = [lang for lang in MODE_LANGS_ALL if lang in MODE_LANGS or len(items.get(lang, {}).get("modes") or []) > 1]
        out: dict[str, Any] = {}
        for lang in langs:
            item = items.get(lang, {})
            installed = [m for m in (item.get("modes") or TRANSLATION_MODES) if m in TRANSLATION_MODES]
            mode = current.get(lang) or item.get("mode") or "fast"
            notes = dict(MODE_NOTES_DEFAULT)
            raw_notes = item.get("mode_notes")
            if isinstance(raw_notes, dict):
                notes.update({k: str(v) for k, v in raw_notes.items() if k in TRANSLATION_MODES and v})
            if not has_method:
                reason = "đang chuẩn bị"
            elif f"vi-{lang}" not in supported:
                reason = "chưa cài cặp này"
            else:
                reason = ""
            out[lang] = {
                "mode": mode if mode in TRANSLATION_MODES else "fast",
                "modes": installed or ["fast"],
                "options": list(TRANSLATION_MODES),
                "available": not reason,
                "reason": reason,
                "notes": notes,
                "measured": bool(isinstance(raw_notes, dict) and any(raw_notes.values())),
            }
        return out

    def set_translation_mode(self, lang: str, mode: str) -> str:
        if not self.translation_modes_available():
            raise Busy("Chế độ dịch đang chuẩn bị, chưa đổi được.")
        if lang not in MODE_LANGS_ALL or mode not in TRANSLATION_MODES:
            raise ValueError(f"Chế độ dịch không hợp lệ: {lang}/{mode}.")
        self._refuse_if_batch()
        result = str(self.controller.set_translation_mode(lang, mode))
        self._save_settings()
        self.mark_dirty()
        return result

    def snapshot(self) -> dict[str, Any]:
        c = self.controller
        st = c.state
        rec = c.recorder
        outcome = st.last_outcome
        with st.lock:
            hist = list(st.session_history)
        started_mono = getattr(st, "continuous_started_at", None)
        started_epoch = None
        if started_mono:
            # One wall-clock start per run: converting on every snapshot would give a slightly
            # different float each time (and make every snapshot look changed).
            cached = getattr(self, "_cont_started", None)
            if cached is None or cached[0] != started_mono:
                cached = (started_mono, round(time.time() - (time.monotonic() - float(started_mono)), 3))
                self._cont_started = cached
            started_epoch = cached[1]
        segs = [dict(s) for s in (getattr(st, "live_segments", None) or [])][-3:]
        batch = self.active_batch
        return {
            "version": self.version,
            "fake": self.fake,
            "mic_replay": Path(self.mic_replay).name if self.mic_replay else None,
            "stage": st.stage,
            "banner": c.status_banner_text,
            "worker_status": c.worker_status_text,
            "direction": st.direction,
            "pair": pair_id(c.language_pair),
            "source_lang": st.source_lang,
            "target_lang": st.target_lang,
            "model_tier": st.model_tier,
            "effective_tier": st.effective_mt_tier,
            "voice": st.tts_voice,
            "auto_play": st.auto_play_after_translate,
            "alert_sound": bool(self.alert_sound),
            "models": dict(st.model_states),
            "tts_note": st.tts_degraded_reason if st.model_states.get("tts") == "ERROR" else "",
            "transcript": c.transcript_text,
            "asr_confidence": st.last_asr_confidence,
            "mismatch_warning": st.language_mismatch_warning,
            "outcome": self._outcome_json(outcome, st.current_source_revision) if outcome is not None else None,
            "recording": {
                "active": bool(rec.is_recording),
                "elapsed_s": round(float(getattr(rec, "elapsed_seconds", 0.0) or 0.0), 2),
                "level": round(float(getattr(rec, "live_level", 0.0) or 0.0), 3),
                "max_s": float(getattr(rec, "max_duration_seconds", 15.0)),
            },
            "speaking": bool(c.speaking.is_set()) or st.stage in PLAY_STAGES,
            "busy": st.stage in BUSY_STAGES or bool(getattr(c.client, "is_busy", False)),
            "continuous": {
                "active": bool(getattr(st, "continuous_active", False)),
                "started_at": started_epoch,
                "segments": segs,
            },
            "conv_run": dict(self.conv_run) if self.conv_run else None,
            "history_count": len(hist),
            "history_tail": [self._history_item(h) for h in hist[-6:]],
            "pairs": self.pairs(),
            "translation_modes": self.translation_modes(),
            "batch": batch.summary() if batch is not None else None,
            "guard": self.guard.owner,
            "practice": dict(self.learn.practice_state, level=self.learn.level()),
        }

    def wants_fast_ticks(self) -> bool:
        st = self.controller.state
        return bool(
            self.controller.recorder.is_recording
            or getattr(st, "continuous_active", False)
            or self.learn.practice_state.get("active")
        )

    def meter(self) -> dict[str, Any] | None:
        """Microphone level and recording clock for the on-screen level meters, sent as small
        "meter" stream events between snapshots: single-sentence recording and the "Nói theo"
        practice recorder. None when no meter is on screen (Hội thoại shows none)."""
        rec = self.controller.recorder
        practising = bool(self.learn.practice_state.get("active"))
        recording = bool(rec.is_recording) and not getattr(self.controller.state, "continuous_active", False)
        if not (recording or practising):
            return None
        return {
            "active": recording,
            "elapsed_s": round(float(getattr(rec, "elapsed_seconds", 0.0) or 0.0), 1) if recording else 0.0,
            "level": round(float(getattr(rec, "live_level", 0.0) or 0.0), 3) if recording else 0.0,
            "practice_level": round(float(self.learn.level() or 0.0), 3) if practising else 0.0,
        }

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _refuse_if_batch(self) -> None:
        if self.active_batch is not None and self.active_batch.state == "running":
            raise Busy("Đang chạy loạt file. Đợi xong hoặc bấm Dừng loạt.")
        if self.guard.owner is not None:
            raise Busy("Hệ thống đang bận với tác vụ khác. Thử lại sau giây lát.")

    def record(self, action: str = "toggle") -> str:
        self._refuse_if_batch()
        c = self.controller
        recording = c.state.stage == "RECORDING_MIC" or c.recorder.is_recording
        if action == "start" and recording:
            return c.state.stage
        if action == "stop" and not recording:
            return c.state.stage
        if action == "stop":
            return c.stop_recording_and_transcribe(run_async=True)
        return c.toggle_recording()

    def translate_text(self, text: str) -> str:
        self._refuse_if_batch()
        c = self.controller
        if text is not None:
            c.update_source_text(text, source="manual")
        return c.translate_current_transcript(text, run_async=True)

    def set_source(self, text: str) -> str:
        return self.controller.update_source_text(text, source="manual")

    def set_direction(self, direction: str | None) -> str:
        c = self.controller
        if direction in (None, "", "toggle") or direction != c.state.direction:
            return c.toggle_language_direction()
        return c.state.direction

    def conversation(self, start: bool) -> bool:
        if start:
            self._refuse_if_batch()
            already = bool(getattr(self.controller.state, "continuous_active", False))
            with self.controller.state.lock:
                hist = self.controller.state.session_history
                last = hist[-1].request_id if hist else 0
            ok = self.controller.start_continuous()
            if ok and not already:
                self.conv_run = {"after": int(last), "started": time.time(), "stopped": None}
                if any(p["active"] and p["status"] == "loading" for p in self.pairs()):
                    self.controller.status_banner_text = (
                        "Đang nghe liên tục — model nhận giọng / giọng đọc vẫn đang nạp, "
                        "câu đầu tiên sẽ chậm hơn (chờ chip “đang nạp model” tắt)."
                    )
            self.mark_dirty()
            return ok
        was = bool(getattr(self.controller.state, "continuous_active", False))
        self.controller.stop_continuous()
        if was and self.conv_run is not None:
            self.conv_run["stopped"] = time.time()
        self.mark_dirty()
        return False

    def summary_turns(self, after: int = 0, upto: int | None = None) -> list[dict[str, Any]]:
        """History items numbered as in the session (no = 1-based position), within
        request ids (after, upto]."""
        items = self.history(0)
        out = []
        for no, item in enumerate(items, start=1):
            rid = int(item["request_id"])
            if rid <= after or (upto is not None and rid > upto):
                continue
            out.append({**item, "no": no})
        return out

    def settings(self, data: dict[str, Any]) -> dict[str, Any]:
        c = self.controller
        if "auto_play" in data:
            c.state.auto_play_after_translate = bool(data["auto_play"])
        if data.get("voice") in ("female", "male"):
            c.set_tts_voice(data["voice"])
        if data.get("model_tier") in MT_TIERS:
            c.set_model_tier(data["model_tier"])
        if "alert_sound" in data:
            self.alert_sound = bool(data["alert_sound"])
        if {"auto_play", "voice", "alert_sound"} & set(data):
            self._save_settings()
        self.mark_dirty()
        return {
            "auto_play": c.state.auto_play_after_translate,
            "voice": c.state.tts_voice,
            "model_tier": c.state.model_tier,
            "alert_sound": self.alert_sound,
        }

    # -- batch --------------------------------------------------------------
    def batch_create(self, lang: str, play: bool) -> BatchJob:
        if self.active_batch is not None and self.active_batch.state == "running":
            raise Busy("Đang chạy một loạt khác.")
        job = BatchJob(lang=lang, play=play, pair=self.controller.language_pair)
        # Warm the WAV decoder/resampler while files upload (scipy.signal takes seconds to import).
        threading.Thread(target=lambda: (__import__("soundfile"), __import__("scipy.signal")), daemon=True).start()
        self.batches = {k: v for k, v in self.batches.items() if v.state == "running"}
        self.batches[job.id] = job
        self.active_batch = job
        self.mark_dirty()
        return job

    def batch_start(self, job: BatchJob) -> None:
        if not job.rows:
            raise ValueError("Chưa có file nào trong loạt.")
        if self.guard.controller_busy():
            raise Busy("Đang phiên dịch hoặc đang nghe hội thoại. Dừng lại trước khi chạy loạt file.")

        def _run() -> None:
            try:
                with self.guard.hold("batch"):
                    job.run(self.controller, self.mark_dirty)
            except Busy as exc:
                job.state = "done"
                for r in job.rows:
                    if r.status == "waiting":
                        r.status, r.error = "error", str(exc)
                self.mark_dirty()

        job.state = "running"
        threading.Thread(target=_run, daemon=True).start()

    def seed_fake_turns(self, n: int, script: str = "default") -> int:
        if not self.fake:
            raise ValueError("Chỉ dùng ở chế độ giả lập.")
        return _fake_seed_turns(self, n, script)

    # -- system ---------------------------------------------------------------
    def system(self) -> dict[str, Any]:
        c = self.controller
        rs = c.release_summary
        totals: list[float] = []
        firsts: list[float] = []
        with self._turn_lock:
            turns = list(self._turns.values())
        for t in turns:
            if t.get("tts_first_ms") is not None:
                totals.append((t.get("asr_ms") or 0) + (t.get("mt_ms") or 0) + t["tts_first_ms"])
                firsts.append(t["tts_first_ms"])
        asr = [t["asr_ms"] for t in turns if t.get("asr_ms")]
        mt = [t["mt_ms"] for t in turns if t.get("mt_ms") is not None]

        def stats(xs: list[float]) -> dict[str, Any] | None:
            if not xs:
                return None
            ys = sorted(xs)
            return {
                "n": len(ys),
                "p50": round(statistics.median(ys), 1),
                "p95": round(ys[min(len(ys) - 1, int(round(0.95 * (len(ys) - 1))))], 1),
                "max": round(ys[-1], 1),
            }

        host: dict[str, Any] = {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()}
        try:
            import psutil  # noqa: PLC0415

            vm = psutil.virtual_memory()
            proc = psutil.Process()
            host.update({
                "cpu_count": psutil.cpu_count(logical=True),
                "ram_total_gb": round(vm.total / 1e9, 1),
                "ram_free_gb": round(vm.available / 1e9, 1),
                "server_rss_mb": round(proc.memory_info().rss / 1e6),
            })
            def _tree_rss(p: Any) -> float:
                # A venv python.exe on Windows is a launcher; the interpreter is its child.
                procs = [p, *p.children(recursive=True)]
                return sum(q.memory_info().rss for q in procs) / 1e6

            host["server_rss_mb"] = round(proc.memory_info().rss / 1e6)
            host["app_tree_rss_mb"] = round(_tree_rss(proc))  # + worker + VieNeu server
            wp = getattr(c.client, "proc", None)
            if wp is not None and wp.poll() is None:
                host["worker_rss_mb"] = round(_tree_rss(psutil.Process(wp.pid)))
        except Exception:
            pass

        models = []
        for tier_id, prov in c.manifest.items():
            models.append({
                "id": tier_id,
                "name": prov.display_name,
                "short": prov.short_label,
                "state": c.state.model_states.get(tier_id, "—"),
                "exists": prov.artifact_exists,
                "size_mb": round(prov.tree_total_bytes / 1e6, 1) if prov.tree_total_bytes else None,
                "dtype": prov.runtime_dtype,
                "device": prov.runtime_device,
                "sha": prov.artifact_sha256_prefix,
                "verified": prov.verified_complete_snapshot,
            })
        audit = [e.format_line() for e in c.state.audit_log[-40:]]
        placement_info: dict[str, Any] | None = None
        try:
            from src.pipeline import placement  # noqa: PLC0415

            placement_info = placement.snapshot()
            gov = getattr(self, "governor", None)
            placement_info["governor"] = gov.as_dict() if gov is not None else None
        except Exception as exc:  # noqa: BLE001 - the System page must still load
            placement_info = {"error": f"{type(exc).__name__}: {exc}"}
        device = (placement_info or {}).get("device") or {}
        return {
            "fake": self.fake,
            "app_version": rs.get("app_version"),
            "release_banner": rs.get("release_banner"),
            "hardware": device.get("label") if device.get("key") not in (None, "unknown") else rs.get("hardware_status"),
            "placement": placement_info,
            "manifest_verifying": c.manifest_verifying,
            "models": models,
            "model_states": dict(c.state.model_states),
            "tiers": [{"id": t, "label": TIER_LABELS.get(t, t)} for t in MT_TIERS],
            "settings": {
                "auto_play": c.state.auto_play_after_translate,
                "voice": c.state.tts_voice,
                "model_tier": c.state.model_tier,
                "safety_gate": os.environ.get("MEDIVOICE_SAFETY_GATE", "advisory"),
                "numbers_as_words": os.environ.get("MEDIVOICE_NUMBERS_AS_WORDS", "1") != "0",
            },
            "offline": {
                "bind": "127.0.0.1",
                "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
                "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE") == "1",
                "external_assets": False,
            },
            "latency": {
                "total": stats(totals),
                "tts_first": stats(firsts),
                "asr": stats(asr),
                "mt": stats(mt),
                "under_2s": sum(1 for t in totals if t < 2000),
                "simulated": self.fake,
            },
            "host": host,
            "worker_log_tail": list(getattr(c.client, "stderr_tail", []))[-12:],
            "audit": audit,
            "uptime_s": round(time.time() - self.started_at),
            "turn_log_dir": str(Path("logs") / "benchmark"),
        }


def _fake_seed_turns(backend: "WebBackend", n: int, script: str = "default") -> int:
    """Run n scripted sentences through the controller (fake client), without playback.
    ``script="visit"``: a visit with medicines, vitals, advice, follow-up, a blocked turn and,
    last, an emergency sentence (summary / QR / alert screenshots)."""
    from src.web.fake import BLOCKED_TEXT, PAIR_SCRIPTS, SCRIPT, VISIT  # noqa: PLC0415

    c = backend.controller
    foreign = c.language_pair[1]
    auto = c.state.auto_play_after_translate
    c.state.auto_play_after_translate = False
    done = 0
    try:
        if script == "visit":
            order = [VISIT[0][0], VISIT[1][0], VISIT[2][0], SCRIPT[9][0], SCRIPT[7][0], VISIT[3][0], VISIT[4][0], BLOCKED_TEXT, VISIT[5][0]]
            items = order[: max(0, n)]
        elif foreign in PAIR_SCRIPTS:
            items = [s for s, _t in PAIR_SCRIPTS[foreign]][: max(0, n)]
        else:
            items = [s for s, _t in SCRIPT][: max(0, n)]
            if n > len(items):
                items.append(BLOCKED_TEXT)
        for text in items:
            is_vi = any(ch in text for ch in "ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụ")
            want = f"vi_to_{foreign}" if is_vi else f"{foreign}_to_vi"
            if c.state.direction != want:
                c.toggle_language_direction()
            c.last_asr_ms = 420.0 + 40 * (done % 5)
            c.update_source_text(text, source="sample")
            c.translate_current_transcript(text, run_async=False)
            outcome = c.state.last_outcome
            if outcome is not None and outcome.safety_passed:
                with backend._turn_lock:  # noqa: SLF001
                    t = backend._turns.get(int(outcome.request_id))  # noqa: SLF001
                    if t is not None:
                        t["asr_ms"] = round(c.last_asr_ms, 1)
                        t["tts_first_ms"] = 310.0 + 23 * (done % 4)
            done += 1
        last = c.state.last_outcome
        if auto and last is not None and last.safety_passed and last.translated_text:
            # Show the turn as the default (auto-play) flow leaves it: spoken, nothing to confirm.
            c.state.last_outcome = last.with_confirmation(True)
            c.state.stage = "READY_TO_PLAY"
            c.status_banner_text = "Đã dịch và đọc bản dịch qua loa."
    finally:
        c.state.auto_play_after_translate = auto
        backend.mark_dirty()
    return done


def _seed_fake_health(health: HealthAdapter) -> None:
    """Fake mode only: two weeks of synthetic readings so the trend view has something to show."""
    try:
        if health.list_readings("bp", limit=1):
            return
        now = time.time()
        import random  # noqa: PLC0415

        rnd = random.Random(7)
        for d in range(14, 0, -1):
            ts = now - d * 86400 + rnd.uniform(-3600, 3600)
            sys_v = round(124 + rnd.gauss(0, 4) + (6 if d <= 2 else 0))
            dia_v = round(79 + rnd.gauss(0, 3) + (4 if d <= 2 else 0))
            pulse = round(72 + rnd.gauss(0, 4))
            health.store.add_reading("bp", {"systolic": sys_v, "diastolic": dia_v, "pulse": pulse}, "manual", ts=ts)
    except Exception:
        pass
