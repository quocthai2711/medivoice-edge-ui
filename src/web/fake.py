"""Fake pipeline for MEDIVOICE_WEB_FAKE=1: the real DesktopController with a scripted client
and recorder, so the UI can be developed and screenshotted without loading any model.

Everything this produces is synthetic and the UI labels it "GIẢ LẬP". Timings are sleeps chosen
to look like the laptop's measured ranges, never presented as measurements.
"""

from __future__ import annotations

import os
import random
import threading
import time
from typing import Any

import numpy as np

from src.desktop.state import (
    DesktopTranslationOutcome,
    compute_source_revision,
    pair_id,
    parse_language_pair,
    resolve_mt_tier,
    split_direction,
)

# (vi, en) pairs used for both directions.
SCRIPT: list[tuple[str, str]] = [
    ("Chào chị, hôm nay chị thấy trong người thế nào?", "Hello, how are you feeling today?"),
    ("I have had a headache since yesterday morning.", "Tôi bị đau đầu từ sáng hôm qua."),
    ("Chị có bị sốt hay buồn nôn không?", "Do you have a fever or nausea?"),
    ("No fever, but I feel dizzy when I stand up.", "Không sốt, nhưng tôi thấy chóng mặt khi đứng dậy."),
    ("Chị có đang dùng thuốc gì không?", "Are you taking any medicine?"),
    ("I take five hundred milligrams of metformin twice a day.", "Tôi uống năm trăm miligam metformin hai lần một ngày."),
    ("Chị có dị ứng với thuốc nào không?", "Are you allergic to any medicine?"),
    ("I am allergic to penicillin.", "Tôi bị dị ứng với penicillin."),
    ("Tôi sẽ đo huyết áp cho chị, chị ngồi yên nhé.", "I will take your blood pressure, please sit still."),
    ("Uống một viên paracetamol sau khi ăn, không quá bốn viên một ngày.", "Take one paracetamol tablet after meals, no more than four tablets a day."),
    ("Is it safe to drive after taking this?", "Uống thuốc này xong lái xe có an toàn không?"),
    ("Nếu đau ngực hoặc khó thở thì quay lại ngay.", "If you have chest pain or trouble breathing, come back immediately."),
]
# A second scripted visit (Hội thoại continues with it after SCRIPT; POST /api/fake/seed
# {"script": "visit"}) for the visit summary, its QR codes and the emergency alert.
VISIT: list[tuple[str, str]] = [
    ("I have a sore throat and a fever of thirty-eight point five degrees.", "Tôi bị đau họng và sốt ba mươi tám phẩy năm độ."),
    ("Huyết áp của anh là một trăm ba mươi trên tám mươi lăm, mạch tám mươi hai.", "Your blood pressure is 130 over 85, pulse 82."),
    ("Anh uống amoxicilin năm trăm mi li gam, ngày ba lần sau ăn, trong bảy ngày.", "Take amoxicillin five hundred milligrams three times a day after meals for seven days."),
    ("Không uống rượu khi đang dùng thuốc.", "Do not drink alcohol while taking the medicine."),
    ("Thứ Năm tuần sau tám giờ sáng anh quay lại tái khám.", "Come back for a follow-up next Thursday at 8 am."),
    ("Help! My father collapsed and he can't breathe!", "Cứu với! Bố tôi ngất xỉu và không thở được!"),
]
# VI-KO / VI-ZH scripted visits (spoken sentence first): the fake pair translations.
KO_SCRIPT: list[tuple[str, str]] = [
    ("Chào chị, hôm nay chị thấy trong người thế nào?", "안녕하세요, 오늘 몸은 좀 어떠세요?"),
    ("어제 아침부터 머리가 아파요.", "Tôi bị đau đầu từ sáng hôm qua."),
    ("Chị có bị sốt hay buồn nôn không?", "열이 나거나 메스꺼우세요?"),
    ("열은 없는데 일어설 때 어지러워요.", "Không sốt, nhưng tôi thấy chóng mặt khi đứng dậy."),
    ("Chị có đang dùng thuốc gì không?", "지금 드시는 약이 있나요?"),
    ("페니실린 알레르기가 있어요.", "Tôi bị dị ứng với penicillin."),
]
ZH_SCRIPT: list[tuple[str, str]] = [
    ("Chào chị, hôm nay chị thấy trong người thế nào?", "您好，今天感觉怎么样？"),
    ("我从昨天早上开始头痛。", "Tôi bị đau đầu từ sáng hôm qua."),
    ("Chị có bị sốt hay buồn nôn không?", "您有发烧或恶心吗？"),
    ("不发烧，但是站起来的时候头晕。", "Không sốt, nhưng tôi thấy chóng mặt khi đứng dậy."),
    ("Chị có đang dùng thuốc gì không?", "您现在在吃什么药吗？"),
    ("我对青霉素过敏。", "Tôi bị dị ứng với penicillin."),
]
PAIR_SCRIPTS = {"ko": KO_SCRIPT, "zh": ZH_SCRIPT}
# Sentences whose fake translation trips the advisory gate / is blocked, to show those states.
ADVISORY = {"I take five hundred milligrams of metformin twice a day."}
BLOCKED_TEXT = "Tiêm hai mươi đơn vị insulin trước bữa tối."

_SPEECH = (0.15 * np.sin(2 * np.pi * 180 * np.arange(16000 * 2) / 16000)).astype(np.float32)


def _is_vi(text: str) -> bool:
    return any(ch in text for ch in "ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụýỳỷỹỵ")


class FakeRecorder:
    """Each start() 'hears' one sentence of 1.6-3.2 s, then auto-stops like the real one."""

    def __init__(self) -> None:
        self.is_recording = False
        self.on_auto_stop = None
        self.auto_stopped_due_to_silence = False
        self.auto_stopped_due_to_limit = False
        self._speech_started = True
        self.live_level = 0.0
        self.max_duration_seconds = 15.0
        self._t0 = 0.0
        self._gen = 0
        self.pause_s = 1.2  # continuous mode: room silence before the next sentence starts

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._t0) if self.is_recording else 0.0

    def start(self) -> tuple[bool, str | None]:
        self._gen += 1
        gen = self._gen
        self.is_recording = True
        self._t0 = time.monotonic()
        self.auto_stopped_due_to_silence = True
        dur = random.uniform(1.6, 3.2) + self.pause_s

        def _run() -> None:
            end = time.monotonic() + dur
            while time.monotonic() < end and self.is_recording and gen == self._gen:
                t = time.monotonic() - self._t0
                self.live_level = 0.0 if t < self.pause_s else abs(np.sin(t * 9.0)) * 0.7 + 0.1
                time.sleep(0.05)
            self.live_level = 0.0
            if gen == self._gen and self.is_recording:
                self.is_recording = False
                if self.on_auto_stop:
                    self.on_auto_stop()

        threading.Thread(target=_run, daemon=True).start()
        return True, None

    def stop(self) -> tuple[list[np.ndarray], float]:
        was = self.is_recording
        self.is_recording = False
        self.live_level = 0.0
        del was
        return [_SPEECH], 2.0


class WavReplayRecorder(FakeRecorder):
    """Stands in for the microphone only: each start() 'hears' the next WAV file of a folder
    (real speech, real models downstream). For testing Hội thoại without a person speaking;
    the UI labels it "MICRO GIẢ LẬP"."""

    def __init__(self, folder: str) -> None:
        super().__init__()
        from pathlib import Path  # noqa: PLC0415

        self.files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".wav", ".flac", ".ogg"))
        if not self.files:
            raise ValueError(f"Không có file WAV trong {folder}")
        self._i = 0
        self._current: np.ndarray | None = None
        self.pause_s = 2.0

    def start(self) -> tuple[bool, str | None]:
        from src.web.batch import decode_wav  # noqa: PLC0415

        path = self.files[self._i % len(self.files)]
        self._i += 1
        self._current, seconds = decode_wav(path.read_bytes())
        self._gen += 1
        gen = self._gen
        self.is_recording = True
        self._t0 = time.monotonic()
        self.auto_stopped_due_to_silence = True
        dur = self.pause_s + seconds + 0.8  # silence, the sentence, end-of-speech wait

        def _run() -> None:
            end = time.monotonic() + dur
            while time.monotonic() < end and self.is_recording and gen == self._gen:
                t = time.monotonic() - self._t0
                self.live_level = 0.0 if t < self.pause_s else abs(np.sin(t * 9.0)) * 0.6 + 0.1
                time.sleep(0.05)
            self.live_level = 0.0
            if gen == self._gen and self.is_recording:
                self.is_recording = False
                if self.on_auto_stop:
                    self.on_auto_stop()

        threading.Thread(target=_run, daemon=True).start()
        return True, None

    def stop(self) -> tuple[list[np.ndarray], float]:
        self.is_recording = False
        self.live_level = 0.0
        audio = self._current if self._current is not None else _SPEECH
        return [audio], float(audio.size) / 16000.0


class _TtsStats:
    def __init__(self, first_audio_ms: float, total_ms: float, seconds: float) -> None:
        self.voice = "giả lập"
        self.first_audio_ms = first_audio_ms
        self.total_ms = total_ms
        self.audio_seconds = seconds


class FakePipelineClient:
    """Stands in for SubprocessPipelineClient (same public surface the controller uses)."""

    def __init__(self, on_message: Any | None = None) -> None:
        self.on_message = on_message or (lambda _m: None)
        self.model_states = {k: "READY" for k in ("vinai_ct2", "marian_fast", "nllb_candidate", "hy_mt", "asr", "tts")}
        self.language_pair: tuple[str, str] = ("vi", "en")
        self.tts_degraded_reason = ""
        self.last_tts_stats: _TtsStats | None = None
        self._busy = threading.Event()
        self._stop_play = threading.Event()
        self._turn = 0
        self._rid = 0
        self.stderr_tail: list[str] = []
        self.tts_voice_gender = "female"
        # Nhanh / Chính xác per language (fake: "accurate" just takes longer to translate).
        self.translation_modes: dict[str, str] = {"ko": "fast"}
        # Seconds a VI-ZH / VI-KO switch "loads" its models (shows the loading state).
        self.pair_load_s = float(os.environ.get("MEDIVOICE_FAKE_PAIR_LOAD_S", "2.0"))

    # -- lifecycle ------------------------------------------------------------
    def start(self, worker_script: Any = None) -> None:
        self.on_message({"type": "ready", "tier": "vinai_ct2", "state": "READY", "msg": "Giả lập sẵn sàng"})

    def preload_tts_async(self) -> None: ...
    def preload_asr(self) -> None: ...
    def preload_tier(self, tier: str) -> None: ...
    def preload_nllb(self) -> None: ...

    def close(self) -> None:
        self._stop_play.set()

    @property
    def is_busy(self) -> bool:
        return self._busy.is_set()

    def is_tier_ready(self, tier: str) -> bool:
        return True

    def cancel_active_request(self, *, restart_worker_if_busy: bool = True) -> bool:
        self._busy.clear()
        return True

    def set_tts_voice(self, gender: str) -> None:
        self.tts_voice_gender = gender

    def supported_pairs(self) -> list[str]:
        return ["vi-en", "vi-zh", "vi-ko"]

    def pair_unavailable_reason(self, pair: str) -> str:
        return ""

    def pair_modes_available(self, lang: str) -> list[str]:
        return ["fast", "accurate"] if lang == "ko" else ["fast"]

    def set_pair_mode(self, lang: str, mode: str) -> str:
        """Same surface as the real client: switching the active pair's mode reloads its MT."""
        if mode not in self.pair_modes_available(lang):
            raise ValueError(f"Chế độ dịch {mode!r} chưa có cho cặp VI-{lang.upper()}.")
        previous = self.translation_modes.get(lang, "fast")
        self.translation_modes[lang] = mode
        if mode != previous and lang in self.language_pair:
            self._load_pair_models(self.language_pair)
        return mode

    def set_language_pair(self, pair: Any) -> tuple[str, str]:
        canon = parse_language_pair(pair)
        changed = canon != self.language_pair
        self.language_pair = canon
        if changed and canon != ("vi", "en"):
            self._load_pair_models(canon)
        return self.language_pair

    def _load_pair_models(self, canon: tuple[str, str]) -> None:
        if self.pair_load_s > 0:
            self.model_states["hy_mt"] = "LOADING"

            def _loaded() -> None:
                time.sleep(self.pair_load_s)
                if self.language_pair == canon:
                    self.model_states["hy_mt"] = "READY"
                    self.on_message({"type": "ready", "tier": "hy_mt", "state": "READY", "msg": "Giả lập: đã nạp model cặp"})

            threading.Thread(target=_loaded, daemon=True).start()

    def stop_audio_playback(self) -> None:
        self._stop_play.set()

    # -- pipeline -------------------------------------------------------------
    def next_sentence(self, lang: str | None) -> tuple[str, str]:
        """Next scripted sentence; lang 'vi'/'en' forces the spoken language."""
        # Each SCRIPT pair lists the spoken sentence first, its translation second.
        foreign = self.language_pair[1]
        script = PAIR_SCRIPTS.get(foreign, SCRIPT + VISIT)
        spoken, counterpart = script[self._turn % len(script)]
        self._turn += 1
        spoken_lang = "vi" if _is_vi(spoken) else foreign
        if lang in (None, "auto") or lang == spoken_lang:
            return spoken, spoken_lang
        return counterpart, ("vi" if _is_vi(counterpart) else foreign)

    def transcribe_audio(self, audio_samples: Any, lang: str, *, timeout: float = 22.0, **_kw: Any) -> dict[str, Any]:
        self._busy.set()
        try:
            ms = random.uniform(380, 720)
            time.sleep(ms / 1000.0)
            text, detected = self.next_sentence(lang)
            return {
                "ok": True,
                "text": text,
                "confidence": round(random.uniform(0.82, 0.97), 2),
                "asr_ms": ms,
                "error_code": None,
                "error_message": None,
                "lang": detected,
                "detected_lang": detected if lang == "auto" else None,
            }
        finally:
            self._busy.clear()

    def _lookup(self, text: str, foreign: str = "en") -> str | None:
        for a, b in PAIR_SCRIPTS.get(foreign, SCRIPT + VISIT):
            if a.strip() == text.strip():
                return b
            if b.strip() == text.strip():
                return a
        return None

    def translate(
        self,
        source_text: str,
        direction: str,
        tier: str,
        *,
        rehearsal_mode: bool = False,
        wait_for_ready_seconds: float = 0.0,
        timeout: float = 20.0,
        asr_ms: float = 0.0,
        asr_confidence: float | None = None,
    ) -> DesktopTranslationOutcome:
        self._busy.set()
        try:
            self._rid += 1
            src_lang, tgt_lang = split_direction(direction)
            used = resolve_mt_tier(direction, tier)
            mt_ms = random.uniform(160, 420)
            if any(self.translation_modes.get(lang) == "accurate" for lang in (src_lang, tgt_lang)):
                mt_ms *= 2.2
            time.sleep(mt_ms / 1000.0)
            text = source_text.strip()
            blocked = text == BLOCKED_TEXT
            codes: tuple[str, ...] = ()
            if blocked:
                codes = ("quantity_binding_mismatch",)
            elif text in ADVISORY:
                codes = ("number_mismatch",)
            foreign = tgt_lang if src_lang == "vi" else src_lang
            translated = "" if blocked else (
                self._lookup(text, foreign) or f"[giả lập {pair_id((src_lang, tgt_lang)).upper()}] {text}"
            )
            return DesktopTranslationOutcome(
                request_id=self._rid,
                origin="BLOCKED" if blocked else "MODEL_RESULT",
                source_text=text,
                source_lang=src_lang,
                target_lang=tgt_lang,
                translated_text=translated,
                raw_model_text=translated,
                safety_passed=not blocked,
                safety_issue_codes=codes,
                requires_confirmation=True,
                confirmed_by_user=False,
                from_cache=False,
                asr_confidence=asr_confidence,
                asr_ms=asr_ms,
                mt_ms=mt_ms,
                norm_ms=2.0,
                engine_label="Giả lập",
                source_revision=compute_source_revision(text, direction, used),
                model_tier_used=used,
            )
        finally:
            self._busy.clear()

    def synthesize_and_play_verified(
        self,
        outcome: DesktopTranslationOutcome,
        *,
        user_confirmed: bool | None = None,
        on_stage_change: Any | None = None,
    ) -> tuple[bool, str]:
        if not outcome.safety_passed or not outcome.translated_text.strip():
            raise RuntimeError("Từ chối phát âm thanh: bản dịch bị chặn.")
        cb = on_stage_change or (lambda _s: None)
        self._stop_play.clear()
        cb("SYNTHESIZING_TTS")
        first = random.uniform(240, 520)
        time.sleep(first / 1000.0)
        cb("PLAYING_TTS")
        seconds = min(4.0, 0.07 * len(outcome.translated_text))
        self._stop_play.wait(seconds)
        self.last_tts_stats = _TtsStats(first, first + seconds * 1000.0, seconds)
        return True, f"Đã phát bản dịch (giả lập; âm thanh đầu tiên sau {first:.0f} ms)."

    # Used by the learning adapter in fake mode.
    def speak_text(self, text: str, lang: str) -> float:
        first = random.uniform(240, 520)
        time.sleep(first / 1000.0 + min(2.5, 0.06 * len(text)))
        return first


def install_translation_modes(controller: Any) -> None:
    """Fake mode only, until DesktopController offers it: the translation-mode contract
    (controller.set_translation_mode, controller.state.translation_modes) on this instance."""
    if callable(getattr(controller, "set_translation_mode", None)):
        return
    client = controller.client
    state = controller.state
    if not isinstance(getattr(state, "translation_modes", None), dict):
        state.translation_modes = dict(getattr(client, "translation_modes", {"ko": "fast"}))

    def set_translation_mode(lang: str, mode: str) -> str:
        if lang not in ("ko",) or mode not in ("fast", "accurate"):
            raise ValueError(f"Chế độ dịch không hợp lệ: {lang}/{mode}.")
        state.translation_modes[lang] = mode
        if isinstance(getattr(client, "translation_modes", None), dict):
            client.translation_modes[lang] = mode
        controller.status_banner_text = "Dịch tiếng Hàn: " + (
            "Chính xác (giả lập: chậm hơn)." if mode == "accurate" else "Nhanh."
        )
        controller.notify_ui()
        return mode

    controller.set_translation_mode = set_translation_mode
