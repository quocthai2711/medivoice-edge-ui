"""Record a translation's input and the PCM produced by its own verified TTS call."""

from __future__ import annotations

from dataclasses import replace
import io
import logging
import wave
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


def current_session(controller: Any) -> str | None:
    store = getattr(controller, "translation_audio", None)
    return store.current_session() if store is not None else None


def _pcm16(samples: np.ndarray) -> bytes:
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    return np.clip(np.rint(audio * 32768.0), -32768, 32767).astype("<i2").tobytes()


def _wav(pcm: bytes | bytearray, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return buffer.getvalue()


def begin_turn(controller: Any, source: str, direction: str, audio=None, *, session=None,
               mode: str = "single", run_id: str | None = None) -> str:
    store = getattr(controller, "translation_audio", None)
    if store is None:
        return ""
    try:
        wav = audio if audio is None or isinstance(audio, bytes) else _wav(_pcm16(audio), 16000)
        return store.begin(source, direction, wav, session=session, mode=mode, run_id=run_id)
    except (OSError, ValueError, wave.Error):
        log.exception("Could not archive translation audio input")
        return ""


def update_turn(controller: Any, token: str, **fields: Any) -> None:
    if token:
        try:
            controller.translation_audio.update(token, **fields)
        except (OSError, ValueError, wave.Error):
            log.exception("Could not update translation audio log")


def uploaded_wav(original: bytes, decoded: np.ndarray) -> bytes:
    """Preserve uploaded PCM WAVs; other accepted file types use the decoded ASR signal."""
    try:
        with wave.open(io.BytesIO(original)) as wav:
            if wav.getcomptype() == "NONE" and wav.getnframes() > 0:
                return original
    except (EOFError, wave.Error):
        pass
    return _wav(_pcm16(decoded), 16000)


def bind_outcome(controller: Any, token: str, outcome: Any) -> Any:
    if not token:
        return outcome
    if outcome.origin == "ERROR":
        status = "error"
    elif not outcome.safety_passed or outcome.origin == "BLOCKED":
        status = "blocked"
    else:
        status = "translated"
    update_turn(controller, token, direction=f"{outcome.source_lang}_to_{outcome.target_lang}",
                asr_text=outcome.source_text, translation=outcome.translated_text if status == "translated" else "", status=status,
                error=outcome.error_message or outcome.error_code or "")
    return replace(outcome, audio_log_turn=token)


class _OutputPCM:
    """Keep rate transitions intact if a streaming voice falls back to another engine."""

    def __init__(self) -> None:
        self.sections: list[tuple[int, bytearray]] = []
        self.interrupted = False

    def append(self, samples: np.ndarray, rate: int) -> None:
        if len(samples):
            if not self.sections or self.sections[-1][0] != rate:
                self.sections.append((rate, bytearray()))
            self.sections[-1][1].extend(_pcm16(samples))

    def wav(self) -> bytes | None:
        if not self.sections:
            return None
        rate, pcm = self.sections[0]
        for section_rate, section in self.sections[1:]:
            if section_rate == rate:
                pcm.extend(section)
                continue
            from math import gcd
            from scipy.signal import resample_poly

            common = gcd(rate, section_rate)
            audio = np.frombuffer(section, dtype="<i2").astype(np.float32) / 32768.0
            pcm.extend(_pcm16(resample_poly(audio, rate // common, section_rate // common)))
        return _wav(pcm, rate)


def play_logged(controller: Any, outcome: Any, **kwargs: Any) -> tuple[bool, str]:
    client = controller.client
    token = getattr(outcome, "audio_log_turn", "")
    if not token or getattr(client, "supports_audio_capture", False) is not True:
        return client.synthesize_and_play_verified(outcome, **kwargs)

    captured = _OutputPCM()
    status, error = "error", ""
    try:
        played, message = client.synthesize_and_play_verified(outcome, audio_capture=captured, **kwargs)
        if played and not captured.interrupted and captured.sections:
            status = "ok"
        else:
            error = message
        return played, message
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        update_turn(controller, token, status=status, error=error, output_wav=captured.wav())
