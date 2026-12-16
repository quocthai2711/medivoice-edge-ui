"""Audio I/O for the Phase 3 eval package."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Callable

import numpy as np


def archive_manifest_wav(
    source: Path, target: Path, decode: Callable[[Path], tuple[np.ndarray, float]],
) -> tuple[np.ndarray, float]:
    """Publish the exact source bytes that will be decoded for this evaluation."""
    import soundfile as sf

    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with source.open("rb") as src, temp_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        if sf.info(str(temp_path)).format not in {"WAV", "WAVEX", "RF64"}:
            raise ValueError("Đầu vào trong manifest phải là file WAV.")
        samples, duration = decode(temp_path)
        os.replace(temp_path, target)
        return samples, duration
    finally:
        temp_path.unlink(missing_ok=True)


def capture_microphone(stop: threading.Event | None = None) -> np.ndarray:
    """Capture the device recorder's raw mono 16 kHz frames before ASR preprocessing."""
    from src.desktop.audio_capture import MicrophoneRecorder

    finished = stop if stop is not None else threading.Event()
    recorder = MicrophoneRecorder(on_auto_stop=finished.set)
    ok, error = recorder.start()
    if not ok:
        raise RuntimeError(error or "Không thể mở microphone.")
    try:
        print("Đang thu microphone. Nói một câu rồi ngừng nói.", flush=True)
        complete = finished.wait(recorder.max_duration_seconds + 3)
    finally:
        chunks, _ = recorder.stop()
    if not complete:
        raise RuntimeError("Microphone không hoàn tất lượt thu. Kiểm tra thiết bị âm thanh.")
    if not chunks:
        raise ValueError("Microphone không trả về mẫu âm thanh.")
    audio = np.concatenate(chunks).ravel()
    if not audio.size or not np.all(np.isfinite(audio)):
        raise ValueError("Mẫu âm thanh từ microphone không hợp lệ.")
    return audio


def play_saved_output(path: Path) -> None:
    import sounddevice as sd
    import soundfile as sf

    audio, sample_rate = sf.read(str(path), dtype="float32")
    sd.play(audio, sample_rate)
    sd.wait()
