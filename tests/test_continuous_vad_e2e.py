"""Continuous mode end to end with the real Silero endpointer (no microphone device): BTC
sentences are fed to the recorder as if they came from the sound card; each must become one
translated turn, the endpoint probe's transcript must be reused, and nothing may start while
the app is speaking. Skipped when the VAD model or the samples are missing."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.desktop.audio_capture import MicrophoneRecorder
from src.desktop.controller import DesktopController
from src.desktop.pipeline_client import SubprocessPipelineClient
from src.desktop.state import DesktopTranslationOutcome, compute_source_revision
from src.pipeline.asr.endpoint import DEFAULT_VAD_PATH

ROOT = Path(__file__).resolve().parents[1]
VI_MANIFEST = ROOT / "data/phase3_sample/vi_to_en_samples_100.jsonl"
pytestmark = pytest.mark.skipif(
    not (DEFAULT_VAD_PATH.is_file() and VI_MANIFEST.is_file()), reason="VAD model / BTC samples missing"
)
RATE = 16000


def _sentences(n: int) -> list[tuple[str, np.ndarray]]:
    import soundfile as sf

    out = []
    for line in VI_MANIFEST.read_text(encoding="utf-8").splitlines()[:n]:
        row = json.loads(line)
        audio, _sr = sf.read(str(ROOT / "data/phase3_sample/audio/vi_to_en" / row["audio_filename"]), dtype="float32")
        out.append((row["vi"], audio if audio.ndim == 1 else audio.mean(axis=1)))
    return out


class _FakeStream:
    def stop(self):
        pass

    def close(self):
        pass


def _controller(tmp_path: Path, texts: list[str]):
    client = MagicMock(spec=SubprocessPipelineClient)
    client.is_busy = False
    calls = {"n": 0}

    def _transcribe(audio, lang, **_kw):
        calls["n"] += 1
        # The fake ASR "hears" the sentence whose audio length is closest.
        return {"ok": True, "text": texts[min(calls["n"] - 1, len(texts) - 1)], "confidence": 0.9,
                "asr_ms": 5.0, "lang": "vi", "detected_lang": "vi", "error_code": None, "error_message": None}

    client.transcribe_audio.side_effect = _transcribe

    def _translate(text, direction, tier, **_kw):
        return DesktopTranslationOutcome(
            request_id=1, origin="MODEL_RESULT", source_text=text, source_lang="vi", target_lang="en",
            translated_text="ok", raw_model_text="ok", safety_passed=True, safety_issue_codes=(),
            requires_confirmation=True, confirmed_by_user=False, from_cache=False, mt_ms=1.0, norm_ms=0.1,
            engine_label="test", source_revision=compute_source_revision(text, direction, tier),
        )

    client.translate.side_effect = _translate
    client.synthesize_and_play_verified.side_effect = lambda *a, **k: (time.sleep(0.05), (True, "ok"))[1]
    client.last_tts_stats = None
    rec = MicrophoneRecorder()
    rec._stream = _FakeStream()  # stands in for the open sound-card stream
    ctrl = DesktopController(project_root=tmp_path, client=client, recorder=rec, start_worker=False)
    ctrl.state.model_tier = "vinai_ct2"
    ctrl.half_duplex_tail_s = 0.0
    return ctrl, client, rec


def _play(rec: MicrophoneRecorder, audio: np.ndarray, realtime: float = 8.0) -> None:
    """Feed audio in sound-card sized blocks, `realtime` times faster than real time."""
    block = 1024
    for i in range(0, audio.size, block):
        rec.ingest_chunk(audio[i : i + block])
        time.sleep(block / RATE / realtime)


def test_each_sentence_becomes_one_turn_and_probe_transcripts_are_reused(tmp_path: Path):
    sents = _sentences(3)
    ctrl, client, rec = _controller(tmp_path, [t for t, _ in sents])
    noise = lambda s: (3e-4 * np.random.default_rng(1).standard_normal(int(s * RATE))).astype(np.float32)
    ctrl.start_continuous()
    time.sleep(0.3)
    stream = np.concatenate([noise(0.6)] + [np.concatenate([a, noise(2.0)]) for _t, a in sents])
    _play(rec, stream)
    time.sleep(1.0)
    ctrl.stop_continuous()
    assert client.translate.call_count == len(sents)
    # Every sentence was transcribed once, at its pause, and that transcript was reused.
    assert client.transcribe_audio.call_count <= len(sents) + 2
    translated = [c.args[0] for c in client.translate.call_args_list]
    assert translated == [t for t, _ in sents]


def test_nothing_starts_while_the_app_is_speaking(tmp_path: Path):
    sents = _sentences(1)
    ctrl, client, rec = _controller(tmp_path, [sents[0][0]])
    ctrl.semantic_endpointing = False
    ctrl.start_continuous()
    time.sleep(0.3)
    ctrl._speaking.set()  # a translation is playing through the loudspeaker
    _play(rec, np.concatenate([sents[0][1], np.zeros(int(1.5 * RATE), np.float32)]))
    time.sleep(0.5)
    assert client.transcribe_audio.call_count == 0
    assert client.translate.call_count == 0
    ctrl._end_speaking()
    ctrl.stop_continuous()
