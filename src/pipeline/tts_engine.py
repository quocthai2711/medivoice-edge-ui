"""Offline TTS: the legacy single-voice Piper engine (``TTSEngine``, fail-closed loading) and
the app's streaming engine (``StreamingVoiceTTS``: Piper English, VieNeu Vietnamese with a
Piper fallback, MeloTTS / Supertonic for zh / ko through ``src.pipeline.pairs``).

What the streaming engine does between a translation and the loudspeaker
(docs/submission/TTS_RESULTS_2026-11.md has the measurements):

* the text is rewritten for the voice (``number_verbalizer.voice_text``): units, "140/90",
  "%", a few abbreviations; the displayed translation is not changed;
* Piper voices get the first clause on its own, so audio starts after one clause instead of
  one sentence;
* synthesis runs ahead on a worker thread while earlier audio plays, so the next chunk is
  ready when the current one ends;
* the output device is opened while the first chunk is being synthesized, not after it;
* every chunk is validated before it is written to the device; a sentence that was spoken
  before is replayed from a small in-memory cache;
* a VieNeu server that died or stopped answering is replaced by the Piper fallback for that
  sentence and restarted in the background.

Each step has an environment switch: ``MEDIVOICE_TTS_PREFETCH``, ``MEDIVOICE_TTS_CLAUSES``,
``MEDIVOICE_TTS_TRIM``, ``MEDIVOICE_TTS_PREOPEN``, ``MEDIVOICE_TTS_CACHE_MB`` and
``MEDIVOICE_VOICE_TEXT`` (``0`` = the behaviour before 28/11/2026). The defaults are ``StreamingOptions`` (constructor ``options``;
the desktop client passes ``tts.streaming`` of configs/pipeline_config.yaml when that section
exists, which needs the key allowed in ``orchestrator.PIPELINE_CONFIG_KEYS`` first).
"""

from __future__ import annotations

import logging
import math
import os
import queue
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from .audio_frontend import MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, validate_audio_input
from .speech_loudness import SpeechLoudness, loudness_target_db

logger = logging.getLogger(__name__)

def piper_load_kwargs() -> dict:
    """Extra PiperVoice.load() arguments: Piper's espeak-ng data folder as a path espeak-ng
    can open when the install folder is not ASCII. espeak-ng uses narrow (ANSI) file APIs
    and calls exit() when it cannot, which killed the app when the package sat in a folder
    with Vietnamese letters (see src/pipeline/native_path.py). Empty for ASCII paths."""
    try:
        from piper.phonemize_espeak import ESPEAK_DATA_DIR
    except Exception:
        return {}
    if str(ESPEAK_DATA_DIR).isascii():
        return {}
    from .native_path import native_path

    return {"espeak_data_dir": native_path(ESPEAK_DATA_DIR)}


@dataclass
class TTSResult:
    audio: np.ndarray
    sample_rate: int
    duration_s: float
    latency_ms: float
    rtf: float
    language: str


DRUG_G2P_VI = {
    "paracetamol": "pa ra xê ta môn",
    "panadol": "pa na đôn",
    "aspirin": "a xpi rin",
    "amoxicillin": "a mốc xi xi lin",
    "ibuprofen": "ai biu prô fen",
    "metformin": "mét pho min",
    "omeprazole": "ô mê pra dôn",
    "atorvastatin": "a to va xta tin",
    "amlodipine": "am lô đi pin",
    "losartan": "lô xa tan",
    "clopidogrel": "clô pi đô grel",
    "warfarin": "oa pha rin",
    "insulin": "in xu lin",
    "morphine": "moóc phin",
    "fentanyl": "phen ta nil",
    "lidocaine": "li đô ca in",
    "epinephrine": "ê pi nê phrin",
    "norepinephrine": "no ê pi nê phrin",
    "dopamine": "đô pa min",
    "dobutamine": "đô bu ta min",
}

DEFAULT_MAX_TTS_TEXT_CHARACTERS = 4096
DEFAULT_MAX_TTS_DURATION_SECONDS = 120.0


def validate_tts_sample_rate(sample_rate: int, *, name: str = "sample_rate") -> int:
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, Integral)
        or not MIN_SAMPLE_RATE <= int(sample_rate) <= MAX_SAMPLE_RATE
    ):
        raise ValueError(
            f"{name} must be an integer in [{MIN_SAMPLE_RATE}, {MAX_SAMPLE_RATE}]"
        )
    return int(sample_rate)


def validate_tts_text(text: str, max_text_characters: int) -> None:
    if not isinstance(text, str):
        raise TypeError("TTS text must be a string")
    if not text.strip():
        raise ValueError("TTS text must not be blank")
    if any(unicodedata.category(character) == "Cc" for character in text):
        raise ValueError("TTS text must not contain control characters")
    if len(text) > max_text_characters:
        raise ValueError(
            f"TTS text has {len(text)} characters; limit is {max_text_characters}"
        )


def _within_full_scale(chunk: np.ndarray) -> np.ndarray:
    """VieNeu samples its codes (temperature 0.8), so a chunk can now and then peak above 1.0.
    ``validate_tts_audio`` would reject the whole sentence; scale such a chunk down to a 0.99
    peak instead. Non-finite samples are left for the validator to reject."""
    audio = np.asarray(chunk, dtype=np.float32)
    if audio.size and np.isfinite(audio).all():
        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio * np.float32(0.99 / peak)
    return audio


def validate_tts_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Validate synthesized or cached audio before it can reach a sink."""
    try:
        value = np.asarray(audio, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("TTS audio must be a numeric array") from exc
    if value.ndim != 1:
        raise ValueError("TTS audio must be one-dimensional mono audio")
    return validate_audio_input(value, validate_tts_sample_rate(sample_rate))


class TTSEngine:
    """Load one Vietnamese and one English Piper voice and cache both sessions."""

    def __init__(
        self,
        vi_model_path: str = "models/tts/vi_VN-vivos-x_low.onnx",
        en_model_path: str = "models/tts/en_US-lessac-medium.onnx",
        output_sample_rate: int | None = None,
        apply_medical_aliases: bool = False,
        max_text_characters: int = DEFAULT_MAX_TTS_TEXT_CHARACTERS,
        max_duration_seconds: float = DEFAULT_MAX_TTS_DURATION_SECONDS,
    ):
        if output_sample_rate is not None:
            output_sample_rate = validate_tts_sample_rate(
                output_sample_rate,
                name="output_sample_rate",
            )
        if (
            isinstance(max_text_characters, bool)
            or not isinstance(max_text_characters, Integral)
        ):
            raise ValueError("max_text_characters must be a positive integer")
        if int(max_text_characters) <= 0:
            raise ValueError("max_text_characters must be a positive integer")
        if (
            isinstance(max_duration_seconds, bool)
            or not isinstance(max_duration_seconds, Real)
            or not math.isfinite(float(max_duration_seconds))
            or float(max_duration_seconds) <= 0.0
        ):
            raise ValueError("max_duration_seconds must be finite and positive")
        self.model_paths = {"vi": Path(vi_model_path), "en": Path(en_model_path)}
        self.requested_sample_rate = output_sample_rate
        self.output_sample_rate = output_sample_rate or 22050
        self.apply_medical_aliases = apply_medical_aliases
        self.max_text_characters = int(max_text_characters)
        self.max_duration_seconds = float(max_duration_seconds)
        self._voices: dict[str, object] = {}
        self._is_loaded = False

    @property
    def is_ready(self) -> bool:
        required = set(self.model_paths)
        return (
            self._is_loaded
            and set(self._voices) == required
            and all(self._voices[language] is not None for language in required)
        )

    def load(self) -> None:
        """Fail immediately if Piper or either checked-in model artifact is absent."""
        if self.is_ready:
            logger.info("TTS engine already ready; skipping reload")
            return
        self._is_loaded = False
        self._voices = {}
        try:
            from piper.voice import PiperVoice
        except ImportError as exc:
            raise RuntimeError("Install piper-tts from requirements-local.txt") from exc

        staged_voices: dict[str, object] = {}
        for language, model_path in self.model_paths.items():
            config_path = Path(f"{model_path}.json")
            missing = [str(path) for path in (model_path, config_path) if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing Piper {language} artifact(s): {missing}. "
                    "Run scripts/download_tts_models.py first."
                )
            staged_voices[language] = PiperVoice.load(
                model_path,
                config_path=config_path,
                **piper_load_kwargs(),
            )

        self._voices = staged_voices
        self._is_loaded = True
        logger.info("Loaded Piper voices: %s", {key: str(value) for key, value in self.model_paths.items()})

    @staticmethod
    def _apply_g2p(text: str, language: str) -> str:
        if language != "vi":
            return text
        result = text
        lower = result.casefold()
        for drug, phonetic in DRUG_G2P_VI.items():
            if drug in lower:
                result = result.replace(drug, phonetic).replace(drug.capitalize(), phonetic)
                lower = result.casefold()
        return result

    @staticmethod
    def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        if source_rate == target_rate:
            return audio.astype(np.float32, copy=False)
        from scipy.signal import resample_poly

        common = gcd(source_rate, target_rate)
        return resample_poly(audio, target_rate // common, source_rate // common).astype(np.float32)

    def synthesize(self, text: str, language: str = "vi") -> TTSResult:
        if not self.is_ready:
            raise RuntimeError(
                "TTS engine is not ready; call load() and verify both voices"
            )
        if language not in self._voices:
            raise ValueError(f"Unsupported TTS language: {language}")
        validate_tts_text(text, self.max_text_characters)

        start = time.perf_counter()
        processed_text = self._apply_g2p(text, language) if self.apply_medical_aliases else text
        audio_chunks = []
        source_rate = None
        source_samples = 0
        chunks = self._voices[language].synthesize(processed_text)
        for index, chunk in enumerate(chunks):
            if not hasattr(chunk, "sample_rate") or not hasattr(
                chunk,
                "audio_float_array",
            ):
                raise RuntimeError(f"Piper returned malformed audio chunk {index}")
            chunk_rate = validate_tts_sample_rate(
                chunk.sample_rate,
                name=f"Piper chunk {index} sample_rate",
            )
            if source_rate is None:
                source_rate = chunk_rate
            elif chunk_rate != source_rate:
                raise RuntimeError(
                    "Piper returned inconsistent sample rates across chunks"
                )
            chunk_audio = validate_tts_audio(chunk.audio_float_array, chunk_rate)
            source_samples += len(chunk_audio)
            if source_samples / source_rate > self.max_duration_seconds:
                raise RuntimeError(
                    "TTS audio duration exceeds limit while consuming Piper chunks"
                )
            audio_chunks.append(chunk_audio)
        if source_rate is None:
            raise RuntimeError(f"Piper returned no audio for language={language}")
        audio = np.concatenate(audio_chunks).astype(np.float32, copy=False)
        target_rate = self.requested_sample_rate or source_rate
        audio = self._resample(audio, source_rate, target_rate)
        audio = validate_tts_audio(audio, target_rate)

        latency_ms = (time.perf_counter() - start) * 1000
        duration_s = len(audio) / target_rate
        if duration_s > self.max_duration_seconds:
            raise RuntimeError(
                f"TTS audio duration {duration_s:.3f}s exceeds limit "
                f"{self.max_duration_seconds:.3f}s"
            )
        self.output_sample_rate = target_rate
        return TTSResult(
            audio=audio,
            sample_rate=target_rate,
            duration_s=duration_s,
            latency_ms=latency_ms,
            rtf=(latency_ms / 1000) / duration_s if duration_s else float("inf"),
            language=language,
        )

    @staticmethod
    def play_audio(audio: np.ndarray, sample_rate: int = 22050) -> None:
        audio = validate_tts_audio(audio, sample_rate)
        if os.environ.get("MEDIVOICE_MUTE_AUDIO") == "1":
            return
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Install sounddevice to play audio interactively") from exc
        try:
            sd.play(audio, sample_rate)
            sd.wait()
        except BaseException:
            try:
                sd.stop()
            except Exception as stop_exc:
                logger.error(
                    "Failed to stop audio output after interruption "
                    "error_type=%s",
                    type(stop_exc).__name__,
                )
            raise


VOICE_GENDERS = ("female", "male")
SLOWEST_RATE, FASTEST_RATE = 0.5, 1.5
DEFAULT_TTS_CACHE_MB = 16.0
_WRITE_BLOCK_SECONDS = 0.1  # audio is handed to the device in blocks, so Stop takes effect at once
# Silence at the edge of an utterance: below -50 dBFS, or 40 dB under the loudest sample so far
# when that is higher (Piper normalizes to full scale and leaves a noise floor near -45 dBFS).
_SILENCE_LEVEL = 0.003
_SILENCE_BELOW_PEAK = 0.01
_LEAD_KEEP_SECONDS = 0.04  # kept before the first sound, so a soft first consonant stays whole
_TAIL_KEEP_SECONDS = 0.08
_EDGE_FADE_SECONDS = 0.005
# Silence left between two separately synthesized pieces (a voice ends every piece with its
# own, often long, pause): after a comma, and after the end of a sentence.
CLAUSE_PAUSE_SECONDS = 0.20
SENTENCE_PAUSE_SECONDS = 0.35
SENTENCE_END_CHARACTERS = "。！？!?."
_START_SLACK_SECONDS = 0.2  # device buffer: how late the next piece may be without a gap


@dataclass
class SpeakStats:
    first_audio_ms: float  # speak() called -> first audio handed to the output device
    total_ms: float  # speak() called -> output device closed
    audio_seconds: float  # length of the sentence at normal speed
    voice: str
    synth_first_ms: float = 0.0  # speak() called -> first chunk synthesized (before the device opens)
    device_open_ms: float = 0.0  # opening and starting the output stream
    gap_ms: float = 0.0  # after the first chunk: time the output had to wait for synthesis
    cached: bool = False  # replayed from the in-memory cache, nothing synthesized
    rate: float = 1.0
    played_seconds: float = 0.0  # audio actually written (differs with rate or after Stop)
    stopped: bool = False


@dataclass(frozen=True)
class SpokenPhrase:
    """What ``SubprocessPipelineClient.speak_phrase`` returns."""

    first_audio_ms: float
    audio_seconds: float  # the phrase at normal speed: the reference for pace feedback
    played_seconds: float  # what was played (longer than audio_seconds when rate < 1)
    rate: float
    voice: str
    cached: bool


def _switch(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    return default


@dataclass
class StreamingOptions:
    """Defaults of the streaming engine; the environment wins when set."""

    prefetch: bool = True  # synthesize ahead on a worker thread while audio plays
    clause_split: bool = True  # Piper: first clause on its own, later pieces growing
    first_clause_words: int = 4
    trim_silence: bool = True  # drop silence before the first and after the last sound
    preopen_device: bool = True  # open the output device while the first chunk is synthesized
    cache_mb: float = DEFAULT_TTS_CACHE_MB  # replay cache, 0 = off

    @classmethod
    def from_mapping(cls, mapping: object) -> "StreamingOptions":
        if isinstance(mapping, StreamingOptions):
            return mapping
        values = dict(mapping) if isinstance(mapping, dict) else {}
        known = {key: values[key] for key in cls.__dataclass_fields__ if key in values}  # type: ignore[attr-defined]
        return cls(**known)

    @property
    def use_prefetch(self) -> bool:
        return _switch("MEDIVOICE_TTS_PREFETCH", bool(self.prefetch))

    @property
    def use_clauses(self) -> bool:
        return _switch("MEDIVOICE_TTS_CLAUSES", bool(self.clause_split))

    @property
    def use_trim(self) -> bool:
        return _switch("MEDIVOICE_TTS_TRIM", bool(self.trim_silence))

    @property
    def use_preopen(self) -> bool:
        return _switch("MEDIVOICE_TTS_PREOPEN", bool(self.preopen_device))

    @property
    def cache_bytes(self) -> int:
        raw = os.environ.get("MEDIVOICE_TTS_CACHE_MB", "").strip()
        try:
            megabytes = float(raw) if raw else float(self.cache_mb)
        except ValueError:
            megabytes = float(self.cache_mb)
        return max(0, int(megabytes * 1024 * 1024))


_CLAUSE_BREAK = re.compile(r"(?<=[,;:!?.])\s+")


def split_for_streaming(text: str, min_words: int = 4) -> list[str]:
    """Split a sentence at clause punctuation so the first piece can play while the rest
    is synthesized. Pieces shorter than ``min_words`` are merged into the next one."""
    parts = [p.strip() for p in _CLAUSE_BREAK.split(text.strip()) if p.strip()]
    pieces: list[str] = []
    buf = ""
    for part in parts:
        buf = f"{buf} {part}".strip() if buf else part
        if len(buf.split()) >= min_words:
            pieces.append(buf)
            buf = ""
    if buf:
        if pieces and len(buf.split()) < min_words:
            pieces[-1] = f"{pieces[-1]} {buf}"
        else:
            pieces.append(buf)
    return pieces or [text]


def streaming_pieces(text: str, first_words: int = 4, growth: float = 1.5) -> list[str]:
    """Pieces for a voice that only returns audio per synthesized piece (Piper).

    The first piece is the shortest run of clauses with ``first_words`` words, so audio
    starts early. A later piece may hold up to ``growth`` times the words already queued:
    it is synthesized while those play, and larger pieces keep the voice's own phrasing
    across commas. Splits only at clause punctuation; joining the pieces gives the text."""
    parts = [p.strip() for p in _CLAUSE_BREAK.split(text.strip()) if p.strip()]
    if len(parts) < 2:
        return [text.strip()] if text.strip() else [text]
    pieces: list[str] = []
    queued = 0
    buf = ""
    for index, part in enumerate(parts):
        buf = f"{buf} {part}".strip() if buf else part
        words = len(buf.split())
        if words < first_words:
            continue
        following = len(parts[index + 1].split()) if index + 1 < len(parts) else 0
        if not pieces or words + following > max(first_words, int(growth * queued)):
            pieces.append(buf)
            queued += words
            buf = ""
    if buf:
        if pieces and len(buf.split()) < first_words:
            pieces[-1] = f"{pieces[-1]} {buf}"
        else:
            pieces.append(buf)
    return pieces


def time_stretch(audio: np.ndarray, rate: float, sample_rate: int) -> np.ndarray:
    """WSOLA time-scale modification: ``rate`` < 1 slows speech down without changing pitch.

    30 ms Hann frames at 50 % output overlap; each input frame is chosen within ±10 ms of its
    nominal position to best continue the previous frame (cross-correlation), which avoids the
    phasiness of a plain phase vocoder on speech."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if rate <= 0 or abs(rate - 1.0) < 1e-3 or x.size < sample_rate // 10:
        return x
    win = max(64, int(0.030 * sample_rate))
    hop_out = win // 2
    hop_in = hop_out * rate
    tol = int(0.010 * sample_rate)
    pad = np.concatenate([np.zeros(tol, np.float32), x, np.zeros(win + tol, np.float32)])
    n_frames = int((x.size - win) / hop_in) + 1 if x.size > win else 1
    window = np.hanning(win).astype(np.float32)
    out = np.zeros(n_frames * hop_out + win, np.float32)
    norm = np.zeros_like(out)
    prev = tol  # position (in pad) of the previous chosen frame
    for k in range(n_frames):
        nominal = tol + int(round(k * hop_in))
        if k == 0:
            best = nominal
        else:
            natural = prev + hop_out
            ref = pad[natural : natural + win]
            lo = max(0, nominal - tol)
            region = pad[lo : nominal + tol + win]
            if ref.size == win and region.size >= win:
                corr = np.correlate(region, ref, mode="valid")
                best = lo + int(np.argmax(corr))
            else:
                best = nominal
        frame = pad[best : best + win]
        if frame.size < win:
            break
        o = k * hop_out
        out[o : o + win] += frame * window
        norm[o : o + win] += window
        prev = best
    norm[norm < 1e-3] = 1.0
    y = out / norm
    end = int(round(x.size / rate))
    return y[: max(1, end)].astype(np.float32)


def trim_edges(samples: np.ndarray, rate: int, lead_keep_s: float = _LEAD_KEEP_SECONDS,
               tail_keep_s: float = _TAIL_KEEP_SECONDS, level: float = _SILENCE_LEVEL) -> np.ndarray:
    """Cut the silence at both ends of one synthesized piece down to ``lead_keep_s`` /
    ``tail_keep_s``. Never adds silence; a piece with no sound at all comes back empty."""
    magnitude = np.abs(samples)
    if magnitude.size:
        level = max(level, _SILENCE_BELOW_PEAK * float(magnitude.max()))
    loud = np.flatnonzero(magnitude > level)
    if loud.size == 0:
        return samples[:0]
    begin = max(0, int(loud[0]) - int(lead_keep_s * rate))
    end = min(samples.size, int(loud[-1]) + 1 + int(tail_keep_s * rate))
    return samples[begin:end]


def join_pause_seconds(piece_text: str) -> float:
    """Pause to leave after a piece that is followed by another one."""
    return SENTENCE_PAUSE_SECONDS if piece_text.rstrip()[-1:] in SENTENCE_END_CHARACTERS else CLAUSE_PAUSE_SECONDS


def trim_stream_silence(chunks, level: float = _SILENCE_LEVEL, lead_keep_s: float = _LEAD_KEEP_SECONDS,
                        tail_keep_s: float = _TAIL_KEEP_SECONDS):
    """Drop the silence before the first sound and after the last one of a chunk stream.

    Works chunk by chunk without waiting for the next one: the silent tail of a chunk is
    held back and only played if more sound follows, so pauses inside the utterance are
    untouched. ``chunks`` yields ``(sample_rate, float32 array)``."""
    started = False
    held: np.ndarray | None = None  # silent tail of the previous chunk
    quiet: np.ndarray | None = None  # first chunk, while nothing but silence has arrived
    rate = 0
    peak = 0.0
    kept = 0  # samples already handed on after the last sound
    for rate, chunk in chunks:
        audio = np.asarray(chunk, dtype=np.float32)
        magnitude = np.abs(audio)
        if magnitude.size:
            peak = max(peak, float(magnitude.max()))
        loud = np.flatnonzero(magnitude > max(level, _SILENCE_BELOW_PEAK * peak))
        if loud.size == 0:
            if started:  # a pause inside the utterance: keep it if sound follows
                held = audio if held is None else np.concatenate([held, audio])
            elif quiet is None:
                quiet = audio
            continue
        first, last = int(loud[0]), int(loud[-1])
        fade = max(1, int(_EDGE_FADE_SECONDS * rate))
        if not started:
            begin = max(0, first - int(lead_keep_s * rate))
            audio = audio[begin:].copy()
            last -= begin
            ramp = min(fade, audio.size)
            if begin and ramp > 1:
                audio[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            started = True
        end = min(audio.size, last + 1 + int(tail_keep_s * rate))
        body, tail = audio[:end], audio[end:]
        kept = end - (last + 1)
        if held is not None and held.size:
            body = np.concatenate([held, body])
        held = tail if tail.size else None
        if body.size:
            yield rate, body
    if started and held is not None and held.size:
        # The end: the rest of the short tail (if the last sound closed its chunk), faded out.
        ramp = max(1, int(_EDGE_FADE_SECONDS * rate))
        last_piece = held[: max(ramp, int(tail_keep_s * rate) - kept)].copy()
        ramp = min(ramp, last_piece.size)
        last_piece[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        yield rate, last_piece
    elif not started and quiet is not None and quiet.size:
        # The voice returned no sound at all (e.g. only punctuation): still an utterance,
        # as before, but a short one.
        yield rate, quiet[: max(1, int(tail_keep_s * rate))]


class _AudioCache:
    """Synthesized sentences by (voice, language, text), least recently used first out.

    Memory only, 16-bit, bounded in bytes: fixed phrases, the phrasebook and "play again"
    do not pay for synthesis twice."""

    def __init__(self) -> None:
        self._items: OrderedDict[tuple, tuple[int, np.ndarray]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def nbytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: tuple) -> tuple[int, np.ndarray] | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
        rate, pcm = item
        return rate, pcm.astype(np.float32) / np.float32(32767.0)

    def put(self, key: tuple, rate: int, audio: np.ndarray, max_bytes: int) -> None:
        pcm = np.round(np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
        if max_bytes <= 0 or pcm.nbytes == 0 or pcm.nbytes > max_bytes // 2:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[1].nbytes
            self._items[key] = (int(rate), pcm)
            self._bytes += pcm.nbytes
            while self._bytes > max_bytes and self._items:
                _, (_, dropped) = self._items.popitem(last=False)
                self._bytes -= dropped.nbytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0


class _Prefetch:
    """Run a chunk generator on a worker thread so synthesis goes on while audio plays.

    ``ahead`` > 0 limits how many finished chunks may wait (the worker then pauses): a source
    that paces itself by back-pressure (VieNeu) must not be drained at full speed."""

    def __init__(self, source, ahead: int = 0) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=max(0, int(ahead)))
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(source,), name="tts-synthesis", daemon=True)
        self._thread.start()

    def _run(self, source) -> None:
        try:
            for item in source:
                if not self._put(("chunk", item)):
                    return
        except BaseException as exc:  # noqa: BLE001 - handed to the playing thread as is
            self._put(("error", exc))
            return
        finally:
            close = getattr(source, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    logger.debug("TTS chunk source did not close cleanly", exc_info=True)
        self._put(("end", None))

    def _put(self, item) -> bool:
        """Queue ``item``; False when the player went away while the queue was full."""
        while not self._cancel.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def __iter__(self):
        while True:
            kind, value = self._queue.get()
            if kind == "chunk":
                yield value
            elif kind == "error":
                raise value
            else:
                return

    def close(self) -> None:
        self._cancel.set()


class StreamingVoiceTTS:
    """Selectable male/female voices with chunk-streamed playback.

    English uses Piper voices; Vietnamese uses VieNeu-TTS v3 Turbo through
    ``VieNeuClient`` (its own environment) and falls back to a Piper voice when
    the VieNeu bundle is missing or its server stops answering. Playback starts on
    the first synthesized chunk and later chunks are synthesized while it plays.
    """

    def __init__(
        self,
        en_voices: dict[str, str],
        vi_vieneu_voices: dict[str, str] | None = None,
        vi_fallback_model_path: str | None = None,
        default_gender: str = "female",
        max_text_characters: int = DEFAULT_MAX_TTS_TEXT_CHARACTERS,
        vieneu_client: object | None = None,
        extra_voices: object | None = None,
        max_duration_seconds: float = DEFAULT_MAX_TTS_DURATION_SECONDS,
        options: object | None = None,
    ):
        if default_gender not in VOICE_GENDERS:
            raise ValueError(f"default_gender must be one of {VOICE_GENDERS}")
        if set(en_voices) != set(VOICE_GENDERS):
            raise ValueError("en_voices must define both female and male Piper models")
        self.en_voice_paths = {gender: Path(path) for gender, path in en_voices.items()}
        self.vi_vieneu_voices = dict(vi_vieneu_voices or {})
        self.vi_fallback_model_path = Path(vi_fallback_model_path) if vi_fallback_model_path else None
        self.gender = default_gender
        self.max_text_characters = int(max_text_characters)
        self.max_duration_seconds = float(max_duration_seconds)
        self.options = StreamingOptions.from_mapping(options)
        self._vieneu = vieneu_client
        self._piper: dict[str, object] = {}
        self._piper_lock = threading.Lock()
        self._vi_backend: str | None = None
        self._is_loaded = False
        # Chinese / Korean voices (src/pipeline/pairs): a callable returning an object with
        # ``synthesize_stream(text, lang) -> Iterator[(chunk, sample_rate)]``, built lazily so
        # VI<->EN sessions never load them.
        self._extra_voices = extra_voices
        self._cache = _AudioCache()
        self._stop = threading.Event()
        self._vieneu_failures = 0
        self._vieneu_restarting = False
        self._fallback_spoke = False  # the last Vietnamese sentence used the fallback voice
        self.max_vieneu_restarts = 2

    @property
    def is_ready(self) -> bool:
        return self._is_loaded and self._vi_backend is not None

    @property
    def vi_backend(self) -> str | None:
        return self._vi_backend

    def set_gender(self, gender: str) -> None:
        if gender not in VOICE_GENDERS:
            raise ValueError(f"gender must be one of {VOICE_GENDERS}")
        self.gender = gender

    def _load_piper(self, key: str, path: Path) -> None:
        from piper.voice import PiperVoice

        config_path = Path(f"{path}.json")
        missing = [str(p) for p in (path, config_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing Piper artifact(s): {missing}")
        voice = PiperVoice.load(path, config_path=config_path, **piper_load_kwargs())
        list(voice.synthesize("Hello."))  # warm the ONNX session before the first real request
        self._piper[key] = voice

    def load(self) -> None:
        for gender, path in self.en_voice_paths.items():
            self._load_piper(f"en:{gender}", path)
        self._vi_backend = None
        if self.vi_vieneu_voices:
            try:
                if self._vieneu is None:
                    from .vieneu_client import VieNeuClient

                    self._vieneu = VieNeuClient()
                self._vieneu.start()
                self._vi_backend = "vieneu"
            except (FileNotFoundError, OSError, RuntimeError) as exc:
                logger.warning("VieNeu TTS unavailable, using Piper fallback: %s", exc)
        if self._vi_backend is None:
            if self.vi_fallback_model_path is None:
                raise RuntimeError("No Vietnamese TTS backend available")
            self._load_piper("vi:fallback", self.vi_fallback_model_path)
            self._vi_backend = "piper"
        if os.environ.get("MEDIVOICE_MUTE_AUDIO") != "1":
            try:  # PortAudio start-up (~0.2 s) now, not inside the first spoken turn
                import sounddevice  # noqa: F401
            except Exception:  # noqa: BLE001 - speak() reports a missing device when it is used
                logger.debug("sounddevice is not available yet", exc_info=True)
        self._is_loaded = True

    @property
    def extra_languages(self) -> tuple[str, ...]:
        return ("zh", "ko") if self._extra_voices is not None else ()

    def _extra(self):
        provider = self._extra_voices
        return provider() if callable(provider) else provider

    def warm_language(self, language: str) -> None:
        """Load the voice of a zh/ko language now (pair selection) instead of on first use."""
        if language in self.extra_languages:
            engines = self._extra()
            voice = engines._tts(language)  # noqa: SLF001 - PairEngines builds lazily
            if hasattr(voice, "load"):
                voice.load()

    # ------------------------------------------------------------------ synthesis
    def _chunks(self, text: str, language: str):
        """Yield (sample_rate, float32 chunk) for one utterance with the current voice."""
        if language not in ("vi", "en"):
            if language not in self.extra_languages:
                raise ValueError(f"No TTS voice for language={language}")
            for chunk, rate in self._extra().synthesize_stream(text, language):
                yield rate, chunk
            return
        if language == "vi" and self._vi_backend == "vieneu":
            voice = self.vi_vieneu_voices[self.gender]
            for chunk in self._vieneu.stream(text, voice=voice):
                yield self._vieneu.sample_rate, _within_full_scale(chunk)
            return
        key = f"en:{self.gender}" if language == "en" else "vi:fallback"
        for chunk in self._piper[key].synthesize(text):
            yield chunk.sample_rate, chunk.audio_float_array

    def _vieneu_serves(self) -> bool:
        return self._vi_backend == "vieneu" and bool(getattr(self._vieneu, "is_ready", True))

    def _voice_text(self, text: str, language: str, engine: str | None = None) -> str:
        if language not in ("vi", "en"):
            return text  # zh / ko: PairEngines applies pairs.numbers.tts_text
        from .number_verbalizer import voice_text

        if engine is None:
            engine = "vieneu" if language == "vi" and self._vieneu_serves() else "piper"
        spoken = voice_text(text, language, engine=engine)
        return spoken if spoken.strip() else text

    def _ensure_vi_fallback(self) -> None:
        with self._piper_lock:
            if "vi:fallback" not in self._piper:
                if self.vi_fallback_model_path is None:
                    raise RuntimeError("No Vietnamese fallback voice is configured")
                self._load_piper("vi:fallback", self.vi_fallback_model_path)

    def _restart_vieneu_async(self) -> None:
        """Bring the VieNeu server back for the next sentence (at most a few times)."""
        restart = getattr(self._vieneu, "restart", None)
        if (not callable(restart) or self._vieneu_restarting
                or self._vieneu_failures >= self.max_vieneu_restarts):
            return
        self._vieneu_restarting = True
        self._vieneu_failures += 1

        def _run() -> None:
            try:
                restart()
                logger.info("VieNeu TTS server restarted")
            except Exception as exc:  # noqa: BLE001 - Vietnamese stays on the fallback voice
                logger.warning("VieNeu TTS restart failed: %s", exc)
            finally:
                self._vieneu_restarting = False

        threading.Thread(target=_run, name="vieneu-restart", daemon=True).start()

    def _piper_chunks(self, key: str, text: str, split: bool):
        pieces = (
            streaming_pieces(text, first_words=max(1, int(self.options.first_clause_words)))
            if split and self.options.use_clauses
            else [text]
        )
        voice = self._piper[key]
        trim = self.options.use_trim
        held: list[tuple[int, np.ndarray]] = []  # synthesized, not yet handed on
        started = False
        for index, piece in enumerate(pieces):
            # Before anything has been spoken, a piece that has a successor is kept until it
            # is known whether the successor can be ready in time (see below).
            guard = not started and index + 1 < len(pieces)
            began = time.perf_counter()
            seconds = 0.0
            for chunk in voice.synthesize(piece):
                audio = chunk.audio_float_array
                if trim:
                    # Piper closes every piece (and every sentence inside it) with its own
                    # pause, up to a second after a comma: keep a clause / sentence pause.
                    audio = np.asarray(audio, dtype=np.float32)
                    cut = trim_edges(audio, chunk.sample_rate, _LEAD_KEEP_SECONDS, join_pause_seconds(piece))
                    audio = cut if cut.size else audio
                if guard:
                    seconds += len(audio) / chunk.sample_rate
                    held.append((chunk.sample_rate, audio))
                    continue
                yield from held
                held = []
                started = True
                yield chunk.sample_rate, audio
            if guard:
                # Start speaking only if the next piece can be ready before this one has
                # played: on a busy CPU a pause before the sentence is better than a stall
                # in the middle of it. The speed is the one just measured on this piece.
                speed = (time.perf_counter() - began) / seconds if seconds else 0.0
                words, following = max(1, len(piece.split())), len(pieces[index + 1].split())
                next_needs = speed * seconds * following / words
                waiting = sum(len(a) / r for r, a in held)
                if next_needs > waiting + _START_SLACK_SECONDS:
                    continue  # keep it back; it goes out together with the next piece
                started = True
                yield from held
                held = []
        yield from held

    def _raw_stream(self, text: str, language: str, split: bool):
        """(rate, chunk) from the backend that serves ``language`` now, in the voice's text."""
        if language == "en":
            yield from self._piper_chunks(f"en:{self.gender}", self._voice_text(text, "en"), split)
            return
        if language != "vi":
            yield from self._chunks(text, language)
            return
        if self._vieneu_serves():
            produced = False
            try:
                for item in self._chunks(self._voice_text(text, "vi"), "vi"):
                    produced = True
                    yield item
                return
            except RuntimeError as exc:
                # Server died or stopped answering. Nothing played yet: say the sentence
                # with the fallback voice. Mid-sentence: fail, so nothing is said twice.
                self._restart_vieneu_async()
                if produced or self.vi_fallback_model_path is None:
                    raise
                logger.warning("VieNeu TTS failed (%s); Piper fallback for this sentence", exc)
                self._fallback_spoke = True
        elif self._vi_backend == "vieneu":
            # The server is down (it died between sentences, or is restarting).
            self._restart_vieneu_async()
            self._fallback_spoke = True
        self._ensure_vi_fallback()
        yield from self._piper_chunks("vi:fallback", self._voice_text(text, "vi", engine="piper"), split)

    def _stream(self, text: str, language: str, split: bool = True):
        """Validated (rate, chunk) pairs ready for the output device."""
        source = self._raw_stream(text, language, split)
        if self.options.use_trim:
            source = trim_stream_silence(source)
        samples = 0
        try:
            for rate, chunk in source:
                chunk = validate_tts_audio(chunk, rate)
                samples += len(chunk)
                if samples / rate > self.max_duration_seconds:
                    raise RuntimeError("TTS audio duration exceeds limit while streaming")
                yield rate, chunk
        finally:
            close = getattr(source, "close", None)
            if callable(close):
                close()

    def _expected_rate(self, language: str) -> int | None:
        """Sample rate the voice of ``language`` will deliver, when it is known beforehand."""
        try:
            if language == "vi" and self._vieneu_serves():
                rate = self._vieneu.sample_rate
            elif language in ("vi", "en"):
                voice = self._piper.get(f"en:{self.gender}" if language == "en" else "vi:fallback")
                rate = voice.config.sample_rate
            else:
                rate = self._extra()._tts(language).sample_rate  # noqa: SLF001
            return validate_tts_sample_rate(int(rate))
        except Exception:  # noqa: BLE001 - unknown: the device is opened on the first chunk
            return None

    def _voice_key(self, language: str) -> str:
        if language == "vi":
            return "vieneu:" + self.vi_vieneu_voices.get(self.gender, "") if self._vieneu_serves() else "piper-vi"
        return f"{language}:{self.gender}"

    def _cache_key(self, text: str, language: str) -> tuple:
        return (self._voice_key(language), language, text)

    def voice_label(self, language: str) -> str:
        if language == "zh":
            return "MeloTTS zh_en"
        if language == "ko":
            return "Supertonic 3 (ko)"
        if language == "vi" and self._vi_backend == "vieneu":
            return f"VieNeu · {self.vi_vieneu_voices[self.gender]}"
        if language == "vi":
            return f"Piper · {self.vi_fallback_model_path.stem}"
        return f"Piper · {self.en_voice_paths[self.gender].stem}"

    def _spoken_label(self, language: str, voice_key: str) -> str:
        if language == "vi" and voice_key == "piper-vi" and self.vi_fallback_model_path is not None:
            return f"Piper · {self.vi_fallback_model_path.stem}"
        return self.voice_label(language)

    def _whole(self, text: str, language: str) -> tuple[np.ndarray, int, bool]:
        """The whole utterance at normal speed: (audio, rate, came from the cache)."""
        max_bytes = self.options.cache_bytes
        key = self._cache_key(text, language)
        hit = self._cache.get(key) if max_bytes else None
        if hit is not None:
            return validate_tts_audio(hit[1], hit[0]), hit[0], True
        rate = None
        parts = []
        self._fallback_spoke = False
        for chunk_rate, chunk in self._stream(text, language, split=False):
            rate = chunk_rate
            parts.append(chunk)
        if rate is None:
            raise RuntimeError(f"TTS returned no audio for language={language}")
        audio = validate_tts_audio(np.concatenate(parts), rate)
        if max_bytes and not self._fallback_spoke:  # never file a fallback reading under the usual voice
            self._cache.put(key, rate, audio, max_bytes)
        return audio, rate, False

    def synthesize(self, text: str, language: str = "vi") -> TTSResult:
        validate_tts_text(text, self.max_text_characters)
        start = time.perf_counter()
        audio, rate, _cached = self._whole(text, language)
        latency_ms = (time.perf_counter() - start) * 1000
        duration_s = len(audio) / rate
        return TTSResult(audio, rate, duration_s, latency_ms, (latency_ms / 1000) / duration_s, language)

    # ------------------------------------------------------------------ playback
    def stop(self) -> None:
        """Stop the sentence being spoken (the Stop button); a later speak() starts clean."""
        self._stop.set()

    def speak(
        self, text: str, language: str = "vi", *, rate: float = 1.0,
        on_audio: Callable[[np.ndarray, int], None] | None = None,
    ) -> SpeakStats:
        """Synthesize and play chunk by chunk; returns time to first audio and totals.

        ``rate`` < 1 plays slower at the same pitch (the whole sentence is synthesized
        first, then stretched); 1.0 streams."""
        validate_tts_text(text, self.max_text_characters)
        if isinstance(rate, bool) or not isinstance(rate, Real) or not math.isfinite(float(rate)):
            raise ValueError("rate must be a number")
        rate = min(FASTEST_RATE, max(SLOWEST_RATE, float(rate)))
        streaming = abs(rate - 1.0) < 1e-3
        mute = os.environ.get("MEDIVOICE_MUTE_AUDIO") == "1"
        sd = None
        if not mute:
            import sounddevice as sd

        self._stop.clear()
        start = time.perf_counter()
        max_bytes = self.options.cache_bytes
        key = self._cache_key(text, language)
        label = self._spoken_label(language, key[0])
        cached = False
        natural_seconds: float | None = None
        prefetch: _Prefetch | None = None
        self._fallback_spoke = False
        if not streaming:
            audio, audio_rate, cached = self._whole(text, language)
            natural_seconds = len(audio) / audio_rate
            slowed = _within_full_scale(time_stretch(audio, rate, audio_rate))
            source = iter([(audio_rate, validate_tts_audio(slowed, audio_rate))])
        else:
            hit = self._cache.get(key) if max_bytes else None
            if hit is not None:
                cached = True
                source = iter([(hit[0], validate_tts_audio(hit[1], hit[0]))])
            elif self.options.use_prefetch:
                # Piper / MeloTTS / Supertonic pieces: synthesize them all as fast as possible.
                # VieNeu streams from its own process and paces itself: one chunk ahead.
                ahead = 1 if language == "vi" and self._vieneu_serves() else 0
                prefetch = _Prefetch(self._stream(text, language), ahead=ahead)
                source = iter(prefetch)
            else:
                source = self._stream(text, language)

        first_audio_ms = synth_first_ms = None
        device_open_ms = gap_ms = 0.0
        samples = 0
        audio_rate = 22050
        stream = None
        stream_rate = 0
        stopped = False
        keep: list[np.ndarray] | None = [] if streaming and not cached and max_bytes else None
        # Louder, even speech on small speakers (speech_loudness.py); the cache keeps the raw voice.
        loud_target = loudness_target_db()
        loud: SpeechLoudness | None = None

        def open_device(rate_hz: int) -> None:
            nonlocal stream, stream_rate, device_open_ms
            opened_at = time.perf_counter()
            stream = sd.OutputStream(samplerate=rate_hz, channels=1, dtype="float32")
            stream.start()
            stream_rate = rate_hz
            device_open_ms += (time.perf_counter() - opened_at) * 1000

        try:
            if not mute and (prefetch is not None or cached) and self.options.use_preopen:
                # The first chunk is being synthesized on the worker thread (or is already in
                # memory): open the device now, so its start-up does not come on top.
                expected = self._expected_rate(language)
                if expected is not None:
                    open_device(expected)
            waiting_since = time.perf_counter()
            for audio_rate, chunk in source:
                now = time.perf_counter()
                if first_audio_ms is None:
                    synth_first_ms = (now - start) * 1000
                    if not mute:
                        if stream is not None and stream_rate != audio_rate:  # e.g. the fallback voice spoke
                            stream.stop()
                            stream.close()
                            stream = None
                        if stream is None:
                            open_device(audio_rate)
                    first_audio_ms = (time.perf_counter() - start) * 1000
                else:
                    gap_ms += (now - waiting_since) * 1000
                if keep is not None:
                    keep.append(chunk)
                if loud_target is not None:
                    if loud is None or loud.sample_rate != audio_rate:
                        loud = SpeechLoudness(audio_rate, target_db=loud_target)
                    chunk = loud.process(chunk)
                block = max(1, int(_WRITE_BLOCK_SECONDS * audio_rate))
                for offset in range(0, len(chunk), block):
                    if self._stop.is_set():
                        stopped = True
                        break
                    piece = chunk[offset : offset + block]
                    if on_audio is not None:
                        on_audio(piece, audio_rate)
                    if stream is not None:
                        stream.write(piece.reshape(-1, 1))
                    samples += len(piece)
                if stopped:
                    break
                waiting_since = time.perf_counter()
        finally:
            if prefetch is not None:
                prefetch.close()
            elif stopped:
                close = getattr(source, "close", None)
                if callable(close):
                    close()
            if stream is not None:
                try:
                    if stopped and hasattr(stream, "abort"):
                        stream.abort()
                    else:
                        stream.stop()
                finally:
                    stream.close()
        if first_audio_ms is None:
            if stopped or self._stop.is_set():
                return SpeakStats(0.0, (time.perf_counter() - start) * 1000, 0.0, label, stopped=True, rate=rate)
            raise RuntimeError(f"TTS returned no audio for language={language}")
        played_seconds = samples / audio_rate
        if self._fallback_spoke:
            label = self._spoken_label(language, "piper-vi")
        elif keep and not stopped:
            self._cache.put(key, audio_rate, np.concatenate(keep), max_bytes)
        return SpeakStats(
            first_audio_ms=first_audio_ms,
            total_ms=(time.perf_counter() - start) * 1000,
            audio_seconds=natural_seconds if natural_seconds is not None else played_seconds,
            voice=label,
            synth_first_ms=synth_first_ms or 0.0,
            device_open_ms=device_open_ms,
            gap_ms=gap_ms,
            cached=cached,
            rate=rate,
            played_seconds=played_seconds,
            stopped=stopped,
        )

    def cache_info(self) -> dict:
        return {"entries": len(self._cache), "bytes": self._cache.nbytes, "hits": self._cache.hits,
                "misses": self._cache.misses, "max_bytes": self.options.cache_bytes}

    def close(self) -> None:
        self._stop.set()
        self._cache.clear()
        if self._vieneu is not None and hasattr(self._vieneu, "close"):
            self._vieneu.close()
