"""Make spoken output loud and even on small speakers: automatic gain plus a peak limiter.

The voices come out at very different levels. On the RB3 on 15/12/2026 a Vietnamese sentence
peaked at about -4 dBFS and the Chinese ones at about -14 dBFS, and the board's two small
speakers sounded too quiet. ``TTSEngine.speak`` now passes every sentence through
``SpeechLoudness`` while it plays:

* a slow automatic gain lifts the speech level towards ``target_db`` (it only ever adds gain,
  at most ``max_gain_db``, and holds its gain through pauses so word onsets are not quiet);
* a limiter keeps every sample under ``ceiling_db``, so loud syllables are pressed down
  instead of clipping. It has no look-ahead: the gain for each 10 ms block is worked out from
  that block's own peak, and the gain is interpolated between blocks without ever exceeding
  what either neighbouring block allows.

It works chunk by chunk (TTS streams), keeps its state across the chunks of one sentence and
adds no delay, so Stop still acts at once. ``MEDIVOICE_TTS_LOUDNESS=0`` turns it off; a number
(for example ``-14``) sets the target level in dBFS instead of the default.
"""

from __future__ import annotations

import math
import os

import numpy as np

# Speech level (fast-attack envelope of 10 ms block RMS) the gain aims for. On the 05/12 board
# recordings -10 made Vietnamese about 5-6 dB louder, Korean about 10, Chinese 12-13; English
# (Piper, already at full scale) changed by under 1 dB.
TARGET_DB = -10.0
CEILING_DB = -1.0  # no sample above this
MAX_GAIN_DB = 15.0  # never lift a voice by more than this
GATE_DB = -45.0  # blocks quieter than this are pauses: they do not move the level estimate
BLOCK_SECONDS = 0.01
LEVEL_ATTACK_SECONDS = 0.02
LEVEL_RELEASE_SECONDS = 0.4
LIMIT_RELEASE_DB_PER_S = 60.0


def loudness_target_db() -> float | None:
    """Target level from MEDIVOICE_TTS_LOUDNESS: None = off, else dBFS (default TARGET_DB)."""
    raw = os.environ.get("MEDIVOICE_TTS_LOUDNESS", "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return None
    if raw in ("", "1", "on", "true", "yes"):
        return TARGET_DB
    try:
        value = float(raw)
    except ValueError:
        return TARGET_DB
    return value if math.isfinite(value) and -40.0 <= value < 0.0 else TARGET_DB


class SpeechLoudness:
    """Streaming automatic gain + limiter for one sentence at one sample rate."""

    def __init__(
        self,
        sample_rate: int,
        *,
        target_db: float = TARGET_DB,
        ceiling_db: float = CEILING_DB,
        max_gain_db: float = MAX_GAIN_DB,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = int(sample_rate)
        self.target_db = float(target_db)
        self.ceiling = float(10.0 ** (ceiling_db / 20.0))
        self.max_gain_db = float(max_gain_db)
        self.block = max(1, int(round(BLOCK_SECONDS * self.sample_rate)))
        block_s = self.block / self.sample_rate
        self._attack = 1.0 - math.exp(-block_s / LEVEL_ATTACK_SECONDS)
        self._release = 1.0 - math.exp(-block_s / LEVEL_RELEASE_SECONDS)
        self._release_step = 10.0 ** (LIMIT_RELEASE_DB_PER_S * block_s / 20.0)
        self._level_db: float | None = None
        self._gain: float | None = None  # gain at the end of the last chunk (linear)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = audio.size
        if n == 0 or not np.isfinite(audio).all():
            return audio  # the TTS validator deals with non-finite audio
        starts = np.arange(0, n, self.block)
        mags = np.abs(audio)
        peaks = np.maximum.reduceat(mags, starts)
        sums = np.add.reduceat(audio.astype(np.float64) ** 2, starts)
        lengths = np.diff(np.append(starts, n))
        rms_db = 10.0 * np.log10(np.maximum(sums / lengths, 1e-20))

        gains = np.empty(len(starts), dtype=np.float64)
        level = self._level_db
        previous = self._gain
        for i in range(len(starts)):
            if rms_db[i] > GATE_DB:
                if level is None:
                    level = float(rms_db[i])
                else:
                    coef = self._attack if rms_db[i] > level else self._release
                    level += coef * (float(rms_db[i]) - level)
            if level is None:  # silence before the first word: nothing to lift, no gain to keep
                gains[i] = 1.0
                continue
            agc_db = min(self.max_gain_db, max(0.0, self.target_db - level))
            want = 10.0 ** (agc_db / 20.0)
            if peaks[i] * want > self.ceiling:
                want = self.ceiling / float(peaks[i])
            gain = want if previous is None else min(want, previous * self._release_step)
            gains[i] = gain
            previous = gain
        self._level_db = level

        # Gain at each block boundary: never more than either block next to it allows, so the
        # limiter holds inside every block; linear in between, so there are no steps.
        first = gains[0] if self._gain is None else min(self._gain, gains[0])
        edges = np.empty(len(starts) + 1, dtype=np.float64)
        edges[0] = first
        edges[1:-1] = np.minimum(gains[:-1], gains[1:])
        edges[-1] = gains[-1]
        self._gain = previous
        positions = np.append(starts, n).astype(np.float64)
        curve = np.interp(np.arange(n, dtype=np.float64), positions, edges)
        out = (audio * curve).astype(np.float32)
        np.clip(out, -1.0, 1.0, out=out)
        return out


def louder_speech(audio: np.ndarray, sample_rate: int, target_db: float = TARGET_DB) -> np.ndarray:
    """One-shot version for a whole sentence."""
    return SpeechLoudness(sample_rate, target_db=target_db).process(audio)
