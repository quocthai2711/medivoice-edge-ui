"""Streaming sentence segmentation for one long passage (chế độ "Đoạn dài").

The audio of a single speaker arrives in blocks. ``LongFormSegmenter.feed`` keeps:

* frame-level speech probabilities (Silero VAD, 32 ms frames) for every sample heard;
* the **pending region**: audio from the start of the first sentence not yet final up to
  now. It is re-decoded whole (a transducer decodes 10 s in ~0.1-0.4 s on the laptop) at
  each pause of >= ``probe_s`` and every ``decode_every_s`` of continuous speech, so a
  sentence split across two decodes is decoded again in one piece, never glued from parts;
* the recognised words of the pending region with their start times (token timestamps of
  the sherpa-onnx transducer; spread over the voiced frames when an engine gives none).

Every gap between two words gets a sentence-end probability from the words around it, the
recogniser's punctuation and the pause the VAD measured there (``boundary.py``). A boundary is
**confirmed** when its probability is >= ``boundary_p`` and either >= ``right_words`` words
follow it or a pause of >= ``confirm_pause_s`` does. Confirmed sentences are final: the
pending region then starts after them (cut at the quietest frame between the two words), so
the remaining "tail" is re-decoded with the next audio. A sentence longer than
``max_words`` / ``max_sentence_s`` without a confirmed end is split at its best clause
boundary (", và", ", nhưng", "; "...).

The tail itself (words after the last confirmed boundary) is closed:

* **provisionally** at a pause of >= ``probe_s`` when it already looks like a finished
  sentence (probability >= ``provisional_p``): it is translated at once, shown as "tạm",
  and kept in the pending region. The next decode either confirms it (it becomes final,
  re-translated only if its words changed) or finds that the speaker went on with the same
  sentence; then it is **revised once** (merged with what followed, translated again);
* **finally** after a long silence (``end_silence_s``, shorter when the text looks complete,
  longer when it ends in "và / của / and / the ..."), or at the end of the stream.

When a decode is cut right after a word (no timestamps, or a cut inside fast speech), the
next decode may repeat the last committed word(s); ``dedupe_overlap`` aligns the end of the
committed text with the start of the new decode and drops the repeat.

Pure numpy + the injected decoder/VAD: tests drive it with fakes.
"""

from __future__ import annotations

import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from src.pipeline.longform.boundary import BoundaryScorer, clause_bonus, norm_word

SAMPLE_RATE = 16000
FRAME = 512
FRAME_S = FRAME / SAMPLE_RATE


@dataclass
class Word:
    text: str
    start: float  # absolute seconds in the stream
    timed: bool = True


@dataclass
class DecodeResult:
    words: list[Word]
    text: str = ""
    ms: float = 0.0
    engine: str = ""
    confidence: float | None = None


class Decoder(Protocol):
    lang: str
    punctuated: bool

    def decode(self, audio: np.ndarray, offset_s: float) -> DecodeResult:
        """Recognise ``audio`` (16 kHz mono) that starts ``offset_s`` into the stream."""


@dataclass
class SegmenterConfig:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    probe_s: float = 0.25
    decode_every_s: float = 2.0
    min_decode_speech_s: float = 0.3
    boundary_p: float = 0.35
    right_words: int = 2
    confirm_pause_s: float = 0.5
    min_words: int = 2
    provisional_p: float = 0.6
    end_silence_s: float = 1.0
    fast_end_silence_s: float = 0.7
    slow_end_silence_s: float = 1.6
    max_words: int = 26
    max_sentence_s: float = 10.0
    max_window_s: float = 28.0
    pre_roll_s: float = 0.3
    min_word_s: float = 0.12
    # Adaptive decode interval: never decode more often than ``cost_factor`` x the last
    # decode time (keeps the real-time factor bounded on a slow / busy CPU).
    cost_factor: float = 2.5
    # Words without timestamps: start the next decode this much before the estimated cut
    # and remove the repeated words by alignment.
    untimed_overlap_s: float = 0.35


@dataclass
class Sentence:
    id: int
    words: list[str]
    start_s: float
    end_s: float  # start of the next word / cut point (audio time)
    status: str = "final"  # provisional | final
    revision: int = 0
    reason: str = ""  # boundary | pause | split | stream_end | silence
    prob: float | None = None
    decided_audio_s: float = 0.0  # audio position when this version was decided
    decided_wall: float = 0.0
    last_word_s: float = 0.0  # start time of the last word (sentence end ~ this + a word)

    @property
    def raw_text(self) -> str:
        return " ".join(self.words)


@dataclass
class _Gap:
    i: int
    prob: float
    pause: float
    cut_s: float


def _norm_list(words: Sequence[str]) -> list[str]:
    return [w for w in (norm_word(x) for x in words) if w]


def _edit(a: Sequence[str], b: Sequence[str]) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)]


def dedupe_overlap(committed: Sequence[str], new: Sequence[str], max_k: int = 6) -> int:
    """How many leading words of ``new`` repeat the end of ``committed`` (the overlap of two
    decodes). Largest k <= max_k whose word sequences match with at most k//3 word errors
    (a repeated word may come back slightly different); 0 when nothing matches."""
    a = [norm_word(w) or str(w).strip() for w in committed][-max_k:]
    b = [norm_word(w) or str(w).strip() for w in new][:max_k]
    best = 0
    for k in range(1, min(len(a), len(b)) + 1):
        tail, head = a[-k:], b[:k]
        if not head[0] or not tail[-1]:
            continue
        errors = _edit(tail, head)
        if errors <= k // 3 and (k > 1 or tail == head):
            best = k
    return best


class LongFormSegmenter:
    def __init__(
        self,
        decoder: Decoder,
        *,
        vad: Any = None,
        config: SegmenterConfig | None = None,
        scorer: BoundaryScorer | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.decoder = decoder
        self.lang = str(getattr(decoder, "lang", "vi"))
        self.punctuated = bool(getattr(decoder, "punctuated", False))
        if vad is None:
            from src.pipeline.asr.endpoint import load_vad  # noqa: PLC0415

            vad = load_vad()
        self.vad = vad
        self.vad.reset()
        self.cfg = config or SegmenterConfig()
        self.scorer = scorer or BoundaryScorer(self.lang, punctuated=self.punctuated)
        self.clock = clock
        self.sentences: list[Sentence] = []
        self.tail_words: list[str] = []
        self.decodes = 0
        self.decode_ms_total = 0.0
        self.last_decode_ms = 0.0
        self.engine = ""
        self._next_id = 1
        self._audio = np.zeros(0, np.float32)  # samples from self._base
        self._base = 0
        self._n = 0  # samples received
        self._carry = np.zeros(0, np.float32)
        self._probs: list[float] = []  # one per frame, absolute frame index
        self._pstart = 0  # pending region start (sample)
        self._last_voiced = -1  # last voiced frame index
        self._voiced_since_decode = 0.0
        self._silence_run = 0.0
        self._decoded_once_this_pause = False
        self._last_decode_n = 0
        self._words: list[Word] = []  # words of the last decode (pending region)
        self._prov: Sentence | None = None
        self._revised_ids: set[int] = set()
        self._closed = False

    # ------------------------------------------------------------------ public
    @property
    def audio_s(self) -> float:
        return self._n / SAMPLE_RATE

    @property
    def tail_text(self) -> str:
        return " ".join(self.tail_words)

    def sentence_audio(self, sentence: Sentence) -> np.ndarray:
        """Samples for a just-emitted sentence, before the next call to feed."""
        start = max(0, round(sentence.start_s * SAMPLE_RATE) - self._base)
        stop = max(start, round(sentence.end_s * SAMPLE_RATE) - self._base)
        return self._audio[start:stop]

    def feed(self, samples: np.ndarray) -> list[tuple[str, Sentence]]:
        """Add audio; returns events ("commit" | "revise" | "finalize" | "retract", sentence)."""
        if self._closed:
            return []
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        # A caller may still need the samples for the events returned by the previous feed.
        self._trim()
        self._audio = np.concatenate([self._audio, x]) if self._audio.size else x.copy()
        self._n += x.size
        buf = np.concatenate([self._carry, x]) if self._carry.size else x
        nf = buf.size // FRAME
        cfg = self.cfg
        for k in range(nf):
            p = float(self.vad.prob(buf[k * FRAME : (k + 1) * FRAME]))
            self._probs.append(p)
            idx = len(self._probs) - 1
            # Hysteresis: speech above threshold; a frame between the two thresholds
            # continues speech that is going on, but never starts it.
            if p >= cfg.threshold or (p >= cfg.neg_threshold and self._last_voiced == idx - 1):
                self._last_voiced = idx
                self._silence_run = 0.0
                self._voiced_since_decode += FRAME_S
                self._decoded_once_this_pause = False
            else:
                self._silence_run += FRAME_S
        self._carry = buf[nf * FRAME :].copy()
        return self._step()

    def flush(self) -> list[tuple[str, Sentence]]:
        """End of stream: decode what is pending and close every sentence."""
        if self._closed:
            return []
        events: list[tuple[str, Sentence]] = []
        if self._has_pending_speech():
            events += self._decode_and_segment(final=True)
        elif self.tail_words or self._prov is not None:
            events += self._close_tail("stream_end")
        self._closed = True
        return events

    # ------------------------------------------------------------------ internals
    def _now_s(self) -> float:
        return len(self._probs) * FRAME_S

    def _has_pending_speech(self) -> bool:
        return self._last_voiced >= 0 and (self._last_voiced + 1) * FRAME >= self._pstart

    def _step(self) -> list[tuple[str, Sentence]]:
        cfg = self.cfg
        events: list[tuple[str, Sentence]] = []
        if not self._has_pending_speech():
            # Nothing said since the last final sentence: keep only a short pre-roll.
            if not self.tail_words and self._prov is None:
                self._pstart = max(self._pstart, len(self._probs) * FRAME - int(cfg.pre_roll_s * SAMPLE_RATE))
            return events
        interval = max(cfg.decode_every_s, cfg.cost_factor * self.last_decode_ms / 1000.0)
        pause_trigger = (
            self._silence_run >= cfg.probe_s
            and not self._decoded_once_this_pause
            and self._voiced_since_decode >= cfg.min_decode_speech_s
        )
        speech_trigger = self._voiced_since_decode >= interval and self._silence_run < cfg.probe_s
        window_s = (len(self._probs) * FRAME - self._pstart) / SAMPLE_RATE
        if pause_trigger or speech_trigger or window_s >= cfg.max_window_s:
            if pause_trigger:
                self._decoded_once_this_pause = True
            events += self._decode_and_segment(final=False)
        elif (self.tail_words or self._prov is not None) and self._silence_run >= cfg.probe_s:
            # No new speech: the tail may close on silence alone (no decode needed).
            events += self._maybe_close_tail_on_silence()
        return events

    def _trim(self) -> None:
        keep_from = max(0, self._pstart - SAMPLE_RATE)
        if keep_from > self._base:
            drop = keep_from - self._base
            self._audio = self._audio[drop:]
            self._base = keep_from

    def _pending_audio(self) -> np.ndarray:
        end = len(self._probs) * FRAME
        a = max(self._pstart, self._base) - self._base
        return self._audio[a : end - self._base]

    # -- decoding --------------------------------------------------------------
    def _decode(self) -> list[Word]:
        audio = self._pending_audio()
        offset = max(self._pstart, self._base) / SAMPLE_RATE
        t0 = self.clock()
        res = self.decoder.decode(audio, offset)
        ms = (self.clock() - t0) * 1000.0
        self.decodes += 1
        self.decode_ms_total += ms
        self.last_decode_ms = ms
        self.engine = res.engine or self.engine
        self._voiced_since_decode = 0.0
        self._last_decode_n = len(self._probs)
        words = [w for w in res.words if str(w.text).strip()]
        if words and not all(w.timed for w in words):
            words = self._spread_times([w.text for w in words], offset)
        # Overlap with the committed text (untimed decodes start before the cut).
        if words and self.sentences:
            prev = self._committed_words(8)
            k = dedupe_overlap(prev, [w.text for w in words])
            if k and (not words[0].timed or words[k - 1].start <= offset + self.cfg.untimed_overlap_s + 0.25):
                words = words[k:]
        return words

    def _committed_words(self, n: int) -> list[str]:
        out: list[str] = []
        for s in reversed(self.sentences):
            if s.status != "final":
                continue
            out = list(s.words) + out
            if len(out) >= n:
                break
        return out[-n:]

    def _spread_times(self, texts: list[str], offset: float) -> list[Word]:
        """No timestamps: place words evenly over the voiced frames of the pending region."""
        f0 = int(max(self._pstart, self._base) // FRAME)
        voiced = [k for k in range(f0, len(self._probs)) if self._probs[k] >= self.cfg.neg_threshold]
        if not voiced:
            voiced = list(range(f0, max(f0 + 1, len(self._probs))))
        n = len(texts)
        return [Word(t, voiced[min(len(voiced) - 1, int(i * len(voiced) / n))] * FRAME_S, timed=False)
                for i, t in enumerate(texts)]

    def _pause_between(self, a_s: float, b_s: float) -> tuple[float, float]:
        """(longest silence run in seconds, time of its middle / quietest point) between
        a_s and b_s (frame times)."""
        fa = max(0, int(a_s / FRAME_S))
        fb = min(len(self._probs), int(b_s / FRAME_S))
        best, run, best_end = 0, 0, -1
        for k in range(fa, fb):
            if self._probs[k] < self.cfg.neg_threshold:
                run += 1
                if run > best:
                    best, best_end = run, k
            else:
                run = 0
        if best:
            mid = (best_end - best / 2.0 + 0.5) * FRAME_S
            return best * FRAME_S, mid
        if fb > fa:
            k = min(range(fa, fb), key=lambda j: self._probs[j])
            return 0.0, (k + 0.5) * FRAME_S
        return 0.0, b_s

    def _gap(self, words: list[Word], i: int, since: int) -> _Gap:
        cfg = self.cfg
        a = words[i].start + cfg.min_word_s
        if i + 1 < len(words):
            b = words[i + 1].start
            pause, cut = self._pause_between(a, b)
            if not words[i + 1].timed:
                cut = min(cut, b)
        else:
            now = self._now_s()
            pause = self._pause_between(a, now)[0] if a < now else 0.0
            cut = min(now, self._last_voiced_s() + 0.1)
        prob = self.scorer.prob([w.text for w in words], i, since, pause)
        return _Gap(i, prob, pause, cut)

    def _last_voiced_s(self) -> float:
        return (self._last_voiced + 1) * FRAME_S

    def _decode_and_segment(self, *, final: bool) -> list[tuple[str, Sentence]]:
        cfg = self.cfg
        words = self._decode()
        events: list[tuple[str, Sentence]] = []
        prov = self._prov
        self._prov = None
        since = 0
        n = len(words)
        i = 0
        while i < n - 1:
            g = self._gap(words, i, since)
            length = i - since + 1
            right = n - 1 - i
            confirmed = (
                g.prob >= cfg.boundary_p
                and length >= cfg.min_words
                and (right >= cfg.right_words or g.pause >= cfg.confirm_pause_s)
            )
            if confirmed:
                events += self._commit(words, since, i, g, "boundary" if g.pause < cfg.confirm_pause_s else "pause", prov)
                prov = None
                since = i + 1
            elif length >= cfg.max_words or (words[i].start - words[since].start) >= cfg.max_sentence_s:
                j = self._best_split(words, since, i)
                if j is not None:
                    gj = self._gap(words, j, since)
                    events += self._commit(words, since, j, gj, "split", prov)
                    prov = None
                    since = j + 1
                    i = since
                    continue
            i += 1
        tail = words[since:]
        self._words = tail
        self.tail_words = [w.text for w in tail]
        if tail:
            g = self._gap(words, n - 1, since)
            if final:
                events += self._commit(words, since, n - 1, g, "stream_end", prov)
                prov = None
                self.tail_words = []
                self._words = []
            else:
                events += self._tail_decision(words, since, g, prov)
                prov = None
                if self._prov is not None and self._prov.status == "provisional":
                    self.tail_words = []  # its words are shown as the provisional sentence
        if prov is not None:
            # The provisional sentence vanished (its words were confirmed inside another
            # sentence or the decode came back empty): retract it.
            self.sentences = [s for s in self.sentences if s.id != prov.id]
            events.append(("retract", prov))
        return events

    def _best_split(self, words: list[Word], since: int, upto: int) -> int | None:
        """Best gap to split an over-long sentence: high boundary probability, clause
        boundary or pause, not too close to either end."""
        lo, hi = since + 3, upto - 2
        if hi < lo:
            return None
        best, best_score = None, -1e9
        for j in range(lo, hi + 1):
            g = self._gap(words, j, since)
            # The probability already counts the pause; the clause bonus breaks near-ties
            # in favour of ", và" / ", nhưng" / "; ".
            score = g.prob + 0.15 * clause_bonus([w.text for w in words], j, self.lang)
            if score > best_score:
                best, best_score = j, score
        return best

    def _commit(self, words: list[Word], since: int, i: int, g: _Gap, reason: str,
                prov: Sentence | None) -> list[tuple[str, Sentence]]:
        """Make words[since..i] a final sentence (reusing the provisional sentence's id when
        it covers the same start) and move the pending region after it."""
        texts = [w.text for w in words[since : i + 1]]
        end_s = g.cut_s if i + 1 < len(words) else max(g.cut_s, words[i].start + self.cfg.min_word_s)
        events: list[tuple[str, Sentence]] = []
        if prov is not None and since == 0:
            same = prov.status == "provisional" and _norm_list(prov.words) == _norm_list(texts)
            prov.words = texts
            prov.end_s = end_s
            prov.status = "final"
            prov.reason = reason
            prov.prob = round(g.prob, 3)
            prov.last_word_s = words[i].start
            if same:
                events.append(("finalize", prov))
            else:
                prov.revision += 1
                prov.decided_audio_s = self._now_s()
                prov.decided_wall = self.clock()
                events.append(("revise", prov))
            sent = prov
        else:
            if prov is not None:
                self.sentences = [s for s in self.sentences if s.id != prov.id]
                events.append(("retract", prov))
            sent = Sentence(
                id=self._new_id(), words=texts, start_s=words[since].start, end_s=end_s, status="final",
                reason=reason, prob=round(g.prob, 3), decided_audio_s=self._now_s(), decided_wall=self.clock(),
                last_word_s=words[i].start,
            )
            self.sentences.append(sent)
            events.append(("commit", sent))
        if i + 1 < len(words):
            nxt = words[i + 1].start
            cut = min(g.cut_s, nxt)
            if not words[i + 1].timed:
                cut = max(sent.start_s, cut - self.cfg.untimed_overlap_s)
            self._pstart = max(self._pstart, int(cut * SAMPLE_RATE))
        else:
            self._pstart = max(self._pstart, int(min(self._now_s(), end_s + 0.05) * SAMPLE_RATE))
        return events

    def _new_id(self) -> int:
        k = self._next_id
        self._next_id += 1
        return k

    def _tail_decision(self, words: list[Word], since: int, g: _Gap, prov: Sentence | None) -> list[tuple[str, Sentence]]:
        """After a decode: close the tail finally (long silence), provisionally (short
        pause + looks finished) or leave it open."""
        cfg = self.cfg
        texts = [w.text for w in words[since:]]
        need = self._end_silence_needed(texts, g.prob)
        if self._silence_run >= need and len(texts) >= 1:
            self._words = []
            self.tail_words = []
            return self._commit(words, since, len(words) - 1, g, "silence", prov)
        events: list[tuple[str, Sentence]] = []
        can_prov = (
            self._silence_run >= cfg.probe_s
            and g.prob >= cfg.provisional_p
            and len(texts) >= cfg.min_words
        )
        if prov is not None and since == 0:
            if prov.status == "provisional" and _norm_list(prov.words) == _norm_list(texts):
                self._prov = prov  # unchanged: stays provisional
                return events
            if prov.status == "provisional" and can_prov and prov.id not in self._revised_ids:
                # Changed but still looks finished: this is its one revision.
                prov.words = texts
                prov.revision += 1
                prov.prob = round(g.prob, 3)
                prov.decided_audio_s = self._now_s()
                prov.decided_wall = self.clock()
                prov.last_word_s = words[-1].start
                prov.end_s = g.cut_s
                self._revised_ids.add(prov.id)
                self._prov = prov
                events.append(("revise", prov))
                return events
            # The speaker went on with the same sentence: reopen it (shown as still being
            # heard); it is translated again only once it is final.
            if prov.status != "open":
                prov.status = "open"
                self._revised_ids.add(prov.id)
                events.append(("reopen", prov))
            prov.words = texts
            self._prov = prov
            return events
        if prov is not None:
            self.sentences = [s for s in self.sentences if s.id != prov.id]
            events.append(("retract", prov))
        if can_prov:
            sent = Sentence(
                id=self._new_id(), words=texts, start_s=words[since].start, end_s=g.cut_s, status="provisional",
                reason="pause", prob=round(g.prob, 3), decided_audio_s=self._now_s(), decided_wall=self.clock(),
                last_word_s=words[-1].start,
            )
            self.sentences.append(sent)
            self._prov = sent
            events.append(("commit", sent))
        return events

    def _end_silence_needed(self, texts: list[str], prob: float) -> float:
        from src.pipeline.asr.completeness import looks_complete  # noqa: PLC0415

        cfg = self.cfg
        verdict = looks_complete(" ".join(texts), self.lang) if self.lang in ("vi", "en") else None
        if verdict == "incomplete":
            return cfg.slow_end_silence_s
        if prob >= 0.8 or verdict == "complete":
            return cfg.fast_end_silence_s if prob >= 0.5 else cfg.end_silence_s
        return cfg.end_silence_s

    def _maybe_close_tail_on_silence(self) -> list[tuple[str, Sentence]]:
        if not self._words:
            return []
        words = self._words
        g = self._gap(words, len(words) - 1, 0)
        need = self._end_silence_needed([w.text for w in words], g.prob)
        if self._silence_run < need:
            return []
        prov, self._prov = self._prov, None
        events = self._commit(words, 0, len(words) - 1, g, "silence", prov)
        self._words = []
        self.tail_words = []
        return events

    def _close_tail(self, reason: str) -> list[tuple[str, Sentence]]:
        if not self._words:
            if self._prov is not None:
                self._prov.status = "final"
                p, self._prov = self._prov, None
                return [("finalize", p)]
            return []
        words = self._words
        g = self._gap(words, len(words) - 1, 0)
        prov, self._prov = self._prov, None
        events = self._commit(words, 0, len(words) - 1, g, reason, prov)
        self._words = []
        self.tail_words = []
        return events

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        audio_s = max(self.audio_s, 1e-6)
        return {
            "audio_s": round(self.audio_s, 2),
            "decodes": self.decodes,
            "decode_ms_total": round(self.decode_ms_total, 1),
            "asr_rtf": round(self.decode_ms_total / 1000.0 / audio_s, 3),
            "engine": self.engine,
        }


def sentence_text(words: Sequence[str]) -> str:
    return unicodedata.normalize("NFC", " ".join(words)).strip()
