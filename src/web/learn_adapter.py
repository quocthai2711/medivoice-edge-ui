"""Phrase learning ("Học câu cơ bản"): the adapter between the web routes and the pipeline.

It owns everything that touches the speakers, the microphone and the recogniser, and ties the
other learning modules together:

* ``learn_content``   curriculum files (phrasebook, vocabulary, dialogues, sounds), cached
* ``learn_exercises`` exercise generation and grading (pure)
* ``learn_sessions``  lesson / review / quiz / role-play sessions
* ``learn_views``     read-only views: path, vocabulary, dialogues, overview, statistics
* ``learn_progress``  learner profiles and spaced repetition (one JSON file)
* ``learn_scoring``   the alignment scorer; ``learn_zh`` the Mandarin sound table

This is the ONE place that decides which languages can be spoken/recognised:

* ``lang_status()`` – readiness reported to the UI: vi/en always; zh/ko when
  ``client.supported_pairs()`` lists VI-ZH / VI-KO (models installed). The zh/ko recogniser is
  loaded by the worker on first use (``transcribe_audio(lang="zh")`` registers SenseVoice with the
  ASR router) without switching the translation screen's active pair; ``loaded`` says whether that
  has happened yet so the UI can warn that the first attempt takes longer.
* ``speak()`` – TTS for one phrase, word or single token through ``client.speak_text(text, lang)``
  (VieNeu vi, Piper en, MeloTTS zh, Supertonic ko). ``slow=True`` synthesises the whole text,
  time-stretches it to 75 % speed with WSOLA (pitch kept) and plays it. The length of the
  normal-speed sample is remembered (in memory) as the reference for the pace feedback.
* ``practice()`` – records one attempt (auto-stops at the end of speech), transcribes it with the
  target-language ASR (gipformer vi, Parakeet en, SenseVoice zh/ko) holding
  ``controller.worker_lock``, scores it (src/web/learn_scoring.py) and records progress
  (src/web/learn_progress.py).

Speaking feedback stays honest: the score says whether the offline recogniser heard the expected
words; it is not a phonetic assessment. Around it the adapter offers what it can measure:

* the last attempt's audio is kept in memory only (never written to disk, dropped after
  ``ATTEMPT_TTL_S``, on the next attempt and when the learner profile changes) so the learner can
  play it back and compare it with the sample (``play_attempt``);
* ``pace``: the attempt's duration against the sample's, when the sample has been played;
* Mandarin: homophones count as heard, the same syllable in another tone is "near" with both tones.

Nothing here writes to ``logs/benchmark``: practice goes straight to ``client.transcribe_audio``
and never through the controller's translation turn, so no practice text reaches the turn logs.
"""

from __future__ import annotations

import datetime as _dt
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.desktop.model_manifest import ROOT
from src.web.learn_content import LANGS as CONTENT_LANGS
from src.web.learn_content import MY_PREFIX, WORD_PREFIX, Content, ContentData, Item
from src.web.learn_progress import LANGS, ProgressStore
from src.web.learn_scoring import score_attempt, stars_for
from src.web.learn_sessions import SessionGone, Sessions

PHRASEBOOK_PATH = ROOT / "data" / "phrasebook" / "phrasebook.json"
NOT_READY_VI = "đang chuẩn bị"
SLOW_RATE = 0.75
FIRST_LOAD_TIMEOUT_S = 120.0
ATTEMPT_TTL_S = 600.0
ATTEMPT_RATE = 16000
SPEAK_MAX_CHARS = 300
MY_MAX_CHARS = 300
PACE_BAND = (0.7, 1.35)  # attempt / sample duration inside this band reads as "similar"


class Busy(RuntimeError):
    """Another activity (translation, batch, practice) holds the pipeline."""


def load_phrasebook(path: Path = PHRASEBOOK_PATH) -> dict[str, Any]:
    import json  # noqa: PLC0415

    return json.loads(path.read_text(encoding="utf-8"))


def similarity(expected: str, heard: str, lang: str) -> dict[str, Any]:
    """Backward-compatible wrapper: score 0-100 and per-token marks (see learn_scoring)."""
    return score_attempt(expected, heard, lang)


# ------------------------------------------------------------------ slow playback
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


def envelope(audio: np.ndarray, bins: int = 40) -> list[float]:
    """A coarse loudness outline (0-1 per bin) for drawing the attempt; not audio."""
    x = np.abs(np.asarray(audio, dtype=np.float32).reshape(-1))
    if x.size == 0:
        return []
    edges = np.linspace(0, x.size, bins + 1).astype(int)
    vals = [float(np.sqrt(np.mean(np.square(x[a:b])))) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    top = max(vals) or 1.0
    return [round(v / top, 3) for v in vals]


def pace_feedback(attempt_s: float | None, reference_s: float | None, *, simulated: bool = False) -> dict[str, Any]:
    """Duration of the attempt against the sample. ``ratio`` > 1 means slower than the sample.
    ``label`` is None when there is no reference yet (the sample has not been played).

    Both durations are rounded to 0.01 s first and everything else is derived from the rounded
    values, so the reported numbers always agree: ``ratio == round(attempt_s / reference_s, 2)``."""
    attempt = round(float(attempt_s), 2) if attempt_s else None
    reference = round(float(reference_s), 2) if reference_s else None
    out: dict[str, Any] = {
        "attempt_s": attempt, "reference_s": reference, "ratio": None, "label": None, "hint": "", "simulated": simulated,
    }
    if not attempt or not reference:
        return out
    ratio = round(attempt / reference, 2)
    out["ratio"] = ratio
    times = f"{attempt:.1f} giây so với mẫu {reference:.1f} giây".replace(".", ",")
    if ratio > PACE_BAND[1]:
        out["label"], out["hint"] = "slower", f"Bạn nói chậm hơn mẫu ({times}). Thử nối các từ liền hơn."
    elif ratio < PACE_BAND[0]:
        out["label"], out["hint"] = "faster", f"Bạn nói nhanh hơn mẫu ({times}). Thử chậm lại cho rõ từng từ."
    else:
        out["label"], out["hint"] = "similar", f"Tốc độ gần với mẫu ({times})."
    return out


class LearnAdapter:
    def __init__(
        self,
        controller: Any,
        guard: "ActivityGuard",
        *,
        fake: bool = False,
        progress_path: Path | None = None,
        project_root: Path | None = None,
        phrasebook_path: Path = PHRASEBOOK_PATH,
        turn_source: Callable[[int], list[dict[str, Any]]] | None = None,
        today: Callable[[], _dt.date] | None = None,
    ) -> None:
        self.controller = controller
        self.guard = guard
        self.fake = fake
        self._recorder: Any = None
        self.practice_state: dict[str, Any] = {"active": False}
        self.phrasebook_path = Path(phrasebook_path)
        self.content = Content(self.phrasebook_path)
        root = Path(project_root or getattr(controller, "project_root", None) or ROOT)
        name = "fake_progress.json" if fake else "progress.json"
        env_path = os.environ.get("MEDIVOICE_LEARN_PROGRESS")  # screenshots / demos: a throw-away file
        self.progress = ProgressStore(
            progress_path or (Path(env_path) if env_path else root / "data" / "learn_progress" / name), today=today
        )
        # Finished interpreter turns for "Câu của tôi": WebBackend.history (read-only).
        self.turn_source = turn_source
        # zh/ko recognisers this session has already loaded through practice.
        self._asr_warm: set[str] = set()
        self._fake_round = 0
        # Fake mode: 1.0 = the scripted delays (UI work), 0 = none (tests).
        try:
            self.fake_speed = max(0.0, float(os.environ.get("MEDIVOICE_FAKE_LEARN_SPEED", "1")))
        except ValueError:
            self.fake_speed = 1.0
        # Fake mode: replace the scripted "heard" text (tests): f(expected, lang) -> heard.
        self.fake_heard: Callable[[str, str], str] | None = None
        # The last attempt's audio: memory only, never written anywhere.
        self._attempt_audio: dict[str, Any] | None = None
        self._attempt_lock = threading.Lock()
        # Seconds of the normal-speed sample, by (lang, text): reference for the pace feedback.
        self._ref_seconds: dict[tuple[str, str], float] = {}
        self.sessions = Sessions(self)

    # -- content ----------------------------------------------------------------
    def data(self) -> ContentData:
        return self.content.get()

    def book(self) -> dict[str, Any]:
        return self.data().book

    def phrase(self, phrase_id: str) -> dict[str, Any]:
        p = self.data().phrases.get(str(phrase_id))
        if p is None:
            raise ValueError(f"Không có câu {phrase_id!r} trong sổ tay.")
        return p

    def phrase_ids(self) -> set[str]:
        return set(self.data().phrases)

    def lesson(self, lesson_id: str) -> dict[str, Any]:
        lesson = self.data().lesson(str(lesson_id))
        if lesson is None:
            raise ValueError(f"Không có bài {lesson_id!r}.")
        return lesson

    @staticmethod
    def check_lang(lang: str) -> str:
        if lang not in LANGS:
            raise ValueError(f"Ngôn ngữ {lang!r} không có trong phần học.")
        return lang

    def my_items(self) -> dict[str, Item]:
        """The active learner's own phrases as items (``my:<id>``)."""
        return {
            MY_PREFIX + c["id"]: Item(ref=MY_PREFIX + c["id"], type="my", texts=dict(c["texts"]), category="my")
            for c in self.progress.my_cards()
        }

    def item(self, ref: str) -> Item:
        ref = str(ref or "")
        if ref.startswith(MY_PREFIX):
            got = self.my_items().get(ref)
            if got is None:
                raise ValueError("Không có câu này trong sổ «Câu của tôi».")
            return got
        got = self.data().item(ref)
        if got is None:
            raise ValueError(f"Không có mục {ref!r} trong nội dung học.")
        return got

    def resolve(self, body: dict[str, Any], lang: str) -> tuple[str, str, str | None]:
        """(text, romanisation, ref) of what a speak / practice request names: ``ref``,
        ``phrase_id``, ``word_id``, ``card_id`` or a literal ``text`` (a single word works)."""
        ref: str | None = None
        if body.get("ref"):
            ref = str(body["ref"])
        elif body.get("phrase_id"):
            ref = str(body["phrase_id"])
            self.phrase(ref)
        elif body.get("word_id"):
            ref = WORD_PREFIX + str(body["word_id"])
        elif body.get("card_id"):
            ref = MY_PREFIX + str(body["card_id"])
        if ref is not None:
            it = self.item(ref)
            if lang in CONTENT_LANGS and not it.has(lang):
                raise ValueError(f"Mục này chưa có bản {lang.upper()}.")
            return it.text(lang), it.roman.get(lang, ""), ref
        text = body.get("text", "")
        if not isinstance(text, str):
            raise ValueError("text phải là chuỗi ký tự.")
        return " ".join(text.split()), "", None

    # -- readiness ------------------------------------------------------------
    def lang_status(self) -> dict[str, dict[str, Any]]:
        client = self.controller.client
        states = getattr(client, "model_states", {}) or {}
        asr = states.get("asr", "NOT_LOADED")
        tts = states.get("tts", "NOT_LOADED")
        extra: set[str] = set()
        fn = getattr(client, "supported_pairs", None)
        if callable(fn):
            try:
                for pair in fn() or ():
                    extra.update(str(pair).replace("_", "-").split("-"))
            except Exception:
                pass
        active = tuple(getattr(client, "language_pair", ("vi", "en")) or ("vi", "en"))
        out: dict[str, dict[str, Any]] = {}
        for lang in ("vi", "en"):
            out[lang] = {
                # TTS loads lazily on first use; NOT_LOADED is still "can speak".
                "speak": tts != "ERROR",
                "listen": asr != "ERROR",
                "loaded": True,
                "note": "" if tts != "ERROR" else self.controller.state.tts_degraded_reason,
            }
        for lang in ("zh", "ko"):
            ready = lang in extra
            out[lang] = {
                "speak": ready and tts != "ERROR",
                "listen": ready and asr != "ERROR",
                "loaded": self.fake or lang in active or lang in self._asr_warm,
                "note": "" if ready else NOT_READY_VI,
            }
        return out

    def _sleep(self, seconds: float) -> None:
        if seconds > 0 and self.fake_speed > 0:
            time.sleep(seconds * self.fake_speed)

    # -- speak ----------------------------------------------------------------
    def speak(self, text: str, lang: str, *, slow: bool = False) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            return {"ok": False, "message": "Không có câu để đọc."}
        if len(text) > SPEAK_MAX_CHARS:
            return {"ok": False, "message": f"Câu quá dài để đọc (tối đa {SPEAK_MAX_CHARS} ký tự)."}
        if not self.lang_status().get(lang, {}).get("speak"):
            return {"ok": False, "message": f"Giọng đọc {lang.upper()} {NOT_READY_VI}."}
        with self.guard.hold("learn-speak"):
            t0 = time.perf_counter()
            if self.fake:
                seconds = round(min(2.5, 0.06 * len(text)) + 0.3, 2)
                if self.fake_speed > 0:
                    first = self.controller.client.speak_text(text, lang)
                    self._sleep(0.4 if slow else 0.0)
                else:
                    first = 300.0
                self._remember_reference(lang, text, seconds)
                return {"ok": True, "first_audio_ms": round(first, 1), "slow": slow, "simulated": True, "seconds": seconds}
            try:
                client = self.controller.client
                speak_phrase = getattr(client, "speak_phrase", None)
                if callable(speak_phrase):
                    # The client's public API: speaks at the given rate, replays a phrase it
                    # has spoken before from memory and reports the normal-speed length.
                    spoken = speak_phrase(text, lang, rate=SLOW_RATE if slow else 1.0)
                    first = spoken.first_audio_ms
                    self._remember_reference(lang, text, float(spoken.audio_seconds or 0.0))
                elif slow:
                    first = self._speak_slow(text, lang)
                else:
                    before = getattr(client, "last_tts_stats", None)
                    first = client.speak_text(text, lang)
                    stats = getattr(client, "last_tts_stats", None)
                    if stats is not None and stats is not before:
                        self._remember_reference(lang, text, float(getattr(stats, "audio_seconds", 0.0) or 0.0))
            except (RuntimeError, ValueError, OSError) as exc:
                return {"ok": False, "message": str(exc)}
            ms = first if first is not None else (time.perf_counter() - t0) * 1000
            out: dict[str, Any] = {"ok": True, "first_audio_ms": round(ms, 1), "slow": slow}
            ref = self._ref_seconds.get((lang, text))
            if ref:
                out["seconds"] = round(ref, 2)
            return out

    def _remember_reference(self, lang: str, text: str, seconds: float) -> None:
        if seconds and seconds > 0.1:
            if len(self._ref_seconds) > 600:
                self._ref_seconds.clear()
            self._ref_seconds[(lang, text)] = float(seconds)

    def _speak_slow(self, text: str, lang: str) -> float:
        """Synthesise the whole phrase, stretch to SLOW_RATE, play. Returns ms to first audio.

        Only for a client without ``speak_phrase(text, lang, rate=...)`` (the pipeline client
        has it; ``speak()`` uses it): reaches into the client's TTS engine directly."""
        client = self.controller.client
        ensure = getattr(client, "_ensure_tts_engine", None)
        eng = ensure() if callable(ensure) else None
        if eng is None or getattr(eng, "is_ready", False) is not True or not hasattr(eng, "synthesize"):
            raise RuntimeError("Giọng đọc chưa nạp được trên máy này.")
        t0 = time.perf_counter()
        res = eng.synthesize(text, language=lang)
        self._remember_reference(lang, text, float(np.asarray(res.audio).size) / float(res.sample_rate))
        audio = time_stretch(res.audio, SLOW_RATE, int(res.sample_rate))
        first = (time.perf_counter() - t0) * 1000.0
        import sounddevice as sd  # noqa: PLC0415

        sd.play(audio, int(res.sample_rate))
        sd.wait()
        return first

    # -- practice ---------------------------------------------------------------
    def attempt(
        self,
        lang: str,
        expected: str,
        *,
        roman: str = "",
        ref: str | None = None,
        alternatives: Any = (),
    ) -> dict[str, Any]:
        """Record one attempt (auto-stops when the speaker stops), transcribe and score it.
        Nothing is saved: the caller decides what the result means for progress.
        ``alternatives`` ([{"text", "roman"}]) are other right answers (homonyms): the attempt
        is scored against each and the best match is reported (``accepted_as`` when it is one)."""
        self.check_lang(lang)
        expected = (expected or "").strip()
        if not expected:
            return {"ok": False, "reason": "no_phrase", "message": "Không có câu để luyện."}
        if not self.lang_status().get(lang, {}).get("listen"):
            return {"ok": False, "reason": "not_ready", "message": f"Nhận dạng giọng {lang.upper()} {NOT_READY_VI}."}
        with self.guard.hold("learn-practice"):
            self.practice_state = {"active": True, "phase": "listening", "lang": lang}
            try:
                if self.fake:
                    self._sleep(1.8)
                    self.practice_state["phase"] = "transcribing"
                    self._sleep(0.4)
                    heard = self.fake_heard(expected, lang) if self.fake_heard else self._fake_attempt(expected, lang)
                    audio: np.ndarray | None = _fake_audio(expected)
                    resp = {"ok": True, "text": heard, "asr_ms": 412.0}
                else:
                    audio = self._record_once()
                    if audio is None:
                        return _no_speech()
                    self.practice_state["phase"] = "transcribing"
                    resp = self._transcribe(audio, lang)
            finally:
                self.practice_state = {"active": False}
        return self._score(resp, expected, lang, roman=roman, audio=audio, ref=ref, alternatives=alternatives)

    def practice(
        self,
        lang: str,
        *,
        phrase_id: str | None = None,
        text: str | None = None,
        record: bool = True,
        ref: str | None = None,
    ) -> dict[str, Any]:
        """Record one attempt, transcribe, score and, when an item is named (``phrase_id`` or any
        ``ref``), save progress. A free ``text`` (a single word, a token) is scored only."""
        self.check_lang(lang)
        ref = ref or phrase_id
        roman = ""
        if ref:
            it = self.item(ref)
            expected, roman = it.text(lang), it.roman.get(lang, "")
        else:
            expected = (text or "").strip()
        out = self.attempt(lang, expected, roman=roman, ref=ref)
        return self._save_attempt(out, lang, ref) if record else out

    def practice_audio(self, audio: np.ndarray, lang: str, *, phrase_id: str | None = None, text: str | None = None) -> dict[str, Any]:
        """Score a given recording (16 kHz mono float) instead of the microphone: tests, WAV checks."""
        self.check_lang(lang)
        roman = ""
        if phrase_id:
            it = self.item(phrase_id)
            expected, roman = it.text(lang), it.roman.get(lang, "")
        else:
            expected = (text or "").strip()
        with self.guard.hold("learn-practice"):
            resp = self._transcribe(audio, lang)
        return self._save_attempt(self._score(resp, expected, lang, roman=roman, audio=audio, ref=phrase_id), lang, phrase_id)

    def _transcribe(self, audio: np.ndarray, lang: str) -> dict[str, Any]:
        client = self.controller.client
        lock = getattr(self.controller, "worker_lock", None) or threading.RLock()
        kwargs: dict[str, Any] = {}
        if lang in ("zh", "ko"):
            # Fixed-language request inside that pair: no language ID, SenseVoice for lang.
            kwargs["pair"] = ("vi", lang)
            if lang not in self._asr_warm:
                kwargs["timeout"] = FIRST_LOAD_TIMEOUT_S
        with lock:
            resp = client.transcribe_audio(audio, lang=lang, **kwargs)
        if resp.get("ok") and lang in ("zh", "ko"):
            self._asr_warm.add(lang)
        return resp

    def _score(
        self,
        resp: dict[str, Any],
        expected: str,
        lang: str,
        *,
        roman: str = "",
        audio: np.ndarray | None = None,
        ref: str | None = None,
        alternatives: Any = (),
    ) -> dict[str, Any]:
        heard = str(resp.get("text", "") or "").strip()
        if not resp.get("ok") or not heard:
            code = str(resp.get("error_code") or "")
            if code in ("empty_asr_transcript", "audio_too_quiet", "audio_too_short", ""):
                return _no_speech()
            return {"ok": False, "reason": "asr_error", "message": resp.get("error_message") or "Không nhận dạng được câu vừa nói."}
        zh = self.data().zh if lang == "zh" else None
        result = score_attempt(expected, heard, lang, zh=zh, pinyin=roman if lang == "zh" else None)
        accepted_as = None
        for alt in alternatives or ():
            other = score_attempt(alt["text"], heard, lang, zh=zh, pinyin=(alt.get("roman") or None) if lang == "zh" else None)
            if other["score"] > result["score"]:
                result, accepted_as = other, alt["text"]
        seconds = self._keep_attempt(audio, lang, ref)
        out = {
            "ok": True,
            "heard": heard,
            "expected": expected,
            "asr_ms": round(float(resp.get("asr_ms", 0.0) or 0.0), 1),
            "simulated": self.fake,
            **result,
            "pace": pace_feedback(seconds, self._ref_seconds.get((lang, accepted_as or expected)), simulated=self.fake),
            "attempt": self.attempt_info(),
        }
        if accepted_as:
            out["accepted_as"] = accepted_as
        return out

    def _save_attempt(self, out: dict[str, Any], lang: str, ref: str | None) -> dict[str, Any]:
        if out.get("ok") and ref:
            missed = [t["t"] for t in out.get("tokens", []) if t.get("s") != "ok"]
            rec = self.progress.record_attempt(lang, ref, int(out["score"]), missed=missed)
            out["xp_gained"] = rec["xp_gained"]
            out["new_best"] = rec["new_best"]
            for key in ("new_achievements", "level_up", "goal_reached", "today"):
                out[key] = rec[key]
            out["progress"] = self.progress.summary(lang, self.phrase_ids())
        return out

    # Kept under its v1 name for callers of the first version.
    def _finish(self, resp: dict[str, Any], expected: str, lang: str, phrase_id: str | None) -> dict[str, Any]:
        return self._save_attempt(self._score(resp, expected, lang, ref=phrase_id), lang, phrase_id)

    def _record_once(self) -> np.ndarray | None:
        from src.desktop.audio_capture import (  # noqa: PLC0415
            AudioValidationError,
            MicrophoneRecorder,
            prepare_recorded_audio,
        )

        done = threading.Event()
        rec: Any = getattr(self.controller, "recorder", None)
        replay = type(rec).__name__ == "WavReplayRecorder"
        prev_cb = None
        if replay:
            # "MICRO GIẢ LẬP": the controller's recorder replays WAV files; practice uses it too.
            prev_cb, rec.on_auto_stop = rec.on_auto_stop, done.set
        else:
            rec = MicrophoneRecorder(max_duration_seconds=8.0, on_auto_stop=done.set)
        self._recorder = rec
        try:
            ok, err = rec.start()
            if not ok:
                raise RuntimeError(f"Không mở được micro: {err}")
            done.wait(12.0)
            chunks, _ = rec.stop()
        finally:
            self._recorder = None
            if replay:
                rec.on_auto_stop = prev_cb
        if not chunks:
            return None
        try:
            return prepare_recorded_audio(np.concatenate(chunks))
        except AudioValidationError:
            return None

    def level(self) -> float:
        rec = self._recorder
        return float(getattr(rec, "live_level", 0.0)) if rec is not None else 0.0

    def _fake_attempt(self, expected: str, lang: str) -> str:
        """Scripted "heard" text for fake mode: perfect, a tone slip, or a missing word, in turn."""
        self._fake_round += 1
        variant = self._fake_round % 3
        if variant == 1:
            return expected
        if lang in ("zh", "ko"):
            chars = [c for c in expected if c.strip()]
            if len(chars) > 3 and variant == 2:
                del chars[len(chars) // 2]
            return "".join(chars)
        words = expected.split()
        if variant == 2 and lang == "vi":
            from src.web.learn_scoring import strip_vi_tones  # noqa: PLC0415

            i = max(0, len(words) - 1)
            words[i] = strip_vi_tones(words[i])
            return " ".join(words)
        if len(words) > 2:
            del words[len(words) // 2]
        elif variant == 0:
            words = words + [random.choice(["uh", "please"])]
        return " ".join(words)

    # -- the last attempt (memory only) ------------------------------------------
    def _keep_attempt(self, audio: np.ndarray | None, lang: str, ref: str | None) -> float | None:
        if audio is None:
            return None
        arr = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
        if arr.size == 0:
            return None
        seconds = float(arr.size) / ATTEMPT_RATE
        with self._attempt_lock:
            self._attempt_audio = {"audio": arr, "lang": lang, "ref": ref, "seconds": seconds, "at": time.monotonic()}
        return seconds

    def _current_attempt(self) -> dict[str, Any] | None:
        with self._attempt_lock:
            kept = self._attempt_audio
            if kept is not None and time.monotonic() - kept["at"] > ATTEMPT_TTL_S:
                self._attempt_audio = kept = None
            return kept

    def attempt_info(self) -> dict[str, Any]:
        """Whether an attempt can be played back; an outline for drawing it. No audio leaves here."""
        kept = self._current_attempt()
        if kept is None:
            return {"available": False}
        return {
            "available": True,
            "seconds": round(kept["seconds"], 2),
            "lang": kept["lang"],
            "ref": kept["ref"],
            "age_s": round(time.monotonic() - kept["at"], 1),
            "envelope": envelope(kept["audio"]),
            "simulated": self.fake,
        }

    def play_attempt(self) -> dict[str, Any]:
        """Play the learner's last attempt through the speakers (the pipeline is held meanwhile)."""
        kept = self._current_attempt()
        if kept is None:
            return {"ok": False, "reason": "no_attempt", "message": "Chưa có lần nói nào để nghe lại. Bấm Nói theo trước."}
        with self.guard.hold("learn-playback"):
            if self.fake:
                self._sleep(min(kept["seconds"], 3.0))
                return {"ok": True, "seconds": round(kept["seconds"], 2), "simulated": True}
            try:
                import sounddevice as sd  # noqa: PLC0415

                sd.play(kept["audio"], ATTEMPT_RATE)
                sd.wait()
            except Exception as exc:  # no output device, driver error
                return {"ok": False, "reason": "audio_error", "message": f"Không phát lại được: {type(exc).__name__}."}
            return {"ok": True, "seconds": round(kept["seconds"], 2)}

    def forget_attempt(self) -> dict[str, Any]:
        with self._attempt_lock:
            self._attempt_audio = None
        return {"ok": True}

    # -- quiz / lessons (first Learn screen) ------------------------------------
    def quiz(self, lang: str, seed: int | None = None) -> list[dict[str, Any]]:
        self.check_lang(lang)
        data = self.data()
        return self.progress.quiz(lang, list(data.phrases.values()), data.path_lessons(), seed=seed)

    def quiz_answer(self, lang: str, phrase_id: str, correct: bool) -> dict[str, Any]:
        self.check_lang(lang)
        self.phrase(phrase_id)
        res = self.progress.record_quiz_answer(lang, phrase_id, correct)
        return {"ok": True, **res, "progress": self.progress.summary(lang, self.phrase_ids())}

    def lesson_done(self, lang: str, lesson_id: str) -> dict[str, Any]:
        self.check_lang(lang)
        lesson = self.lesson(lesson_id)
        res = self.progress.complete_lesson(lang, lesson_id, list(lesson["phrases"]))
        return {**res, "progress": self.progress.summary(lang, self.phrase_ids())}

    def summary(self, lang: str) -> dict[str, Any]:
        self.check_lang(lang)
        return self.progress.summary(lang, self.phrase_ids())

    # -- profiles -----------------------------------------------------------------
    def activate_profile(self, profile_id: str) -> dict[str, Any]:
        """Switch learner: the previous learner's attempt audio and open sessions go."""
        out = self.progress.activate(profile_id)
        self.forget_attempt()
        self.sessions.clear()
        return out

    def delete_profile(self, profile_id: str, confirm: bool) -> dict[str, Any]:
        was_active = self.progress.active_id == profile_id
        out = self.progress.delete_profile(profile_id, confirm=confirm)
        if was_active:
            self.forget_attempt()
            self.sessions.clear()
        return out

    # -- "Câu của tôi": phrases saved from the interpreter --------------------------
    def _turns(self) -> list[dict[str, Any]]:
        if self.turn_source is None:
            return []
        try:
            return list(self.turn_source(0))
        except Exception:
            return []

    @staticmethod
    def _turn_texts(turn: dict[str, Any]) -> dict[str, str] | None:
        src, tgt = str(turn.get("source_lang", "")), str(turn.get("target_lang", ""))
        a, b = " ".join(str(turn.get("source_text", "")).split()), " ".join(str(turn.get("translated_text", "")).split())
        if src not in LANGS or tgt not in LANGS or src == tgt or not a or not b:
            return None
        return {src: a, tgt: b}

    def my_candidates(self, limit: int = 40) -> list[dict[str, Any]]:
        """Finished interpreter turns that passed the safety check, newest first. A blocked or
        failed turn is never offered."""
        saved = [c["texts"] for c in self.progress.my_cards()]
        out = []
        for turn in reversed(self._turns()):
            texts = self._turn_texts(turn)
            if turn.get("kind") not in ("ok", "advisory") or texts is None:
                continue
            out.append({
                "request_id": int(turn["request_id"]),
                "time": turn.get("time", ""),
                "source_lang": turn["source_lang"],
                "target_lang": turn["target_lang"],
                "source_text": texts[turn["source_lang"]],
                "translated_text": texts[turn["target_lang"]],
                "advisory": turn.get("kind") == "advisory",
                "reasons": list(turn.get("reasons") or []),
                "saved": texts in saved,
                "too_long": max(len(t) for t in texts.values()) > MY_MAX_CHARS,
            })
            if len(out) >= limit:
                break
        return out

    def my_save(self, request_id: Any) -> dict[str, Any]:
        try:
            if isinstance(request_id, bool):
                raise ValueError
            rid = int(request_id)
        except (TypeError, ValueError):
            raise ValueError("Cần số thứ tự lượt dịch (request_id).") from None
        if self.turn_source is None:
            raise ValueError("Chưa nối được với màn hình Phiên dịch nên chưa lưu được câu.")
        turn = next((t for t in self._turns() if int(t.get("request_id", -1)) == rid), None)
        if turn is None:
            raise ValueError("Không tìm thấy lượt dịch này trong phiên hiện tại (phiên đã được xoá?).")
        if turn.get("kind") == "blocked":
            raise ValueError("Lượt dịch này bị kiểm tra an toàn chặn nên không lưu vào «Câu của tôi».")
        texts = self._turn_texts(turn)
        if turn.get("kind") not in ("ok", "advisory") or texts is None:
            raise ValueError("Lượt dịch này chưa có bản dịch hoàn chỉnh nên không lưu được.")
        if max(len(t) for t in texts.values()) > MY_MAX_CHARS:
            raise ValueError(f"Câu quá dài để luyện (tối đa {MY_MAX_CHARS} ký tự mỗi ngôn ngữ).")
        card = self.progress.my_add(
            texts,
            source_lang=turn["source_lang"],
            target_lang=turn["target_lang"],
            advisory=turn.get("kind") == "advisory",
            reasons=turn.get("reasons") or (),
        )
        return {"ok": True, "card": self._card_view(card), **{k: card[k] for k in ("duplicate", "new_achievements", "level_up", "goal_reached", "today") if k in card}}

    def _card_view(self, card: dict[str, Any]) -> dict[str, Any]:
        ref = MY_PREFIX + card["id"]
        state = {}
        for lang in card["texts"]:
            it = self.progress.items(lang).get(ref)
            if it:
                state[lang] = {k: it.get(k) for k in ("box", "due", "best", "last", "attempts", "stars")}
        return {
            "id": card["id"],
            "ref": ref,
            "created": card["created"],
            "texts": dict(card["texts"]),
            "langs": [x for x in LANGS if x in card["texts"]],
            "source_lang": card["source_lang"],
            "target_lang": card["target_lang"],
            "advisory": bool(card.get("advisory")),
            "reasons": list(card.get("reasons") or []),
            "state": state,
        }

    def my_list(self) -> dict[str, Any]:
        cards = [self._card_view(c) for c in self.progress.my_cards()]
        cards.reverse()  # newest first
        return {"cards": cards, "count": len(cards), "by_lang": {lang: sum(1 for c in cards if lang in c["texts"]) for lang in LANGS}}

    def my_delete(self, card_id: str) -> dict[str, Any]:
        if not self.progress.my_delete(str(card_id)):
            raise ValueError("Không có câu này trong sổ «Câu của tôi».")
        return {"ok": True, **self.my_list()}


def _fake_audio(expected: str) -> np.ndarray:
    """Fake mode: a quiet tone as long as the phrase would take to say (so play-back works)."""
    seconds = min(4.0, max(0.8, 0.075 * len(expected)))
    t = np.arange(int(seconds * ATTEMPT_RATE)) / ATTEMPT_RATE
    return (0.12 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def _no_speech() -> dict[str, Any]:
    return {
        "ok": False,
        "reason": "no_speech",
        "message": "Không nghe thấy tiếng nói. Bấm Nói theo rồi đọc to, rõ, gần micro.",
    }


__all__ = [
    "ActivityGuard", "Busy", "LearnAdapter", "SessionGone", "load_phrasebook", "similarity", "stars_for", "time_stretch",
]


class ActivityGuard:
    """One pipeline user at a time across translation, batch and practice."""

    def __init__(self, controller: Any) -> None:
        self.controller = controller
        self._lock = threading.Lock()
        self.owner: str | None = None

    def controller_busy(self) -> bool:
        st = self.controller.state
        return bool(
            getattr(st, "continuous_active", False)
            or st.stage in ("RECORDING_MIC", "TRANSCRIBING_ASR", "TRANSLATING_MT")
            or getattr(self.controller.client, "is_busy", False)
        )

    def hold(self, owner: str) -> "_Hold":
        return _Hold(self, owner)


class _Hold:
    def __init__(self, guard: ActivityGuard, owner: str) -> None:
        self.guard = guard
        self.owner = owner

    def __enter__(self) -> "_Hold":
        if self.guard.controller_busy() or not self.guard._lock.acquire(blocking=False):  # noqa: SLF001
            who = self.guard.owner or "phiên dịch"
            raise Busy(f"Hệ thống đang bận ({_OWNER_VI.get(who, who)}). Thử lại sau giây lát.")
        self.guard.owner = self.owner
        return self

    def __exit__(self, *exc: Any) -> None:
        self.guard.owner = None
        self.guard._lock.release()  # noqa: SLF001


_OWNER_VI = {
    "batch": "đang chạy loạt file",
    "learn-speak": "đang đọc câu mẫu",
    "learn-practice": "đang nghe bạn nói theo",
    "learn-playback": "đang phát lại lần nói của bạn",
    "phiên dịch": "đang phiên dịch",
}
