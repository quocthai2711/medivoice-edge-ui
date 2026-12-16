"""One "Đoạn dài" session: audio in (microphone, a WAV file played at speaking pace, the
mic-replay folder, or the simulated passage), the streaming segmenter on its own thread,
translation of each finished sentence through the app's client (safety gate included) on
another, optional reading aloud, and a JSON snapshot for the UI.

The session never touches the controller's own state: it uses the controller's public
handles only (``client``, ``worker_lock``, ``state.model_tier``, ``language_pair``).
"""

from __future__ import annotations

import dataclasses
import queue
import statistics
import threading
import time
from uuid import uuid4
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.desktop.translation_audio import begin_turn, bind_outcome, current_session, play_logged, update_turn
from src.pipeline.longform.decoders import (
    ScriptedDecoder,
    ScriptedVAD,
    WorkerDecoder,
    build_transducer_decoder,
    join_units,
)
from src.pipeline.longform.segmenter import LongFormSegmenter, SegmenterConfig, Sentence

SAMPLE_RATE = 16000
BLOCK = 1600  # 0.1 s
MAX_SESSION_S = 60 * 60  # one hour of audio at most
FEED_MAX_S = 1.0  # audio handed to the segmenter per feed (see _segment_loop)
PARAGRAPH_GAP_S = 1.4
PARAGRAPH_MAX = 6
LOW_CONF = 0.55

_DECODERS: dict[str, Any] = {}
_DECODER_LOCK = threading.Lock()


def _now() -> float:
    return time.time()


class _Capture:
    """Microphone (sounddevice, default input, 16 kHz mono float32), same device handling as
    the app's recorder; chunks go to ``out``."""

    def __init__(self, out: "queue.Queue[np.ndarray | None]") -> None:
        self.out = out
        self.level = 0.0
        self._stream: Any = None

    def start(self) -> None:
        import sounddevice as sd  # noqa: PLC0415

        def _cb(indata: Any, _frames: int, _t: Any, _status: Any) -> None:
            x = np.array(indata[:, 0], dtype=np.float32, copy=True)
            self.level = float(min(1.0, np.sqrt(np.mean(x * x)) * 12.0)) if x.size else 0.0
            self.out.put(x)

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1024, callback=_cb)
        self._stream.start()

    def stop(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self.level = 0.0
        self.out.put(None)


class _Player:
    """Feeds a recording to ``out`` at ``speed`` x real time (0 = as fast as possible)."""

    def __init__(self, audio: np.ndarray, out: "queue.Queue[np.ndarray | None]", speed: float = 1.0) -> None:
        self.audio = audio
        self.out = out
        self.speed = float(speed)
        self.level = 0.0
        self._stop = threading.Event()
        self.pos = 0

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="longform-player").start()

    def _run(self) -> None:
        t0 = time.perf_counter()
        n = self.audio.size
        while self.pos < n and not self._stop.is_set():
            x = self.audio[self.pos : self.pos + BLOCK]
            self.pos += x.size
            self.level = float(min(1.0, np.sqrt(np.mean(x * x)) * 12.0)) if x.size else 0.0
            self.out.put(x)
            if self.speed > 0:
                due = t0 + self.pos / SAMPLE_RATE / self.speed
                wait = due - time.perf_counter()
                if wait > 0:
                    self._stop.wait(wait)
        self.level = 0.0
        self.out.put(None)

    def stop(self) -> None:
        self._stop.set()


class LongFormSession:
    """Owned by the web routes (one at a time). ``controller`` is the app's DesktopController."""

    def __init__(self, controller: Any, *, fake: bool = False, root: Path | None = None,
                 on_change: Callable[[], None] | None = None, mic_replay: str | None = None) -> None:
        from src.desktop.model_manifest import ROOT  # noqa: PLC0415

        self.controller = controller
        self.fake = fake
        self.root = root or ROOT
        self.on_change = on_change or (lambda: None)
        self.mic_replay = mic_replay
        self.version = 0
        self._cv = threading.Condition()
        self._lock = threading.RLock()
        self._reset_fields()
        self.live_read = False

    # ------------------------------------------------------------------ state
    def _reset_fields(self) -> None:
        self.phase = "idle"  # idle | loading | listening | finishing | done | error
        self.source = ""  # mic | file | replay | simulated
        self.file_name = ""
        self.lang = ""
        self.target = ""
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.error = ""
        self.warning = ""
        self.engine = ""
        self.sentences: dict[int, dict[str, Any]] = {}
        self.order: list[int] = []
        self.tail = ""
        self.reading: dict[str, Any] = {"active": False, "sentence_id": None}
        self._seg: LongFormSegmenter | None = None
        self._audio_q: "queue.Queue[np.ndarray | None]" = queue.Queue()
        self._mt_q: "queue.Queue[tuple[int, int] | None]" = queue.Queue()
        self._read_q: "queue.Queue[int | None]" = queue.Queue()
        self._src: Any = None
        self._threads: list[threading.Thread] = []
        self._stop_read = threading.Event()
        self._hold: Any = None
        self._audio_s = 0.0
        self._audio_session: str | None = None
        self._audio_run: str | None = None
        self._wall0 = 0.0
        self._speed = 1.0
        self._confs: list[float] = []
        self._fake_script: Any = None

    def _changed(self) -> None:
        with self._cv:
            self.version += 1
            self._cv.notify_all()
        try:
            self.on_change()
        except Exception:
            pass

    def wait_change(self, version: int, timeout: float) -> int:
        with self._cv:
            if self.version == version:
                self._cv.wait(timeout)
            return self.version

    @property
    def active(self) -> bool:
        return self.phase in ("loading", "listening", "finishing")

    # ------------------------------------------------------------------ control
    def start(self, lang: str, *, source: str = "mic", audio: np.ndarray | None = None, file_name: str = "",
              speed: float = 1.0, hold: Any = None) -> None:
        """Begin a session. ``source``: mic | file (``audio``) | simulated. ``hold``: an
        entered ActivityGuard hold, released when the session ends."""
        pair = tuple(self.controller.language_pair)
        if lang not in pair:
            raise ValueError(f"Ngôn ngữ nguồn phải thuộc cặp đang dùng ({pair[0]}-{pair[1]}).")
        with self._lock:
            if self.active:
                raise RuntimeError("Đang có một đoạn dài chạy.")
            self._reset_fields()
            self._hold = hold
            self.lang = lang
            self.target = pair[1] if lang == pair[0] else pair[0]
            self.source = source
            self.file_name = file_name
            self._audio_session = current_session(self.controller)
            self._audio_run = uuid4().hex
            self.phase = "loading"
            self.started_at = _now()
            self._speed = speed if source == "file" else 1.0
        self._changed()
        t = threading.Thread(target=self._run, args=(audio,), daemon=True, name="longform-session")
        t.start()
        self._threads = [t]

    def stop(self) -> None:
        """Stop listening; what was said is finished (decoded, segmented, translated)."""
        src = self._src
        if src is not None:
            src.stop()
        elif self.phase == "loading":
            self._audio_q.put(None)

    def reset(self) -> None:
        if self.active:
            raise RuntimeError("Dừng đoạn dài trước khi xóa.")
        self.stop_audio()
        with self._lock:
            live = self.live_read
            self._reset_fields()
            self.live_read = live
        self._changed()

    def set_live_read(self, on: bool) -> None:
        self.live_read = bool(on)
        self._changed()

    # ------------------------------------------------------------------ main loop
    def _decoder(self) -> Any:
        if self.fake:
            from src.pipeline.longform.fake import passage_script  # noqa: PLC0415

            words, intervals, total_s = passage_script(self.lang)
            self._fake_script = (words, intervals, total_s)
            return ScriptedDecoder(words, self.lang, punctuated=self.lang != "vi", ms=120.0, sleep=True)
        c = self.controller
        if self.lang in ("vi", "en"):
            with _DECODER_LOCK:
                dec = _DECODERS.get(self.lang)
                if dec is None:
                    dec = build_transducer_decoder(self.lang, self.root, threads=2)
                    if dec is not None:
                        _DECODERS[self.lang] = dec
            if dec is not None:
                return dec
        return WorkerDecoder(c.client, self.lang, tuple(c.language_pair), lock=c.worker_lock)

    def _run(self, audio: np.ndarray | None) -> None:
        try:
            decoder = self._decoder()
            self.engine = getattr(decoder, "name", "")
            vad = None
            if self.fake:
                vad = ScriptedVAD(self._fake_script[1])
            cfg = SegmenterConfig()
            if self.lang == "zh":
                cfg.max_words = 80
            self._seg = LongFormSegmenter(decoder, vad=vad, config=cfg)
            for target, name in ((self._mt_loop, "longform-mt"), (self._read_loop, "longform-read")):
                th = threading.Thread(target=target, daemon=True, name=name)
                th.start()
                self._threads.append(th)
            if self.source == "file" and audio is not None:
                self._src = _Player(audio, self._audio_q, self._speed)
            elif self.fake:
                total_s = self._fake_script[2]
                self._src = _Player(np.zeros(int(total_s * SAMPLE_RATE), np.float32), self._audio_q, 1.0)
                self.source = "simulated"
            elif self.mic_replay:
                self._src = _Player(_replay_audio(self.mic_replay, self.lang), self._audio_q, 1.0)
                self.source = "replay"
            else:
                self._src = _Capture(self._audio_q)
            self._wall0 = time.perf_counter()
            self._src.start()
            self.phase = "listening"
            self._changed()
            self._segment_loop()
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.phase = "error"
            if self._src is not None:
                try:
                    self._src.stop()
                except Exception:
                    pass
        finally:
            self._mt_q.put(None)
            self._changed()
            if self.phase != "error":
                self._finish_async()

    def _finish_async(self) -> None:
        def _wait() -> None:
            for th in self._threads[1:2]:
                th.join(timeout=600)
            self.phase = "done" if self.phase != "error" else "error"
            self.finished_at = _now()
            self._release()
            self._changed()

        threading.Thread(target=_wait, daemon=True).start()

    def _release(self) -> None:
        hold, self._hold = self._hold, None
        if hold is not None:
            try:
                hold.__exit__(None, None, None)
            except Exception:
                pass

    def _segment_loop(self) -> None:
        seg = self._seg
        assert seg is not None
        ended = False
        while not ended:
            try:
                first = self._audio_q.get(timeout=0.5)
            except queue.Empty:
                continue
            chunks = []
            if first is None:
                ended = True
            else:
                chunks.append(first)
            # Take everything that arrived while the last decode ran.
            while not ended:
                try:
                    nxt = self._audio_q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    ended = True
                else:
                    chunks.append(nxt)
            if chunks:
                x = np.concatenate(chunks)
                # At most FEED_MAX_S per feed: the segmenter decodes all pending audio at once,
                # so a file read faster than real time (speed 0) arriving as one 3-minute chunk
                # was decoded in one 176 s pass (+2.5 GB in 3 s, the tablet app was killed;
                # 14/12/2026). Fed in slices it steps through the passage as if it were live.
                step = int(FEED_MAX_S * SAMPLE_RATE)
                for i in range(0, x.size, step):
                    part = x[i : i + step]
                    self._audio_s += part.size / SAMPLE_RATE
                    self._apply(seg.feed(part))
                    if self._audio_s >= MAX_SESSION_S:
                        self.warning = "Đã đủ 60 phút: phiên tự dừng."
                        self.stop()
                        break
            if ended:
                self.phase = "finishing"
                self._changed()
                self._apply(seg.flush())
        self.tail = ""
        self._changed()

    # ------------------------------------------------------------------ events
    def _apply(self, events: list[tuple[str, Sentence]]) -> None:
        seg = self._seg
        changed = False
        with self._lock:
            for kind, s in events:
                changed = True
                rec = self.sentences.get(s.id)
                if kind == "retract":
                    if rec is not None:
                        self.sentences.pop(s.id, None)
                        self.order = [k for k in self.order if k != s.id]
                    continue
                if kind == "reopen":
                    if rec is not None:
                        rec["status"] = "open"
                    continue
                text, hits = self._final_text(s)
                new = rec is None
                if new:
                    rec = {"id": s.id, "translation": "", "kind": "pending", "reasons": [], "emergency": None,
                           "lag_s": None, "mt_ms": None, "version": 0, "translated_version": -1}
                same_text = rec.get("text") == text
                rec.update(text=text, status=s.status, revision=s.revision, start_s=round(s.start_s, 2),
                           end_s=round(s.end_s, 2), last_word_s=s.last_word_s, reason=s.reason, term_hits=hits)
                if not same_text:
                    rec.pop("_audio_turn", None)
                if (self._audio_session and seg is not None and not rec.get("_audio_turn")
                        and (s.status == "final" or self.live_read)):
                    samples = seg.sentence_audio(s)
                    source = {"mic": "microphone", "file": "upload"}.get(self.source, self.source)
                    token = begin_turn(self.controller, source, self._direction(), samples,
                                       session=self._audio_session, mode="longform", run_id=self._audio_run)
                    rec["_audio_turn"] = token
                    update_turn(self.controller, token, asr_text=text)
                    if same_text and rec.get("_outcome") is not None:
                        rec["_outcome"] = bind_outcome(self.controller, token, rec["_outcome"])
                    elif same_text and rec.get("kind") in ("error", "blocked"):
                        update_turn(self.controller, token, status=rec["kind"],
                                    error="; ".join(rec.get("reasons") or []))
                if new:
                    self.sentences[s.id] = rec
                    self.order.append(s.id)
                    self.order.sort(key=lambda k: self.sentences[k]["start_s"])
                if not same_text or rec["translated_version"] < 0:
                    rec["version"] += 1
                    rec["kind"] = "pending"
                    self._mt_q.put((s.id, rec["version"]))
                elif kind == "finalize" and rec["kind"] != "pending":
                    pass  # unchanged text: the provisional translation stands
            if seg is not None:
                tail = join_units(seg.tail_words, self.lang)
                if self.order and self.sentences[self.order[-1]]["status"] == "open":
                    tail = ""  # the reopened sentence shows the words being heard
                if tail != self.tail:
                    self.tail = tail
                    changed = True
        if changed:
            self._check_language()
            self._changed()
        elif seg is not None:
            self._changed_if_level()

    def _changed_if_level(self) -> None:
        # Level / elapsed tick at most ~5 per second.
        now = time.perf_counter()
        if now - getattr(self, "_last_tick", 0.0) > 0.2:
            self._last_tick = now
            self._changed()

    def _final_text(self, s: Sentence) -> tuple[str, list[str]]:
        """Casing, question mark / full stop for Vietnamese, drug-name correction
        (``finalize_transcript``, the app's single place for it)."""
        from src.pipeline.asr.postprocess import finalize_transcript  # noqa: PLC0415

        raw = join_units(s.words, self.lang)
        punct = bool(getattr(self._seg.decoder, "punctuated", False)) if self._seg else False
        try:
            text, hits = finalize_transcript(raw, self.lang, punctuated=punct)
        except Exception:
            text, hits = raw, []
        return (text or raw), [str(h) for h in hits][:6]

    def _check_language(self) -> None:
        """Warn when the recogniser is unsure for several sentences in a row (speech in the
        other language decoded as this one gives low token confidence)."""
        seg = self._seg
        dec = seg.decoder if seg else None
        conf = getattr(dec, "last_confidence", None)
        if conf is None or seg is None or seg.decodes == getattr(self, "_conf_decodes", -1):
            return
        self._conf_decodes = seg.decodes
        self._confs.append(float(conf))
        recent = self._confs[-4:]
        other = {"vi": "Việt", "en": "Anh", "zh": "Trung", "ko": "Hàn"}.get(self.target, self.target)
        if len(recent) >= 3 and statistics.mean(recent) < LOW_CONF:
            self.warning = (f"Nhận dạng không chắc chắn ở mấy câu gần đây: người nói có thể đang nói tiếng {other}? "
                            "Kiểm tra ngôn ngữ nguồn.")
        elif self.warning.startswith("Nhận dạng không chắc"):
            self.warning = ""

    # ------------------------------------------------------------------ translation
    def _direction(self) -> str:
        return f"{self.lang}_to_{self.target}"

    def _mt_loop(self) -> None:
        c = self.controller
        while True:
            item = self._mt_q.get()
            if item is None:
                return
            sid, version = item
            with self._lock:
                rec = self.sentences.get(sid)
                if rec is None or rec["version"] != version:
                    continue  # retracted or a newer version is queued
                text = rec["text"]
            t0 = time.perf_counter()
            try:
                outcome = self._translate(text)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if rec["version"] == version:
                        rec.update(kind="error", reasons=[f"{type(exc).__name__}: {exc}"], translated_version=version)
                        update_turn(c, rec.get("_audio_turn", ""), status="error", error=str(exc))
                self._changed()
                continue
            mt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                if rec["version"] != version or sid not in self.sentences:
                    continue
                self._store_outcome(rec, outcome, version, mt_ms)
                if self.live_read and rec["kind"] in ("ok", "advisory") and rec["status"] != "open":
                    self._read_q.put(sid)
            self._changed()

    def _translate(self, text: str) -> Any:
        c = self.controller
        tier = c.state.model_tier
        with c.worker_lock:
            outcome = c.client.translate(text, direction=self._direction(), tier=tier,
                                         wait_for_ready_seconds=60.0, timeout=60.0)
        if self.fake:
            from src.pipeline.longform.fake import scripted_translation  # noqa: PLC0415

            scripted = scripted_translation(text, self.lang, self.target)
            if scripted and getattr(outcome, "safety_passed", False):
                try:
                    outcome = dataclasses.replace(outcome, translated_text=scripted, raw_model_text=scripted)
                except Exception:
                    pass
        return outcome

    def _store_outcome(self, rec: dict[str, Any], outcome: Any, version: int, mt_ms: float) -> None:
        from src.web.backend import friendly_codes, outcome_kind  # noqa: PLC0415

        if rec.get("_audio_turn"):
            outcome = bind_outcome(self.controller, rec["_audio_turn"], outcome)
        kind = outcome_kind(outcome)
        translated = outcome.translated_text if kind in ("ok", "advisory") else ""
        rec.update(
            kind=kind,
            translation=translated,
            reasons=friendly_codes(outcome.safety_issue_codes) if kind != "error" else [str(outcome.error_message or outcome.error_code)],
            codes=list(outcome.safety_issue_codes),
            engine=getattr(outcome, "engine_label", ""),
            mt_ms=round(float(getattr(outcome, "mt_ms", mt_ms)) + float(getattr(outcome, "norm_ms", 0.0)), 1),
            translated_version=version,
        )
        rec["_outcome"] = outcome if kind in ("ok", "advisory") else None
        rec["emergency"] = self._emergency(rec["text"], translated)
        # Lag: the end of the sentence in the audio -> its translation on screen.
        # (Measured only when the audio plays in real time: microphone or file at 1x.)
        end_audio = min(float(rec.get("end_s") or 0.0), float(rec.get("last_word_s") or 0.0) + 0.6)
        if self._speed == 1.0:
            rec["lag_s"] = round(max(0.0, time.perf_counter() - (self._wall0 + end_audio)), 2)

    def _emergency(self, source: str, translated: str) -> Any:
        try:
            from src.clinical.emergency import match_turn  # noqa: PLC0415

            return match_turn(source or "", translated or "", self.lang, self.target)
        except Exception:
            return None

    # ------------------------------------------------------------------ reading aloud
    def read_all(self, from_id: int | None = None) -> int:
        """Read the translated passage (ok / advisory sentences) from ``from_id`` on."""
        if self.reading.get("active"):
            return 0
        self._stop_read.clear()
        n = 0
        with self._lock:
            started = from_id is None
            for sid in self.order:
                if not started and sid == from_id:
                    started = True
                rec = self.sentences[sid]
                if started and rec.get("_outcome") is not None and rec["status"] == "final":
                    self._read_q.put(sid)
                    n += 1
        if n and not any(t.is_alive() and t.name == "longform-read" for t in self._threads):
            th = threading.Thread(target=self._read_loop, daemon=True, name="longform-read")
            th.start()
            self._threads.append(th)
        return n

    def stop_audio(self) -> None:
        self._stop_read.set()
        while True:
            try:
                self._read_q.get_nowait()
            except queue.Empty:
                break
        try:
            self.controller.client.stop_audio_playback()
        except Exception:
            pass

    def _read_loop(self) -> None:
        while True:
            try:
                sid = self._read_q.get(timeout=1.0)
            except queue.Empty:
                if not self.active and not self.reading.get("active"):
                    return
                continue
            if sid is None or self._stop_read.is_set():
                self._stop_read.clear() if sid is None else None
                continue
            with self._lock:
                rec = self.sentences.get(sid)
                outcome = rec.get("_outcome") if rec else None
            if outcome is None:
                continue
            self.reading = {"active": True, "sentence_id": sid}
            self._changed()
            try:
                play_logged(self.controller, outcome.with_confirmation(True), user_confirmed=True)
            except Exception as exc:  # noqa: BLE001
                self.warning = f"Không đọc được bản dịch: {type(exc).__name__}: {exc}"
            finally:
                if self._read_q.empty() or self._stop_read.is_set():
                    self.reading = {"active": False, "sentence_id": None}
                self._changed()

    # ------------------------------------------------------------------ output
    def items(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            para = 0
            prev_end = None
            in_para = 0
            for no, sid in enumerate(self.order, start=1):
                r = self.sentences[sid]
                if prev_end is not None and (r["start_s"] - prev_end >= PARAGRAPH_GAP_S or in_para >= PARAGRAPH_MAX):
                    para += 1
                    in_para = 0
                in_para += 1
                prev_end = r["end_s"]
                out.append({k: v for k, v in r.items() if not k.startswith("_")} | {"no": no, "paragraph": para})
            return out

    def stats(self) -> dict[str, Any]:
        seg = self._seg
        items = self.items()
        lags = sorted(i["lag_s"] for i in items if i.get("lag_s") is not None)
        mts = [i["mt_ms"] for i in items if i.get("mt_ms")]
        audio_s = self._audio_s
        out: dict[str, Any] = {
            "audio_s": round(audio_s, 1),
            "sentences": sum(1 for i in items if i["status"] == "final"),
            "revised": sum(1 for i in items if i.get("revision", 0) > 0),
            "engine": self.engine,
            "asr_rtf": None,
            "mt_p50_ms": round(statistics.median(mts)) if mts else None,
            "lag_p50_s": round(statistics.median(lags), 2) if lags else None,
            "lag_p90_s": round(lags[min(len(lags) - 1, int(0.9 * (len(lags) - 1)))], 2) if lags else None,
            "rtf": None,
            "simulated": self.fake,
        }
        if seg is not None and audio_s > 0:
            out["asr_rtf"] = round(seg.decode_ms_total / 1000.0 / audio_s, 3)
            out["rtf"] = round((seg.decode_ms_total + sum(mts)) / 1000.0 / audio_s, 3)
            out["decodes"] = seg.decodes
        return out

    def snapshot(self) -> dict[str, Any]:
        src = self._src
        pair = tuple(self.controller.language_pair)
        elapsed = self._audio_s
        total = None
        if isinstance(src, _Player):
            total = round(src.audio.size / SAMPLE_RATE, 1)
        return {
            "version": self.version,
            "phase": self.phase,
            "active": self.active,
            "source": self.source,
            "file_name": self.file_name,
            "lang": self.lang or pair[0],
            "target": self.target or pair[1],
            "pair": f"{pair[0]}-{pair[1]}",
            "fake": self.fake,
            "mic_replay": bool(self.mic_replay),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round(elapsed, 1),
            "total_s": total,
            "speed": self._speed,
            "level": round(float(getattr(src, "level", 0.0) or 0.0), 3) if self.active else 0.0,
            "sentences": self.items(),
            "tail": self.tail,
            "stats": self.stats(),
            "warning": self.warning,
            "error": self.error,
            "reading": dict(self.reading),
            "live_read": self.live_read,
        }

    def export_txt(self) -> str:
        items = self.items()
        names = {"vi": "Tiếng Việt", "en": "Tiếng Anh", "zh": "Tiếng Trung", "ko": "Tiếng Hàn"}
        when = time.strftime("%d/%m/%Y %H:%M", time.localtime(self.started_at or time.time()))
        src = {"mic": "micro", "file": f"file {self.file_name}", "replay": "micro giả lập (phát lại WAV)",
               "simulated": "GIẢ LẬP (dữ liệu mẫu, không chạy model)"}.get(self.source, self.source)
        lines = [
            "MediVoice Edge — Đoạn dài (bản dịch song ngữ)",
            f"Thời gian: {when} · Nguồn: {src}",
            f"Chiều dịch: {names.get(self.lang, self.lang)} → {names.get(self.target, self.target)}",
            "Bản dịch máy, chạy trên máy; cần người có chuyên môn kiểm tra trước khi dùng cho quyết định lâm sàng.",
            "",
        ]
        para = None
        for it in items:
            if it["status"] != "final":
                continue
            if para is not None and it["paragraph"] != para:
                lines.append("")
            para = it["paragraph"]
            tr = it.get("translation") or ""
            if it.get("kind") == "blocked":
                tr = "[Bản dịch bị chặn bởi kiểm tra an toàn: " + "; ".join(it.get("reasons") or []) + "]"
            elif it.get("kind") == "error":
                tr = "[Lỗi dịch]"
            elif it.get("kind") == "advisory":
                tr += "  [cần kiểm tra: " + "; ".join(it.get("reasons") or []) + "]"
            lines.append(f"{it['no']}. {it['text']}")
            lines.append(f"   → {tr}")
        lines.append("")
        lines.append("Toàn văn bản dịch:")
        lines.append(" ".join(it.get("translation") or "" for it in items if it["status"] == "final" and it.get("translation")))
        return "\n".join(lines) + "\n"

    def summary_turns(self) -> list[dict[str, Any]]:
        """The final sentences as history-like turns (visit summary)."""
        out = []
        when = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.started_at or time.time()))
        for it in self.items():
            if it["status"] != "final":
                continue
            out.append({"request_id": it["id"], "no": it["no"], "time": when, "source_lang": self.lang,
                        "target_lang": self.target, "source_text": it["text"], "translated_text": it.get("translation") or "",
                        "kind": it.get("kind", "ok") if it.get("kind") != "pending" else "error",
                        "reasons": it.get("reasons") or [], "emergency": it.get("emergency")})
        return out


def _replay_audio(folder: str, lang: str) -> np.ndarray:
    """MEDIVOICE_WEB_MIC_REPLAY: the folder's WAV files as one passage (0.4 s apart)."""
    from src.web.batch import decode_wav  # noqa: PLC0415

    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".wav", ".flac", ".ogg"))
    parts = [np.zeros(int(0.5 * SAMPLE_RATE), np.float32)]
    for p in files[:200]:
        audio, _s = decode_wav(p.read_bytes())
        parts += [audio, np.zeros(int(0.4 * SAMPLE_RATE), np.float32)]
    return np.concatenate(parts)
