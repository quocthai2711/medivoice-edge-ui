"""Học (learn) and Sức khỏe (health) on the tablet: the laptop's own Python, run by Chaquopy.

PyBridge.kt starts Python, calls ``init(host, root)`` once and then ``handle(...)`` for every
/api/learn/* and /api/health/* request the Kotlin server (Server.kt) receives. Everything below
the routes is the laptop's code, copied unchanged at build time:

* src/web/learn_routes.py + learn_adapter.py + the other learn_* modules (lessons, exercises,
  sessions, scoring, progress, profiles, "Câu của tôi");
* src/web/health_adapter.py + src/health/ (BP photo reading with OpenCV, classification,
  SQLite store, personal baseline / trend).

What the laptop gets from its desktop controller, the tablet gets from Kotlin through ``host``
(PyHost in PyBridge.kt): the TTS voices, the ASR models, the microphone and the loudspeaker.
The route functions for health are the ones in src/web/server.py, repeated here because that
file is the laptop's FastAPI server as a whole.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as _dt
import inspect
import json
import os
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import parse_qsl

_host: Any = None
_app: Any = None
_backend: Any = None


def host() -> Any:
    return _host


# --------------------------------------------------------------------------- JSON
def _default(o: Any) -> Any:
    try:
        import numpy as np  # noqa: PLC0415

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (_dt.datetime, _dt.date)):
        return o.isoformat()
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    raise TypeError(f"{type(o).__name__} is not JSON serialisable")


def to_json(content: Any) -> bytes:
    """FastAPI's JSONResponse: UTF-8, no NaN, compact."""
    return json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=_default).encode("utf-8")


def _loads(s: Any) -> Any:
    return json.loads(str(s))


# --------------------------------------------------------------------------- the controller
class _State:
    """controller.state: what ActivityGuard and lang_status read."""

    tts_degraded_reason = ""
    model_tier = "hy_mt"  # the tablet translates every pair with HY-MT1.5 (state.PAIR_MT_TIER)

    @property
    def stage(self) -> str:
        return str(_host.stage())

    @property
    def continuous_active(self) -> bool:
        return bool(_host.continuousActive())


_request_ids = __import__("itertools").count(1_000_000)  # apart from the Kotlin turn numbers


def evaluate_clinical_safety(source: str, translated: str, src: str, tgt: str) -> tuple[bool, tuple[str, ...]]:
    """src/desktop/pipeline_client.py's evaluate_clinical_safety on the full text: the laptop's
    safety guard (numbers, doses, negation, units) plus the identity-copy check. Advisory by
    default like the laptop (MEDIVOICE_SAFETY_GATE=block fails closed). The tablet has no
    reviewed VI-EN medical lexicon, so no terminology check."""
    from src.pipeline.safety_guard import safety_issue_codes, validate_translation  # noqa: PLC0415

    issues: list[str] = []
    check = validate_translation(source, translated, src, tgt)
    if not check.safe:
        issues.extend(check.issues)
    if src != tgt and len(source.strip().split()) >= 2 and translated.strip().casefold() == source.strip().casefold():
        issues.append("identity_fallback_blocked")
    codes = safety_issue_codes(issues)
    if os.environ.get("MEDIVOICE_SAFETY_GATE", "advisory").strip().lower() != "block":
        return True, codes
    return len(codes) == 0, codes


class AndroidClient:
    """controller.client: the laptop's pipeline client, answered by the tablet's engine."""

    is_busy = False
    last_tts_stats: Any = None

    @property
    def model_states(self) -> dict[str, str]:
        return _loads(_host.modelStates())

    def supported_pairs(self) -> list[str]:
        return ["vi-en", "vi-zh", "vi-ko"]

    @property
    def language_pair(self) -> tuple[str, str]:
        a, _, b = str(_host.pair()).partition("-")
        return (a or "vi", b or "en")

    def speak_phrase(self, text: str, lang: str, rate: float = 1.0) -> SimpleNamespace:
        """Speak at ``rate`` (0.75 = the slow sample), wait until it has been heard, and report
        the time to first audio and the normal-speed length (pace feedback)."""
        r = _loads(_host.speak(text, lang, float(rate)))
        if not r.get("ok"):
            raise RuntimeError(r.get("message") or "Không đọc được câu này.")
        return SimpleNamespace(first_audio_ms=float(r.get("first_audio_ms") or 0.0), audio_seconds=float(r.get("audio_seconds") or 0.0))

    def speak_text(self, text: str, lang: str) -> float:
        return self.speak_phrase(text, lang).first_audio_ms

    def transcribe_audio(self, audio: Any, lang: str = "vi", pair: Any = None, timeout: float | None = None, **_kw: Any) -> dict[str, Any]:
        """{ok, text, asr_ms, detected_lang?} or {ok: False, error_code, error_message}.
        ``lang="auto"``: the spoken language is identified first (Whisper tiny), within ``pair``."""
        import numpy as np  # noqa: PLC0415

        a = np.asarray(audio, dtype="<f4").reshape(-1)
        if lang == "auto":
            p = tuple(pair) if pair else self.language_pair
            return _loads(_host.transcribeAuto(a.tobytes(), str(p[0]), str(p[1])))
        return _loads(_host.transcribe(lang, a.tobytes()))

    def translate(self, text: str, direction: str = "vi_to_en", tier: str | None = None, wait_for_ready_seconds: float = 0.0,
                  timeout: float | None = None, asr_ms: float = 0.0, asr_confidence: float | None = None, **_kw: Any) -> Any:
        """The laptop client's translate(): HY-MT1.5 on the tablet, then the clinical safety
        check, as a DesktopTranslationOutcome (src/desktop/state.py)."""
        from src.desktop.state import PAIR_MT_TIER, DesktopTranslationOutcome  # noqa: PLC0415

        src, _, tgt = direction.partition("_to_")
        cleaned = " ".join(str(text or "").split())
        common = dict(request_id=next(_request_ids), source_text=cleaned, source_lang=src, target_lang=tgt,
                      confirmed_by_user=False, from_cache=False, asr_confidence=asr_confidence,
                      asr_ms=float(asr_ms or 0.0), model_tier_used=PAIR_MT_TIER)
        r = _loads(_host.translate(cleaned, src, tgt))
        if not r.get("ok"):
            return DesktopTranslationOutcome(
                origin="ERROR", translated_text="", raw_model_text="", safety_passed=False,
                safety_issue_codes=("model_not_ready",), requires_confirmation=False, degraded_mode="text_only",
                degradation_code="model_not_ready", engine_label="Unavailable (Fail-Closed)", error_code="model_not_ready",
                error_message=r.get("message") or f"Không dịch được ({src}→{tgt}).", **common)
        out = " ".join(str(r.get("text") or "").split()).strip()
        t0 = time.perf_counter()
        safe_ok, codes = evaluate_clinical_safety(cleaned, out, src, tgt)
        return DesktopTranslationOutcome(
            origin="MODEL_RESULT" if safe_ok else "BLOCKED", translated_text=out if safe_ok else "", raw_model_text=out,
            safety_passed=safe_ok, safety_issue_codes=tuple(codes), requires_confirmation=bool(safe_ok), degraded_mode=None,
            engine_label=f"HY-MT1.5-1.8B Q4 ({src.upper()}→{tgt.upper()})", mt_ms=float(r.get("mt_ms") or 0.0),
            norm_ms=max(0.1, round((time.perf_counter() - t0) * 1000.0, 2)),
            error_code=None if safe_ok else (codes[0] if codes else "safety_blocked"), **common)

    def synthesize_and_play_verified(self, outcome: Any, user_confirmed: bool | None = None, on_stage_change: Any = None,
                                     **_kw: Any) -> tuple[bool, str]:
        """Read a safe, confirmed translation aloud (Nạp WAV, Đoạn dài). Returns (played, message)."""
        stage = on_stage_change or (lambda _s: None)
        confirmed = bool(user_confirmed) if user_confirmed is not None else bool(outcome.confirmed_by_user)
        if not outcome.safety_passed or not str(outcome.translated_text or "").strip():
            return False, "Không có bản dịch an toàn để đọc."
        if outcome.requires_confirmation and not confirmed:
            return False, "Cần xác nhận bản dịch trước khi đọc."
        stage("SYNTHESIZING_TTS")
        r = _loads(_host.speak(outcome.translated_text, outcome.target_lang, 1.0))
        if not r.get("ok"):
            return False, str(r.get("message") or "")
        self.last_tts_stats = SimpleNamespace(first_audio_ms=float(r.get("first_audio_ms") or 0.0), audio_seconds=float(r.get("audio_seconds") or 0.0))
        stage("PLAYING_TTS")
        return True, ""

    def stop_audio_playback(self) -> None:
        _host.playStop()


class AndroidController:
    def __init__(self, root: Path) -> None:
        self.project_root = root
        self.client = AndroidClient()
        self.state = _State()
        self.worker_lock = threading.RLock()
        self.recorder = None  # learn_adapter then builds a MicrophoneRecorder (AndroidRecorder)
        # No translation_audio store: the per-turn audio log stays a laptop option
        # (MEDIVOICE_AUDIO_LOG=1); src/desktop/translation_audio.py then only plays.

    @property
    def language_pair(self) -> tuple[str, str]:
        return self.client.language_pair

    def stop_audio(self) -> None:
        _host.playStop()


class AndroidTransducerDecoder:
    """src/pipeline/longform/decoders.py's TransducerDecoder for Đoạn dài on the tablet: the
    same gipformer (vi) / Parakeet (en) models through the app's sherpa-onnx, with the token
    timestamps the segmenter needs to cut sentences."""

    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.punctuated = lang != "vi"           # Parakeet writes case and punctuation; gipformer does not
        self.name = "gipformer-65m" if lang == "vi" else "parakeet-tdt-0.6b"
        self.last_confidence: float | None = None

    def decode(self, audio: Any, offset_s: float) -> Any:
        import numpy as np  # noqa: PLC0415
        from src.pipeline.longform.decoders import tokens_to_words  # noqa: PLC0415
        from src.pipeline.longform.segmenter import DecodeResult  # noqa: PLC0415

        a = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
        if a.size < 1600:
            return DecodeResult([], "", 0.0, self.name)
        peak = float(np.max(np.abs(a)))  # src.pipeline.asr.base.normalize_gain
        if peak >= 1e-4:
            a = a * (0.9 / peak)
        t0 = time.perf_counter()
        r = _loads(_host.transcribeTimed(self.lang, a.astype("<f4").tobytes()))
        words = tokens_to_words(list(r.get("tokens", [])), list(r.get("timestamps", [])), offset_s, lower=self.lang == "vi")
        text = " ".join(w.text for w in words)
        return DecodeResult(words, text, (time.perf_counter() - t0) * 1000.0, self.name, None)


class AndroidSileroVAD:
    """src/pipeline/asr/endpoint.py's SileroVAD (speech probability of each 512-sample frame)
    for Đoạn dài, through the app's sherpa-onnx Silero. Without it the laptop code falls back
    to EnergyVAD, which took every gap between words for a sentence end (194 sentences for a
    48-sentence passage, 14/12/2026)."""

    kind = "silero"

    def __init__(self) -> None:
        self.reset()

    CONTEXT = 64  # Silero v5 reads the last 64 samples of the previous frame first (endpoint.SileroVAD)

    def reset(self) -> None:
        import numpy as np  # noqa: PLC0415

        self._context = np.zeros(self.CONTEXT, dtype="<f4")
        _host.vadReset()

    def prob(self, frame: Any) -> float:
        import numpy as np  # noqa: PLC0415

        x = np.asarray(frame, dtype="<f4").reshape(-1)
        if x.size != 512:
            x = np.pad(x, (0, max(0, 512 - x.size)))[:512]
        p = float(_host.vadProb(np.concatenate([self._context, x]).tobytes()))
        self._context = x[-self.CONTEXT:].copy()
        return p


def load_vad(kind: str | None = None, model_path: Any = None) -> Any:
    from src.pipeline.asr.endpoint import EnergyVAD  # noqa: PLC0415

    kind = (os.environ.get("MEDIVOICE_VAD") or kind or "auto").strip().lower()
    return EnergyVAD() if kind == "energy" else AndroidSileroVAD()


def build_transducer_decoder(lang: str, _root: Any = None, **_kw: Any) -> Any:
    return AndroidTransducerDecoder(lang) if lang in ("vi", "en") else None


def decode_wav(data: bytes) -> tuple[Any, float]:
    """src/web/batch.py's decode_wav on the tablet: any WAV / MP3 / FLAC / OGG / M4A the
    phone can decode (MediaCodec), as mono float32 at 16 kHz, plus its duration."""
    import numpy as np  # noqa: PLC0415

    arr = np.frombuffer(bytes(_host.decodeAudio(bytes(data))), dtype="<f4").copy()
    if arr.size == 0:
        raise ValueError("Không đọc được file âm thanh.")
    return arr, float(arr.size) / 16000.0


class AndroidRecorder:
    """src.desktop.audio_capture.MicrophoneRecorder for "Nói theo": the tablet's microphone,
    stopped by the Silero VAD at the end of speech (or after max_duration_seconds)."""

    def __init__(self, max_duration_seconds: float = 8.0, on_auto_stop: Callable[[], None] | None = None, **_kw: Any) -> None:
        self.max_s = float(max_duration_seconds)
        self.on_auto_stop = on_auto_stop
        self.live_level = 0.0
        self._running = False

    def start(self) -> tuple[bool, str | None]:
        if not bool(_host.recStart(self.max_s)):
            return False, "micro đang được dùng cho việc khác"
        self._running = True
        threading.Thread(target=self._watch, name="practice-mic", daemon=True).start()
        return True, None

    def _watch(self) -> None:
        while self._running:
            self.live_level = float(_host.recLevel())
            if bool(_host.recDone()):
                self._running = False
                if self.on_auto_stop is not None:
                    self.on_auto_stop()
                return
            time.sleep(0.04)

    def stop(self) -> tuple[list[Any], None]:
        import numpy as np  # noqa: PLC0415

        self._running = False
        self.live_level = 0.0
        arr = np.frombuffer(bytes(_host.recStop()), dtype="<f4").copy()
        return ([arr] if arr.size else []), None


class AndroidBle:
    """src.health.BleVitals on the tablet: Android's Bluetooth LE (Ble.kt) scans, connects and
    subscribes; the packets are decoded by the laptop's own src/health/gatt.py (heart rate,
    blood pressure cuff, pulse oximeter), so a reading looks exactly like on the laptop."""

    def __init__(self, *_a: Any, **_kw: Any) -> None:
        self._callbacks: list[Callable[[dict], None]] = []
        self._lock = threading.Lock()
        self.readings: list[dict] = []
        self.last_error: str | None = None
        self._address: str | None = None
        global _ble
        _ble = self

    def available(self) -> bool:
        return bool(_host.bleAvailable())

    def scan(self, timeout_s: float = 6.0) -> list[dict]:
        from src.health import gatt  # noqa: PLC0415

        r = _loads(_host.bleScan(float(timeout_s)))
        if not r.get("ok"):
            self.last_error = r.get("message")
            from src.health.ble import BleError  # noqa: PLC0415

            raise BleError(r.get("message") or "Không quét được Bluetooth.")
        out = []
        for d in r.get("devices", []):
            services = sorted({gatt.SERVICES[u.lower()] for u in d.get("uuids", []) if u.lower() in gatt.SERVICES})
            name = d.get("name")
            if not name and not services:
                continue
            out.append({"address": d["address"], "name": name or "(không tên)", "rssi": d.get("rssi"),
                        "services": services, "supported": bool(services)})
        out.sort(key=lambda d: (not d["supported"], -(d["rssi"] or -999)))
        return out

    def connect(self, address: str) -> None:
        from src.health import gatt  # noqa: PLC0415
        from src.health.ble import BleError  # noqa: PLC0415

        r = _loads(_host.bleConnect(address, json.dumps(sorted(gatt.PARSERS))))
        if not r.get("ok"):
            self.last_error = r.get("detail") or r.get("message")
            raise BleError(r.get("message") or "Không kết nối được thiết bị. Bật thiết bị, để gần máy và thử lại.", r.get("detail") or "")
        self._address = address

    def disconnect(self) -> None:
        self._address = None
        _host.bleDisconnect()

    def subscribe(self, callback: Callable[[dict], None]) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def on_data(self, address: str, uuid: str, data: bytes) -> None:
        from src.health import gatt  # noqa: PLC0415

        parser = gatt.PARSERS.get(uuid.lower())
        if parser is None:
            return
        try:
            reading = parser(bytes(data))
        except Exception as e:  # noqa: BLE001
            self.last_error = f"parse failed: {e}"
            return
        reading.update(ts=time.time(), source="ble", device=address)
        self.readings = (self.readings + [reading])[-200:]
        with self._lock:
            cbs = list(self._callbacks)
        for cb in cbs:
            try:
                cb(reading)
            except Exception:  # noqa: BLE001
                traceback.print_exc()


_ble: AndroidBle | None = None


def ble_data(address: str, uuid: str, data: Any) -> None:
    """Ble.kt: one notification / indication from the connected device."""
    if _ble is not None:
        _ble.on_data(str(address), str(uuid), bytes(data))


class AndroidBackend:
    """be(): what learn_routes and the health routes reach for on the laptop's WebBackend."""

    fake = False

    def __init__(self, root: Path) -> None:
        from src.web.health_adapter import HealthAdapter  # noqa: PLC0415
        from src.web.learn_adapter import ActivityGuard, LearnAdapter  # noqa: PLC0415

        self.project_root = root
        self.controller = AndroidController(root)
        self.guard = ActivityGuard(self.controller)
        self.learn = LearnAdapter(self.controller, self.guard, project_root=root, turn_source=self.history)
        self.health = HealthAdapter()
        self.health.on_ble_reading(lambda reading: _host.event("ble", to_json(reading).decode("utf-8")))

        # Nạp WAV (src/web/batch.py) and Đoạn dài (src/web/longform_routes.py)
        self.batches: dict[int, Any] = {}
        self.active_batch: Any = None
        self.mic_replay = None

    def history(self, after: int = 0) -> list[dict[str, Any]]:
        return list(_loads(_host.history(int(after))).get("items", []))

    def mark_dirty(self) -> None:
        _host.changed()

    # --- src/web/backend.py, unchanged in substance --------------------------------------
    def summary_turns(self, after: int = 0, upto: int | None = None) -> list[dict[str, Any]]:
        """History items numbered as in the session (no = 1-based position), within
        request ids (after, upto]."""
        out = []
        for no, item in enumerate(self.history(0), start=1):
            rid = int(item["request_id"])
            if rid <= after or (upto is not None and rid > upto):
                continue
            out.append({**item, "no": no})
        return out

    def batch_create(self, lang: str, play: bool) -> Any:
        from src.web.batch import BatchJob  # noqa: PLC0415
        from src.web.learn_adapter import Busy  # noqa: PLC0415

        if self.active_batch is not None and self.active_batch.state == "running":
            raise Busy("Đang chạy một loạt khác.")
        job = BatchJob(lang=lang, play=play, pair=self.controller.language_pair)
        self.batches = {k: v for k, v in self.batches.items() if v.state == "running"}
        self.batches[job.id] = job
        self.active_batch = job
        self.mark_dirty()
        return job

    def batch_start(self, job: Any) -> None:
        from src.web.learn_adapter import Busy  # noqa: PLC0415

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
        threading.Thread(target=_run, daemon=True, name="batch").start()

    def busy_owner(self) -> str:
        """What holds the pipeline (Kotlin refuses Từng câu / Hội thoại meanwhile): "" if free."""
        b = self.active_batch
        if b is not None and getattr(b, "state", "") == "running":
            return "loạt file"
        return str(self.guard.owner or "")


def register_batch(app: Any, be: Callable[[], Any]) -> None:
    """src/web/server.py's /api/batch routes, unchanged."""
    from fastapi import HTTPException, Request  # noqa: PLC0415
    from fastapi.responses import Response  # noqa: PLC0415

    @app.post("/api/batch")
    async def batch_create(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        job = be().batch_create(str(body.get("lang", "auto")), bool(body.get("play", True)))
        return job.to_dict()

    def _job(batch_id: int) -> Any:
        job = be().batches.get(batch_id)
        if job is None:
            raise HTTPException(404, "Không tìm thấy loạt file.")
        return job

    @app.post("/api/batch/{batch_id}/file")
    async def batch_file(batch_id: int, request: Request, name: str = "audio.wav") -> dict[str, Any]:
        job = _job(batch_id)
        data = await request.body()
        if not data:
            raise HTTPException(400, "File rỗng.")
        row = job.add_file(Path(name).name or "audio.wav", data)
        be().mark_dirty()
        return {"ok": True, "index": row.index, "total": len(job.rows)}

    @app.post("/api/batch/{batch_id}/start")
    async def batch_start(batch_id: int) -> dict[str, Any]:
        job = _job(batch_id)
        be().batch_start(job)
        return job.summary()

    @app.post("/api/batch/{batch_id}/cancel")
    async def batch_cancel(batch_id: int) -> dict[str, Any]:
        job = _job(batch_id)
        job.cancel.set()
        be().controller.stop_audio()
        return job.summary()

    @app.get("/api/batch/{batch_id}")
    async def batch_get(batch_id: int) -> dict[str, Any]:
        return _job(batch_id).to_dict()

    @app.get("/api/batch/{batch_id}/csv")
    async def batch_csv(batch_id: int) -> Any:
        job = _job(batch_id)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(job.created))
        return Response(
            job.to_csv(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="medivoice_batch_{stamp}.csv"'},
        )


# --------------------------------------------------------------------------- health routes
MAX_IMAGE_BYTES = 12 * 1024 * 1024


def _json_body(data: bytes) -> dict[str, Any]:
    from fastapi import HTTPException  # noqa: PLC0415

    if not data:
        return {}
    try:
        val = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(400, f"JSON không hợp lệ: {exc}") from exc
    if not isinstance(val, dict):
        raise HTTPException(400, "Cần một đối tượng JSON.")
    return val


def register_health(app: Any, be: Callable[[], Any]) -> None:
    """src/web/server.py's /api/health/* routes, unchanged."""
    from fastapi import HTTPException, Request  # noqa: PLC0415

    @app.get("/api/health/status")
    async def health_status() -> dict[str, Any]:
        return be().health.status()

    @app.post("/api/health/bp/read")
    async def health_read(request: Request) -> dict[str, Any]:
        data = await request.body()
        if not data:
            raise HTTPException(400, "Chưa có ảnh.")
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Ảnh quá lớn (tối đa 12 MB).")
        return await asyncio.to_thread(be().health.read_bp, data)

    @app.post("/api/health/classify")
    async def health_classify(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        try:
            s, d = float(body["systolic"]), float(body["diastolic"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, "Cần số huyết áp tâm thu và tâm trương.") from exc
        p = body.get("pulse")
        return be().health.classify(s, d, float(p) if p not in (None, "") else None)

    @app.post("/api/health/readings")
    async def health_add(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        kind = str(body.get("kind", "bp"))
        values = body.get("values") or {}
        if not isinstance(values, dict):
            raise HTTPException(400, "values phải là đối tượng.")
        if kind == "bp":
            try:
                s, d = int(values["systolic"]), int(values["diastolic"])
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(400, "Cần số huyết áp tâm thu và tâm trương.") from exc
            if not (50 <= s <= 260 and 30 <= d <= 160 and d < s):
                raise HTTPException(400, "Số đo nằm ngoài khoảng hợp lý (tâm thu 50–260, tâm trương 30–160, tâm trương nhỏ hơn tâm thu).")
            pulse = values.get("pulse")
            values = {"systolic": s, "diastolic": d}
            if pulse not in (None, ""):
                values["pulse"] = int(pulse)
        elif kind in ("hr", "pulse"):
            kind = "hr"  # src.health stores heart rate as kind "hr"
            try:
                bpm = int(values["bpm"])
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(400, "Cần số nhịp mạch.") from exc
            if not 30 <= bpm <= 220:
                raise HTTPException(400, "Nhịp mạch nằm ngoài khoảng hợp lý (30–220).")
            values = {"bpm": bpm}
            if isinstance(body.get("values", {}).get("quality"), (int, float)):
                values["quality"] = float(body["values"]["quality"])
        else:
            raise HTTPException(400, "Loại chỉ số không hỗ trợ.")
        # src.health.HealthStore accepts camera | ble | manual | rppg.
        source = {"upload": "camera", "camera_rppg": "rppg"}.get(str(body.get("source", "manual")), str(body.get("source", "manual")))
        if source not in ("camera", "ble", "manual", "rppg"):
            source = "manual"
        row = await asyncio.to_thread(be().health.add_reading, kind, values, source)
        return {"ok": True, "reading": row}

    @app.get("/api/health/readings")
    async def health_list(kind: str | None = None, limit: int = 200) -> dict[str, Any]:
        return {"items": await asyncio.to_thread(be().health.list_readings, kind, min(max(limit, 1), 500))}

    @app.get("/api/health/trend")
    async def health_trend(kind: str = "bp") -> dict[str, Any]:
        return await asyncio.to_thread(be().health.trend, kind)

    @app.post("/api/health/ble/scan")
    async def ble_scan() -> dict[str, Any]:
        h = be().health
        if not h.status()["ble_available"]:
            return {"ok": False, "devices": [], "message": "Bluetooth chưa sẵn sàng trên máy này."}
        return {"ok": True, "devices": await asyncio.to_thread(h.ble_scan, 6.0)}

    @app.post("/api/health/ble/connect")
    async def ble_connect(request: Request) -> dict[str, Any]:
        body = _json_body(await request.body())
        ok = await asyncio.to_thread(be().health.ble_connect, str(body.get("address", "")))
        return {"ok": ok}

    @app.post("/api/health/ble/disconnect")
    async def ble_disconnect() -> dict[str, Any]:
        await asyncio.to_thread(be().health.ble_disconnect)
        return {"ok": True}


# --------------------------------------------------------------------------- start-up
def init(host_obj: Any, root: str) -> str:
    """Import the laptop modules and register their routes. Returns "" or the error text."""
    global _host, _app, _backend
    _host = host_obj
    base = Path(root)
    for sub in ("data/phrasebook", "data/learn_progress", "data/health", "logs/health"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    os.environ["MEDIVOICE_ROOT"] = str(base)
    os.environ.setdefault("MEDIVOICE_HEALTH_DB", str(base / "data" / "health" / "health_station.sqlite3"))
    try:
        import src.desktop.audio_capture as audio_capture  # noqa: PLC0415
        from fastapi import FastAPI, Request  # noqa: PLC0415
        from fastapi.responses import JSONResponse  # noqa: PLC0415
        from src.web.learn_adapter import Busy  # noqa: PLC0415
        from src.web.learn_routes import register_learn  # noqa: PLC0415

        import src.health as health  # noqa: PLC0415
        import src.pipeline.longform.session as longform_session  # noqa: PLC0415
        import src.web.batch as batch  # noqa: PLC0415
        from src.web.clinical_routes import register as register_clinical  # noqa: PLC0415
        from src.web.longform_routes import register as register_longform  # noqa: PLC0415

        # "Nói theo" records through the tablet's microphone (the laptop's uses sounddevice);
        # Bluetooth devices go through Android's BLE stack (the laptop's uses bleak); audio
        # files are decoded by Android (the laptop's soundfile + scipy); Đoạn dài decodes with
        # the app's sherpa-onnx models (the laptop's in-process sherpa engines).
        audio_capture.MicrophoneRecorder = AndroidRecorder
        health.BleVitals = AndroidBle
        batch.decode_wav = decode_wav
        longform_session.build_transducer_decoder = build_transducer_decoder
        import src.pipeline.asr.endpoint as endpoint  # noqa: PLC0415

        endpoint.load_vad = load_vad  # Silero through sherpa-onnx (no onnxruntime for Python here)
        # These two find configs/ from their own file location (the repo root on the laptop);
        # on the tablet configs/ is copied under the app's Python folder (PyBridge.kt).
        import src.clinical.emergency as emergency  # noqa: PLC0415
        import src.pipeline.medical_terms.lexicon as drug_lexicon  # noqa: PLC0415

        import src.pipeline.longform.boundary as boundary  # noqa: PLC0415

        boundary.DATA_DIR = base / "longform_data"  # boundary_<lang>.npz + combiners.json
        emergency.ROOT = base
        emergency.DEFAULT_TERMS_PATH = base / "configs" / "emergency_terms.json"
        drug_lexicon.ROOT = base
        drug_lexicon.DEFAULT_LEXICON_PATH = base / "configs" / "medical_terms" / "drug_lexicon.json"
        _backend = AndroidBackend(base)
        app = FastAPI()

        # src/web/server.py's app-wide handlers (checked in this order).
        @app.exception_handler(Busy)
        async def _busy(_req: Request, exc: Busy) -> JSONResponse:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=409)

        @app.exception_handler(ValueError)
        async def _bad(_req: Request, exc: ValueError) -> JSONResponse:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

        register_learn(app, lambda: _backend)
        register_health(app, lambda: _backend)
        register_batch(app, lambda: _backend)
        register_clinical(app, lambda: _backend)  # phiếu tóm tắt, QR, emergency terms
        register_longform(app, lambda: _backend)  # Đoạn dài
        _app = app
        return ""
    except Exception:
        return traceback.format_exc()


def extra_state() -> str:
    """The snapshot fields the Python side owns: practice {active, phase?, lang?, level},
    batch (the active Nạp WAV job's summary or null) and guard (who holds the pipeline)."""
    if _backend is None:
        return '{"practice":{"active":false,"level":0.0},"batch":null,"guard":null}'
    learn = _backend.learn
    b = _backend.active_batch
    return to_json({
        "practice": dict(learn.practice_state, level=round(float(learn.level() or 0.0), 3)),
        "batch": b.summary() if b is not None else None,
        "guard": _backend.guard.owner,
    }).decode("utf-8")


def busy_owner() -> str:
    return _backend.busy_owner() if _backend is not None else ""


# --------------------------------------------------------------------------- streamed replies
class _Stream:
    """A StreamingResponse (Đoạn dài's /api/longform/stream) running in its own thread and
    event loop; Kotlin pulls its chunks with stream_next() until it ends or the WebView
    disconnects (stream_close)."""

    def __init__(self, content: Any) -> None:
        import queue  # noqa: PLC0415

        self.q: Any = queue.Queue(maxsize=256)
        self.closed = False
        threading.Thread(target=lambda: asyncio.run(self._pump(content)), name="py-stream", daemon=True).start()

    async def _pump(self, content: Any) -> None:
        try:
            if hasattr(content, "__aiter__"):
                async for chunk in content:
                    if self.closed:
                        break
                    self.q.put(chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk))
            else:
                for chunk in content:
                    if self.closed:
                        break
                    self.q.put(chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        finally:
            self.q.put(None)


_streams: dict[str, _Stream] = {}


def stream_next(sid: str, timeout_ms: int) -> Any:
    """The next chunk (bytes), b"" when none came within timeout_ms, None at the end."""
    import queue  # noqa: PLC0415

    s = _streams.get(sid)
    if s is None:
        return None
    try:
        item = s.q.get(timeout=max(0.0, timeout_ms / 1000.0))
    except queue.Empty:
        return b""
    if item is None:
        _streams.pop(sid, None)
    return item


def stream_close(sid: str) -> None:
    s = _streams.pop(sid, None)
    if s is not None:
        s.closed = True


# --------------------------------------------------------------------------- requests
def _convert(value: str, annotation: Any) -> Any:
    text = str(annotation).replace(" ", "")
    kinds = [k for k in text.replace("Optional[", "").replace("]", "").split("|") if k and k != "None"]
    kind = kinds[0] if kinds else "str"
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() in ("1", "true", "yes", "on")
    return value


async def _call(fn: Callable[..., Any], request: Any, path_params: dict[str, str]) -> Any:
    from fastapi import HTTPException  # noqa: PLC0415

    kwargs: dict[str, Any] = {}
    for name, p in inspect.signature(fn).parameters.items():
        ann = p.annotation
        if "Request" in str(ann):
            kwargs[name] = request
        elif name in path_params:
            try:
                kwargs[name] = _convert(path_params[name], ann)  # /api/batch/{batch_id} is an int
            except ValueError:
                raise HTTPException(422, f"Tham số {name} không hợp lệ.") from None
        elif name in request.query_params:
            try:
                kwargs[name] = _convert(request.query_params[name], ann)
            except ValueError:
                raise HTTPException(422, f"Tham số {name} không hợp lệ.") from None
        elif p.default is inspect.Parameter.empty:
            raise HTTPException(422, f"Thiếu tham số {name}.")
    return await fn(**kwargs)


def _reply(result: Any, request: Any = None) -> list[Any]:
    """[status, content type, body, headers JSON] or, for a streamed reply, the same plus the
    stream id as a fifth item (the body is then empty: Kotlin pulls it with stream_next)."""
    from fastapi.responses import Response, StreamingResponse  # noqa: PLC0415

    if isinstance(result, StreamingResponse):
        sid = __import__("uuid").uuid4().hex
        stream = _Stream(result.content)
        _streams[sid] = stream
        if request is not None:
            request._disconnected = lambda: stream.closed
        return [result.status_code, result.media_type, b"", json.dumps(result.headers), sid]
    if isinstance(result, Response):
        return [result.status_code, result.media_type, bytes(result.body), json.dumps(result.headers)]
    return [200, "application/json", to_json(result), "{}"]


def handle(method: str, path: str, query: str, body: Any) -> list[Any]:
    """One request -> [status, content type, body bytes, headers as JSON]."""
    from fastapi import HTTPException, Request  # noqa: PLC0415

    if _app is None:
        return [503, "application/json", to_json({"ok": False, "message": "Học và Sức khỏe chưa khởi động xong."}), "{}"]
    raw = bytes(body) if body is not None else b""
    request = Request(method, path, dict(parse_qsl(query or "", keep_blank_values=True)), raw)
    matched_path = False
    for m, rx, fn in _app.routes:
        hit = rx.match(path)
        if not hit:
            continue
        matched_path = True
        if m != method:
            continue
        request.path_params = hit.groupdict()
        try:
            return _reply(asyncio.run(_call(fn, request, request.path_params)), request)
        except HTTPException as exc:
            return [exc.status_code, "application/json", to_json({"detail": exc.detail, "message": exc.detail}), json.dumps(exc.headers)]
        except Exception as exc:  # an app exception handler (learn_routes' _Fail), or a bug
            for cls, handler in _app.exception_handlers.items():
                if isinstance(exc, cls):
                    return _reply(asyncio.run(handler(request, exc)))
            traceback.print_exc()
            # src.health.BleError carries a sentence for the user (message_vi).
            message = getattr(exc, "message_vi", None) or "Lỗi máy chủ Học / Sức khỏe."
            return [500, "application/json", to_json({"detail": f"{type(exc).__name__}: {exc}", "message": message}), "{}"]
    if matched_path:
        return [405, "application/json", to_json({"detail": "Method Not Allowed"}), "{}"]
    return [404, "application/json", to_json({"detail": "Not Found"}), "{}"]
