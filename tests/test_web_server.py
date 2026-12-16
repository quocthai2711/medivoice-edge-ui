"""Web UI server (src/web) against the fake pipeline: no models, no microphone, no network."""

from __future__ import annotations

import io
import json
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.web.backend import WebBackend
from src.web.batch import BatchJob, decode_wav
from src.web.health_adapter import HealthAdapter, _fallback_classify_bp
from src.web.learn_adapter import similarity
from src.web.server import create_app


@pytest.fixture
def client(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>MediVoice Edge</title>", encoding="utf-8")
    app = create_app(lambda: WebBackend(fake=True, project_root=tmp_path), dist=dist)
    with TestClient(app) as c:
        yield c


def _wait(c: TestClient, pred, timeout: float = 15.0) -> dict:
    end = time.monotonic() + timeout
    s = c.get("/api/state").json()
    while time.monotonic() < end:
        s = c.get("/api/state").json()
        if pred(s):
            return s
        time.sleep(0.1)
    raise AssertionError(f"timed out; last stage={s.get('stage')} banner={s.get('banner')!r}")


def _wav(seconds: float = 1.5, sr: int = 22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        t = np.arange(int(sr * seconds)) / sr
        w.writeframes((np.sin(2 * np.pi * 220 * t) * 3000).astype(np.int16).tobytes())
    return buf.getvalue()


def test_state_reports_fake_mode_and_pairs(client: TestClient) -> None:
    s = client.get("/api/state").json()
    assert s["fake"] is True
    assert s["stage"] == "IDLE"
    pairs = {p["id"]: p["status"] for p in s["pairs"]}
    assert pairs["vi-en"] == "ready"
    # The fake client reports VI-ZH / VI-KO installed (supported_pairs()); VI-EN is active.
    assert pairs["vi-zh"] == "ready" and pairs["vi-ko"] == "ready"
    assert s["pair"] == "vi-en" and [p["id"] for p in s["pairs"] if p["active"]] == ["vi-en"]


def test_pair_endpoint_switches_direction_and_translates(client: TestClient) -> None:
    r = client.post("/api/translate/pair", json={"pair": "vi-ko"}).json()
    assert r["ok"] and r["pair"] == "vi-ko"
    s = client.get("/api/state").json()
    assert s["pair"] == "vi-ko" and s["direction"] == "vi_to_ko"
    assert s["source_lang"] == "vi" and s["target_lang"] == "ko"
    client.post("/api/translate/direction", json={})
    assert client.get("/api/state").json()["direction"] == "ko_to_vi"
    client.post("/api/settings", json={"auto_play": False})
    client.post("/api/translate/text", json={"text": "어디가 아프세요?"})
    s = _wait(client, lambda st: st["outcome"] is not None)
    assert s["outcome"]["source_lang"] == "ko" and s["outcome"]["target_lang"] == "vi"
    assert client.post("/api/translate/pair", json={"pair": "vi-fr"}).status_code == 400
    assert client.post("/api/translate/pair", json={"pair": "vi-en"}).json()["pair"] == "vi-en"
    assert client.get("/api/state").json()["direction"] == "en_to_vi"


def test_typed_sentence_is_translated_spoken_and_timed(client: TestClient) -> None:
    r = client.post("/api/translate/text", json={"text": "Chị có dị ứng với thuốc nào không?"})
    assert r.status_code == 200 and r.json()["ok"]
    s = _wait(client, lambda s: s["outcome"] is not None and s["outcome"]["tts_first_ms"] is not None)
    o = s["outcome"]
    assert o["kind"] == "ok"
    assert o["translated_text"] == "Are you allergic to any medicine?"
    assert o["mt_ms"] > 0 and o["total_ms"] >= o["tts_first_ms"]
    hist = client.get("/api/history").json()["items"]
    assert hist[-1]["translated_text"] == "Are you allergic to any medicine?"


def test_blocked_translation_is_hidden_and_silent(client: TestClient) -> None:
    from src.web.fake import BLOCKED_TEXT

    client.post("/api/translate/text", json={"text": BLOCKED_TEXT})
    s = _wait(client, lambda s: s["outcome"] is not None)
    o = s["outcome"]
    assert o["kind"] == "blocked"
    assert o["translated_text"] == ""
    assert o["tts_first_ms"] is None and o["reasons"]
    assert s["stage"] == "SAFETY_BLOCKED"


def test_push_to_talk_records_and_translates(client: TestClient) -> None:
    assert client.post("/api/translate/record", json={"action": "start"}).json()["ok"]
    _wait(client, lambda s: s["stage"] == "RECORDING_MIC")
    client.post("/api/translate/record", json={"action": "stop"})
    s = _wait(client, lambda s: s["outcome"] is not None, timeout=20)
    assert s["outcome"]["source_lang"] == "vi" and s["outcome"]["asr_ms"] > 0


def test_direction_toggle(client: TestClient) -> None:
    assert client.post("/api/translate/direction", json={}).json()["direction"] == "en_to_vi"
    assert client.get("/api/state").json()["target_lang"] == "vi"


def test_continuous_conversation_runs_hands_free(client: TestClient) -> None:
    client.post("/api/conversation/start")
    s = _wait(client, lambda s: s["continuous"]["active"] and s["history_count"] >= 2, timeout=30)
    assert s["continuous"]["started_at"] is not None
    client.post("/api/conversation/stop")
    s = _wait(client, lambda s: not s["continuous"]["active"])
    langs = {t["source_lang"] for t in client.get("/api/history").json()["items"]}
    assert langs <= {"vi", "en"}


def test_batch_of_wav_files_with_csv(client: TestClient) -> None:
    job = client.post("/api/batch", json={"lang": "auto", "play": False}).json()
    for name in ("a.wav", "b.wav"):
        r = client.post(f"/api/batch/{job['id']}/file?name={name}", content=_wav())
        assert r.status_code == 200
    client.post(f"/api/batch/{job['id']}/start")
    end = time.monotonic() + 30
    d = client.get(f"/api/batch/{job['id']}").json()
    while d["state"] == "running" and time.monotonic() < end:
        time.sleep(0.2)
        d = client.get(f"/api/batch/{job['id']}").json()
    assert d["state"] == "done" and d["done"] == 2
    assert all(r["status"] == "done" and r["translated_text"] and r["total_ms"] for r in d["rows"])
    csv_text = client.get(f"/api/batch/{job['id']}/csv").text
    assert csv_text.startswith("﻿index,name,status")
    assert "a.wav" in csv_text and "b.wav" in csv_text


def test_batch_refuses_start_without_files(client: TestClient) -> None:
    job = client.post("/api/batch", json={}).json()
    r = client.post(f"/api/batch/{job['id']}/start")
    assert r.status_code == 400


def test_health_reading_validation_and_history(client: TestClient) -> None:
    bad = client.post("/api/health/readings", json={"kind": "bp", "values": {"systolic": 80, "diastolic": 120}})
    assert bad.status_code == 400
    ok = client.post(
        "/api/health/readings",
        json={"kind": "bp", "source": "manual", "values": {"systolic": 152, "diastolic": 96, "pulse": 80}},
    ).json()
    assert ok["ok"] and ok["reading"]["category"]["severity"] >= 2
    items = client.get("/api/health/readings?kind=bp").json()["items"]
    assert any(r["values"]["systolic"] == 152 for r in items)
    pulse = client.post("/api/health/readings", json={"kind": "hr", "values": {"bpm": 72, "quality": 0.7}})
    assert pulse.status_code == 200
    trend = client.get("/api/health/trend?kind=bp").json()
    assert "alerts" in trend


def test_health_image_reader_never_invents_numbers(client: TestClient) -> None:
    r = client.post("/api/health/bp/read", content=b"\xff\xd8\xff\xe0 not really a jpeg")
    d = r.json()
    assert r.status_code == 200
    if not client.get("/api/health/status").json()["reader_ready"]:
        assert d["ok"] is False and d["systolic"] is None and d["reason_vi"]


def test_phrasebook_and_practice(client: TestClient) -> None:
    book = client.get("/api/learn/phrasebook").json()
    assert len(book["phrases"]) >= 100
    assert {c["id"] for c in book["categories"]} >= {"greetings", "medicine", "emergency"}
    assert book["status"]["zh"]["speak"] is True  # fake client lists VI-ZH as installed
    p = book["phrases"][0]
    res = client.post("/api/learn/practice", json={"text": p["en"], "lang": "en"}).json()
    assert res["ok"] and 0 <= res["score"] <= 100
    zh = client.post("/api/learn/speak", json={"text": p["zh"], "lang": "zh"}).json()
    assert zh["ok"] is True


def test_settings_and_system(client: TestClient) -> None:
    r = client.post("/api/settings", json={"auto_play": False, "voice": "male"}).json()
    assert r["auto_play"] is False and r["voice"] == "male"
    sysinfo = client.get("/api/system").json()
    assert sysinfo["fake"] is True and sysinfo["latency"]["simulated"] is True
    assert sysinfo["offline"]["bind"] == "127.0.0.1"


def test_stream_sends_a_state_event(tmp_path: Path) -> None:
    import asyncio

    from src.web.server import create_app as make

    app = make(lambda: WebBackend(fake=True, project_root=tmp_path), dist=tmp_path)
    with TestClient(app):
        route = next(r for r in app.routes if getattr(r, "path", "") == "/api/stream")

        class _Req:
            async def is_disconnected(self) -> bool:
                return False

        async def first_chunk() -> str:
            resp = await route.endpoint(_Req())
            it = resp.body_iterator
            chunk = await it.__anext__()
            await it.aclose()
            return chunk if isinstance(chunk, str) else chunk.decode()

        chunk = asyncio.run(first_chunk())
    assert "event: state" in chunk
    payload = json.loads(chunk.split("data: ", 1)[1].split("\n", 1)[0])
    assert payload["fake"] is True


def test_frontend_served_with_spa_fallback(client: TestClient) -> None:
    assert "MediVoice Edge" in client.get("/").text
    assert "MediVoice Edge" in client.get("/suc-khoe").text
    assert client.get("/api/nope").status_code == 404


def test_frontend_missing_dist_explains_build(tmp_path: Path) -> None:
    app = create_app(lambda: WebBackend(fake=True, project_root=tmp_path), dist=tmp_path / "nothing")
    with TestClient(app) as c:
        r = c.get("/")
    assert r.status_code == 503 and "pnpm build" in r.text


# ----------------------------------------------------------------- pure helpers
def test_similarity_scores_words_and_characters() -> None:
    assert similarity("Xin chào bác sĩ", "xin chào bác sĩ.", "vi")["score"] == 100
    part = similarity("I am allergic to penicillin", "I am allergic", "en")
    assert 40 < part["score"] < 100
    assert [t["ok"] for t in part["tokens"]] == [True, True, True, False, False]
    assert similarity("我头疼。", "我头疼", "zh")["score"] == 100
    assert similarity("배가 아파요.", "배가 아파요", "ko")["score"] == 100


def test_fallback_bp_categories() -> None:
    assert _fallback_classify_bp(118, 76)["code"] == "normal"
    assert _fallback_classify_bp(135, 85)["code"] == "stage1"
    assert _fallback_classify_bp(150, 95)["code"] == "stage2"
    assert _fallback_classify_bp(185, 100)["severity"] == 3


def test_fallback_store_baseline_alert(tmp_path: Path) -> None:
    h = HealthAdapter(fake=True, store_path=tmp_path / "r.jsonl", use_package=False)
    for i, s in enumerate((120, 122, 119, 121, 120)):
        h.store.add_reading("bp", {"systolic": s, "diastolic": 80, "pulse": 70}, "manual", ts=1000.0 + i)
    h.store.add_reading("bp", {"systolic": 160, "diastolic": 80, "pulse": 70}, "manual", ts=2000.0)
    trend = h.trend("bp")
    assert trend["baseline"]["systolic"]["median"] == pytest.approx(120.0)
    assert any(a["field"] == "systolic" for a in trend["alerts"])


def test_decode_wav_resamples_to_16k() -> None:
    audio, seconds = decode_wav(_wav(2.0, sr=44100))
    assert abs(seconds - 2.0) < 0.01 and audio.dtype == np.float32
    assert abs(audio.size - 32000) <= 2


def test_batch_job_limits() -> None:
    job = BatchJob(lang="xx", play=False)
    assert job.lang == "auto"
    job.add_file("a.wav", b"123")
    job.state = "running"
    with pytest.raises(ValueError):
        job.add_file("b.wav", b"123")


# ------------------------------------------------------------- settings screen
def test_translation_mode_endpoint_and_snapshot(client: TestClient) -> None:
    s = client.get("/api/state").json()
    ko = s["translation_modes"]["ko"]
    assert ko["available"] is True and ko["mode"] == "fast" and ko["reason"] == ""
    assert ko["options"] == ["fast", "accurate"] and ko["modes"] == ["fast", "accurate"]
    assert ko["notes"]["accurate"] == "Chậm hơn, chính xác hơn" and ko["measured"] is False
    r = client.post("/api/settings/translation_mode", json={"lang": "ko", "mode": "accurate"}).json()
    assert r["ok"] and r["mode"] == "accurate"
    assert client.get("/api/state").json()["translation_modes"]["ko"]["mode"] == "accurate"
    assert client.post("/api/settings/translation_mode", json={"lang": "ko", "mode": "turbo"}).status_code == 400
    assert client.post("/api/settings/translation_mode", json={"lang": "fr", "mode": "fast"}).status_code == 400


def test_translation_mode_disabled_until_pipeline_offers_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.desktop.controller import DesktopController

    be = WebBackend(fake=True, project_root=tmp_path, start_worker=False)
    try:
        if "set_translation_mode" in vars(be.controller):
            del be.controller.set_translation_mode  # the fake shim (older controller)
        if hasattr(DesktopController, "set_translation_mode"):
            monkeypatch.delattr(DesktopController, "set_translation_mode")
        ko = be.translation_modes()["ko"]
        assert ko["available"] is False and ko["reason"] == "đang chuẩn bị" and ko["mode"] == "fast"
        app = create_app(lambda: be, dist=tmp_path)
        with TestClient(app) as c:
            r = c.post("/api/settings/translation_mode", json={"lang": "ko", "mode": "accurate"})
            assert r.status_code == 409 and "đang chuẩn bị" in r.json()["message"]
    finally:
        be.shutdown()


def test_translation_mode_reads_pipeline_pair_items(tmp_path: Path) -> None:
    be = WebBackend(fake=True, project_root=tmp_path, start_worker=False)
    try:
        be.controller.client.supported_pairs = lambda: [
            "vi-en",
            {"id": "vi-ko", "modes": ["fast", "accurate"], "mode": "fast",
             "mode_notes": {"accurate": "~2,4 s/câu, chrF +6"}},
            {"id": "vi-zh", "modes": ["fast"], "mode": "fast", "mode_notes": {}},
        ]
        modes = be.translation_modes()
        assert set(modes) == {"ko"}  # Chinese has a single mode: no control
        assert modes["ko"]["notes"]["accurate"] == "~2,4 s/câu, chrF +6" and modes["ko"]["measured"] is True
        # Dict items still count as installed pairs.
        assert {p["id"]: p["status"] for p in be.pairs()}["vi-ko"] == "ready"
        be.controller.client.supported_pairs = lambda: ["vi-en"]
        assert be.translation_modes()["ko"]["reason"] == "chưa cài cặp này"
    finally:
        be.shutdown()


def test_pair_switch_shows_loading_then_ready(client: TestClient) -> None:
    client.post("/api/translate/pair", json={"pair": "vi-zh"})
    s = client.get("/api/state").json()
    assert {p["id"]: p["status"] for p in s["pairs"]}["vi-zh"] == "loading"
    s = _wait(client, lambda st: {p["id"]: p["status"] for p in st["pairs"]}["vi-zh"] == "ready", timeout=8)
    assert s["pair"] == "vi-zh"


def test_pair_refused_during_conversation(client: TestClient) -> None:
    client.post("/api/conversation/start")
    try:
        r = client.post("/api/translate/pair", json={"pair": "vi-ko"})
        assert r.status_code == 409
    finally:
        client.post("/api/conversation/stop")


def test_settings_persist_across_restarts(tmp_path: Path) -> None:
    be = WebBackend(fake=True, project_root=tmp_path, start_worker=False)
    try:
        be.set_pair("vi-ko")
        be.settings({"voice": "male", "auto_play": False, "alert_sound": True})
        be.set_translation_mode("ko", "accurate")
    finally:
        be.shutdown()
    saved = json.loads((tmp_path / "logs" / "web" / "settings_fake.json").read_text(encoding="utf-8"))
    assert saved == {
        "pair": "vi-ko", "auto_play": False, "voice": "male", "alert_sound": True, "translation_modes": {"ko": "accurate"},
    }
    be2 = WebBackend(fake=True, project_root=tmp_path, start_worker=False)
    try:
        s = be2.snapshot()
        assert s["pair"] == "vi-ko" and s["voice"] == "male" and s["auto_play"] is False and s["alert_sound"] is True
        assert s["translation_modes"]["ko"]["mode"] == "accurate"
    finally:
        be2.shutdown()


# ------------------------------------------------------- state stream (/api/stream)
class _StreamReader(threading.Thread):
    """Reads a server-sent event stream in the background: ``events`` = (time, event, data)."""

    def __init__(self, client: TestClient, path: str = "/api/stream") -> None:
        super().__init__(daemon=True)
        self.client = client
        self.path = path
        self.events: list[tuple[float, str, dict]] = []
        self.comments = 0
        self.stop = False
        self.start()

    def run(self) -> None:
        with self.client.stream("GET", self.path) as resp:
            event = ""
            for line in resp.iter_lines():
                if self.stop:
                    break
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    self.events.append((time.monotonic(), event, json.loads(line[5:])))
                elif line.startswith(":"):
                    self.comments += 1

    def of(self, event: str) -> list[dict]:
        return [d for _t, e, d in list(self.events) if e == event]

    def wait_for(self, pred, timeout: float = 5.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return
            time.sleep(0.02)
        raise AssertionError(f"stream: timed out; events so far: {[e for _t, e, _d in self.events]}")

    def close(self) -> None:
        """Ask the reader to leave; the next event (any real change) wakes it."""
        self.stop = True
        try:
            self.client.post("/api/translate/direction", json={})
        except Exception:
            pass
        self.join(5.0)


def test_state_core_ignores_the_clock_the_level_and_the_counter() -> None:
    from src.web.server import state_core

    a = {"version": 3, "stage": "RECORDING_MIC", "recording": {"active": True, "elapsed_s": 1.2, "level": 0.4, "max_s": 15.0}}
    b = {"version": 9, "stage": "RECORDING_MIC", "recording": {"active": True, "elapsed_s": 2.6, "level": 0.1, "max_s": 15.0}}
    assert state_core(a) == state_core(b)
    assert a["recording"]["elapsed_s"] == 1.2 and a["version"] == 3  # the snapshot itself is untouched
    assert state_core(a) != state_core({**b, "stage": "TRANSCRIBING_ASR"})
    assert state_core(a) != state_core({**b, "recording": {**b["recording"], "active": False}})


def test_stream_client_keeps_only_the_newest_state_and_meter() -> None:
    from src.web.server import _Hub, _Client

    hub = _Hub()
    slow = _Client()
    hub.clients.add(slow)
    hub.publish("state", {"n": 1})
    hub.publish("meter", {"level": 0.1})
    hub.publish("ble", {"kind": "bp"})
    hub.publish("state", {"n": 2})  # supersedes state 1 and the older meter
    hub.publish("meter", {"level": 0.3})
    hub.publish("meter", {"level": 0.5})
    assert slow.wake.is_set()
    out = slow.take()
    assert out == (
        'event: ble\ndata: {"kind": "bp"}\n\n'
        'event: state\ndata: {"n": 2}\n\n'
        'event: meter\ndata: {"level": 0.5}\n\n'
    )
    assert slow.take() == ""  # nothing is sent twice


def test_stream_is_silent_until_the_state_really_changes(client: TestClient) -> None:
    reader = _StreamReader(client)
    try:
        reader.wait_for(lambda: len(reader.of("state")) >= 1)
        first = reader.of("state")[0]
        assert first["fake"] is True and first["stage"] == "IDLE"
        # Idle: no periodic snapshot (the old stream re-sent the whole state every 5 s) ...
        time.sleep(5.6)
        assert len(reader.events) == 1
        # ... and a change counter bump alone is not a change.
        client.app.state.holder["backend"].mark_dirty()
        time.sleep(0.8)
        assert len(reader.events) == 1
        # A real change arrives at once, as one full snapshot.
        t0 = time.monotonic()
        assert client.post("/api/translate/direction", json={}).json()["direction"] == "en_to_vi"
        reader.wait_for(lambda: len(reader.of("state")) >= 2, timeout=2.0)
        assert reader.events[1][0] - t0 < 1.0
        assert reader.of("state")[1]["direction"] == "en_to_vi"
        assert reader.of("meter") == []
    finally:
        reader.close()


def test_recording_sends_meter_events_instead_of_snapshots(client: TestClient) -> None:
    backend = client.app.state.holder["backend"]
    assert backend.meter() is None  # no meter on screen while idle
    reader = _StreamReader(client)
    try:
        reader.wait_for(lambda: len(reader.of("state")) >= 1)
        assert client.post("/api/translate/record", json={"action": "start"}).json()["ok"]
        _wait(client, lambda s: s["stage"] == "RECORDING_MIC")
        t_start = time.monotonic()
        # The fake recorder hears one sentence (2.8-4.4 s) and stops by itself.
        _wait(client, lambda s: s["stage"] != "RECORDING_MIC", timeout=12)
        t_end = time.monotonic()
        during = [(e, d) for t, e, d in list(reader.events) if t_start <= t <= t_end]
        meters = [d for e, d in during if e == "meter"]
        states = [d for e, d in during if e == "state"]
        assert len(meters) >= 10, f"expected a stream of meter events, got {len(meters)}"
        assert set(meters[0]) == {"active", "elapsed_s", "level", "practice_level"}
        assert all(m["active"] for m in meters)
        elapsed = [m["elapsed_s"] for m in meters]
        assert elapsed == sorted(elapsed) and elapsed[-1] > 1.0
        assert max(m["level"] for m in meters) > 0.1
        # The level and the clock no longer drag a full snapshot along five times a second.
        assert len(states) <= 4, f"{len(states)} snapshots while only the level moved"
        s = _wait(client, lambda st: st["outcome"] is not None, timeout=20)
        assert s["recording"]["active"] is False
        reader.wait_for(lambda: reader.of("state")[-1]["recording"]["active"] is False)
    finally:
        reader.close()


def test_conversation_stream_only_sends_changed_snapshots(client: TestClient) -> None:
    from src.web.server import state_core

    backend = client.app.state.holder["backend"]
    reader = _StreamReader(client)
    try:
        reader.wait_for(lambda: len(reader.of("state")) >= 1)
        client.post("/api/conversation/start")
        _wait(client, lambda s: s["continuous"]["active"] and s["history_count"] >= 1, timeout=30)
        assert backend.meter() is None  # Hội thoại shows no level meter
        time.sleep(2.0)
        client.post("/api/conversation/stop")
        _wait(client, lambda s: not s["continuous"]["active"])
        states = reader.of("state")
        assert len(states) >= 4
        for a, b in zip(states, states[1:]):
            assert state_core(a) != state_core(b), "the same state was sent twice"
        started = {s["continuous"]["started_at"] for s in states if s["continuous"]["active"]}
        assert len(started) == 1  # one stable start time per run (the clock is drawn in the browser)
        assert reader.of("meter") == []
        assert states[-1]["history_count"] >= 1 and states[-1]["history_tail"]
    finally:
        reader.close()


def test_frontend_assets_are_cached_and_missing_ones_are_404(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>MediVoice Edge</title>", encoding="utf-8")
    (dist / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    app = create_app(lambda: WebBackend(fake=True, project_root=tmp_path), dist=dist)
    with TestClient(app) as c:
        js = c.get("/assets/index-abc123.js")
        assert js.status_code == 200 and "immutable" in js.headers["cache-control"]
        assert c.get("/").headers["cache-control"] == "no-store"
        # A chunk of an older build must not come back as index.html under a script URL.
        assert c.get("/assets/index-old999.js").status_code == 404
        assert "MediVoice Edge" in c.get("/cai-dat").text


# ------------------------------------------------- launcher (python -m src.web)
def _http(url: str, timeout: float = 3.0) -> tuple[int, str, dict]:
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8"), dict(r.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8"), dict(exc.headers)


def test_loading_page_answers_on_the_port_until_the_server_takes_over() -> None:
    from src.web.__main__ import Splash, _who_answers

    splash = Splash(0)  # any free port
    base = f"http://127.0.0.1:{splash.port}/"
    try:
        status, body, headers = _http(base)
        assert status == 200 and "Đang mở MediVoice Edge" in body and "Máy chủ cục bộ đang khởi động" in body
        assert headers["Cache-Control"] == "no-store"
        assert "http://" not in body and "https://" not in body  # nothing fetched from outside
        assert _http(base + "cai-dat?mode=single")[0] == 200  # any page address
        api_status, api_body, _ = _http(base + "api/pairs")
        assert api_status == 503 and json.loads(api_body) == {"ok": False, "message": "starting"}
        assert _http(base + "assets/index-abc.js")[0] == 503  # a file is not answered with HTML
        assert _who_answers(base) == "starting"
        splash.stop()
        splash.stop()  # idempotent
        assert splash.sock.fileno() != -1  # still open: the real server listens on this socket
    finally:
        splash.close()


def test_launcher_does_not_start_twice_on_a_taken_port(capsys: pytest.CaptureFixture[str]) -> None:
    import socket

    from src.web.__main__ import Splash, main

    # Another MediVoice instance (here: its loading page) owns the port: report it and leave.
    splash = Splash(0)
    try:
        assert main(["--port", str(splash.port)]) == 0
        assert "Đã chạy sẵn" in capsys.readouterr().out
    finally:
        splash.close()
    # Something that is not MediVoice owns the port: an error, not a second server.
    other = socket.socket()
    other.bind(("127.0.0.1", 0))
    other.listen(1)
    try:
        assert main(["--port", str(other.getsockname()[1])]) == 1
        assert "đang được chương trình khác dùng" in capsys.readouterr().out
    finally:
        other.close()


def test_launcher_hands_the_port_from_the_loading_page_to_the_app(tmp_path: Path) -> None:
    """`python -m src.web --fake`: the port answers from the start (loading page / 503), then
    the app, with no moment in between where the connection is refused."""
    import os
    import socket
    import subprocess
    import sys
    import urllib.error

    import psutil

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MEDIVOICE_WEB_SETTINGS=str(tmp_path / "settings.json"))
    env.pop("MEDIVOICE_WEB_MIC_REPLAY", None)
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "src.web", "--fake", "--port", str(port)],
        cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}/"
    seen: list[str] = []
    refused_after_first_answer = 0
    try:
        end = time.monotonic() + 90
        while time.monotonic() < end:
            assert proc.poll() is None, "the server process exited"
            try:
                status, body, _ = _http(base + "api/pairs", timeout=5.0)
            except (urllib.error.URLError, OSError):
                if seen:
                    refused_after_first_answer += 1
                time.sleep(0.02)
                continue
            kind = "app" if status == 200 else "starting" if status == 503 else f"http {status}"
            if not seen or seen[-1] != kind:
                seen.append(kind)
            if kind == "app":
                assert [p["id"] for p in json.loads(body)["pairs"]] == ["vi-en", "vi-zh", "vi-ko"]
                break
            time.sleep(0.02)
        assert seen and seen[-1] == "app", f"never became ready: {seen}"
        assert set(seen) <= {"starting", "app"}
        assert refused_after_first_answer == 0
        # The page address now gives the built UI (or the "not built" note), not the loading page.
        status, body, _ = _http(base)
        assert "Máy chủ cục bộ đang khởi động" not in body
        assert _http(base + "api/state")[0] == 200
    finally:
        try:
            procs = [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)]
        except psutil.Error:
            procs = []
        for p in procs:
            try:
                p.kill()
            except psutil.Error:
                pass
        proc.wait(15)
