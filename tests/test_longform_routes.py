"""Đoạn dài routes on the fake backend: the simulated passage is segmented by the real
segmenter, translated through the (fake) client, exported, read aloud; a WAV file is accepted;
the session holds the pipeline guard while it runs."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.web.backend import WebBackend
from src.web.server import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDIVOICE_WEB_SETTINGS", str(tmp_path / "settings.json"))
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app = create_app(lambda: WebBackend(fake=True, project_root=tmp_path), dist=dist)
    with TestClient(app) as c:
        yield c


def _wait(c: TestClient, pred, timeout: float = 60.0) -> dict:
    end = time.monotonic() + timeout
    s = c.get("/api/longform/state").json()
    while time.monotonic() < end:
        if pred(s):
            return s
        time.sleep(0.2)
        s = c.get("/api/longform/state").json()
    raise AssertionError(f"timeout; last state: phase={s['phase']} sentences={len(s['sentences'])} error={s['error']}")


def _fast_passage(monkeypatch) -> None:
    """Play the simulated passage 8x faster (the test should not take 40 s)."""
    import src.pipeline.longform.session as session

    orig = session._Player.__init__

    def init(self, audio, out, speed=1.0):
        orig(self, audio, out, 8.0 if speed == 1.0 else speed)

    monkeypatch.setattr(session._Player, "__init__", init)


def test_idle_state(client: TestClient) -> None:
    s = client.get("/api/longform/state").json()
    assert s["phase"] == "idle" and s["active"] is False
    assert s["fake"] is True and s["pair"] == "vi-en" and s["lang"] == "vi"
    assert s["sentences"] == [] and s["live_read"] is False


def test_simulated_passage_is_segmented_translated_and_exported(client: TestClient, monkeypatch) -> None:
    _fast_passage(monkeypatch)
    r = client.post("/api/longform/start", json={"lang": "vi"})
    assert r.status_code == 200, r.text
    s = client.get("/api/state").json()
    assert s["guard"] == "đoạn dài"
    # Another mode cannot take the pipeline meanwhile.
    assert client.post("/api/conversation/start").status_code in (200, 409)
    assert client.post("/api/translate/record", json={"action": "start"}).status_code == 409
    s = _wait(client, lambda s: s["phase"] == "done")
    finals = [x for x in s["sentences"] if x["status"] == "final"]
    assert len(finals) >= 8, [x["text"] for x in s["sentences"]]
    assert all(x["kind"] in ("ok", "advisory") for x in finals)
    assert all(x["translation"] for x in finals)
    assert "Kết quả xét nghiệm máu" in " ".join(x["text"] for x in finals)
    assert "blood test results" in " ".join(x["translation"] for x in finals)
    assert s["stats"]["simulated"] is True and s["stats"]["sentences"] == len(finals)
    assert client.get("/api/state").json()["guard"] is None  # released at the end
    txt = client.get("/api/longform/export.txt")
    assert txt.status_code == 200 and "attachment" in txt.headers["content-disposition"]
    body = txt.content.decode("utf-8-sig")
    assert "GIẢ LẬP" in body and "→" in body and "blood test results" in body
    summ = client.get("/api/longform/summary").json()
    assert summ["source"] == "longform" and summ["fake"] is True
    r = client.post("/api/longform/read", json={}).json()
    assert r["ok"] and r["sentences"] == len(finals)
    _wait(client, lambda s: s["reading"]["active"], timeout=10)
    assert client.post("/api/longform/stop_audio").json()["ok"]
    _wait(client, lambda s: not s["reading"]["active"], timeout=15)
    assert client.post("/api/longform/reset").json()["ok"]
    assert client.get("/api/longform/state").json()["sentences"] == []


def test_stop_finishes_what_was_said(client: TestClient) -> None:
    assert client.post("/api/longform/start", json={"lang": "vi"}).status_code == 200
    _wait(client, lambda s: s["phase"] == "listening")
    time.sleep(1.5)
    assert client.post("/api/longform/stop").json()["ok"]
    s = _wait(client, lambda s: s["phase"] == "done")
    assert s["active"] is False
    # A second start while one runs is refused.


def test_second_start_is_refused_while_running(client: TestClient) -> None:
    assert client.post("/api/longform/start", json={"lang": "vi"}).status_code == 200
    r = client.post("/api/longform/start", json={"lang": "vi"})
    assert r.status_code == 409
    client.post("/api/longform/stop")
    _wait(client, lambda s: s["phase"] == "done")


def test_source_language_must_be_in_the_pair(client: TestClient) -> None:
    r = client.post("/api/longform/start", json={"lang": "ko"})
    assert r.status_code == 400


def test_wav_file_upload_runs_the_session(client: TestClient) -> None:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000 * 2, np.float32), 16000, format="WAV", subtype="PCM_16")
    r = client.post("/api/longform/file?name=bai_noi.wav&lang=vi&speed=0", content=buf.getvalue())
    assert r.status_code == 200, r.text
    assert r.json()["seconds"] == pytest.approx(2.0, abs=0.1)
    s = _wait(client, lambda s: s["phase"] == "done")
    assert s["source"] == "file" and s["file_name"] == "bai_noi.wav"
    assert client.post("/api/longform/file?lang=vi", content=b"").status_code == 400
    assert client.post("/api/longform/file?lang=vi", content=b"not a wav").status_code == 400


def test_live_read_option(client: TestClient) -> None:
    r = client.post("/api/longform/options", json={"live_read": True}).json()
    assert r["live_read"] is True
    assert client.get("/api/longform/state").json()["live_read"] is True


def test_stream_endpoint_sends_state(client: TestClient) -> None:
    with client.stream("GET", "/api/longform/stream") as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("event: longform"):
                break


def test_stream_resends_the_sentences_only_when_they_change(client: TestClient) -> None:
    """Level / elapsed-time ticks (several a second) travel as "longform-tick" events without
    the sentences; the whole passage is sent again only when a sentence changed."""
    import json
    import threading

    events: list[tuple[str, dict]] = []
    stop = threading.Event()

    def read() -> None:
        with client.stream("GET", "/api/longform/stream") as resp:
            event = ""
            for line in resp.iter_lines():
                if stop.is_set():
                    break
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    events.append((event, json.loads(line[5:])))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        assert client.post("/api/longform/start", json={"lang": "vi"}).json()["ok"]
        _wait(client, lambda s: len(s["sentences"]) >= 2, timeout=40)
        time.sleep(1.0)
    finally:
        stop.set()
        client.post("/api/longform/stop")
        reader.join(15)
    fulls = [d for e, d in events if e == "longform"]
    ticks = [d for e, d in events if e == "longform-tick"]
    assert events[0][0] == "longform" and "sentences" in fulls[0]
    assert len(ticks) >= 5 and all("sentences" not in t for t in ticks)
    assert all({"version", "phase", "elapsed_s", "level", "tail", "stats"} <= set(t) for t in ticks)
    for a, b in zip(fulls, fulls[1:]):
        assert a["sentences"] != b["sentences"], "the sentences were sent again unchanged"
    assert len(fulls[-1]["sentences"]) >= 2
    # Ticks outnumber full states: the passage is not re-sent five times a second.
    assert len(ticks) > len(fulls)
