"""Clinical routes of the web server (visit summary, QR, emergency) against the fake backend."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.web.backend import WebBackend
from src.web.server import create_app


@pytest.fixture
def client(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>MediVoice Edge</title>", encoding="utf-8")
    app = create_app(lambda: WebBackend(fake=True, project_root=tmp_path), dist=dist)
    with TestClient(app) as c:
        yield c


def test_history_turns_carry_the_emergency_result(client: TestClient) -> None:
    assert client.post("/api/fake/seed", json={"turns": 9, "script": "visit"}).json()["turns"] == 9
    items = client.get("/api/history").json()["items"]
    by_text = {t["source_text"]: t for t in items}
    alert = by_text["Help! My father collapsed and he can't breathe!"]["emergency"]
    assert alert["level"] == "alert" and alert["severity"] == "critical"
    assert alert["phrase_source"] and alert["phrase_target"]
    assert by_text["Không uống rượu khi đang dùng thuốc."]["emergency"] is None
    state = client.get("/api/state").json()
    assert state["outcome"]["emergency"]["level"] == "alert"


def test_summary_route_builds_sections_and_qr(client: TestClient) -> None:
    client.post("/api/fake/seed", json={"turns": 9, "script": "visit"})
    s = client.get("/api/summary").json()
    assert s["fake"] is True and s["pair"] == "vi-en"
    sections = {sec["id"]: sec["items"] for sec in s["sections"]}
    assert {it["drug"]["id"] for it in sections["drugs"]} == {"amoxicillin", "paracetamol"}
    assert sections["followup"][0]["summary"]["en"] == "Next Thursday · 8:00 AM"
    assert any(it["vital"]["kind"] == "bp" for it in sections["vitals"])
    assert [e["reason"] for e in s["excluded"]] == ["blocked"]
    emergency_items = [it for sec in s["sections"] for it in sec["items"] if it.get("emergency")]
    assert emergency_items and emergency_items[0]["no"] == 9
    assert s["qr"]["parts"] and all(p["bytes"] <= 1000 for p in s["qr"]["parts"])
    # Range: only the turns after request id 7.
    s2 = client.get("/api/summary", params={"after": 7}).json()
    assert s2["turn_count"] == 2


def test_summary_qr_route_uses_the_edited_items(client: TestClient) -> None:
    client.post("/api/fake/seed", json={"turns": 9, "script": "visit"})
    s = client.get("/api/summary").json()
    items = [it for sec in s["sections"] for it in sec["items"]]
    for it in items:
        if it["section"] != "drugs":
            it["include"] = False
    next(it for it in items if it["section"] == "drugs")["summary"]["vi"] = "Amoxicilin 500 mg — đã sửa"
    meta = {"date": s["date"], "time_from": s["time_from"], "time_to": s["time_to"], "langs": s["langs"], "patient": "BN 12"}
    r = client.post("/api/summary/qr", json={"items": items, "meta": meta}).json()
    text = "\n".join(p["text"] for p in r["parts"])
    assert "đã sửa" in text and "BN/Pt: BN 12" in text
    assert "rượu" not in text
    assert client.post("/api/summary/qr", json={"items": "x"}).status_code == 400


def test_conversation_run_is_tracked_for_the_summary(client: TestClient) -> None:
    client.post("/api/fake/seed", json={"turns": 3, "script": "visit"})
    client.post("/api/conversation/start")
    run = client.get("/api/state").json()["conv_run"]
    assert run["after"] == 3 and run["stopped"] is None
    time.sleep(0.2)
    client.post("/api/conversation/stop")
    run = client.get("/api/state").json()["conv_run"]
    assert run["stopped"] is not None


def test_emergency_terms_route(client: TestClient) -> None:
    r = client.get("/api/emergency/terms").json()
    assert r["size"] >= 200 and r["rule"]
    assert any(c["id"] == "breathing" for c in r["concepts"])
