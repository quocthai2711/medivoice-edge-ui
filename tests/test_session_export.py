"""Unit tests for session export routes (/api/session/export.csv and /api/session/export.json)."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.desktop.state import DesktopTranslationOutcome
from src.web.backend import WebBackend
from src.web.fake import BLOCKED_TEXT
from src.web.server import create_app
from src.web.session_export import CSV_COLUMNS


def _make_fast_backend(tmp_path: Path) -> WebBackend:
    be = WebBackend(fake=True, project_root=tmp_path)
    # Eliminate synthetic sleeps in FakePipelineClient so unit tests execute in milliseconds.
    raw_client = be.controller.client

    def _fast_Outcome_seed() -> None:
        pass

    del _fast_Outcome_seed
    be.controller.state.auto_play_after_translate = False
    raw_client.pair_load_s = 0.0
    return be


def _record_synthetic_turn(
    be: WebBackend,
    *,
    req_id: int,
    source_lang: str,
    target_lang: str,
    source_text: str,
    translated_text: str,
    origin: str = "MODEL_RESULT",
    safety_passed: bool = True,
    codes: tuple[str, ...] = (),
    asr_conf: float | None = 0.9123,
    asr_ms: float = 410.0,
    mt_ms: float = 220.0,
    norm_ms: float = 5.0,
    tts_first_ms: float | None = 315.0,
    engine: str = "VinAI Translate v2 (INT8)",
) -> None:
    outcome = DesktopTranslationOutcome(
        request_id=req_id,
        origin=origin,
        source_text=source_text,
        source_lang=source_lang,
        target_lang=target_lang,
        translated_text="" if not safety_passed else translated_text,
        raw_model_text=translated_text,
        safety_passed=safety_passed,
        safety_issue_codes=codes,
        requires_confirmation=False,
        confirmed_by_user=True,
        from_cache=False,
        asr_confidence=asr_conf,
        asr_ms=asr_ms,
        mt_ms=mt_ms,
        norm_ms=norm_ms,
        engine_label=engine,
    )
    be.controller.state.add_session_history(outcome)
    with be._turn_lock:  # noqa: SLF001
        be._turns[req_id] = {  # noqa: SLF001
            "asr_ms": round(asr_ms, 1),
            "mt_ms": round(mt_ms + norm_ms, 1),
            "source_lang": source_lang,
            "target_lang": target_lang,
            "engine": engine,
            "tts_first_ms": round(tts_first_ms, 1) if tts_first_ms is not None else None,
            "origin": origin,
            "asr_confidence": round(asr_conf, 4) if asr_conf is not None else None,
        }


@pytest.fixture
def app_and_backend(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>MediVoice Edge</title>", encoding="utf-8")
    holder: dict[str, WebBackend] = {}

    def factory() -> WebBackend:
        be = _make_fast_backend(tmp_path)
        holder["be"] = be
        return be

    app = create_app(factory, dist=dist)
    with TestClient(app) as client:
        yield client, holder["be"]


def test_empty_session_exports_clean_csv_and_json(app_and_backend) -> None:
    client, _be = app_and_backend

    csv_res = client.get("/api/session/export.csv")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert 'attachment; filename="medivoice_session_' in csv_res.headers["content-disposition"]
    assert csv_res.headers["content-disposition"].endswith('.csv"')
    assert csv_res.content.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel

    raw_text = csv_res.content.decode("utf-8")
    assert raw_text.startswith("\ufeff")
    rows = list(csv.reader(io.StringIO(raw_text.lstrip("\ufeff"))))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == 1

    json_res = client.get("/api/session/export.json")
    assert json_res.status_code == 200
    assert "application/json" in json_res.headers["content-type"]
    assert 'attachment; filename="medivoice_session_' in json_res.headers["content-disposition"]
    assert json_res.headers["content-disposition"].endswith('.json"')

    payload = json.loads(json_res.content.decode("utf-8"))
    assert payload["fake"] is True
    assert payload["turn_count"] == 0
    assert payload["turns"] == []
    assert payload["after"] == 0
    for stage in ("asr_ms", "mt_ms", "tts_first_ms", "total_ms"):
        assert payload["latency_summary"][stage]["count"] == 0
        assert payload["latency_summary"][stage]["p50_ms"] is None


def test_export_csv_and_json_preserve_multilingual_text_timings_and_safety(app_and_backend) -> None:
    client, be = app_and_backend

    # Run one real turn through the wrapped fake client to verify _wrap_client records asr_confidence.
    be.controller.state.last_asr_confidence = 0.87654
    be.controller.last_asr_ms = 450.0
    be.controller.translate_current_transcript(
        "Chào chị, hôm nay chị thấy trong người thế nào?",
        run_async=False,
    )
    first_rid = be.controller.state.last_outcome.request_id
    with be._turn_lock:  # noqa: SLF001
        be._turns[int(first_rid)]["tts_first_ms"] = 320.0  # noqa: SLF001

    # Add multilingual + advisory + blocked turns.
    _record_synthetic_turn(
        be,
        req_id=first_rid + 1,
        source_lang="ko",
        target_lang="vi",
        source_text="어제 아침부터 머리가 아파요.",
        translated_text="Tôi bị đau đầu từ sáng hôm qua.",
        codes=("number_mismatch",),
        asr_conf=0.934,
        asr_ms=510.0,
        mt_ms=380.0,
        norm_ms=10.0,
        tts_first_ms=290.0,
        engine="NLLB-200 1.3B (KO→VI) · Nhanh",
    )
    _record_synthetic_turn(
        be,
        req_id=first_rid + 2,
        source_lang="zh",
        target_lang="vi",
        source_text="我对青霉素过敏。",
        translated_text="Tôi bị dị ứng với penicillin.",
        asr_conf=0.96,
        asr_ms=480.0,
        mt_ms=340.0,
        norm_ms=0.0,
        tts_first_ms=305.0,
        engine="HY-MT 1.8B",
    )
    _record_synthetic_turn(
        be,
        req_id=first_rid + 3,
        source_lang="vi",
        target_lang="en",
        source_text=BLOCKED_TEXT,
        translated_text="",
        origin="BLOCKED",
        safety_passed=False,
        codes=("quantity_binding_mismatch",),
        asr_conf=0.71,
        asr_ms=390.0,
        mt_ms=210.0,
        norm_ms=2.0,
        tts_first_ms=None,
        engine="Giả lập",
    )

    # Check /api/history includes new fields without breaking existing keys.
    hist = client.get("/api/history").json()["items"]
    assert len(hist) == 4
    assert hist[0]["asr_confidence"] == pytest.approx(0.8765)
    assert hist[0]["origin"] == "MODEL_RESULT"
    assert hist[0]["engine"] == "Giả lập"
    assert hist[1]["kind"] == "advisory"
    assert hist[3]["kind"] == "blocked" and hist[3]["origin"] == "BLOCKED"

    # Check CSV export
    csv_res = client.get("/api/session/export.csv")
    decoded = csv_res.content.decode("utf-8")
    assert decoded.startswith("\ufeff")
    parsed = list(csv.DictReader(io.StringIO(decoded.lstrip("\ufeff"))))
    assert len(parsed) == 4
    assert parsed[0]["turn_index"] == "1"
    assert parsed[0]["direction"] == "vi_to_en"
    assert parsed[0]["source_text"] == "Chào chị, hôm nay chị thấy trong người thế nào?"
    assert parsed[0]["translated_text"] == "Hello, how are you feeling today?"
    assert float(parsed[0]["asr_confidence"]) == pytest.approx(0.8765)
    assert parsed[1]["source_text"] == "어제 아침부터 머리가 아파요."
    assert parsed[1]["safety_status"] == "advisory"
    assert parsed[1]["safety_codes"] == "number_mismatch"
    assert "Sai lệch" in parsed[1]["safety_reasons"]
    assert parsed[2]["source_text"] == "我对青霉素过敏。"
    assert parsed[3]["safety_status"] == "blocked"
    assert parsed[3]["translated_text"] == ""
    assert parsed[3]["tts_first_ms"] == ""
    assert parsed[3]["total_ms"] == ""

    # Check JSON export
    payload = client.get("/api/session/export.json").json()
    assert payload["turn_count"] == 4
    assert payload["pair"] == "vi-en"
    assert payload["voice"] in ("female", "male")
    assert isinstance(payload["translation_modes"], dict)
    assert payload["latency_summary"]["asr_ms"]["count"] == 4
    assert payload["latency_summary"]["total_ms"]["count"] == 3  # blocked turn has no TTS
    assert payload["latency_summary"]["total_ms"]["p50_ms"] > 0
    assert payload["latency_summary"]["total_ms"]["p95_ms"] >= payload["latency_summary"]["total_ms"]["p50_ms"]

    turns = payload["turns"]
    assert [t["turn_index"] for t in turns] == [1, 2, 3, 4]
    assert set(turns[0].keys()) == set(CSV_COLUMNS)
    assert turns[1]["safety_codes"] == ["number_mismatch"]
    assert isinstance(turns[1]["safety_reasons"], list) and len(turns[1]["safety_reasons"]) == 1
    assert turns[3]["safety_status"] == "blocked"
    assert turns[3]["translated_text"] == ""


def test_export_after_filter_and_conv_scope(app_and_backend) -> None:
    client, be = app_and_backend

    for i in range(1, 5):
        _record_synthetic_turn(
            be,
            req_id=i,
            source_lang="vi" if i % 2 == 1 else "en",
            target_lang="en" if i % 2 == 1 else "vi",
            source_text=f"Câu gốc số {i}",
            translated_text=f"Translated line {i}",
        )

    # Simulate a Hội thoại run that started after request_id=2.
    be.conv_run = {"after": 2, "started": time.time() - 10.0, "stopped": time.time()}

    all_json = client.get("/api/session/export.json").json()
    assert all_json["turn_count"] == 4
    assert [t["request_id"] for t in all_json["turns"]] == [1, 2, 3, 4]

    conv_json = client.get("/api/session/export.json?scope=conv").json()
    assert conv_json["after"] == 2
    assert conv_json["turn_count"] == 2
    assert [t["request_id"] for t in conv_json["turns"]] == [3, 4]
    assert [t["turn_index"] for t in conv_json["turns"]] == [1, 2]

    conv_csv_rows = list(
        csv.DictReader(io.StringIO(client.get("/api/session/export.csv?scope=conv").content.decode("utf-8-sig")))
    )
    assert [int(r["request_id"]) for r in conv_csv_rows] == [3, 4]

    # Explicit `after` overrides scope="conv" default.
    override_json = client.get("/api/session/export.json?scope=conv&after=1").json()
    assert override_json["after"] == 1
    assert [t["request_id"] for t in override_json["turns"]] == [2, 3, 4]

    override_zero = client.get("/api/session/export.json?scope=conv&after=0").json()
    assert override_zero["after"] == 0
    assert override_zero["turn_count"] == 4


def test_export_emergency_and_pair_columns(app_and_backend) -> None:
    client, be = app_and_backend
    _record_synthetic_turn(
        be, req_id=1, source_lang="en", target_lang="vi",
        source_text="I have chest pain and I can't breathe.",
        translated_text="Tôi bị đau ngực và tôi không thở được.",
    )
    _record_synthetic_turn(
        be, req_id=2, source_lang="vi", target_lang="en",
        source_text="Mời anh ngồi xuống ghế.", translated_text="Please sit down on the chair.",
    )
    turns = client.get("/api/session/export.json").json()["turns"]
    assert [t["pair"] for t in turns] == ["vi-en", "vi-en"]
    assert turns[0]["emergency"].startswith("alert: ")
    assert turns[1]["emergency"] == ""
    rows = list(csv.DictReader(io.StringIO(client.get("/api/session/export.csv").content.decode("utf-8-sig"))))
    assert rows[0]["emergency"].startswith("alert: ") and rows[1]["pair"] == "vi-en"
