"""Sign-language routes (/api/sign/*): offline MediaPipe assets and taught examples per pack."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.web.backend import WebBackend
from src.web.server import create_app
from src.web.sign_routes import clean_template


def _frame(t: float = 0.0, hands: int = 1) -> dict:
    lm = [[0.5 + i * 0.001, 0.5 - i * 0.002, -0.01 * i] for i in range(21)]
    return {
        "t": t,
        "w": 640,
        "h": 480,
        "hands": [{"side": "R" if k == 0 else "L", "score": 0.97, "lm": lm} for k in range(hands)],
        "pose": [[0.5, 0.3]] * 13,
    }


def _template(concept: str = "DAU", n: int = 6, **extra) -> dict:
    return {"concept": concept, "kind": "sign", "dominant": "R", "frames": [_frame(i * 33.3) for i in range(n)], **extra}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def client(root: Path, monkeypatch):
    monkeypatch.setenv("MEDIVOICE_WEB_SETTINGS", str(root / "settings.json"))
    dist = root / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app = create_app(lambda: WebBackend(fake=True, project_root=root), dist=dist)
    with TestClient(app) as c:
        yield c


def _assets(root: Path) -> None:
    base = root / "models" / "mediapipe"
    (base / "wasm").mkdir(parents=True)
    (base / "hand_landmarker.task").write_bytes(b"hand")
    (base / "pose_landmarker_lite.task").write_bytes(b"pose")
    (base / "wasm" / "vision_wasm_internal.js").write_text("// js", encoding="utf-8")
    (base / "wasm" / "vision_wasm_internal.wasm").write_bytes(b"\0asm")


def test_status_names_missing_assets_then_ok(client: TestClient, root: Path) -> None:
    s = client.get("/api/sign/status").json()
    if not s["ok"]:  # this project root has no models/mediapipe and the repo copy is absent
        assert "hand_landmarker.task" in s["missing"] and "fetch_models.py" in s["message"]
    _assets(root)
    s = client.get("/api/sign/status").json()
    assert s["ok"] is True and s["missing"] == [] and s["pose"] is True and s["fake"] is True


def test_assets_are_whitelisted_and_typed(client: TestClient, root: Path) -> None:
    _assets(root)
    r = client.get("/api/sign/assets/wasm/vision_wasm_internal.wasm")
    assert r.status_code == 200 and r.headers["content-type"] == "application/wasm" and r.content == b"\0asm"
    assert client.get("/api/sign/assets/wasm/vision_wasm_internal.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/api/sign/assets/hand_landmarker.task").content == b"hand"
    assert client.get("/api/sign/assets/settings.json").status_code == 404
    assert client.get("/api/sign/assets/..%2F..%2Fsettings.json").status_code == 404


def test_add_list_delete_clear(client: TestClient, root: Path) -> None:
    r = client.post("/api/sign/templates/vsl", json={"template": _template("DAU")})
    assert r.status_code == 200, r.text
    tid = r.json()["ids"][0]
    client.post("/api/sign/templates/vsl", json={"templates": [_template("DAU"), _template("SOT")]})
    items = client.get("/api/sign/templates/vsl").json()["templates"]
    assert [t["concept"] for t in items] == ["DAU", "DAU", "SOT"]
    assert items[0]["frames"][0]["hands"][0]["side"] == "R" and len(items[0]["frames"][0]["hands"][0]["lm"]) == 21
    assert client.get("/api/sign/status").json()["packs"] == {"vsl": 3}
    assert (root / "data" / "sign_templates" / "vsl.json").is_file()

    assert client.delete(f"/api/sign/templates/vsl/{tid}").json()["count"] == 2
    assert client.delete(f"/api/sign/templates/vsl/{tid}").status_code == 404
    assert client.post("/api/sign/templates/vsl/clear", json={"concept": "DAU"}).json() == {"ok": True, "removed": 1, "count": 1}
    assert client.post("/api/sign/templates/vsl/clear", json={}).json()["count"] == 0
    # packs are separate files
    client.post("/api/sign/templates/asl", json={"template": _template("TOI")})
    assert client.get("/api/sign/templates/vsl").json()["templates"] == []
    assert len(client.get("/api/sign/templates/asl").json()["templates"]) == 1


def test_bad_input_is_refused_in_vietnamese(client: TestClient) -> None:
    assert client.get("/api/sign/templates/..").status_code in (400, 404)
    assert client.get("/api/sign/templates/VSL!").status_code == 400
    bad = _template()
    bad["frames"][0]["hands"][0]["lm"] = bad["frames"][0]["hands"][0]["lm"][:20]
    r = client.post("/api/sign/templates/vsl", json={"template": bad})
    assert r.status_code == 400 and "21 điểm" in r.json()["message"]
    r = client.post("/api/sign/templates/vsl", json={"template": _template("bad concept!")})
    assert r.status_code == 400
    nan = _template()
    nan["frames"][0]["hands"][0]["lm"][0][0] = float("inf")
    with pytest.raises(ValueError):
        clean_template(json.loads(json.dumps(nan)))
    assert client.post("/api/sign/templates/vsl", content=b"not json", headers={"Content-Type": "application/json"}).status_code == 400


def test_import_export_roundtrip(client: TestClient) -> None:
    for c in ("DAU", "SOT", "HO"):
        client.post("/api/sign/templates/vsl", json={"template": _template(c)})
    exp = client.get("/api/sign/templates/vsl/export")
    assert exp.status_code == 200 and "attachment" in exp.headers["content-disposition"]
    data = exp.json()
    assert data["format"] == "medivoice-sign-templates" and len(data["templates"]) == 3
    # the same file imported again adds nothing (same ids)
    assert client.post("/api/sign/templates/vsl/import", json=data).json()["added"] == 0
    # into another pack, with one damaged example
    data["templates"].append({"concept": "X", "frames": []})
    r = client.post("/api/sign/templates/ksl/import", json=data).json()
    assert r["added"] == 3 and r["skipped_invalid"] == 1 and r["count"] == 3
    r = client.post("/api/sign/templates/ksl/import", json={"templates": data["templates"][:1], "replace": True}).json()
    assert r["count"] == 1


def test_damaged_store_is_kept_aside(client: TestClient, root: Path) -> None:
    d = root / "data" / "sign_templates"
    d.mkdir(parents=True)
    (d / "vsl.json").write_text("{broken", encoding="utf-8")
    assert client.get("/api/sign/templates/vsl").json()["templates"] == []
    assert any(p.name.startswith("vsl.damaged-") for p in d.iterdir())


def test_clean_template_keeps_only_known_fields() -> None:
    t = clean_template({**_template("DAU", n=2), "evil": "x", "source": "correction", "dominant": "L"})
    assert set(t) == {"id", "concept", "kind", "dominant", "source", "signer", "created", "frames"}
    assert t["dominant"] == "L" and t["source"] == "correction" and len(t["id"]) >= 6
    assert clean_template({**_template(), "kind": "letter", "concept": "A"})["kind"] == "letter"
    with pytest.raises(ValueError):
        clean_template({**_template(), "kind": "video"})


def test_trained_models_and_ort_are_served(client: TestClient, root: Path) -> None:
    _assets(root)
    sign = root / "models" / "sign"
    ort = root / "models" / "ort"
    sign.mkdir(parents=True)
    ort.mkdir(parents=True)
    (sign / "vsl_basic.onnx").write_bytes(b"onnx")
    (sign / "vsl_basic.json").write_text('{"labels": ["A"]}', encoding="utf-8")
    (sign / "asl_basic.onnx").write_bytes(b"onnx")  # no .json: not offered
    (ort / "ort-wasm-simd-threaded.wasm").write_bytes(b"\0asm")
    assert client.get("/api/sign/status").json()["models"] == ["vsl_basic"]
    assert client.get("/api/sign/assets/model/vsl_basic.onnx?v=abc").content == b"onnx"
    assert client.get("/api/sign/assets/model/vsl_basic.json").json() == {"labels": ["A"]}
    assert client.get("/api/sign/assets/ort/ort-wasm-simd-threaded.wasm").headers["content-type"] == "application/wasm"
    assert client.get("/api/sign/assets/model/../../settings.json").status_code == 404
    assert client.get("/api/sign/assets/model/xyz.onnx").status_code == 404


def test_only_the_simple_set_models_are_offered(client: TestClient, root: Path) -> None:
    _assets(root)
    sign = root / "models" / "sign"
    sign.mkdir(parents=True)
    for name in ("vsl", "vsl_basic", "asl_basic"):
        (sign / f"{name}.onnx").write_bytes(b"onnx")
        (sign / f"{name}.json").write_text('{"labels": ["A"]}', encoding="utf-8")
    # a full-vocabulary model left on disk is neither offered nor served (removed from the app 16/12/2026)
    assert client.get("/api/sign/status").json()["models"] == ["vsl_basic", "asl_basic"]
    assert client.get("/api/sign/assets/model/vsl.onnx").status_code == 404
    assert client.get("/api/sign/assets/model/vsl_basic.onnx?v=1").content == b"onnx"
    assert client.get("/api/sign/assets/model/asl_basic.json").json() == {"labels": ["A"]}
