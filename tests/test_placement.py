"""Placement policy and heat / memory guard (src/pipeline/placement.py) on a simulated RB3."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.pipeline import placement as p


def fake_rb3(root: Path, *, temps: dict[str, int] | None = None, avail_mb: int = 4600) -> Path:
    (root / "proc/device-tree").mkdir(parents=True)
    (root / "proc/device-tree/compatible").write_bytes(b"qcom,qcs6490-addons-rb3gen2-vision-mezz\0qcom,qcm6490\0")
    (root / "dev").mkdir()
    (root / "dev/fastrpc-cdsp").write_text("")
    (root / "dev/kgsl-3d0").write_text("")
    zones = temps or {"cpu4-thermal": 40500, "gpuss0-thermal": 38000, "nspss0-thermal": 37200, "vbat": 4235}
    for i, (kind, milli) in enumerate(zones.items()):
        z = root / f"sys/class/thermal/thermal_zone{i}"
        z.mkdir(parents=True)
        (z / "type").write_text(kind + "\n")
        (z / "temp").write_text(f"{milli}\n")
    (root / "proc/meminfo").write_text(f"MemTotal:  5421020 kB\nMemAvailable: {avail_mb * 1024} kB\n")
    return root


@pytest.fixture()
def profiles():
    return p.load_profiles()


def test_detects_rb3_and_its_units(tmp_path, profiles):
    dev = p.detect_device(profiles, fake_rb3(tmp_path))
    assert dev.key == "rb3_qcs6490"
    assert dev.units["htp"] and dev.units["gpu"]
    assert dev.runtimes["gpu"] is False          # no GPU runtime wired into the app


def test_rb3_plan_keeps_cpu_where_npu_failed_parity(tmp_path, profiles):
    dev = p.detect_device(profiles, fake_rb3(tmp_path))
    dev = p.Device(dev.key, dev.label, dev.machine, dev.compatible, dev.units, {**dev.runtimes, "htp": True})
    choices = {c.task: c for c in p.plan(profiles, dev)}
    # NPU ran the Vietnamese encoder but 33/40 transcripts matched: never chosen.
    assert choices["asr_vi"].unit == "cpu"
    assert "lệch" in choices["asr_vi"].reason
    assert choices["sign_vsl"].unit == "browser"
    assert choices["tts_en"].unit == "cpu" and choices["tts_en"].p50_ms == 296
    assert "probe_marian_encoder" not in choices


def test_fastest_passing_unit_wins(profiles):
    prof = {"tasks": {"t": {"label": "T", "dev": {
        "cpu": {"p50_ms": 100, "quality": "ok"},
        "htp": {"p50_ms": 20, "quality": "ok"},
        "gpu": {"p50_ms": 5, "quality": "parity_fail"},
    }}}}
    dev = p.Device("dev", "D", "aarch64", (), {"cpu": True, "htp": True, "gpu": True},
                   {"cpu": True, "htp": True, "gpu": True})
    (c,) = p.plan(prof, dev)
    assert c.unit == "htp" and c.p50_ms == 20
    # Same profile, NPU runtime missing on this device: CPU.
    dev2 = p.Device("dev", "D", "aarch64", (), dev.units, {"cpu": True, "htp": False, "gpu": True})
    assert p.plan(prof, dev2)[0].unit == "cpu"


def test_guard_levels(tmp_path):
    calm = p.guard(fake_rb3(tmp_path / "a"))
    assert calm.level == "normal" and calm.temps_c["npu"] == pytest.approx(37.2)
    hot = p.guard(fake_rb3(tmp_path / "b", temps={"cpu7-thermal": 88000}))
    assert hot.level == "hot" and {a["code"] for a in hot.actions} >= {"fewer_threads", "tts_no_prefetch"}
    low = p.guard(fake_rb3(tmp_path / "c", avail_mb=400))
    assert low.level == "low_memory" and low.actions[0]["code"] == "release_idle_pairs"
    assert p.env_threads_for("hot", 4) == 2 and p.env_threads_for("normal", 4) == 4


def test_governor_applies_once_and_undoes(tmp_path):
    calls = []
    env = {"MEDIVOICE_TTS_PREFETCH": "1"}
    gov = p.Governor(release_idle=lambda: calls.append(1) or True, env=env)
    low = p.guard(fake_rb3(tmp_path / "low", avail_mb=400))
    assert gov.step(low) and calls == [1]
    assert gov.step(low) == [] and calls == [1]                 # not repeated while still low
    hot = p.guard(fake_rb3(tmp_path / "hot", temps={"cpu7-thermal": 90000}))
    gov.step(hot)
    assert env["MEDIVOICE_TTS_PREFETCH"] == "0"
    calm = p.guard(fake_rb3(tmp_path / "calm"))
    notes = gov.step(calm)
    assert env["MEDIVOICE_TTS_PREFETCH"] == "1" and "bật lại" in notes[0]
    assert gov.as_dict()["active"] == []
    # Heat and low RAM together: both handled.
    both = p.guard(fake_rb3(tmp_path / "both", temps={"cpu7-thermal": 90000}, avail_mb=300))
    codes = {a["code"] for a in both.actions}
    assert {"release_idle_pairs", "tts_no_prefetch"} <= codes


def test_system_payload_has_placement(tmp_path):
    from fastapi.testclient import TestClient

    from src.web.backend import WebBackend
    from src.web.server import create_app

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app = create_app(lambda: WebBackend(fake=True, project_root=tmp_path), dist=dist)
    with TestClient(app) as client:
        body = client.get("/api/system").json()
    assert body["placement"]["placement"], body["placement"]
    assert {"device", "guard", "experiments"} <= set(body["placement"])


def test_snapshot_shape(tmp_path):
    p.reset_cache()
    try:
        s = p.snapshot(fake_rb3(tmp_path))
    finally:
        p.reset_cache()
    assert s["device"]["key"] == "rb3_qcs6490"
    assert {c["task"] for c in s["placement"]} >= {"asr_vi", "asr_en", "mt_vi_en", "mt_en_vi", "tts_en", "sign_vsl"}
    assert s["experiments"][0]["task"] == "probe_marian_encoder"
    assert s["guard"]["level"] == "normal"
