"""Sign-language routes of the local web server (/api/sign/*).

Recognition itself runs in the browser (web/src/sign/: MediaPipe hand + pose landmarks, then
our own features, DTW template matching, handshape rules and a phrase-aware decoder). The
server only does two things, both offline:

* serves the MediaPipe runtime and models from ``models/mediapipe/`` (gitignored like every
  other model; ``scripts/fetch_models.py --only mediapipe`` rebuilds it), so the camera
  feature works with no network;
* stores the sign examples a signer taught on this machine, one JSON file per sign language
  in ``data/sign_templates/<pack>.json``. An example is raw landmarks (not features), so a
  better feature extractor later re-reads the same recordings. They describe a person's
  body movement, so they stay on this laptop (gitignored) unless the user exports them.

Registered by ``src/web/server.py`` (``register(app, be)``).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from src.desktop.model_manifest import ROOT

# Served names -> (path under models/mediapipe, media type). Nothing else is reachable.
ASSETS: dict[str, tuple[str, str]] = {
    "hand_landmarker.task": ("hand_landmarker.task", "application/octet-stream"),
    "pose_landmarker_lite.task": ("pose_landmarker_lite.task", "application/octet-stream"),
    "wasm/vision_wasm_internal.js": ("wasm/vision_wasm_internal.js", "text/javascript; charset=utf-8"),
    "wasm/vision_wasm_internal.wasm": ("wasm/vision_wasm_internal.wasm", "application/wasm"),
    # ONNX Runtime Web (CPU wasm backend) for the trained recogniser: models/ort/
    "ort/ort-wasm-simd-threaded.wasm": ("../ort/ort-wasm-simd-threaded.wasm", "application/wasm"),
    "ort/ort-wasm-simd-threaded.mjs": ("../ort/ort-wasm-simd-threaded.mjs", "text/javascript; charset=utf-8"),
}
# Trained recognisers, one per sign language: models/sign/<pack>.onnx + <pack>.json (labels,
# input version, measured accuracy). scripts/sign/train.py writes them. Since 16/12/2026 the app
# serves only the simple set, "<lang>_basic" (scripts/sign/basic/: letters, numbers, family,
# greetings, everyday, hospital, feelings); the full-vocabulary models were taken out of the app.
MODEL_PACKS = ("vsl_basic", "asl_basic")
for _p in MODEL_PACKS:
    ASSETS[f"model/{_p}.onnx"] = (f"../sign/{_p}.onnx", "application/octet-stream")
    ASSETS[f"model/{_p}.json"] = (f"../sign/{_p}.json", "application/json")
REQUIRED_ASSETS = ("hand_landmarker.task", "wasm/vision_wasm_internal.js", "wasm/vision_wasm_internal.wasm")

PACK_RE = re.compile(r"^[a-z][a-z0-9_-]{1,23}$")
CONCEPT_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
MAX_TEMPLATES_PER_PACK = 6000
MAX_FRAMES = 160
MAX_HANDS = 2
HAND_POINTS = 21
MAX_POSE_POINTS = 33
KINDS = ("sign", "letter", "number")
SOURCES = ("record", "correction", "import", "synthetic")


class _Store:
    """One JSON file per pack, rewritten atomically; a lock serialises writers."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.lock = threading.Lock()

    def path(self, pack: str) -> Path:
        return self.root / f"{pack}.json"

    def load(self, pack: str) -> list[dict[str, Any]]:
        p = self.path(pack)
        if not p.is_file():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A damaged file is kept aside, never silently overwritten.
            bad = p.with_suffix(f".damaged-{int(time.time())}.json")
            try:
                p.replace(bad)
            except OSError:
                pass
            return []
        items = data.get("templates") if isinstance(data, dict) else None
        return [t for t in items if isinstance(t, dict)] if isinstance(items, list) else []

    def save(self, pack: str, templates: list[dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(pack)
        tmp = p.with_suffix(".tmp")
        body = {"format": "medivoice-sign-templates", "version": 1, "pack": pack, "templates": templates}
        tmp.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, p)

    def packs(self) -> dict[str, int]:
        out: dict[str, int] = {}
        if not self.root.is_dir():
            return out
        for p in sorted(self.root.glob("*.json")):
            if PACK_RE.match(p.stem):
                out[p.stem] = len(self.load(p.stem))
        return out


def _num(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError("toạ độ không hợp lệ")
    return round(float(v), 5)


def _points(raw: Any, n_max: int, dims: tuple[int, ...]) -> list[list[float]]:
    if not isinstance(raw, list) or not raw or len(raw) > n_max:
        raise ValueError("danh sách điểm không hợp lệ")
    out = []
    for pt in raw:
        if not isinstance(pt, list) or len(pt) not in dims:
            raise ValueError("điểm không hợp lệ")
        out.append([_num(v) for v in pt])
    return out


def clean_template(raw: Any, *, source: str | None = None) -> dict[str, Any]:
    """Validate one example and keep only known fields (raises ValueError in Vietnamese)."""
    if not isinstance(raw, dict):
        raise ValueError("Mẫu kí hiệu phải là một đối tượng JSON.")
    concept = str(raw.get("concept", ""))
    if not CONCEPT_RE.match(concept):
        raise ValueError("Mẫu thiếu mã kí hiệu (concept) hợp lệ.")
    kind = str(raw.get("kind", "sign"))
    if kind not in KINDS:
        raise ValueError(f"Loại mẫu {kind!r} không hợp lệ.")
    frames_raw = raw.get("frames")
    if not isinstance(frames_raw, list) or not frames_raw or len(frames_raw) > MAX_FRAMES:
        raise ValueError(f"Mẫu cần 1–{MAX_FRAMES} khung hình.")
    frames = []
    try:
        for f in frames_raw:
            if not isinstance(f, dict):
                raise ValueError("khung hình không hợp lệ")
            hands_raw = f.get("hands") or []
            if not isinstance(hands_raw, list) or len(hands_raw) > MAX_HANDS:
                raise ValueError("số bàn tay không hợp lệ")
            hands = []
            for h in hands_raw:
                if not isinstance(h, dict) or h.get("side") not in ("L", "R"):
                    raise ValueError("bàn tay không hợp lệ")
                lm = _points(h.get("lm"), HAND_POINTS, (3,))
                if len(lm) != HAND_POINTS:
                    raise ValueError("bàn tay cần đủ 21 điểm")
                hands.append({"side": h["side"], "score": _num(h.get("score", 1.0)), "lm": lm})
            pose = f.get("pose")
            frame: dict[str, Any] = {
                "t": _num(f.get("t", 0)),
                "w": int(_num(f.get("w", 640))),
                "h": int(_num(f.get("h", 480))),
                "hands": hands,
                "pose": _points(pose, MAX_POSE_POINTS, (2, 3)) if pose else None,
            }
            if frame["w"] <= 0 or frame["h"] <= 0:
                raise ValueError("kích thước khung không hợp lệ")
            frames.append(frame)
    except ValueError as exc:
        raise ValueError(f"Mẫu kí hiệu hỏng: {exc}.") from None
    src = source or str(raw.get("source", "record"))
    tid = str(raw.get("id") or "")
    return {
        "id": tid if re.match(r"^[A-Za-z0-9_-]{6,40}$", tid) else uuid.uuid4().hex[:16],
        "concept": concept,
        "kind": kind,
        "dominant": "L" if raw.get("dominant") == "L" else "R",
        "source": src if src in SOURCES else "record",
        "signer": str(raw.get("signer", ""))[:40],
        "created": _num(raw.get("created", time.time() * 1000)),
        "frames": frames,
    }


def _pack(pack: str) -> str:
    if not PACK_RE.match(pack):
        raise HTTPException(400, "Mã ngôn ngữ kí hiệu không hợp lệ.")
    return pack


async def _body(request: Request) -> Any:
    raw = await request.body()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        raise HTTPException(400, "Nội dung gửi lên không phải JSON.") from None


def assets_dir(project_root: Path) -> Path:
    own = project_root / "models" / "mediapipe"
    return own if own.is_dir() else ROOT / "models" / "mediapipe"


def register(app: FastAPI, be: Callable[[], Any]) -> None:
    stores: dict[Path, _Store] = {}

    def root() -> Path:
        return Path(getattr(be(), "project_root", ROOT))

    def store() -> _Store:
        d = root() / "data" / "sign_templates"
        if d not in stores:
            stores[d] = _Store(d)
        return stores[d]

    @app.get("/api/sign/status")
    async def sign_status() -> dict[str, Any]:
        base = assets_dir(root())
        present = {name: (base / rel).is_file() for name, (rel, _mt) in ASSETS.items()}
        missing = [n for n in REQUIRED_ASSETS if not present[n]]
        return {
            "ok": not missing,
            "assets": present,
            "missing": missing,
            "pose": present["pose_landmarker_lite.task"],
            "models": [p for p in MODEL_PACKS if present[f"model/{p}.onnx"] and present[f"model/{p}.json"]],
            "packs": store().packs(),
            "fake": bool(getattr(be(), "fake", False)),
            "message": "" if not missing else (
                "Thiếu model MediaPipe trong models/mediapipe ("
                + ", ".join(missing)
                + "). Chạy: .venv\\Scripts\\python.exe scripts\\fetch_models.py --only mediapipe"
            ),
        }

    @app.get("/api/sign/assets/{name:path}", include_in_schema=False)
    async def sign_asset(name: str) -> Response:
        entry = ASSETS.get(name)
        if entry is None:
            raise HTTPException(404)
        path = assets_dir(root()) / entry[0]
        if not path.is_file():
            raise HTTPException(404, f"Thiếu {entry[0]} trong models/mediapipe.")
        return FileResponse(path, media_type=entry[1], headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/sign/templates/{pack}")
    async def list_templates(pack: str) -> dict[str, Any]:
        st = store()
        with st.lock:
            items = st.load(_pack(pack))
        return {"pack": pack, "templates": items}

    @app.post("/api/sign/templates/{pack}")
    async def add_templates(pack: str, request: Request) -> dict[str, Any]:
        body = await _body(request)
        raw = body.get("templates") if isinstance(body, dict) and "templates" in body else [
            body.get("template") if isinstance(body, dict) else None
        ]
        if not isinstance(raw, list) or not raw:
            raise HTTPException(400, "Không có mẫu để lưu.")
        clean = [clean_template(t) for t in raw[:200]]
        st = store()
        with st.lock:
            items = st.load(_pack(pack))
            have = {t.get("id") for t in items}
            for t in clean:
                while t["id"] in have:
                    t["id"] = uuid.uuid4().hex[:16]
                have.add(t["id"])
            if len(items) + len(clean) > MAX_TEMPLATES_PER_PACK:
                raise HTTPException(409, f"Đã đủ {MAX_TEMPLATES_PER_PACK} mẫu cho ngôn ngữ này; xoá bớt trước.")
            items.extend(clean)
            st.save(pack, items)
        return {"ok": True, "ids": [t["id"] for t in clean], "count": len(items)}

    @app.delete("/api/sign/templates/{pack}/{tid}")
    async def delete_template(pack: str, tid: str) -> dict[str, Any]:
        st = store()
        with st.lock:
            items = st.load(_pack(pack))
            keep = [t for t in items if t.get("id") != tid]
            if len(keep) == len(items):
                raise HTTPException(404, "Không tìm thấy mẫu này.")
            st.save(pack, keep)
        return {"ok": True, "count": len(keep)}

    @app.post("/api/sign/templates/{pack}/clear")
    async def clear_templates(pack: str, request: Request) -> dict[str, Any]:
        """{concept?}: drop every example of one sign, or of the whole pack."""
        body = await _body(request)
        concept = str(body.get("concept", "")) if isinstance(body, dict) else ""
        st = store()
        with st.lock:
            items = st.load(_pack(pack))
            keep = [t for t in items if concept and t.get("concept") != concept]
            st.save(pack, keep)
        return {"ok": True, "removed": len(items) - len(keep), "count": len(keep)}

    @app.post("/api/sign/templates/{pack}/import")
    async def import_templates(pack: str, request: Request) -> dict[str, Any]:
        """{templates: [...], replace?: bool} or a whole exported file."""
        body = await _body(request)
        raw = body.get("templates") if isinstance(body, dict) else body
        if not isinstance(raw, list):
            raise HTTPException(400, "File không có danh sách mẫu (templates).")
        if len(raw) > MAX_TEMPLATES_PER_PACK:
            raise HTTPException(400, f"Tối đa {MAX_TEMPLATES_PER_PACK} mẫu mỗi lần nhập.")
        clean, bad = [], 0
        for t in raw:
            try:
                clean.append(clean_template(t, source=None))
            except ValueError:
                bad += 1
        replace = bool(body.get("replace")) if isinstance(body, dict) else False
        st = store()
        with st.lock:
            items = [] if replace else st.load(_pack(pack))
            have = {t.get("id") for t in items}
            added = 0
            for t in clean:
                if t["id"] in have:
                    continue  # the same example imported twice
                if len(items) >= MAX_TEMPLATES_PER_PACK:
                    break
                items.append(t)
                have.add(t["id"])
                added += 1
            st.save(pack, items)
        return {"ok": True, "added": added, "skipped_invalid": bad, "count": len(items)}

    @app.get("/api/sign/templates/{pack}/export")
    async def export_templates(pack: str) -> JSONResponse:
        st = store()
        with st.lock:
            items = st.load(_pack(pack))
        stamp = time.strftime("%Y%m%d-%H%M")
        return JSONResponse(
            {"format": "medivoice-sign-templates", "version": 1, "pack": pack, "templates": items},
            headers={"Content-Disposition": f'attachment; filename="mau_ki_hieu_{pack}_{stamp}.json"'},
        )
