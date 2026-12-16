"""Responses for the tablet's FastAPI stand-in (see fastapi/__init__.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class Response:
    media_type: str | None = None

    def __init__(
        self,
        content: Any = b"",
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        media_type: str | None = None,
    ) -> None:
        self.status_code = int(status_code)
        self.headers = dict(headers or {})
        self.media_type = media_type or self.media_type or "application/octet-stream"
        self.body = content if isinstance(content, (bytes, bytearray)) else str(content).encode("utf-8")


class JSONResponse(Response):
    media_type = "application/json"

    def __init__(self, content: Any = None, status_code: int = 200, headers: dict[str, str] | None = None, media_type: str | None = None) -> None:
        from mv_bridge import to_json  # noqa: PLC0415  (one JSON encoder for every reply)

        super().__init__(to_json(content), status_code, headers, media_type)


class StreamingResponse(Response):
    """An (async) iterator of str / bytes chunks; mv_bridge runs it and Kotlin streams it."""

    def __init__(self, content: Any, status_code: int = 200, headers: dict[str, str] | None = None, media_type: str | None = None) -> None:
        super().__init__(b"", status_code, headers, media_type or "text/plain")
        self.content = content


class FileResponse(Response):
    def __init__(self, path: str | Path, status_code: int = 200, headers: dict[str, str] | None = None, media_type: str | None = None, filename: str | None = None) -> None:
        super().__init__(Path(path).read_bytes(), status_code, headers, media_type)
        if filename:
            self.headers.setdefault("Content-Disposition", f'attachment; filename="{filename}"')
