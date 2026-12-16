"""The small part of FastAPI that the laptop's learn / health routes use, for the tablet.

The tablet has no ASGI server: the Kotlin web server (Server.kt) hands each /api/learn/* and
/api/health/* request to mv_bridge.handle(), which finds the route registered here and calls it.
Only what src/web/learn_routes.py and the health routes need is implemented: get / post /
delete / put decorators with {param} and {param:path} paths, exception_handler, Request.body()
/ json(), HTTPException, and the responses in fastapi.responses.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: F401  (re-exported)


class HTTPException(Exception):
    def __init__(self, status_code: int, detail: Any = None, headers: dict[str, str] | None = None) -> None:
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = detail
        self.headers = headers or {}


class Request:
    def __init__(self, method: str, path: str, query: dict[str, str], body: bytes) -> None:
        self.method = method
        self.query_params = query
        self.path_params: dict[str, str] = {}
        self._body = body

        class _Url:
            pass

        self.url = _Url()
        self.url.path = path

    async def body(self) -> bytes:
        return self._body

    async def json(self) -> Any:
        return json.loads(self._body.decode("utf-8") or "null")

    # A streamed reply learns that the WebView went away through this (mv_bridge._reply).
    _disconnected: Any = None

    async def is_disconnected(self) -> bool:
        return bool(self._disconnected()) if self._disconnected is not None else False


_PARAM = re.compile(r"\{(\w+)(?::(\w+))?\}")


def _compile(path: str) -> re.Pattern[str]:
    out, pos = [], 0
    for m in _PARAM.finditer(path):
        out.append(re.escape(path[pos:m.start()]))
        out.append(f"(?P<{m.group(1)}>.+)" if m.group(2) == "path" else f"(?P<{m.group(1)}>[^/]+)")
        pos = m.end()
    out.append(re.escape(path[pos:]))
    return re.compile("^" + "".join(out) + "$")


class FastAPI:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        # (method, compiled path, handler) in registration order: the first match wins, as in
        # FastAPI (/api/learn/profiles/import is registered before /api/learn/profiles/{pid}).
        self.routes: list[tuple[str, re.Pattern[str], Callable[..., Any]]] = []
        self.exception_handlers: dict[type, Callable[..., Any]] = {}

        class _AppState:  # app.state (the long-form routes keep their session holder there)
            pass

        self.state = _AppState()

    def _add(self, method: str, path: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        rx = _compile(path)

        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.routes.append((method, rx, fn))
            return fn

        return deco

    def get(self, path: str, **_kw: Any):
        return self._add("GET", path)

    def post(self, path: str, **_kw: Any):
        return self._add("POST", path)

    def delete(self, path: str, **_kw: Any):
        return self._add("DELETE", path)

    def put(self, path: str, **_kw: Any):
        return self._add("PUT", path)

    def exception_handler(self, exc_class: type):
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.exception_handlers[exc_class] = fn
            return fn

        return deco
