"""Check that a folder of wheels is complete for an offline ``pip install --no-index`` on the board.

pip cannot resolve dependencies for another platform (markers such as ``sys_platform == "win32"``
are evaluated on the laptop), so the bundle downloads exact pins with ``--no-deps``. This script
reads every wheel's METADATA, evaluates its Requires-Dist markers for Linux aarch64 / CPython
3.12, and reports any dependency that no wheel in the folder satisfies.

    python board/check_wheelhouse.py <wheel dir> [<wheel dir> ...]   # exit 1 when something is missing
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

BOARD_ENV = {
    "implementation_name": "cpython",
    "implementation_version": "3.12.8",
    "os_name": "posix",
    "platform_machine": "aarch64",
    "platform_python_implementation": "CPython",
    "platform_release": "6.8.0",
    "platform_system": "Linux",
    "platform_version": "#1 SMP",
    "python_full_version": "3.12.8",
    "python_version": "3.12",
    "sys_platform": "linux",
}


def _metadata(wheel: Path) -> str:
    with zipfile.ZipFile(wheel) as zf:
        for name in zf.namelist():
            if re.match(r"[^/]+\.dist-info/METADATA$", name):
                return zf.read(name).decode("utf-8", "replace")
    return ""


def _requires(meta: str, extras: set[str]) -> list[Requirement]:
    out = []
    for line in meta.splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        req = Requirement(line.split(":", 1)[1].strip())
        if req.marker is not None:
            envs = [dict(BOARD_ENV, extra=e) for e in (extras or {""})]
            if not any(req.marker.evaluate(env) for env in envs):
                continue
        out.append(req)
    return out


def check(dirs: list[Path]) -> int:
    have: dict[str, list] = {}
    wheels = [w for d in dirs for w in sorted(d.glob("*.whl"))]
    for w in wheels:
        name, version, _build, _tags = parse_wheel_filename(w.name)
        have.setdefault(canonicalize_name(name), []).append((version, w))
    missing = 0
    for w in wheels:
        for req in _requires(_metadata(w), set()):
            key = canonicalize_name(req.name)
            versions = [v for v, _ in have.get(key, [])]
            if not any(req.specifier.contains(v, prereleases=True) for v in versions):
                missing += 1
                found = ", ".join(str(v) for v in versions) or "không có"
                print(f"THIẾU  {w.name.split('-')[0]} cần {req}  (đang có: {found})")
    print(f"{len(wheels)} wheel · {len(have)} gói · thiếu {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(check([Path(p) for p in sys.argv[1:]]))
