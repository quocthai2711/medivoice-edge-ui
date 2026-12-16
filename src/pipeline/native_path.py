"""Paths that native libraries with narrow (ANSI) file APIs can open on Windows.

espeak-ng (Piper), and sherpa-onnx's BPE-vocab / hotword / lexicon readers open files with
``fopen`` / ``std::ifstream`` on a ``char*`` path, which Windows interprets in the ANSI code
page. A package unpacked into a folder with Vietnamese letters (``D:\\Bản Demo MediVoice``)
then fails to open them (sherpa-onnx aborts the worker, espeak-ng calls exit()).

``native_path(p)`` returns, in order of preference: the path itself when it is ASCII; the
path relative to the working directory when that is ASCII (Run_MediVoice.bat starts in the
package root and the app never changes directory); the 8.3 short name; an ASCII copy under
%ProgramData%\\MediVoiceEdge\\pathcache (or %PUBLIC%); else the original path.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)
_cache: dict[str, str] = {}


def _short_name(path: str) -> str:
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(path, buf, 1024):
            return buf.value
    except Exception:
        pass
    return ""


def _ascii_copy(src: Path) -> str:
    tag = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:12]
    for base in (os.environ.get("ProgramData"), os.environ.get("PUBLIC")):
        if not base or not base.isascii() or not src.name.isascii():
            continue
        dst = Path(base) / "MediVoiceEdge" / "pathcache" / tag / src.name
        try:
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.is_file() or dst.stat().st_size != src.stat().st_size or dst.stat().st_mtime < src.stat().st_mtime:
                    shutil.copy2(src, dst)
            return str(dst)
        except OSError:
            continue
    return ""


def native_path(path: Union[str, Path]) -> str:
    s = str(path)
    if os.name != "nt" or s.isascii() or not s:
        return s
    hit = _cache.get(s)
    if hit is not None:
        return hit
    out = ""
    try:
        rel = os.path.relpath(s, os.getcwd())
        if rel.isascii() and os.path.exists(rel):
            out = rel
    except ValueError:  # another drive
        pass
    if not out:
        short = _short_name(s)
        if short.isascii() and short:
            out = short
    if not out and os.path.exists(s):
        out = _ascii_copy(Path(s))
    if not out:
        out = s
    logger.info("Non-ASCII path for a native library: %s -> %s", s, out)
    _cache[s] = out
    return out
