"""Record and export the actual audio used by ordinary Translate turns."""

import csv
import hashlib
import io
import itertools
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
from zipfile import ZIP_DEFLATED, ZipFile
from src.web import translation_audio_formats as formats
from src.web import translation_audio_library as library

LOG = logging.getLogger(__name__)
SESSION = re.compile(r"session_\d{8}_\d{6}_[a-f0-9]{12}")
TURN = re.compile(r"TURN_[0-9]{4,12}")
HEADERS = {"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"}


def _session_id() -> str:
    return datetime.now().strftime("session_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:12]


def _csv(columns, rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _revision(rows) -> str:
    digest = hashlib.sha256()
    for row in rows:
        values = tuple(row[key] for key in row.keys() if key not in ("mode", "run_id"))
        if any(row[key] for key in ("mode", "run_id") if key in row.keys()):
            values += (row["mode"], row["run_id"])
        digest.update(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class TranslationAudioStore:
    def __init__(self, directory: Path, mic_source: str = "microphone", *, read_only: bool = False,
                 library_dir: Path | None = None):
        self.root = Path(directory)
        self.mic_source = mic_source
        self.read_only = read_only
        self._lock = threading.RLock()
        self._current = _session_id()
        self._error = ""
        self._db: sqlite3.Connection | None = None
        self.library_root = Path(library_dir).absolute() if library_dir is not None else (
            None if read_only else library.board_library(self.root))
        self._library_error = ""
        if self.library_root is not None:
            try:
                library.ensure_folders(self.library_root)
            except (OSError, ValueError) as exc:
                self._library_failed(exc)

    def _library_failed(self, exc):
        self._library_error = "Chưa đồng bộ được WAV vào thư mục chế độ. Có thể tải log gốc trong Phiên dịch."
        LOG.warning("Translate WAV folder sync failed (%s)", type(exc).__name__)

    def _publish(self, sid, number):
        if self.library_root is not None:
            try:
                library.publish_turn(self, sid, number)
                self._library_error = ""
            except (KeyError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                self._library_failed(exc)

    def current_session(self) -> str:
        with self._lock:
            return self._current

    def ensure_session(self) -> str:
        # A reserved ID is sufficient to pin an asynchronous job to this session.
        return self.current_session()

    def new_session(self) -> None:
        with self._lock:
            self._current = _session_id()

    def _database(self) -> sqlite3.Connection:
        if self._db is None and self.read_only:
            uri = (self.root / "turns.sqlite3").resolve().as_uri() + "?mode=ro"
            self._db = sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=10)
            self._db.row_factory = sqlite3.Row
        if self._db is None:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            db = sqlite3.connect(self.root / "turns.sqlite3", check_same_thread=False, timeout=10)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("""CREATE TABLE IF NOT EXISTS turns (
                    session TEXT NOT NULL, number INTEGER NOT NULL, source TEXT NOT NULL,
                    direction TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
                    asr_text TEXT NOT NULL DEFAULT '', translation TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '', input TEXT, output TEXT,
                    created REAL NOT NULL, updated REAL NOT NULL, PRIMARY KEY (session, number)
                )""")
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    columns = {row["name"] for row in db.execute("PRAGMA table_info(turns)")}
                    for name in ("mode", "run_id"):
                        if name not in columns:
                            db.execute(f"ALTER TABLE turns ADD COLUMN {name} TEXT")
            except BaseException:
                db.close()
                raise
            self._db = db
        return self._db

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _failed(self, exc: Exception) -> None:
        self._error = "Không ghi được đầy đủ log âm thanh. Kiểm tra dung lượng và quyền ghi trên thiết bị."
        LOG.warning("Translate audio storage failed (%s)", type(exc).__name__)

    def _save_wav(self, folder: Path, turn: str, source: bytes | Path) -> str:
        """Publish an immutable version so an export can finish while capture continues."""
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        name = turn + ".wav"
        if (folder / name).exists():
            name = turn + "_" + uuid.uuid4().hex[:12] + ".wav"
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as temp:
            tmp = Path(temp.name)
        try:
            if isinstance(source, (str, Path)):
                with Path(source).open("rb") as reader, tmp.open("wb") as writer:
                    shutil.copyfileobj(reader, writer)
            else:
                tmp.write_bytes(source)
            with tmp.open("rb") as reader:
                header = reader.read(12)
            if header[:4] not in (b"RIFF", b"RF64", b"RIFX") or header[8:] != b"WAVE" or tmp.stat().st_size <= 44:
                raise ValueError("Invalid or empty WAV")
            os.replace(tmp, folder / name)
        finally:
            tmp.unlink(missing_ok=True)
        return name

    def begin(self, source: str, direction: str, input_wav: bytes | Path | None = None, *,
              session: str | None = None, mode: str | None = None, run_id: str | None = None) -> str:
        if self.read_only:
            raise PermissionError("Kho log đang mở ở chế độ chỉ đọc.")
        with self._lock:
            sid = session or self._current
            if not SESSION.fullmatch(sid):
                raise ValueError("Invalid Translate audio session")
            try:
                db = self._database()
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    number = db.execute("SELECT coalesce(max(number),0)+1 FROM turns WHERE session=?", (sid,)).fetchone()[0]
                    turn = f"TURN_{number:04d}"
                    source = self.mic_source if source == "microphone" else source
                    name = None
                    if input_wav is not None:
                        name = self._save_wav(self.root / sid / "input_audio", turn, input_wav)
                    now = time.time()
                    db.execute("""INSERT INTO turns (session,number,source,direction,input,created,updated,mode,run_id)
                                  VALUES (?,?,?,?,?,?,?,?,?)""", (sid, number, source, direction, name, now, now, mode, run_id))
                self._error = ""
                if name:
                    self._publish(sid, number)
                return f"{sid}/{turn}"
            except (OSError, ValueError, sqlite3.Error) as exc:
                self._failed(exc)
                return ""

    def update(self, token: str | None, *, direction=None, asr_text=None, translation=None, status=None,
               error=None, output_wav: bytes | Path | None = None, input_wav: bytes | Path | None = None) -> None:
        if self.read_only:
            raise PermissionError("Kho log đang mở ở chế độ chỉ đọc.")
        if not token:
            return
        sid, _, turn = token.partition("/")
        if not SESSION.fullmatch(sid) or not TURN.fullmatch(turn):
            return
        number = int(turn[5:])
        with self._lock:
            try:
                db = self._database()
                with db:
                    row = db.execute("SELECT * FROM turns WHERE session=? AND number=?", (sid, number)).fetchone()
                    if row is None:
                        return
                    values = {"direction": direction, "asr_text": asr_text, "translation": translation,
                              "status": status, "error": error}
                    changes = {key: value for key, value in values.items() if value is not None}
                    retired = []
                    for side, wav in (("input", input_wav), ("output", output_wav)):
                        if wav is not None:
                            folder = self.root / sid / (side + "_audio")
                            changes[side] = self._save_wav(folder, turn, wav)
                            if row[side]:
                                retired.append(folder / row[side])
                    changes["updated"] = time.time()
                    fields = ", ".join(k + "=?" for k in changes)
                    db.execute(f"UPDATE turns SET {fields} WHERE session=? AND number=?", (*changes.values(), sid, number))
                for p in retired:
                    p.unlink(missing_ok=True)
                self._error = ""
                if (input_wav is not None or output_wav is not None
                        or (direction is not None and direction != row["direction"])):
                    self._publish(sid, number)
            except (ValueError, OSError, sqlite3.Error) as exc:
                self._failed(exc)

    def state(self) -> dict:
        with self._lock:
            sessions = []
            if (self.root / "turns.sqlite3").is_file():
                try:
                    result = self._database().execute("""
                        SELECT session AS id, count(*) AS turns, count(input) AS inputs, count(output) AS outputs,
                               sum(status='pending') AS pending, min(created) AS started_at
                               FROM turns GROUP BY session ORDER BY min(created) DESC""")
                    sessions = [dict(row, started_at=formats.recorded_at(row["started_at"])) for row in result]
                except (OSError, sqlite3.Error) as exc:
                    self._failed(exc)
            return {"current": self._current if any(s["id"] == self._current for s in sessions) else None,
                    "sessions": sessions, "error": self._error or self._library_error,
                    "local_library": self.library_root is not None}

    def _rows(self, sid: str):
        if not SESSION.fullmatch(sid) or not (self.root / "turns.sqlite3").exists():
            raise KeyError(sid)
        rows = self._database().execute("SELECT * FROM turns WHERE session=? ORDER BY number", (sid,)).fetchall()
        if not rows:
            raise KeyError(sid)
        return rows

    def offline_sessions(self) -> list[dict]:
        """One committed SQLite view, including sessions owned by earlier app processes."""
        if not (self.root / "turns.sqlite3").is_file():
            return []
        with self._lock:
            rows = self._database().execute("SELECT * FROM turns ORDER BY session, number")
            sessions = []
            for sid, group in itertools.groupby(rows, lambda row: row["session"]):
                turns = list(group)
                sessions.append({
                    "id": sid, "turns": len(turns), "inputs": sum(bool(t["input"]) for t in turns),
                    "outputs": sum(bool(t["output"]) for t in turns), "revision": _revision(turns),
                    "created": min(t["created"] for t in turns),
                })
            return sorted(sessions, key=lambda item: (item["created"], item["id"]), reverse=True)

    def turns(self, sid: str) -> list[dict]:
        with self._lock:
            return [{"id": f"TURN_{r['number']:04d}", "source": r["source"], "direction": r["direction"],
                     "status": r["status"], "input": bool(r["input"]), "output": bool(r["output"]),
                     "recorded_at": formats.recorded_at(r["created"]), "mode": formats.row_mode(r),
                     "run_id": formats.row_run(r),
                     "input_filename": formats.turn_filename(r, "input") if r["input"] else None,
                     "output_filename": formats.turn_filename(r, "output") if r["output"] else None} for r in self._rows(sid)]

    def _source_path(self, sid: str, row, side: str) -> Path:
        if not SESSION.fullmatch(sid):
            raise KeyError(sid)
        turn = f"TURN_{row['number']:04d}"
        name = row[side]
        if not name or not re.fullmatch(turn + r"(?:_[a-f0-9]{12})?\.wav", name):
            raise KeyError(turn)
        folder = self.root / sid / (side + "_audio")
        p = folder / name
        if p.resolve() != self.root.resolve() / sid / (side + "_audio") / name or not p.is_file():
            raise KeyError(turn)
        return p

    def _snapshot_file(self, sid: str, row, side: str, destination: Path) -> None:
        p = self._source_path(sid, row, side)
        try:
            os.link(p, destination)
        except OSError:
            shutil.copyfile(p, destination)

    def wave(self, sid: str, turn: str, side: str, target: Path) -> str:
        if not SESSION.fullmatch(sid) or not TURN.fullmatch(turn) or side not in {"input", "output"}:
            raise KeyError(turn)
        with self._lock:
            row = self._database().execute("SELECT * FROM turns WHERE session=? AND number=?", (sid, int(turn[5:]))).fetchone()
            if row is None or turn != f"TURN_{row['number']:04d}":
                raise KeyError(turn)
            self._snapshot_file(sid, row, side, target)
            return formats.turn_filename(row, side)

    @contextmanager
    def _snapshot(self, sid: str, parent: Path, run: str | None = None, mode: str | None = None,
                  include_unknown: bool = False):
        # Another process may replace a turn's generated WAV and retire the previous inode.
        # Pin files, then verify the sampled rows before compressing or using the serial port.
        for _ in range(5):
            with tempfile.TemporaryDirectory(prefix="snapshot-", dir=parent) as tmp:
                with self._lock:
                    rows = self._rows(sid)
                    if run is not None:
                        rows = [row for row in rows if formats.row_run(row) == run]
                    if mode is not None:
                        allowed = {mode, None} if include_unknown else {mode}
                        rows = [row for row in rows if library.folder_mode(row) in allowed]
                    if not rows:
                        raise KeyError(run or mode)
                    files = []
                    failure = None
                    try:
                        for row in rows:
                            turn = f"TURN_{row['number']:04d}"
                            for side in ("input", "output"):
                                if row[side]:
                                    local = Path(tmp) / f"{side}_{turn}.wav"
                                    self._snapshot_file(sid, row, side, local)
                                    files.append((local, f"{side}_audio/{turn}.wav"))
                    except (FileNotFoundError, KeyError) as exc:
                        failure = exc
                    # Additions after our initial read don't change the existing
                    # turns in this snapshot, including an interleaved second run.
                    numbers = {r["number"] for r in rows}
                    latest = [r for r in self._rows(sid) if r["number"] in numbers]
                    if latest != rows:
                        continue
                    if failure is not None:
                        raise failure
                yield rows, files
                return
        raise RuntimeError("Phiên đang cập nhật liên tục. Hãy xuất lại sau khi lượt hiện tại hoàn tất.")

    def export(self, sid: str, target: Path, *, snapshot_dir: Path | None = None, layout: str | None = None,
               transcript: bool = True, run: str | None = None, mode: str | None = None,
               include_unknown: bool = False) -> str:
        if layout is not None and layout not in formats.LAYOUTS:
            raise ValueError("Kiểu xuất âm thanh không hợp lệ.")
        if run is not None and (layout is None or not formats.RUN.fullmatch(run)):
            raise ValueError("Mã lần chạy không hợp lệ.")
        if mode is not None and (layout is None or mode not in library.MODE_FOLDERS):
            raise ValueError("Chế độ lưu WAV không hợp lệ.")
        if include_unknown and (mode is None or run is not None):
            raise ValueError("Chọn một chế độ để lưu các lượt cũ chưa rõ chế độ.")
        index, results, log_lines = [], [], []
        with self._snapshot(sid, snapshot_dir or target.parent, run, mode, include_unknown) as (rows, files):
            if not files:
                raise ValueError("Phiên chưa có tệp âm thanh.")
            if layout is not None:
                formats.write_export(sid, rows, files, target, layout, transcript, run)
                return _revision(rows)
            for r in rows:
                turn = f"TURN_{r['number']:04d}"
                input_file = f"input_audio/{turn}.wav" if r["input"] else ""
                output_file = f"output_audio/{turn}.wav" if r["output"] else ""
                index.append((turn, r["status"], r["source"], input_file, output_file, r["direction"]))
                duration_ms = round(1000 * (r["updated"] - r["created"]))
                results.append((turn, r["status"], r["translation"], r["error"], duration_ms, r["asr_text"], r["direction"]))
                log_lines.append(f"{datetime.fromtimestamp(r['updated']).isoformat(timespec='seconds')} {turn} {r['status']}")
            with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=3) as z:
                for side in ("input_audio/", "output_audio/"):
                    z.writestr(side, b"")
                z.writestr("audio_index.csv", _csv(("id", "status", "input_source", "input_file", "output_file", "direction"), index))
                z.writestr("result.csv", _csv(("id", "status", "output_text", "message", "duration_ms", "source_text", "direction"), results))
                z.writestr("log.txt", ("\n".join(log_lines) + "\n").encode("utf-8"))
                for path, name in files:
                    z.write(path, name)
            return _revision(rows)


def register(app, be) -> None:
    # The board's offline USB/UART exporter also runs with the system Python.
    from fastapi import HTTPException, Request
    from starlette.background import BackgroundTask
    from starlette.responses import FileResponse, JSONResponse

    def store(request: Request) -> TranslationAudioStore:
        if request.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(403, "Mở bản ghi từ ứng dụng MediVoice.")
        return be().translation_audio

    @app.get("/api/translation-audio/state")
    def state(request: Request):
        return JSONResponse(store(request).state(), headers=HEADERS)

    @app.get("/api/translation-audio/turns")
    def turns(request: Request, session: str):
        try:
            return JSONResponse({"session": session, "turns": store(request).turns(session)}, headers=HEADERS)
        except KeyError:
            raise HTTPException(404, "Không tìm thấy phiên dịch.") from None

    def download(request: Request, session: str, turn: str | None = None, side: str | None = None, *,
                 layout: str | None = None, transcript: bool = True, run: str | None = None):
        audio = store(request)
        if not SESSION.fullmatch(session) or (turn is not None and (not TURN.fullmatch(turn) or side not in {"input", "output"})):
            raise HTTPException(404, "Không tìm thấy tệp âm thanh.")
        if not audio.root.is_dir():
            raise HTTPException(404, "Không tìm thấy phiên dịch.")
        # Keeping snapshots on the recording volume makes them hard links, so a
        # large download doesn't pause capture while duplicating all WAV data.
        temp = tempfile.TemporaryDirectory(prefix=".download-", dir=audio.root)
        name = f"{session}.zip" if turn is None else f"{turn}_{side}.wav"
        path = Path(temp.name) / name
        try:
            if turn is None:
                audio.export(session, path, layout=layout, transcript=transcript, run=run)
                if layout is not None:
                    with ZipFile(path) as archive:
                        name = archive.comment.decode("ascii") + ".zip"
            else:
                name = audio.wave(session, turn, side, path)
            return FileResponse(path, media_type="application/zip" if turn is None else "audio/wav",
                                filename=name, headers=HEADERS, background=BackgroundTask(temp.cleanup))
        except BaseException as exc:
            temp.cleanup()
            if isinstance(exc, KeyError):
                raise HTTPException(404, "Không tìm thấy tệp âm thanh của lượt này.") from None
            if isinstance(exc, ValueError):
                raise HTTPException(409, str(exc)) from None
            raise

    @app.get("/api/translation-audio/wav")
    def wave(request: Request, session: str, turn: str, source: str):
        return download(request, session, turn, source)

    @app.get("/api/translation-audio/export")
    def export(request: Request, session: str, layout: Literal["turns", "sequence", "both"] | None = None,
               transcript: bool = True, run: str | None = None):
        if run is not None and (layout is None or not formats.RUN.fullmatch(run)):
            raise HTTPException(422, "Chọn kiểu xuất và mã lần chạy hợp lệ.")
        return download(request, session, layout=layout, transcript=transcript, run=run)
