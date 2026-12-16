"""Publish normal Translate recordings in the three folders on the Ubuntu board."""

import argparse
import json
import os
import shutil
import sqlite3
import stat
import sys
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from src.web import translation_audio_formats as formats

MODE_FOLDERS = {"single": "01_Tung_cau", "conversation": "02_Hoi_thoai", "longform": "03_Doan_dai"}


def folder_mode(row):
    mode = formats.row_mode(row)
    if mode == "batch" and row["source"] == "upload":
        # Nạp file WAV is a tab of Từng câu. Older unspecific uploads can also be from Đoạn dài.
        return "single"
    return mode if mode in MODE_FOLDERS else None


def board_library(log_root):
    project = log_root.resolve().parent.parent
    if sys.platform != "linux" or not (project / "board/run_web.sh").is_file():
        return None
    board_home = Path("/home/ubuntu/medivoice")
    return (board_home if project.is_relative_to(board_home) else project) / "WAV_Phien_Dich"


def ensure_folders(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("Thư mục WAV không được là liên kết tượng trưng.")
    for folder in MODE_FOLDERS.values():
        path = root / folder
        path.mkdir(mode=0o700, exist_ok=True)
        if path.is_symlink():
            raise ValueError("Thư mục chế độ không được là liên kết tượng trưng.")


def _stamp(path):
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return "other"
    return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"


@contextmanager
def _writer(log_root):
    # Serialize both live callbacks and a separate CLI backfill. A kernel lock
    # disappears on process exit. Pre-committed file identities survive a crash.
    with (log_root / ".wav-library.lock").open("a+b") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        else:
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        with closing(sqlite3.connect(log_root / "wav_library.sqlite3", timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("""CREATE TABLE IF NOT EXISTS published (
                root TEXT, session TEXT, number INTEGER, side TEXT, folder TEXT, name TEXT,
                wanted TEXT, stamp TEXT, original TEXT,
                PRIMARY KEY(root, session, number, side, folder, name, stamp))""")
            yield db


def _copy(source, temporary):
    # An edit to a user-facing WAV must never alter the recorded input or TTS log.
    with source.open("rb") as src, temporary.open("wb") as dst:
        if sys.platform == "linux":
            import fcntl
            try:
                fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # Linux FICLONE, copy on write.
                return
            except OSError:
                pass
        shutil.copyfileobj(src, dst, length=256 * 1024)


def _exclusive_publish(staged, dest):
    try:
        # This links the independent staging copy, never the source WAV.
        os.link(staged, dest)
    except FileExistsError:
        raise
    except OSError:
        # File systems such as FAT cannot link. Claim the name exclusively first.
        with dest.open("xb"):
            pass
        marker = _stamp(dest)
        try:
            if _stamp(dest) != marker:
                raise FileExistsError(dest)
            os.replace(staged, dest)
        except BaseException:
            if _stamp(dest) == marker:
                dest.unlink(missing_ok=True)
            raise


def _publish_side(db, root, row, side, raw, folder):
    key = (str(root), row["session"], row["number"], side)
    records = db.execute("SELECT * FROM published WHERE root=? AND session=? AND number=? AND side=?", key).fetchall()
    owned = {}
    for record in records:
        if record["folder"] in MODE_FOLDERS.values() and Path(record["name"]).name == record["name"]:
            path = root / record["folder"] / record["name"]
            if _stamp(path) == record["stamp"]:
                owned[path] = record
    wanted = formats.turn_filename(row, side)
    canonical = root / folder / wanted
    dest = next((path for path, old in owned.items()
                 if path.parent == canonical.parent and old["wanted"] == wanted), canonical)
    original = f"{raw.name}/{_stamp(raw)}"
    existing = owned.get(dest)
    if existing is None or existing["original"] != original:
        with tempfile.NamedTemporaryFile(dir=canonical.parent, prefix=".medivoice-", suffix=".part", delete=False) as temp:
            staged = Path(temp.name)
        try:
            _copy(raw, staged)
            new_stamp = _stamp(staged)
            suffix = 1
            while True:
                present = _stamp(dest)
                old = owned.get(dest)
                may_replace = old is not None and old["stamp"] == present
                if present is not None and not may_replace:
                    suffix += 1
                    dest = canonical.with_name(f"{canonical.stem}_{suffix}.wav")
                    continue
                # Remember the exact staged inode before making it visible. If the process
                # exits between rename and cleanup, backfill recognizes its own copy.
                with db:
                    db.execute("INSERT OR REPLACE INTO published VALUES (?,?,?,?,?,?,?,?,?)",
                               (*key, folder, dest.name, wanted, new_stamp, original))
                if may_replace:
                    if _stamp(dest) != old["stamp"]:
                        continue
                    os.replace(staged, dest)
                else:
                    try:
                        _exclusive_publish(staged, dest)
                    except FileExistsError:
                        continue
                break
        finally:
            staged.unlink(missing_ok=True)
    else:
        new_stamp = existing["stamp"]
    for path, previous in owned.items():
        if path != dest and _stamp(path) == previous["stamp"]:
            path.unlink(missing_ok=True)
    with db:
        db.execute("""DELETE FROM published WHERE root=? AND session=? AND number=? AND side=?
                      AND NOT (folder=? AND name=? AND stamp=?)""", (*key, folder, dest.name, new_stamp))


def publish_turn(store, sid, number):
    root = store.library_root
    if root is None:
        return 0
    ensure_folders(root)
    with _writer(store.root) as db:
        for _ in range(3):
            row = store._database().execute("SELECT * FROM turns WHERE session=? AND number=?", (sid, number)).fetchone()
            mode = folder_mode(row) if row is not None else None
            if not mode:
                return 0
            count = 0
            try:
                for side in ("input", "output"):
                    if row[side]:
                        raw = store._source_path(sid, row, side)
                        _publish_side(db, root, row, side, raw, MODE_FOLDERS[mode])
                        count += 1
            except (FileNotFoundError, KeyError):
                latest = store._database().execute("SELECT * FROM turns WHERE session=? AND number=?", (sid, number)).fetchone()
                if latest != row:
                    continue
                raise
            return count
    raise RuntimeError("Lượt dịch đang cập nhật liên tục. Hãy đồng bộ lại thư mục WAV.")


def backfill(store):
    ensure_folders(store.library_root)
    report = {"turns": 0, "wavs": 0, "unknown_mode": 0, "errors": 0}
    if not (store.root / "turns.sqlite3").is_file():
        return report
    rows = store._database().execute("SELECT * FROM turns ORDER BY session, number").fetchall()
    for row in rows:
        report["turns"] += 1
        if not folder_mode(row):
            report["unknown_mode"] += 1
            continue
        try:
            report["wavs"] += publish_turn(store, row["session"], row["number"])
        except (KeyError, OSError, RuntimeError, ValueError, sqlite3.Error):
            report["errors"] += 1
    return report


if __name__ == "__main__":
    from src.web.translation_audio import TranslationAudioStore
    cli = argparse.ArgumentParser(description="Đồng bộ WAV đã có chế độ vào ba thư mục Phiên dịch.")
    cli.add_argument("--log-dir", type=Path, default=Path(__file__).resolve().parents[2] / "logs" / "translation_audio")
    cli.add_argument("--dest", type=Path)
    options = cli.parse_args()
    destination = options.dest or board_library(options.log_dir)
    if not destination:
        cli.error("Chỉ định thư mục đích bằng --dest.")
    store = TranslationAudioStore(options.log_dir, read_only=True, library_dir=destination)
    try:
        report = backfill(store)
        print(json.dumps(report))
        raise SystemExit(1 if report["errors"] else 0)
    finally:
        store.close()
