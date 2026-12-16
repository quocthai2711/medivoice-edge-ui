"""Export Translate input/output WAV archives on the RB3 without Wi-Fi or the web app."""

import argparse
import base64
import errno
import hashlib
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.web.translation_audio import SESSION, TranslationAudioStore

LAYOUTS = ('turns', 'sequence', 'both')


def export_revision(source_revision, layout):
    if layout is None:
        return source_revision
    return hashlib.sha256(f'medivoice-audio-v3/{layout}/{source_revision}'.encode('ascii')).hexdigest()


def nonce(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", value):
        raise argparse.ArgumentTypeError("Invalid serial transfer nonce")
    return value


def session_id(value):
    if not SESSION.fullmatch(value):
        raise argparse.ArgumentTypeError("Mã phiên dịch không hợp lệ.")
    return value


def emit(tag, record, *fields):
    print("MV1", tag, record, *fields, flush=True)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def serial_archive(tag, session, path, revision):
    emit(tag, "BEGIN", session, path.stat().st_size, checksum(path), revision)
    count = 0
    with path.open("rb") as stream:
        while block := stream.read(384):
            emit(tag, "DATA", count, base64.b64encode(block).decode("ascii"))
            count += 1
    emit(tag, "END", count)


def list_sessions(store, tag, layout=None):
    sessions = store.offline_sessions()
    if tag:
        emit(tag, "LIST", len(sessions))
        for row in sessions:
            emit(tag, "ITEM", row["id"], row["turns"], row["inputs"], row["outputs"], export_revision(row["revision"], layout))
        emit(tag, "ENDLIST", len(sessions))
    else:
        print("Mã phiên\tLượt\tWAV vào\tWAV ra")
        for row in sessions:
            print(row["id"], row["turns"], row["inputs"], row["outputs"], sep="\t")


def export_session(store, session, tag, destination, work_dir, *, ssh=False, layout=None):
    # Keep the WAV hard links on the board's data volume. Only the compressed archive
    # occupies space on the USB drive, which may use FAT and lack hard links.
    work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if destination is not None and not destination.is_dir():
        raise ValueError("Thư mục đích chưa có. Kiểm tra điểm gắn USB hoặc tạo thư mục đích trước khi xuất.")
    with tempfile.TemporaryDirectory(prefix=".mv-export-", dir=destination or work_dir) as tmp:
        path = Path(tmp) / (session + ".zip")
        options = {'layout': layout} if layout else {}
        source_revision = store.export(session, path, snapshot_dir=work_dir, **options)
        revision = export_revision(source_revision, layout)
        if tag:
            serial_archive(tag, session, path, revision)
            return
        if ssh:
            header = f"MVNET1 {session} {revision} {path.stat().st_size} {checksum(path)}\n"
            with path.open("rb") as archive:
                sys.stdout.buffer.write(header.encode("ascii"))
                shutil.copyfileobj(archive, sys.stdout.buffer, 256 * 1024)
            sys.stdout.buffer.flush()
            return
        if layout:
            from zipfile import ZipFile
            with ZipFile(path) as archive:
                stem = archive.comment.decode('ascii')
            if not re.fullmatch(r'MediVoice_[A-Za-z0-9_+-]{5,145}', stem):
                raise ValueError('Tên gói xuất không hợp lệ.')
            final = destination / f'{stem}_{revision[:8]}.zip'
        else:
            final = destination / f"{session}_{revision[:16]}.zip"
        with path.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(path, final)
        if os.name == "posix":
            descriptor = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
            try:
                try:
                    os.fsync(descriptor)
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                        raise
            finally:
                os.close(descriptor)
        print(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=PROJECT / "logs" / "translation_audio")
    parser.add_argument("--work-dir", type=Path, default=Path.home() / ".cache" / "medivoice" / "export")
    commands = parser.add_subparsers(required=True, dest="command")
    listing = commands.add_parser("list", help="Liệt kê các phiên đã ghi.")
    listing.add_argument("--serial", type=nonce)
    listing.add_argument('--layout', choices=LAYOUTS)
    exporting = commands.add_parser("export", help="Xuất WAV và bảng đối chiếu của phiên.")
    exporting.add_argument('--layout', choices=LAYOUTS, help='turns: từng câu; sequence: cả chuỗi; both: cả hai.')
    which = exporting.add_mutually_exclusive_group(required=True)
    which.add_argument("--session", type=session_id)
    which.add_argument("--all", action="store_true", help="Xuất mỗi phiên có âm thanh thành một ZIP.")
    where = exporting.add_mutually_exclusive_group(required=True)
    where.add_argument("--serial", type=nonce)
    where.add_argument("--ssh", action="store_true", help="Truyền ZIP nhị phân qua SSH không cấp TTY.")
    where.add_argument("--dest", type=Path, help="Thư mục nhận trên USB hoặc ổ cục bộ.")
    args = parser.parse_args()
    if args.command == "export" and args.all and args.dest is None:
        parser.error("--all dùng với --dest; đường truyền gửi từng phiên.")
    store = TranslationAudioStore(args.log_dir, read_only=True)
    try:
        if args.command == "list":
            list_sessions(store, args.serial, args.layout)
        elif args.all:
            for row in store.offline_sessions():
                if row["inputs"] or row["outputs"]:
                    export_session(store, row["id"], None, args.dest, args.work_dir, layout=args.layout)
        else:
            export_session(store, args.session, args.serial, args.dest, args.work_dir, ssh=args.ssh, layout=args.layout)
        return 0
    except (KeyError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        if isinstance(exc, KeyError):
            message = "Không tìm thấy phiên hoặc tệp WAV của lượt dịch."
        elif isinstance(exc, (OSError, sqlite3.Error)):
            message = "Không đọc hoặc ghi được dữ liệu. Kiểm tra ổ đĩa, dung lượng và quyền truy cập."
        else:
            message = str(exc)
        if args.serial:
            emit(args.serial, "ERROR", base64.b64encode(message.encode("utf-8")).decode("ascii"))
        else:
            print(message, file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
