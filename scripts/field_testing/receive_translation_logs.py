"""Copy MediVoice session ZIPs from the RB3 UART to this laptop, without network access."""
from __future__ import annotations

import argparse
import base64
import binascii
import ctypes
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile


SESSION = re.compile(r"session_\d{8}_\d{6}_[a-f0-9]{12}\Z")
HASH = re.compile(r"[a-f0-9]{64}\Z")
PORT = re.compile(r"COM[1-9][0-9]{0,3}\Z", re.I)
ESCAPES = re.compile(rb"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
PROMPT = re.compile(rb"(?:^|[\r\n])ubuntu@[a-zA-Z0-9._-]+:(?:~|/)[a-zA-Z0-9_./~+%-]*\$ \Z")
LOGIN = re.compile(rb"(?:login:|password:)\s*\Z", re.I)
BOARD_PY = "/home/ubuntu/medivoice/.venv/bin/python"
HELPER = "/home/ubuntu/medivoice/scripts/field_testing/export_translation_offline.py"
CHUNK = 384
LAYOUTS = ('turns', 'sequence', 'both')
FRIENDLY = re.compile(r'MediVoice_[A-Za-z0-9_+-]{5,145}\Z')


class ReceiveError(Exception):
    """An actionable transport, protocol or verification failure."""


class IntegrityError(ReceiveError):
    """A transfer finished, but the archive cannot be accepted."""


class WindowsSerial:
    """Exclusive Win32 COM handle, 115200 8N1, no handshake and no DTR/RTS reset."""
    def __init__(self, port: str):
        if os.name != "nt":
            raise ReceiveError("Công cụ COM cần chạy trên laptop Windows.")
        if not PORT.fullmatch(port):
            raise ReceiveError("Tên cổng cần có dạng COM3.")
        from ctypes import wintypes as w

        class DCB(ctypes.Structure):
            _fields_ = [("length", w.DWORD), ("baud", w.DWORD), ("flags", w.DWORD),
                        ("reserved", w.WORD), ("xon_limit", w.WORD), ("xoff_limit", w.WORD),
                        ("bits", w.BYTE), ("parity", w.BYTE), ("stop", w.BYTE),
                        ("xon", ctypes.c_char), ("xoff", ctypes.c_char), ("error", ctypes.c_char),
                        ("eof", ctypes.c_char), ("event", ctypes.c_char), ("reserved1", w.WORD)]

        class Timeouts(ctypes.Structure):
            _fields_ = [(n, w.DWORD) for n in ("interval", "read_mult", "read_ms", "write_mult", "write_ms")]

        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        def function(name, result, *args):
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = args, result
            return fn
        open_port = function("CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE)
        self._close = function("CloseHandle", w.BOOL, w.HANDLE)
        get_state = function("GetCommState", w.BOOL, w.HANDLE, ctypes.POINTER(DCB))
        set_state = function("SetCommState", w.BOOL, w.HANDLE, ctypes.POINTER(DCB))
        set_timeouts = function("SetCommTimeouts", w.BOOL, w.HANDLE, ctypes.POINTER(Timeouts))
        setup = function("SetupComm", w.BOOL, w.HANDLE, w.DWORD, w.DWORD)
        buffer_args = (w.HANDLE, w.LPVOID, w.DWORD, ctypes.POINTER(w.DWORD), w.LPVOID)
        self._read = function("ReadFile", w.BOOL, *buffer_args)
        self._write = function("WriteFile", w.BOOL, *buffer_args)
        self.handle = open_port("\\\\.\\" + port.upper(), 0xC0000000, 0, None, 3, 0, None)
        if self.handle == ctypes.c_void_p(-1).value:
            error = ctypes.get_last_error()
            raise ReceiveError(f"Không mở được {port} (Windows {error}). Kiểm tra cáp Prolific và đóng PuTTY nếu đang giữ cổng.")
        try:
            setup(self.handle, 1024 * 1024, 4096)
            state = DCB()
            state.length = ctypes.sizeof(state)
            self.check(get_state(self.handle, ctypes.byref(state)))
            state.baud, state.bits, state.parity, state.stop, state.flags = 115200, 8, 0, 0, 1
            self.check(set_state(self.handle, ctypes.byref(state)))
            self.check(set_timeouts(self.handle, ctypes.byref(Timeouts(0xFFFFFFFF, 0, 0, 0, 3000))))
            self.buffer = ctypes.create_string_buffer(65536)
            self.count = w.DWORD()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(success):
        if not success:
            raise ctypes.WinError(ctypes.get_last_error())

    def read(self) -> bytes:
        self.check(self._read(self.handle, self.buffer, len(self.buffer), ctypes.byref(self.count), None))
        return self.buffer.raw[:self.count.value] if self.count.value else b""

    def write(self, data: bytes):
        buf = ctypes.create_string_buffer(data)
        self.check(self._write(self.handle, buf, len(data), ctypes.byref(self.count), None))
        if self.count.value != len(data):
            raise ReceiveError("Cổng COM chưa ghi hết lệnh.")

    def close(self):
        self._close(self.handle)


class Console:
    def __init__(self, serial, prepare_timeout=600, layout=None):
        self.serial = serial
        self.buffer = bytearray()
        self.prepare_timeout = prepare_timeout
        if layout is not None and layout not in LAYOUTS:
            raise ReceiveError('Kiểu xuất không hợp lệ.')
        self.layout = layout

    def idle_prompt(self):
        # Read pending output. Ctrl+L redraws a Bash line without submitting it.
        observed = bytes(self.buffer)
        self.buffer.clear()
        deadline = time.monotonic() + 0.45
        while time.monotonic() < deadline:
            observed = (observed + self.serial.read())[-4096:]
            time.sleep(0.02)
        clean = ESCAPES.sub(b"", observed)
        if LOGIN.search(clean):
            raise ReceiveError("UART đang chờ đăng nhập. Đăng nhập ubuntu bằng PuTTY, để trống dòng lệnh, rồi đóng PuTTY.")
        if clean.strip() and not PROMPT.search(clean):
            raise ReceiveError("UART đang có dữ liệu hoặc dòng lệnh chưa trống. Chờ dấu nhắc ubuntu rồi chạy lại.")
        self.serial.write(b"\x0c")
        redraw = b""
        last_data = time.monotonic()
        deadline = last_data + 3
        while time.monotonic() < deadline:
            chunk = self.serial.read()
            if chunk:
                redraw = (redraw + chunk)[-4096:]
                last_data = time.monotonic()
            elif time.monotonic() - last_data >= 0.15 and PROMPT.search(ESCAPES.sub(b"", redraw)):
                return
            time.sleep(0.015)
        raise ReceiveError("Chưa xác nhận được dấu nhắc Bash trống của ubuntu. Kiểm tra PuTTY 115200 8N1, rồi đóng PuTTY.")

    def record(self, nonce: str, timeout: float) -> list[str]:
        prefix = f"MV1 {nonce} ".encode("ascii")
        finished = f"MVSH {nonce} ".encode("ascii")
        deadline = time.monotonic() + timeout
        while True:
            end = self.buffer.find(b"\n")
            if end != -1:
                line = bytes(self.buffer[:end]).strip(b"\r")
                del self.buffer[:end+1]
                # Bash can leave its bracketed-paste-off sequence or terminal redraw on
                # the first exporter line. The command echo never contains this token.
                if not line.startswith(prefix):
                    at = line.find(prefix)
                    if at >= 0:
                        line = line[at:]
                if line.startswith(finished):
                    if line == finished + b"0":
                        raise IntegrityError("Thiếu khung kết thúc UART dù trình xuất đã chạy xong.")
                    raise ReceiveError("Chương trình xuất trên RB3 đã thoát trước khi gửi đủ dữ liệu. Kiểm tra bản cập nhật trên bo.")
                if not line.startswith(prefix):
                    continue
                try:
                    fields = line[len(prefix):].decode("ascii").split()
                except UnicodeError:
                    return ["DAMAGED"]  # Allow the receiver to drain an incomplete transfer.
                if fields[:1] == ["ERROR"]:
                    try:
                        detail = base64.b64decode(fields[1], validate=True).decode("utf-8")
                    except (IndexError, ValueError, UnicodeError):
                        detail = "Lỗi từ trình xuất trên bo."
                    raise ReceiveError(detail)
                return fields
            if len(self.buffer) > 131072:
                raise IntegrityError("Mất ranh giới bản ghi UART.")
            if time.monotonic() >= deadline:
                raise ReceiveError("Quá thời gian chờ RB3. Kiểm tra cáp và trạng thái bo.")
            chunk = self.serial.read()
            if chunk:
                self.buffer.extend(chunk)
            else:
                time.sleep(0.01)

    def start(self, session=None) -> str:
        if session is not None and not SESSION.fullmatch(session):
            raise ReceiveError("Mã phiên không hợp lệ.")
        self.idle_prompt()
        nonce = secrets.token_hex(12)
        action = f"export --session {session}" if session else "list"
        if self.layout:
            action += ' --layout ' + self.layout
        command = f"printf '\\n'; {BOARD_PY} -u {HELPER} {action} --serial {nonce}; printf '\\nMVSH %s %d\\n' {nonce} \"$?\"\r"
        self.serial.write(command.encode("ascii"))
        return nonce

    def finished(self, nonce: str):
        # Consume the shell's exit marker; leave the next prompt for the next idle check.
        marker = f"MVSH {nonce} ".encode()
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            end = self.buffer.find(b"\n")
            if end >= 0:
                line = bytes(self.buffer[:end]).strip(b"\r")
                del self.buffer[:end+1]
                if line.startswith(marker):
                    if line != marker + b"0":
                        raise ReceiveError("Trình xuất trả mã lỗi trên bo.")
                    return
                continue
            self.buffer.extend(self.serial.read())
            time.sleep(0.01)
        raise ReceiveError("Không xác nhận được trình xuất đã kết thúc. Kiểm tra cổng UART.")


@dataclass(frozen=True)
class Session:
    id: str
    turns: int
    inputs: int
    outputs: int
    revision: str


def parse_item(fields: list[str]) -> Session:
    if (len(fields) != 6 or fields[0] != "ITEM" or not SESSION.fullmatch(fields[1])
            or not all(i.isascii() and i.isdigit() for i in fields[2:5]) or not HASH.fullmatch(fields[5])):
        raise ReceiveError("Thông tin phiên trả về không hợp lệ.")
    return Session(fields[1], *map(int, fields[2:5]), fields[5])


def sessions(console) -> list[Session]:
    nonce = console.start()
    data = console.record(nonce, console.prepare_timeout)
    if len(data) != 2 or data[0] != "LIST" or not data[1].isdigit():
        kind = data[0] if data and data[0] in {"ITEM", "ENDLIST", "BEGIN", "END", "DATA", "DAMAGED"} else "?"
        raise ReceiveError(f"RB3 trả danh sách phiên sai định dạng (khung đầu {kind}, {len(data)} trường).")
    found = []
    seen = set()
    for _ in range(int(data[1])):
        row = parse_item(console.record(nonce, 30))
        if row.id in seen:
            raise ReceiveError("Danh sách có phiên trùng mã.")
        seen.add(row.id)
        found.append(row)
    if console.record(nonce, 30) != ["ENDLIST", str(len(found))]:
        raise ReceiveError("Danh sách phiên bị thiếu.")
    console.finished(nonce)
    return found


def disk_path(path: Path) -> Path:
    """Use the Windows Unicode namespace for the long, fully verified archive filenames."""
    if os.name != "nt":
        return path
    name = str(path.absolute())
    if name.startswith("\\\\?\\"):
        return Path(name)
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def verified_existing(directory: Path, session: Session) -> Path | None:
    record = directory / '.medivoice-recus' / f'{session.id}--{session.revision}.json'
    if record.is_file():
        try:
            receipt = json.loads(record.read_text(encoding='utf-8'))
            name, checksum = receipt['file'], receipt['sha256']
            if isinstance(name, str) and name.endswith('.zip') and FRIENDLY.fullmatch(name[:-4]) and HASH.fullmatch(checksum):
                local = directory / name
                with local.open('rb') as reader:
                    if hashlib.file_digest(reader, 'sha256').hexdigest() == checksum:
                        return local
        except (OSError, ValueError, KeyError, TypeError):
            pass
    for path in disk_path(directory).glob(f"{session.id}--{session.revision}--*.zip"):
        checksum = path.stem.rsplit("--", 1)[-1].split(".")[0]
        if HASH.fullmatch(checksum) and path.is_file():
            with path.open("rb") as reader:
                if hashlib.file_digest(reader, "sha256").hexdigest() == checksum:
                    return directory / path.name
    return None


def publish(part: Path, directory: Path, session: str, revision: str, digest: str) -> Path:
    if not SESSION.fullmatch(session) or not HASH.fullmatch(revision) or not HASH.fullmatch(digest):
        raise ReceiveError("Tên phiên hoặc mã kiểm tra tệp không hợp lệ.")
    with ZipFile(disk_path(part)) as archive:
        rich = 'manifest.csv' in archive.namelist()
        stem = archive.comment.decode('ascii') if rich else f"{session}--{revision}--{digest}"
    if rich and not FRIENDLY.fullmatch(stem):
        raise IntegrityError('Tên gói xuất từ RB3 không hợp lệ.')
    suffix = 0
    while True:
        name = stem if not suffix else (f'{stem}__v{suffix + 1}' if rich else f"{stem}.{suffix}")
        target = disk_path(directory / (name + ".zip"))
        try:
            if os.name == "nt":
                os.rename(disk_path(part), target)  # Win32 refuses to replace an existing file.
            else:
                os.link(part, target)
            break
        except FileExistsError:
            with target.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == digest:
                    break
            suffix += 1
    if rich:
        receipts = directory / '.medivoice-recus'
        receipts.mkdir(exist_ok=True)
        receipt_path = receipts / f'{session}--{revision}.json'
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=receipts, delete=False) as tmp:
            json.dump({'file': target.name, 'sha256': digest}, tmp)
        try:
            os.replace(tmp.name, receipt_path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return directory / target.name


def verify_zip(path: Path, expected_sha256: str, expected_size: int):
    """Validate the actual on-disk bytes from either local transport before publishing."""
    path = disk_path(path)
    if path.stat().st_size != expected_size:
        raise IntegrityError("Độ dài ZIP trên laptop không khớp.")
    with path.open("rb") as reader:
        if hashlib.file_digest(reader, "sha256").hexdigest() != expected_sha256:
            raise IntegrityError("SHA-256 của ZIP trên laptop không khớp.")
    try:
        with ZipFile(path) as archive:
            if archive.testzip() or not {'audio_index.csv', 'manifest.csv'}.intersection(archive.namelist()):
                raise IntegrityError("ZIP có lỗi CRC hoặc thiếu bảng đối chiếu âm thanh.")
    except BadZipFile as exc:
        raise IntegrityError("Tệp đã nhận không phải ZIP hợp lệ.") from exc


def receive(console, session: Session, directory: Path) -> Path:
    nonce = console.start(session.id)
    head = console.record(nonce, console.prepare_timeout)
    if (len(head) != 5 or head[:2] != ["BEGIN", session.id] or not head[2].isdigit()
            or not HASH.fullmatch(head[3]) or not HASH.fullmatch(head[4])):
        raise ReceiveError("RB3 trả thông tin ZIP sai định dạng.")
    total, expected, revision = int(head[2]), head[3], head[4]
    size, count = 0, 0
    error = "" if total and shutil.disk_usage(directory).free >= total else "ZIP rỗng hoặc laptop không đủ chỗ trống."
    started = last = time.monotonic()
    print(f"  {session.id} · {total:,} byte, đang nhận qua UART…", flush=True)
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".mv-recv-", suffix=".part", delete=False) as temp:
        part = Path(temp.name)
    try:
        with part.open("wb") as out:
            while True:
                row = console.record(nonce, 40)
                if row[:1] == ["END"]:
                    if row != ["END", str(count)]:
                        error = error or "Sai tổng số khối UART."
                    break
                if error:
                    continue  # Drain to END before retry; never interrupt the board.
                try:
                    if len(row) != 3 or row[:2] != ["DATA", str(count)]:
                        raise ValueError
                    block = base64.b64decode(row[2], validate=True)
                    if len(block) != min(CHUNK, total-size) or not block:
                        raise ValueError
                    out.write(block)
                    size += len(block)
                    count += 1
                except (binascii.Error, ValueError):
                    error = "Mất hoặc sai thứ tự một khối UART."
                except OSError as exc:
                    error = f"Không ghi được tệp trên laptop ({exc})."
                now = time.monotonic()
                if now-last >= 10:
                    print(f"  {100*size/total:.1f}% · {size//1024:,} / {total//1024:,} KiB · {size/(now-started)/1024:.1f} KiB/s", flush=True)
                    last = now
        console.finished(nonce)
        if error or size != total:
            raise IntegrityError(error or "Độ dài hoặc SHA-256 của ZIP không khớp.")
        verify_zip(part, expected, total)
        return publish(part, directory, session.id, revision, expected)
    finally:
        part.unlink(missing_ok=True)


def default_directory() -> Path:
    known = Path(r"D:\QBao projects\Onevoice")
    base = known if known.is_dir() else Path.home() / "Documents" / "MediVoice"
    return base / "Field_Testing_Logs"


def add_layout_options(parser):
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument('--layout', choices=LAYOUTS, default='both', help='turns: từng câu; sequence: cả chuỗi; both: cả hai (mặc định).')
    choices.add_argument('--choose-layout', action='store_true', help='Chọn kiểu xuất bằng bàn phím.')


def choose_layout():
    print('1. Từng câu     2. Cả chuỗi     3. Cả hai')
    options = {'1':'turns', '2':'sequence', '3':'both', '':'both'}
    while True:
        choice = input('Chọn kiểu xuất (Enter để tải cả hai): ').strip()
        if choice in options:
            return options[choice]
        print('Nhập 1, 2 hoặc 3.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    add_layout_options(parser)
    parser.add_argument("--out", type=Path, default=default_directory())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--latest", action="store_true")
    mode.add_argument("--all", action="store_true", help="Nhận mọi phiên mới hoặc có thay đổi (mặc định).")
    mode.add_argument("--session")
    parser.add_argument("--open", action="store_true", help="Mở thư mục đích khi hoàn tất.")
    args = parser.parse_args(argv)
    if args.choose_layout:
        args.layout = choose_layout()
    if args.session and not SESSION.fullmatch(args.session):
        parser.error("Mã phiên không hợp lệ.")
    target = args.out.expanduser().resolve()
    serial = WindowsSerial(args.port)
    try:
        console = Console(serial, layout=args.layout)
        rows = sessions(console)
        print(f"{len(rows)} phiên trên RB3.")
        if args.list:
            for row in rows:
                print(f"{row.id} · {row.turns} lượt · {row.inputs} WAV vào · {row.outputs} WAV ra")
            return
        if args.session:
            rows = [row for row in rows if row.id == args.session]
            if not rows:
                raise ReceiveError("Không tìm thấy phiên đã chọn.")
        rows = [row for row in rows if row.inputs or row.outputs]
        if args.latest:
            rows = rows[:1]
        target.mkdir(parents=True, exist_ok=True)
        for row in rows:
            path = verified_existing(target, row)
            if path:
                print(f"Đã có bản trùng SHA-256: {path}")
                continue
            for attempt in range(3):
                try:
                    path = receive(console, row, target)
                    print(f"Đã nhận và kiểm tra SHA-256: {path}")
                    break
                except IntegrityError as exc:
                    if attempt == 2:
                        raise
                    print(f"{exc} Đang nhận lại phiên (lần {attempt+2}/3).", flush=True)
        print(f"Thư mục ZIP trên laptop: {target}")
        if args.open:
            os.startfile(target)
    finally:
        serial.close()


if __name__ == "__main__":
    try:
        main()
    except (ReceiveError, OSError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Đã dừng nhận trên laptop. Chờ RB3 gửi xong trước khi chạy lại.", file=sys.stderr)
        sys.exit(130)
