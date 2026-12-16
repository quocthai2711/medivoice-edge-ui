"""Tải các phiên Phiên dịch đã lưu từ RB3 qua SSH trên mạng nội bộ."""
from __future__ import annotations

import argparse
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Công cụ lấy log cần Python 3.11 trở lên hoặc bộ Python kèm theo MediVoice.")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from receive_translation_logs import (
    BOARD_PY, HASH, HELPER, SESSION, IntegrityError, ReceiveError,
    add_layout_options, choose_layout, default_directory, parse_item, publish, verified_existing, verify_zip,
)

HOSTS = ("172.25.196.161", "10.42.0.1")


def native_ssh():
    # System32 is redirected to SysWOW64 in a 32-bit process.
    system = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    for folder in ("Sysnative", "System32"):
        ssh = system / folder / "OpenSSH" / "ssh.exe"
        if ssh.is_file():
            return str(ssh)
    raise ReceiveError("Windows chưa có OpenSSH Client.")


def connection(ssh, key, host):
    return [ssh, "-T", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
            "-o", "ForwardAgent=no", "-o", "StrictHostKeyChecking=yes",
            "-o", "HostKeyAlias=10.42.0.1", "-o", "ConnectTimeout=4",
            "-o", "ServerAliveInterval=8", "-o", "ServerAliveCountMax=3",
            "-i", str(key), "ubuntu@" + host, "exec", BOARD_PY, HELPER]


def parse_list(raw, tag):
    try:
        lines = [s.split() for s in raw.decode("ascii").splitlines()]
    except UnicodeError as exc:
        raise ReceiveError("Danh sách phiên trên RB3 sai định dạng.") from exc
    if len(lines) < 2 or any(row[:2] != ["MV1", tag] for row in lines):
        raise ReceiveError("Không nhận đủ danh sách phiên từ RB3.")
    count = str(len(lines) - 2)
    if lines[0][2:] != ["LIST", count] or lines[-1][2:] != ["ENDLIST", count]:
        raise ReceiveError("Số phiên nhận được không khớp.")
    records = [parse_item(row[2:]) for row in lines[1:-1]]
    if len({r.id for r in records}) != len(records):
        raise ReceiveError("RB3 trả về hai phiên cùng mã.")
    return records


def find_board(ssh, key, hosts, run=subprocess.run, *, layout=None):
    errors = []
    for host in hosts:
        argv = connection(ssh, key, host)
        tag = secrets.token_hex(8)
        try:
            command = [*argv, 'list', '--serial', tag]
            if layout:
                command.extend(['--layout', layout])
            result = run(command, capture_output=True, timeout=60, check=False)
        except subprocess.TimeoutExpired:
            errors.append(f"{host}: RB3 chưa phản hồi trong 60 giây.")
            continue
        if result.returncode == 0:
            return host, argv, parse_list(result.stdout, tag)
        reason = result.stderr.decode(errors="replace").strip()
        if result.returncode != 255:
            raise ReceiveError(f"RB3 ở {host}: {reason or 'Không đọc được danh sách. Kiểm tra bản cài trên bo.'}")
        errors.append(f"{host}: {reason}")
    raise ReceiveError("Chưa kết nối SSH được tới RB3. Nối cùng mạng LAN hoặc nối mạng USB-C.\n" + "\n".join(errors))


def receive(session, argv, directory, popen=subprocess.Popen, *, layout=None):
    existing = verified_existing(directory, session)
    if existing:
        print("Đã có và đã kiểm tra:", existing.name)
        return existing
    command = [*argv, 'export', '--session', session.id, '--ssh']
    if layout:
        command.extend(['--layout', layout])
    with popen(command,
               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as process:
        part = None
        try:
            stream = process.stdout
            header = stream.readline(240)
            fields = header.decode("ascii", errors="replace").split()
            if (not header.endswith(b"\n") or len(fields) != 5 or fields[:2] != ["MVNET1", session.id]
                    or not HASH.fullmatch(fields[2]) or not fields[3].isascii() or not fields[3].isdigit()
                    or not HASH.fullmatch(fields[4])):
                raise ReceiveError("Thiếu thông tin kiểm tra ZIP. Kiểm tra bản cài RB3 có hỗ trợ export --ssh.")
            revision, size, digest = fields[2], int(fields[3]), fields[4]
            if size <= 0 or shutil.disk_usage(directory).free < size:
                raise ReceiveError("Kích thước ZIP không hợp lệ hoặc ổ đĩa trên laptop không đủ trống.")
            received, last = 0, time.monotonic()
            with tempfile.NamedTemporaryFile(prefix=".rb3-net-", suffix=".part", dir=directory, delete=False) as file:
                part = Path(file.name)
                while received < size:
                    chunk = stream.read(min(1024 * 1024, size - received))
                    if not chunk:
                        raise IntegrityError("Kết nối ngắt trước khi nhận đủ ZIP.")
                    file.write(chunk)
                    received += len(chunk)
                    if time.monotonic() - last >= 3:
                        print(f"  {100 * received / size:.0f}% ({received / 1048576:.1f}/{size / 1048576:.1f} MiB)", flush=True)
                        last = time.monotonic()
                file.flush()
                os.fsync(file.fileno())
            if stream.read(1) or process.wait() != 0:
                raise IntegrityError("RB3 báo lỗi hoặc gửi thừa dữ liệu.")
            verify_zip(part, digest, size)
            return publish(part, directory, session.id, revision, digest)
        finally:
            if process.poll() is None:
                process.kill()
            if part is not None:
                part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=HOSTS, help="Chỉ thử địa chỉ đã chọn")
    add_layout_options(parser)
    parser.add_argument("--out", type=Path, default=default_directory())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--latest", action="store_true")
    mode.add_argument("--session")
    mode.add_argument("--all", action="store_true", help="Lấy mọi phiên mới hoặc thay đổi (mặc định)")
    parser.add_argument("--open", action="store_true", help="Mở thư mục tải xong")
    args = parser.parse_args()
    if args.choose_layout:
        args.layout = choose_layout()
    if args.session and not SESSION.fullmatch(args.session):
        parser.error("Mã phiên không hợp lệ.")
    key = Path.home() / ".ssh" / "medivoice_rb3"
    if not key.is_file():
        raise ReceiveError(f"Chưa tìm thấy khóa SSH của RB3 trên laptop: {key}")
    host, argv, sessions = find_board(native_ssh(), key, [args.host] if args.host else HOSTS, layout=args.layout)
    print(f"Đã kết nối RB3 qua {host}.")
    if args.list:
        for row in sessions:
            print(f"{row.id}   {row.turns} lượt   {row.inputs} WAV vào   {row.outputs} WAV ra")
        if not sessions:
            print("Chưa có phiên.")
        return
    selected = [r for r in sessions if (r.inputs or r.outputs) and (not args.session or r.id == args.session)]
    if args.session and not selected:
        raise ReceiveError("Mã phiên chưa có hoặc chưa có âm thanh.")
    if not selected:
        print("RB3 chưa có phiên chứa WAV.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for row in selected[:1] if args.latest else selected:
        print(f"{row.id} ({row.inputs} WAV vào, {row.outputs} WAV ra)", flush=True)
        print("ZIP đã xác minh:", receive(row, argv, args.out, layout=args.layout))
    if args.open:
        os.startfile(args.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, ReceiveError, KeyboardInterrupt) as exc:
        print(f"Chưa tải xong: {exc or 'Đã dừng.'}", file=sys.stderr)
        sys.exit(1)
