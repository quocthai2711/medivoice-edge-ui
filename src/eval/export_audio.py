"""Export one completed MediVoice microphone or manifest session for the judges."""

from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path, PureWindowsPath
from zipfile import ZIP_DEFLATED, ZipFile


def _wav_file(folder: Path, turn_id: str) -> Path | None:
    path = folder / f"{turn_id}.wav"
    if path.is_symlink() or folder.is_symlink():
        raise ValueError(f"Liên kết tệp không hợp lệ: {path}")
    if not path.exists():
        return None
    with path.open("rb") as stream:
        header = stream.read(12)
    if header[:4] not in (b"RIFF", b"RF64", b"RIFX") or header[8:] != b"WAVE":
        raise ValueError(f"WAV không hợp lệ: {path.name}")
    return path


def export_session(session: Path, destination: Path) -> Path:
    """Write a new archive using result.csv as the list of turns to hand over."""
    session, destination = Path(session).resolve(), Path(destination).absolute()
    if destination.suffix.lower() != ".zip":
        raise ValueError("Tên file bàn giao cần có đuôi .zip.")
    result, log = session / "result.csv", session / "log.txt"
    if not all(p.is_file() and not p.is_symlink() for p in (result, log)):
        raise ValueError("Chọn đúng thư mục phiên có result.csv và log.txt.")
    results = result.read_bytes()
    reader = csv.DictReader(io.StringIO(results.decode("utf-8-sig"), newline=""))
    if not {"id", "status"}.issubset(reader.fieldnames or ()):
        raise ValueError("result.csv thiếu cột id hoặc status.")

    live = (session / "output_audio").is_dir()
    source_dir = session / "input_audio"
    translated_dir = session / ("output_audio" if live else "audio")
    inventory = io.StringIO(newline="")
    index = csv.writer(inventory, lineterminator="\n")
    index.writerow(("id", "status", "input_source", "input_file", "output_file"))
    files: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for row in reader:
        rid, status = row["id"] or "", row["status"] or ""
        if (not rid or re.search(r'[<>:"/\\|?*\x00-\x1f]', rid)
                or PureWindowsPath(f"{rid}.wav").is_reserved() or rid.casefold() in seen):
            raise ValueError(f"Mã lượt không hợp lệ hoặc bị trùng: {rid!r}")
        if status not in {"ok", "error", "empty", "unsupported", "timeout"}:
            raise ValueError(f"{rid}: trạng thái không hợp lệ.")
        seen.add(rid.casefold())
        src = _wav_file(source_dir, rid)
        dst = _wav_file(translated_dir, rid) if status == "ok" else None
        if status == "ok" and (src is None or dst is None):
            raise ValueError(f"{rid}: dòng ok thiếu WAV đầu vào hoặc đầu ra. Kiểm tra lại phiên.")
        src_name = f"input_audio/{rid}.wav" if src else ""
        dst_name = f"output_audio/{rid}.wav" if dst else ""
        if src:
            files.append((src, src_name))
        if dst:
            files.append((dst, dst_name))
        index.writerow((rid, status, "microphone" if live else "manifest", src_name, dst_name))
    if not seen:
        raise ValueError("Phiên chưa có lượt đã hoàn tất.")

    # Exclusive creation preserves earlier handovers and any user-selected file.
    with destination.open("xb") as stream:
        try:
            with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=3) as archive:
                archive.writestr("audio_index.csv", inventory.getvalue().encode("utf-8"))
                archive.writestr("result.csv", results)
                archive.write(log, "log.txt")
                archive.writestr("input_audio/", b"")
                archive.writestr("output_audio/", b"")
                for path, name in files:
                    archive.write(path, name)
        except BaseException:
            stream.close()
            destination.unlink(missing_ok=True)
            raise
    return destination


def _menu() -> int:
    print("MediVoice Edge · Audio Log\n1. Thu và dịch từ microphone\n2. Xuất ZIP âm thanh của một phiên")
    choice = input("Chọn 1 hoặc 2: ").strip()
    if choice == "1":
        from src.eval.ovac_eval import main as evaluate

        folder = input("Thư mục lưu [logs/eval]: ").strip().strip('"') or "logs/eval"
        direction = input("Chiều dịch [vi2en] hoặc en2vi: ").strip() or "vi2en"
        return evaluate(["--mic", folder, direction])
    if choice == "2":
        folder = input("Dán đường dẫn thư mục phiên có result.csv: ").strip().strip('"')
        if folder:
            return main([folder])
    return 2


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--menu"]:
        try:
            return _menu()
        except (EOFError, KeyboardInterrupt):
            return 130
    if len(args) not in (1, 2):
        print("Cách dùng: --export THU_MUC_PHIEN [FILE.zip]", file=sys.stderr)
        return 2
    folder = Path(args[0]).resolve()
    destination = Path(args[1]) if len(args) == 2 else folder.with_name(folder.name + "_audio.zip")
    try:
        print(f"Đã xuất hai nguồn âm thanh: {export_session(folder, destination)}")
        return 0
    except FileExistsError:
        print("File ZIP đã tồn tại. Chọn tên khác để giữ bản bàn giao trước.", file=sys.stderr)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Chưa xuất được: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
