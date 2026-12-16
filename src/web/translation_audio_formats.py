"""Human-readable exports and streaming sequence rendering for Translate recordings."""

import array
import csv
import io
import re
import struct
import sys
import wave
from datetime import datetime, timedelta, timezone
from zipfile import ZIP_DEFLATED, ZipFile

VIETNAM = timezone(timedelta(hours=7))
LAYOUTS = {"turns": "tung-cau", "sequence": "ca-chuoi", "both": "ca-hai"}
MODES = {"single": "tung-luot", "conversation": "hoi-thoai", "longform": "doan-dai", "batch": "hang-loat"}
PAIR = re.compile(r"([a-z]{2})\s*(_to_|-to-|to|2|->|=>|→|⇒|➜|<-|←|⇐|-)\s*([a-z]{2})", re.ASCII)
RUN = re.compile(r"[a-f0-9]{32}")
PAUSE_MS = 250


def recorded_at(epoch):
    return datetime.fromtimestamp(epoch, VIETNAM).isoformat(timespec="milliseconds")


def _stem(sid, epoch):
    stamp = datetime.fromtimestamp(epoch, VIETNAM).strftime("%Y%m%d_%H%M%S")
    return f"MediVoice_{stamp}_GMT7_{sid.rsplit('_', 1)[-1]}"


def direction_label(direction):
    match = PAIR.fullmatch((direction or "").strip().lower())
    if not match:
        return "auto"
    source, separator, target = match.groups()
    return f"{target}-{source}" if separator in ("<-", "←", "⇐") else f"{source}-{target}"


def export_stem(sid, epoch, layout, run=None, *, rows=()):
    tags = []
    if rows:
        directions = {direction_label(row["direction"]) for row in rows}
        modes = {row_mode(row) for row in rows}
        tags.append(next(iter(directions)) if len(directions) == 1 else "da-chieu")
        if len(modes) == 1 and modes <= MODES.keys():
            tags.append(MODES[next(iter(modes))])
        elif len(modes & MODES.keys()) > 1:
            tags.append("nhieu-che-do")
    context = "".join("_" + tag for tag in tags)
    scope = f"_run-{run}" if run else ""
    return f"{_stem(sid, epoch)}{context}{scope}_{LAYOUTS[layout]}"


def row_mode(row):
    if "mode" in row.keys() and row["mode"]:
        return row["mode"]
    return "single" if row["source"] == "typed" else "unknown"


def row_run(row):
    return row["run_id"] if "run_id" in row.keys() else None


def turn_filename(row, side):
    pair = direction_label(row["direction"])
    label = "vao" if side == "input" else "ra"
    return f"{_stem(row['session'], row['created'])}_TURN_{row['number']:04d}_{pair}_{label}.wav"


def _meta(path):
    try:
        with wave.open(str(path), "rb") as source:
            channels, width, rate, frames, compression, _ = source.getparams()
        if not (1 <= channels <= 32 and width in (1, 2, 3, 4) and 1 <= rate <= 192000
                and frames > 0 and compression == "NONE"):
            raise ValueError("unsupported PCM")
        return channels, width, rate, frames
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        raise ValueError(f"Không thể ghép {path.name} thành WAV PCM. Chọn xuất từng câu để lấy bản gốc.") from exc


def _mono(block, channels, width):
    if width == 1:
        values = [(byte - 128) << 8 for byte in block]
    elif width == 3:
        values = [int.from_bytes(block[i:i+3], "little", signed=True) >> 8 for i in range(0, len(block), 3)]
    else:
        values = array.array("h" if width == 2 else "i")
        values.frombytes(block)
        if sys.byteorder != "little":
            values.byteswap()
        if width == 4:
            values = [value >> 16 for value in values]
    if channels == 1:
        return values
    return [sum(values[i:i+channels]) // channels for i in range(0, len(values), channels)]


def _pcm_bytes(samples):
    data = array.array("h", samples)
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


def _append_pcm(member, path, params, output_rate):
    channels, width, rate, frames = params
    # Linear interpolation at the original or a higher sample rate. Keep only one
    # block and its last sample across reads, including at non-integer rate ratios.
    consumed = produced = 0
    previous = 0
    expected = (frames * output_rate + rate // 2) // rate
    with wave.open(str(path), "rb") as source:
        while consumed < frames:
            amount = min(4096, frames - consumed)
            chunk = source.readframes(amount)
            if len(chunk) != amount * width * channels:
                raise ValueError(f"WAV bị thiếu dữ liệu: {path.name}")
            if rate == output_rate:
                member.write(chunk if width == 2 and channels == 1 else _pcm_bytes(_mono(chunk, channels, width)))
            else:
                samples = _mono(chunk, channels, width)
                block = [previous, *samples]
                last = consumed + amount - 1
                limit = expected if last == frames - 1 else min(expected, last * output_rate // rate + 1)
                while produced < limit:
                    end = min(produced + 4096, limit)
                    batch = array.array("h")
                    for i in range(produced, end):
                        left, fraction = divmod(i * rate, output_rate)
                        at = left - consumed + 1
                        a = block[at]
                        b = block[min(at + 1, len(block) - 1)]
                        batch.append(a + (b - a) * fraction // output_rate)
                    if sys.byteorder != "little":
                        batch.byteswap()
                    member.write(batch.tobytes())
                    produced = end
                previous = samples[-1]
            consumed += amount
    return expected


def _sequence(archive, name, parts, manifest, side):
    # Plan the header up front so the WAV streams directly into the ZIP. ZIP members
    # are not seekable, and a large session should never need a second WAV on disk.
    meta = [_meta(path) for _, path in parts]
    rate = max(item[2] for item in meta)
    gap = (rate * PAUSE_MS + 500) // 1000
    sizes = [(frames * rate + source_rate // 2) // source_rate for _, _, source_rate, frames in meta]
    total = sum(sizes) + (len(parts) - 1) * gap
    if total > (0xffffffff - 36) // 2:
        raise ValueError("Chuỗi quá dài cho WAV RIFF. Chọn xuất từng câu hoặc chọn một lần chạy.")
    with archive.open(name, "w", force_zip64=True) as member:
        # RIFF/WAVE: 16-byte PCM fmt chunk followed by the sized mono PCM16 data chunk.
        member.write(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + 2 * total, b"WAVE", b"fmt ",
                                 16, 1, 1, rate, rate * 2, 2, 16, b"data", 2 * total))
        position = 0
        for index, ((turn, path), params) in enumerate(zip(parts, meta)):
            if index:
                member.write(b"\0\0" * gap)
                position += gap
            record = manifest[turn]
            record[f"{side}_sequence"] = name
            record[f"{side}_start_ms"] = round(1000 * position / rate, 3)
            position += _append_pcm(member, path, params, rate)
            record[f"{side}_end_ms"] = round(1000 * position / rate, 3)


def _table(columns, records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf-8-sig")


def write_export(sid, rows, files, target, layout, transcript, run):
    by_name = {name: path for path, name in files}
    first = min(r["created"] for r in rows)
    stem = export_stem(sid, first, layout, run, rows=rows)
    manifest = {}
    info = ["session", "id", "recorded_at", "direction", "mode", "run_id", "source", "status"]
    texts = ["source_text", "output_text"]
    side_columns = [f"{side}_{key}" for side in ("input", "output")
                    for key in ("available", "file", "sequence", "start_ms", "end_ms")]
    with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=3) as archive:
        archive.comment = stem.encode("ascii")
        for row in rows:
            turn = f"TURN_{row['number']:04d}"
            entry = dict(session=sid, id=turn, recorded_at=recorded_at(row["created"]), direction=row["direction"],
                         mode=row_mode(row), run_id=row_run(row) or "", source=row["source"], status=row["status"])
            if transcript:
                entry.update(source_text=row["asr_text"], output_text=row["translation"])
            manifest[turn] = entry
        for side, label in (("input", "vao"), ("output", "ra")):
            parts = []
            for row in rows:
                turn = f"TURN_{row['number']:04d}"
                local = by_name.get(f"{side}_audio/{turn}.wav")
                manifest[turn][f"{side}_available"] = bool(local)
                if local is not None:
                    parts.append((turn, local))
                    if layout in ("turns", "both"):
                        name = f"{side}_audio/{turn_filename(row, side)}"
                        archive.write(local, name)
                        manifest[turn][f"{side}_file"] = name
            if parts and layout in ("sequence", "both"):
                _sequence(archive, f"sequence/{stem}_{label}.wav", parts, manifest, side)
        archive.writestr("manifest.csv", _table(info + side_columns + (texts if transcript else []), manifest.values()))
        if transcript:
            archive.writestr("transcript.csv", _table(info + texts, manifest.values()))
            lines = [f"{r['id']} | {r['recorded_at']} | {r['direction']} | {r['mode']}\n"
                     f"Vào: {r['source_text']}\nRa: {r['output_text']}\n" for r in manifest.values()]
            archive.writestr("transcript.txt", ("\n".join(lines) + "\n").encode("utf-8"))
        archive.writestr("README.txt", (
            "Thời điểm được ghi theo UTC+07:00. Các lượt mang số TURN theo thứ tự ghi nhận.\n"
            "WAV từng lượt giữ nguyên nội dung tệp nguồn. Hai chuỗi âm thanh vào và ra ghép riêng theo số TURN.\n"
            "Giữa hai tệp có âm thanh cùng phía có 250 ms im lặng. Lượt thiếu tệp được bỏ qua ở phía tương ứng.\n"
            "WAV chuỗi dùng PCM 16-bit mono, lấy trung bình các kênh và dùng tần số cao nhất của mỗi phía.\n"
            "Các cột start_ms/end_ms trong manifest.csv là vị trí trong chuỗi của từng phía.\n"
        ).encode("utf-8"))
