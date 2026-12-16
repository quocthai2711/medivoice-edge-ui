"""Organizer (BTC) sample sets for VI<->ZH and VI<->KO.

Raw layout downloaded from the organizers' Drive folders::

    data/phase3_sample/vi_ko/OneVoice_V_to_K_samples_180.xlsx
    data/phase3_sample/vi_ko/{Vie,Kor}_text/VK-0143.txt
    data/phase3_sample/vi_ko/{Vie,Kor}_voice/VK-0143.wav
    data/phase3_sample/vi_zh/... (prefix VM-, folders Vie_* / Man_*)

``convert_pair`` writes ``samples.jsonl`` (one row per id: vi, <tgt>, vi_audio, <tgt>_audio)
using the per-id text files, falling back to the spreadsheet when a text file is missing.
"""

from __future__ import annotations

import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SAMPLE_ROOT = ROOT / "data" / "phase3_sample"
PAIR_LAYOUT = {
    "vi_ko": {"other": "ko", "prefix": "VK", "folder": "Kor"},
    "vi_zh": {"other": "zh", "prefix": "VM", "folder": "Man"},
}
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx_rows(path: Path) -> list[list[str]]:
    """Minimal .xlsx reader (first sheet, cell text only) without openpyxl."""
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
        sheets = sorted(n for n in zf.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        root = ET.fromstring(zf.read(sheets[0]))
    rows: list[list[str]] = []
    for row in root.iter(f"{{{_NS['m']}}}row"):
        cells: dict[int, str] = {}
        for c in row.findall("m:c", _NS):
            ref = c.get("r", "")
            col = 0
            for ch in re.match(r"[A-Z]+", ref).group(0):
                col = col * 26 + (ord(ch) - 64)
            v = c.find("m:v", _NS)
            if c.get("t") == "s" and v is not None:
                val = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(f"{{{_NS['m']}}}t"))
            else:
                val = v.text if v is not None and v.text is not None else ""
            cells[col - 1] = val
        if cells:
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    return rows


def _read_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8-sig").strip()


def convert_pair(pair: str, base: Path = SAMPLE_ROOT) -> Path:
    lay = PAIR_LAYOUT[pair]
    other, prefix, folder = lay["other"], lay["prefix"], lay["folder"]
    d = base / pair
    sheet: dict[str, dict] = {}
    for xlsx in sorted(d.glob("*.xlsx")):
        rows = read_xlsx_rows(xlsx)
        header = [h.strip().lower() for h in rows[0]]
        for r in rows[1:]:
            rec = dict(zip(header, r))
            sid = next((v for v in r if re.fullmatch(rf"{prefix}-\d+", v.strip())), None)
            if sid:
                sheet[sid.strip()] = rec
    ids = {p.stem for p in (d / f"{folder}_text").glob(f"{prefix}-*.txt")}
    ids |= {p.stem for p in (d / "Vie_text").glob(f"{prefix}-*.txt")}
    ids |= set(sheet)
    out = d / "samples.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for sid in sorted(ids):
            vi = _read_text(d / "Vie_text" / f"{sid}.txt")
            tg = _read_text(d / f"{folder}_text" / f"{sid}.txt")
            rec = sheet.get(sid, {})
            if vi is None:
                vi = next((v for k, v in rec.items() if "vi" in k and v and not v.endswith(".wav")), None)
            if tg is None:
                tg = next((v for k, v in rec.items() if other in k or "kor" in k or "man" in k or "chin" in k), None)
            row = {
                "id": sid, "vi": vi, other: tg,
                "vi_audio": f"Vie_voice/{sid}.wav" if (d / "Vie_voice" / f"{sid}.wav").is_file() else None,
                f"{other}_audio": f"{folder}_voice/{sid}.wav" if (d / f"{folder}_voice" / f"{sid}.wav").is_file() else None,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def load_samples(pair: str, base: Path = SAMPLE_ROOT) -> list[dict]:
    path = base / pair / "samples.jsonl"
    if not path.is_file():
        convert_pair(pair, base)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("vi") and r.get(PAIR_LAYOUT[pair]["other"])]
