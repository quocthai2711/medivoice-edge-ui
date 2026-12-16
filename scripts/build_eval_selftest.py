"""Build OVAC eval-mode input folders from the organizers' sample data (observe data).

    python scripts/build_eval_selftest.py <out_root>

Creates, per language pair, ``<out_root>/<pair>/input/manifest.csv`` + ``audio/<id>.wav``
(PCM 16-bit mono 16 kHz, as the guide's ffmpeg command produces) and ``refs.jsonl``
(source text and reference translation per id, used only for scoring, never by the app).
Ids follow the guide (letters, digits, underscore): VE-0037 -> VE_0037.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[1]
S = REPO / "data" / "phase3_sample"


def to16k(src: Path, dst: Path) -> None:
    audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g)
    mono = np.clip(mono, -1.0, 1.0)
    sf.write(str(dst), mono.astype(np.float32), 16000, subtype="PCM_16", format="WAV")


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build(out: Path, name: str, items: list[tuple[str, Path, str, str, str]]) -> None:
    inp = out / name / "input"
    (inp / "audio").mkdir(parents=True, exist_ok=True)
    refs = []
    with open(inp / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "audio", "direction"])
        for rid, wav, direction, src_text, ref in items:
            to16k(wav, inp / "audio" / f"{rid}.wav")
            w.writerow([rid, f"audio/{rid}.wav", direction])
            refs.append({"id": rid, "direction": direction, "source": src_text, "ref": ref})
    (out / name / "refs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refs), encoding="utf-8")
    print(name, len(items))


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    vien = []
    for r in jl(S / "vi_to_en_samples_100.jsonl"):
        vien.append((r["id"].replace("-", "_"), S / "audio" / "vi_to_en" / r["audio_filename"], "vi2en", r["vi"], r["en_ref"]))
    for r in jl(S / "en_to_vi_samples_100_official.jsonl"):
        vien.append((r["id"].replace("-", "_"), S / "audio" / "en_to_vi" / r["audio_filename"], "en2vi", r["en"], r["vi_ref"]))
    build(out, "vi_en", vien)
    for lang, folder in (("zh", "vi_zh"), ("ko", "vi_ko")):
        rows = jl(S / folder / "samples.jsonl")
        items = []
        for r in rows:
            rid = r["id"].replace("-", "_")
            items.append((f"{rid}_V", S / folder / r["vi_audio"], f"vi2{lang}", r["vi"], r[lang]))
        for r in rows:
            rid = r["id"].replace("-", "_")
            items.append((f"{rid}_{lang.upper()}", S / folder / r[f"{lang}_audio"], f"{lang}2vi", r[lang], r["vi"]))
        build(out, f"vi_{lang}", items)


if __name__ == "__main__":
    main()
