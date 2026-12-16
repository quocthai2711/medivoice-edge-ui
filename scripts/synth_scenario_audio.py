"""Read a scenario's lines aloud with the app's own offline TTS voices (synthetic dry run).

Vietnamese lines use VieNeu (``.venv-tts`` + ``scripts/vieneu_tts_server.py``), English lines
use Piper (cori / john). One 16 kHz mono WAV per line, named so that sorting by name keeps the
script order, so the folder can be replayed through the real app with
``python -m src.web --mic-replay <dir>`` (see ``scripts/dryrun_scenario.py``).

Usage:
    .venv\\Scripts\\python.exe scripts\\synth_scenario_audio.py \\
        --scenario data\\scenarios\\inpatient_30m_150turns_ref.jsonl \\
        --out data\\reports\\scenario_eval\\dryrun_audio --first 1 --last 52

Synthetic voices are not human speech: numbers from a run on these files are a dry run of
the scoring chain, not a measurement of the live demo.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Speaker -> voice. VieNeu preset names (Vietnamese) and Piper models (English).
VI_VOICES = {"Y tá": "Ngọc Huyền", "Bác sĩ": "Hải Đăng"}
EN_VOICES = {
    "Bệnh nhân": "models/tts/en_US-john-medium.onnx",
    "Người nhà": "models/tts/en_GB-cori-high.onnx",
    "Bác sĩ hội chẩn": "models/tts/en_GB-cori-high.onnx",
}
VI_DEFAULT = "Ngọc Huyền"
EN_DEFAULT = "models/tts/en_GB-cori-high.onnx"


def load_lines(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for i, r in enumerate(rows, start=1):
        r.setdefault("turn_id", i)
    return rows


class VieNeu:
    """The app's VieNeu TTS server (stdin JSON lines in, float32 chunks out)."""

    def __init__(self) -> None:
        py = REPO / ".venv-tts" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.proc = subprocess.Popen(
            [str(py), str(REPO / "scripts" / "vieneu_tts_server.py")],
            cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        self.sr = int(self._header()["sample_rate"])

    def _header(self) -> dict:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("VieNeu TTS server exited")
            try:
                return json.loads(line.decode("utf-8"))
            except ValueError:
                continue

    def say(self, text: str, voice: str) -> np.ndarray:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write((json.dumps({"id": 1, "text": text, "voice": voice}) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        pieces = []
        while True:
            h = self._header()
            if h.get("type") == "chunk":
                pieces.append(np.frombuffer(self.proc.stdout.read(4 * int(h["samples"])), dtype="<f4"))
            elif h.get("type") in ("end", "error"):
                break
        return np.concatenate(pieces) if pieces else np.zeros(1, np.float32)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="data/scenarios/inpatient_30m_150turns_ref.jsonl")
    ap.add_argument("--out", default="data/reports/scenario_eval/dryrun_audio")
    ap.add_argument("--first", type=int, default=1, help="first turn_id (inclusive)")
    ap.add_argument("--last", type=int, default=52, help="last turn_id (inclusive)")
    args = ap.parse_args(argv)

    import librosa
    import soundfile as sf

    rows = [r for r in load_lines(REPO / args.scenario) if args.first <= int(r["turn_id"]) <= args.last]
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.wav"):
        old.unlink()

    manifest: list[dict] = []
    vi_rows = [r for r in rows if r.get("source_lang", r.get("lang")) == "vi"]
    en_rows = [r for r in rows if r.get("source_lang", r.get("lang")) != "vi"]

    def save(r: dict, audio: np.ndarray, sr: int, voice: str) -> None:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000)
        peak = float(np.max(np.abs(audio))) or 1.0
        audio = (audio / peak * 0.8).astype(np.float32)
        lang = r.get("source_lang", r.get("lang"))
        name = f"T{int(r['turn_id']):03d}_{lang}.wav"
        sf.write(str(out / name), audio, 16000)
        manifest.append({"turn_id": int(r["turn_id"]), "file": name, "lang": lang, "voice": voice,
                         "seconds": round(audio.size / 16000, 2), "text": r.get("source_text", r.get("text"))})

    if vi_rows:
        tts = VieNeu()
        try:
            for r in vi_rows:
                voice = VI_VOICES.get(r.get("speaker", ""), VI_DEFAULT)
                save(r, tts.say(r["source_text"], voice), tts.sr, voice)
                print(f"vi T{int(r['turn_id']):03d} {voice}", flush=True)
        finally:
            tts.close()
    if en_rows:
        from piper import PiperVoice

        loaded: dict[str, PiperVoice] = {}
        for r in en_rows:
            model = EN_VOICES.get(r.get("speaker", ""), EN_DEFAULT)
            if model not in loaded:
                loaded[model] = PiperVoice.load(str(REPO / model))
            voice = loaded[model]
            audio = np.concatenate([c.audio_float_array for c in voice.synthesize(r["source_text"])])
            save(r, audio, voice.config.sample_rate, Path(model).stem)
            print(f"en T{int(r['turn_id']):03d} {Path(model).stem}", flush=True)

    manifest.sort(key=lambda m: m["turn_id"])
    (out / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n", encoding="utf-8"
    )
    total = sum(m["seconds"] for m in manifest)
    print(f"wrote {len(manifest)} WAVs ({total / 60:.1f} min of speech) to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
