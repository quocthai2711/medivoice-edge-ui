"""Dump whisper-tiny language-ID shares P(vi | vi,en) for the user's recordings and the BTC samples,
to calibrate the dual-decode band of the ASR router.

    .venv\\Scripts\\python.exe scripts\\eval_lid_shares.py [--speaker bao]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.asr.router import PairSpeechRecognizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", default="bao")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "pipeline_config.yaml").read_text(encoding="utf-8"))["asr"]
    router = PairSpeechRecognizer(cfg, ROOT, threads=4)
    lid = router.lid()
    rows = []
    folder = ROOT / "data" / "user_recordings" / args.speaker
    for l in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        a, _ = sf.read(folder / r["wav"], dtype="float32")
        _, share = lid.detect_pair(a, ("vi", "en"))
        rows.append({"set": "user", "id": f"{r['id']}_t{r['take']}", "lang": r["lang"], "share_vi": share,
                     "seconds": round(len(a) / 16000, 2)})
    for sub, lang in (("vi_to_en", "vi"), ("en_to_vi", "en")):
        for p in sorted((ROOT / "data" / "phase3_sample" / "audio" / sub).glob("*.wav")):
            a, _ = sf.read(p, dtype="float32")
            _, share = lid.detect_pair(a, ("vi", "en"))
            rows.append({"set": "btc", "id": p.stem, "lang": lang, "share_vi": share, "seconds": round(len(a) / 16000, 2)})
    out = ROOT / "data" / "reports" / "user_voice" / "lid_shares.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print("written", out, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
