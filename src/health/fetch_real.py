"""Download the openly licensed real BP-monitor photos used for evaluation.

Two sources, both recorded in data/health/SOURCES.md; nothing is committed:

* Wikimedia Commons photos listed in data/health/real_photos.jsonl (author, license,
  page, our manual label, split). 1280-px thumbnails are fetched.
* Hugging Face dataset chakibmed/bp-monitor-seven-segment (MIT), config "readings":
  its own dev / test split (one monitor, mostly 160-px display crops).

Layout written to --out:
    <out>/dev/       Commons "dev" photos + HF dev       -> tuned on
    <out>/heldout/   Commons "heldout" photos + HF test  -> only for final numbers
each with labels.jsonl for `python -m src.health.eval_ocr --real <out>/heldout`.

    .venv\\Scripts\\python.exe -m src.health.fetch_real --out "D:\\QBao projects\\_tmp\\health_real_eval"

Development-time tool only; the app never downloads anything.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[2] / "data" / "health" / "real_photos.jsonl"
UA = {"User-Agent": "MediVoiceEdge-eval/0.2 (offline OCR evaluation)"}
HF_REPO = "chakibmed/bp-monitor-seven-segment"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/readings"


def _get(url: str, tries: int = 5) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            time.sleep(15 * (k + 1))
    raise RuntimeError("unreachable")


def thumb_url(title: str, width: int = 1280) -> str:
    q = urllib.parse.urlencode({"action": "query", "titles": title, "prop": "imageinfo", "iiprop": "url",
                                "iiurlwidth": width, "format": "json"})
    pages = json.loads(_get("https://commons.wikimedia.org/w/api.php?" + q))["query"]["pages"]
    info = next(iter(pages.values()))["imageinfo"][0]
    return info.get("thumburl") or info["url"]


def _is_image(b: bytes) -> bool:
    return b[:3] == b"\xff\xd8\xff" or b[:8] == b"\x89PNG\r\n\x1a\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-hf", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    labels: dict[str, list] = {"dev": [], "heldout": []}
    for split in labels:
        (out / split).mkdir(parents=True, exist_ok=True)

    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not item.get("eval"):
            continue
        split = item.get("split", "dev")
        dest = out / split / item["file"]
        if not dest.exists():
            data = _get(item.get("thumb") or thumb_url(item["title"]))
            if not _is_image(data):
                raise SystemExit(f"{item['file']}: not an image")
            dest.write_bytes(data)
            time.sleep(1.0)
        labels[split].append({"file": item["file"], "systolic": item["systolic"], "diastolic": item["diastolic"],
                              "pulse": item["pulse"], "source": "commons", "note": item.get("note", "")})

    if not args.no_hf:
        for hf_split, split in (("dev", "dev"), ("test", "heldout")):
            meta = _get(f"{HF_BASE}/{hf_split}/metadata.csv").decode("utf-8")
            for row in csv.DictReader(io.StringIO(meta)):
                name = "hf_" + row["file_name"]
                dest = out / split / name
                if not dest.exists():
                    data = _get(f"{HF_BASE}/{hf_split}/{row['file_name']}")
                    if not _is_image(data):
                        raise SystemExit(f"{name}: not an image")
                    dest.write_bytes(data)
                labels[split].append({"file": name, "systolic": int(row["systolic"]),
                                      "diastolic": int(row["diastolic"]), "pulse": int(row["pulse"]),
                                      "source": "hf:" + HF_REPO, "note": row.get("image_kind", "")})

    for split, rows in labels.items():
        (out / split / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"{split}: {len(rows)} labelled photos -> {out / split / 'labels.jsonl'}")


if __name__ == "__main__":
    main()
