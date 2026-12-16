# data/health — sources and licenses

| Path | What | Source / license |
|---|---|---|
| `samples/synth_0*.jpg`, `samples/labels.jsonl` | 6 synthetic BP-monitor photos used as test fixtures | Rendered by `src/health/synth_lcd.py` (dev seed 99). Our own work, same license as this repo. No brand names, no real device artwork. |
| `real_photos.jsonl` | Manifest of 91 Wikimedia Commons photos of blood-pressure monitors; 25 have a readable digital display and our manual label (`"eval": true`), split into `dev` (9, tuned on) and `heldout` (16, final numbers only) | Each line records the Commons page, author and license (CC0, public domain, CC BY 2.0/3.0/4.0, CC BY-SA 2.0/3.0/4.0, one CeCILL). Images are **not** stored in the repo; `python -m src.health.fetch_real --out <dir>` downloads the 1280-px thumbnails for local evaluation only. Attribution: see the `author`, `license` and `page` fields. Excluded photos carry a `note` saying why. |
| (downloaded, not stored) HF `chakibmed/bp-monitor-seven-segment`, config `readings` | 55 real photos of one home monitor's backlit LCD (53 app display crops at 160 px, 2 full photos), labelled SYS / DIA / PULSE by the person measured | MIT license, <https://huggingface.co/datasets/chakibmed/bp-monitor-seven-segment>. We keep its own split: its `dev` (29) joins our dev set, its `test` (26) joins our held-out set. Fetched by the same `fetch_real` command. |
| `health_station.sqlite3` (runtime, git-ignored) | The station's own readings | Created on the device; never committed (`.gitignore` here). |

Model used by the reader (not data, listed for completeness): `models/health/ppocrv4_rec.onnx` =
PaddleOCR PP-OCRv4 text recogniser (Apache-2.0), the ONNX export shipped in RapidOCR
(`rapidocr-onnxruntime`, Apache-2.0), sha256 `48fc40f2…683b`, 10.9 MB, git-ignored like all of
`models/`.

Labels for the Commons photos were read by eye from the photos (SYS / DIA / PULSE as displayed);
photos whose pulse or display could not be read with certainty were excluded rather than guessed.

Not used: the Oxford "bp_bg_meters" dataset (Finnegan et al., J Med Eng Technol 2019) — the download
link (cameralab.eng.ox.ac.uk/data/bp_bg_meters.zip) redirects to a homepage and the page gives no
license, only a citation request. Roboflow Universe BP-monitor sets need an account to download and
mostly show no license. Kaggle was not searched (account needed to download).
