"""The tablet's stand-in for the laptop's src/desktop/model_manifest.py: only ROOT.

ROOT is the app's writable Python folder (MainActivity -> PyBridge sets MEDIVOICE_ROOT before
anything is imported): data/phrasebook/ (copied from the APK at start-up), data/learn_progress/
and data/health/ live under it, as they live under the repo root on the laptop.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("MEDIVOICE_ROOT", "."))
