"""Write ASR hotword lists from the drug lexicon.

  .venv\\Scripts\\python.exe -m src.pipeline.medical_terms.hotwords

configs/medical_terms/asr_hotwords_vi.txt / asr_hotwords_en.txt: one term per line, in
the written form an ASR should emit (canonical spelling first, then alternates), for
contextual biasing (e.g. faster-whisper ``hotwords=`` / initial prompt).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .lexicon import DrugLexicon, ROOT, load_lexicon

OUT_DIR = ROOT / "configs" / "medical_terms"


def hotwords(lang: str, lexicon: Optional[DrugLexicon] = None) -> List[str]:
    lexicon = lexicon or load_lexicon()
    seen: set[str] = set()
    out: List[str] = []
    for entry in lexicon.drugs:
        for form in entry.forms(lang) or entry.forms("en"):
            if form.casefold() not in seen:
                seen.add(form.casefold())
                out.append(form)
    return out


def write_hotword_files(out_dir: Path = OUT_DIR) -> None:
    for lang in ("vi", "en"):
        path = out_dir / f"asr_hotwords_{lang}.txt"
        path.write_text("\n".join(hotwords(lang)) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    write_hotword_files()
