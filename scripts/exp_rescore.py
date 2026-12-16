"""Re-score saved end-to-end outputs (scripts/exp_e2e_score.py) with post-processing variants,
without running any model. Shows how much each text normalisation moves BLEU / chrF2.

  python scripts/exp_rescore.py data/reports/exp_e2e/base_fixedlang.jsonl
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.pipeline.number_verbalizer import verbalize_numbers  # noqa: E402


def btc_form(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


VARIANTS = {
    "as_served": lambda out, lang: out,
    "numbers_as_words": lambda out, lang: verbalize_numbers(out, lang),
}


def main() -> int:
    import sacrebleu

    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        for direction in ("vi_to_en", "en_to_vi"):
            rs = [r for r in rows if r["direction"] == direction]
            lang = "en" if direction == "vi_to_en" else "vi"
            refs = [btc_form(r["ref"]) for r in rs]
            for name, fn in VARIANTS.items():
                hyps = [btc_form(fn(r["out"], lang)) for r in rs]
                bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
                chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
                changed = sum(1 for r in rs if fn(r["out"], lang) != r["out"])
                print(f"{Path(path).stem} {direction} {name:18s} BLEU {bleu:6.2f} chrF2 {chrf:6.2f} (changed {changed}/{len(rs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
