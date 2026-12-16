"""Does the shape of the ASR text fed to VinAI change the score? Re-translates the saved ASR
output of an exp_e2e run with input variants (as-is vs sentence-case) and scores each.

  python scripts/exp_mt_input.py data/reports/exp_e2e/base_fixedlang.jsonl
"""

from __future__ import annotations

import json
import os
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


def sentence_case(text: str) -> str:
    text = text.strip()
    return re.sub(r"(^|[.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), text)


def main() -> int:
    import sacrebleu

    from src.desktop.model_manifest import VINAI_CT2_DIRS
    from src.pipeline.ct2_translator import CT2Translator

    tr = CT2Translator("mbart_directional", {d: str(REPO / "models/mt/ct2" / n) for d, n in VINAI_CT2_DIRS.items()},
                       cpu_threads=int(os.environ.get("MEDIVOICE_MT_THREADS", "4")))
    tr.load()
    rows = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
    variants = {"as_is": lambda t: t, "sentence_case": sentence_case}
    for direction in ("vi_to_en", "en_to_vi"):
        rs = [r for r in rows if r["direction"] == direction and r["asr"]]
        tgt = "en" if direction == "vi_to_en" else "vi"
        refs = [btc_form(r["ref"]) for r in rs]
        for name, fn in variants.items():
            outs = []
            for r in rs:
                hyps = tr.translate(fn(r["asr"]), direction, beam_size=5, num_hypotheses=1)
                outs.append(hyps[0].text if hyps else "")
            for label, final in (("digits", outs), ("words", [verbalize_numbers(o, tgt) for o in outs])):
                hy = [btc_form(o) for o in final]
                print(f"{direction} input={name:13s} numbers={label:6s} BLEU {sacrebleu.corpus_bleu(hy, [refs]).score:6.2f} "
                      f"chrF2 {sacrebleu.corpus_chrf(hy, [refs], word_order=2).score:6.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
