"""VinAI decoding settings (beam size x length penalty) on saved ASR text, both directions.

  python scripts/exp_mt_decode.py data/reports/exp_e2e/final_all.jsonl
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.pipeline.number_verbalizer import verbalize_numbers  # noqa: E402


def btc_form(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def main() -> int:
    import ctranslate2
    import sacrebleu
    from transformers import AutoTokenizer

    from src.desktop.model_manifest import VINAI_CT2_DIRS
    from src.desktop.pipeline_client import sentence_case

    rows = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
    codes = {"vi": "vi_VN", "en": "en_XX"}
    for direction in ("vi_to_en", "en_to_vi"):
        src_lang, tgt_lang = direction.split("_to_")
        model_dir = REPO / "models/mt/ct2" / VINAI_CT2_DIRS[direction]
        tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").is_dir() else model_dir
        tok = AutoTokenizer.from_pretrained(str(tok_dir), src_lang=codes[src_lang])
        tr = ctranslate2.Translator(str(model_dir), device="cpu", compute_type="int8",
                                    intra_threads=int(os.environ.get("MEDIVOICE_MT_THREADS", "4")))
        rs = [r for r in rows if r["direction"] == direction and r["asr"]]
        srcs = [tok.convert_ids_to_tokens(tok.encode(sentence_case(r["asr"]) if src_lang == "vi" else r["asr"])) for r in rs]
        refs = [btc_form(r["ref"]) for r in rs]
        for beam in (5, 8):
            for lp in (0.8, 1.0, 1.2):
                t = time.perf_counter()
                outs = []
                for s in srcs:
                    res = tr.translate_batch([s], target_prefix=[[codes[tgt_lang]]], beam_size=beam,
                                             length_penalty=lp, max_decoding_length=2 * len(s) + 16)[0]
                    hyp = [x for x in res.hypotheses[0] if x != codes[tgt_lang]]
                    outs.append(tok.decode(tok.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip())
                ms = 1000 * (time.perf_counter() - t) / max(len(srcs), 1)
                hy = [btc_form(verbalize_numbers(o, tgt_lang)) for o in outs]
                print(f"{direction} beam={beam} lp={lp}: BLEU {sacrebleu.corpus_bleu(hy, [refs]).score:6.2f} "
                      f"chrF2 {sacrebleu.corpus_chrf(hy, [refs], word_order=2).score:6.2f} ({ms:.0f} ms/sent laptop)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
