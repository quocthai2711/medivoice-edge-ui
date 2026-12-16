"""MT speed/quality grid on the board: beam size x Latin-only vocabulary map (CTranslate2 vmap).

Uses the BTC sample manifests' gold source text (no ASR) so only MT changes between rows.

  .venv/bin/python scripts/exp_mt_speed.py --limit 100 --beams 1 2 3 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SETS = {
    "vi_to_en": ("data/phase3_sample/vi_to_en_samples_100.jsonl", "vi", "en_ref"),
    "en_to_vi": ("data/phase3_sample/en_to_vi_samples_100_official.jsonl", "en", "vi_ref"),
}
MODELS = {
    "vi_to_en": "models/mt/ct2/vinai-vi2en-v2-int8",
    "en_to_vi": "models/mt/ct2/vinai-en2vi-v2-int8",
}
LANG = {"vi": "vi_VN", "en": "en_XX"}
_LATIN_OK = re.compile(r"^[\w\s.,;:!?'\"()\[\]{}\-–—/\\%&@#$*+=<>|~^`°…·₫€£$]+$")


def btc_form(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def is_latin_token(tok: str) -> bool:
    body = tok.replace("▁", "")
    if not body:
        return True
    if not _LATIN_OK.match(body):
        return False
    for ch in body:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if not name.startswith("LATIN"):
                return False
    return True


def build_vmap_dir(model_dir: Path, tokenizer, out_dir: Path) -> int:
    """Copy of the model dir (hard links) plus vmap.txt = every Latin-script target token."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in model_dir.iterdir():
        dst = out_dir / item.name
        if dst.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            try:
                os.link(item, dst)
            except OSError:
                shutil.copy2(item, dst)
    vocab = tokenizer.get_vocab()
    keep = [t for t in vocab if is_latin_token(t) or t.startswith("<") or re.fullmatch(r"[a-z]{2}_[A-Z]{2}", t)]
    (out_dir / "vmap.txt").write_text("\t" + " ".join(keep) + "\n", encoding="utf-8")
    return len(keep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--beams", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("MEDIVOICE_CPU_THREADS", "4")))
    ap.add_argument("--directions", nargs="+", default=list(SETS))
    ap.add_argument("--out", type=Path, default=REPO / "data" / "reports" / "exp_mt_speed.json")
    args = ap.parse_args()

    import ctranslate2
    import sacrebleu
    from transformers import AutoTokenizer

    results = []
    for direction in args.directions:
        manifest, src_key, ref_key = SETS[direction]
        rows = [json.loads(l) for l in (REPO / manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = rows[: args.limit]
        src_lang, tgt_lang = direction.split("_to_")
        model_dir = REPO / MODELS[direction]
        tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").is_dir() else model_dir
        tok = AutoTokenizer.from_pretrained(str(tok_dir), src_lang=LANG[src_lang])
        vmap_dir = Path("/tmp") / f"vmap_{direction}"
        n_keep = build_vmap_dir(model_dir, tok, vmap_dir)
        print(f"{direction}: vmap keeps {n_keep} of {len(tok.get_vocab())} tokens", flush=True)
        sources = [tok.convert_ids_to_tokens(tok.encode(r[src_key])) for r in rows]
        refs = [r[ref_key] for r in rows]
        for use_vmap in (False, True):
            tr = ctranslate2.Translator(str(vmap_dir if use_vmap else model_dir), device="cpu",
                                       compute_type="int8", inter_threads=1, intra_threads=args.threads)
            # warm up
            tr.translate_batch([sources[0]], target_prefix=[[LANG[tgt_lang]]], beam_size=1, use_vmap=use_vmap)
            for beam in args.beams:
                outs, times = [], []
                for toks in sources:
                    t = time.perf_counter()
                    res = tr.translate_batch([toks], target_prefix=[[LANG[tgt_lang]]], beam_size=beam,
                                             max_decoding_length=max(96, 2 * len(toks) + 16), use_vmap=use_vmap)[0]
                    times.append((time.perf_counter() - t) * 1000)
                    hyp = [x for x in res.hypotheses[0] if x != LANG[tgt_lang]]
                    outs.append(tok.decode(tok.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip())
                bleu = sacrebleu.corpus_bleu([btc_form(o) for o in outs], [[btc_form(r) for r in refs]]).score
                chrf = sacrebleu.corpus_chrf([btc_form(o) for o in outs], [[btc_form(r) for r in refs]], word_order=2).score
                row = {"direction": direction, "beam": beam, "vmap": use_vmap, "bleu": round(bleu, 2),
                       "chrf2": round(chrf, 2), "ms_p50": round(statistics.median(times)),
                       "ms_mean": round(statistics.mean(times)), "ms_max": round(max(times)), "n": len(outs),
                       "outputs": outs}
                results.append(row)
                print(f"{direction} beam={beam} vmap={use_vmap}: BLEU {bleu:.2f} chrF2 {chrf:.2f} "
                      f"p50 {row['ms_p50']} ms mean {row['ms_mean']} ms max {row['ms_max']} ms", flush=True)
            del tr
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
