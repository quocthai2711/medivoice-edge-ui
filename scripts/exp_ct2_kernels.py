"""Micro-benchmark CTranslate2 on the board: compute type x intra threads for VinAI VI->EN and
the PhoWhisper encoder+decoder. Prints median latency over a fixed set of inputs.

  .venv/bin/python scripts/exp_ct2_kernels.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    import ctranslate2
    from transformers import AutoTokenizer

    print("supported:", ctranslate2.get_supported_compute_types("cpu"), flush=True)
    rows = [json.loads(l) for l in (REPO / "data/phase3_sample/vi_to_en_samples_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:12]
    model_dir = REPO / "models/mt/ct2/vinai-vi2en-v2-int8"
    tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").is_dir() else model_dir
    tok = AutoTokenizer.from_pretrained(str(tok_dir), src_lang="vi_VN")
    srcs = [tok.convert_ids_to_tokens(tok.encode(r["vi"])) for r in rows]
    configs = [(ct, th) for ct in ("int8", "int8_float32", "float32") for th in (4, 3, 2)]
    if len(sys.argv) > 1:
        configs = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]]
    for ct, th in configs:
        try:
            tr = ctranslate2.Translator(str(model_dir), device="cpu", compute_type=ct, inter_threads=1, intra_threads=th)
        except Exception as exc:  # unsupported type
            print(f"{ct} t={th}: {exc}", flush=True)
            continue
        tr.translate_batch([srcs[0]], target_prefix=[["en_XX"]], beam_size=1)
        times = []
        for s in srcs:
            t = time.perf_counter()
            tr.translate_batch([s], target_prefix=[["en_XX"]], beam_size=5, max_decoding_length=2 * len(s) + 16)
            times.append((time.perf_counter() - t) * 1000)
        print(f"MT beam5 {ct} threads={th}: p50 {statistics.median(times):.0f} ms mean {statistics.mean(times):.0f} ms", flush=True)
        del tr
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
