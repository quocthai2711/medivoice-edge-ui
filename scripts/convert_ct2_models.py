"""Convert ASR/MT checkpoints to CTranslate2 int8 for fast, low-RAM CPU inference.

ctranslate2 4.8's converter calls ``from_pretrained(dtype=...)``; transformers
4.46 (pinned by this project) only understands ``torch_dtype``. The shim below
renames the argument for the duration of the conversion.

LoRA adapters are merged into the base weights first (``--adapter``), because
CTranslate2 converts plain Transformers checkpoints only.

Examples:
  python scripts/convert_ct2_models.py --model vinai/PhoWhisper-small --out models/asr/ct2/phowhisper-small-int8
  python scripts/convert_ct2_models.py --model facebook/nllb-200-distilled-600M \
      --adapter models/mt/nllb_wiseft_general_clinical_winner --out models/mt/ct2/nllb-winner-int8
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import transformers
from ctranslate2.converters import TransformersConverter

COPY_FILES = (
    "tokenizer.json",
    "preprocessor_config.json",
    "sentencepiece.bpe.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def _patch_dtype_kwarg() -> None:
    original = transformers.PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        if "dtype" in kwargs:
            kwargs.setdefault("torch_dtype", kwargs.pop("dtype"))
        return original(cls, *args, **kwargs)

    transformers.PreTrainedModel.from_pretrained = classmethod(from_pretrained)


def merge_adapter(base: str, adapter: Path, work_dir: Path) -> Path:
    import torch
    from peft import PeftModel

    # fp16 halves peak RAM; the result is re-quantized to int8 anyway.
    model = transformers.AutoModelForSeq2SeqLM.from_pretrained(
        base, low_cpu_mem_usage=True, torch_dtype=torch.float16
    )
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.save_pretrained(work_dir, safe_serialization=True)
    transformers.AutoTokenizer.from_pretrained(base).save_pretrained(work_dir)
    del model, merged
    return work_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or local Transformers checkpoint.")
    parser.add_argument("--adapter", type=Path, help="Optional PEFT/LoRA adapter to merge first.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quantization", default="int8")
    args = parser.parse_args()

    _patch_dtype_kwarg()
    with tempfile.TemporaryDirectory(prefix="ct2_merge_") as tmp:
        source = str(merge_adapter(args.model, args.adapter, Path(tmp))) if args.adapter else args.model
        copy = [f for f in COPY_FILES if (Path(source) / f).exists()] if Path(source).is_dir() else None
        converter = TransformersConverter(source, copy_files=copy, low_cpu_mem_usage=True)
        converter.convert(str(args.out), quantization=args.quantization, force=True)
    if not args.adapter and not Path(args.model).is_dir():
        # Hub checkpoints: copy tokenizer/processor files from the local cache.
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(args.model, allow_patterns=list(COPY_FILES)))
        for name in COPY_FILES:
            if (snap / name).exists() and not (args.out / name).exists():
                shutil.copy2(snap / name, args.out / name)
    size_mb = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {args.out} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
