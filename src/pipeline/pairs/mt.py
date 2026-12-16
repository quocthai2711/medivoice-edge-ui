"""Machine translation backends for the VI<->ZH and VI<->KO pairs.

Three interchangeable backends, all offline and CPU-only:

- ``HYMTTranslator``: Tencent HY-MT1.5-1.8B (a translation-specialised LLM) as GGUF
  through llama-cpp-python. Supports glossary ("terminology intervention") prompts.
- ``NLLBTranslator``: NLLB-200 distilled (600M / 1.3B) as CTranslate2 int8.
- ``M2M100Translator``: M2M100-418M as CTranslate2.

Every backend exposes ``translate(text, src, tgt, glossary=None) -> list[str]`` (n-best,
best first) and ``load()``; nothing is loaded in ``__init__``.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

NLLB_CODES = {"vi": "vie_Latn", "zh": "zho_Hans", "ko": "kor_Hang", "en": "eng_Latn"}
M2M_CODES = {"vi": "__vi__", "zh": "__zh__", "ko": "__ko__", "en": "__en__"}

# HY-MT prompt language names: Chinese template for any pair touching zh, English otherwise
# (as documented in the model card).
_HY_NAMES_ZH = {"zh": "中文", "vi": "越南语", "ko": "韩语", "en": "英语"}
_HY_NAMES_EN = {"zh": "Chinese", "vi": "Vietnamese", "ko": "Korean", "en": "English"}


def hy_prompt(text: str, src: str, tgt: str, glossary: Sequence[tuple[str, str]] | None = None,
              examples: Sequence[tuple[str, str]] | None = None) -> str:
    """Build the HY-MT1.5 user prompt for one segment (model-card templates).

    ``glossary``: (source term, target term) pairs -> terminology-intervention template.
    ``examples``: (source, reference translation) pairs from the translation memory ->
    contextual-translation template (the examples are context, not text to translate).
    """
    terms = ""
    if glossary:
        lines = "\n".join(f"{s} 翻译成 {t}" for s, t in glossary)
        terms = f"参考下面的翻译：\n{lines}\n\n"
    if examples:
        ctx = "\n".join(f"{s}\n{t}" for s, t in examples)
        return (f"{terms}{ctx}\n参考上面的信息，把下面的文本翻译成{_HY_NAMES_ZH[tgt]}，"
                f"注意不需要翻译上文，也不要额外解释：\n{text}")
    if "zh" in (src, tgt) or glossary:
        return f"{terms}将以下文本翻译为{_HY_NAMES_ZH[tgt]}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
    return (
        f"Translate the following segment into {_HY_NAMES_EN[tgt]}, without additional explanation."
        f"\n\n{text}"
    )


_THINK = re.compile(r"<think>.*?</think>", re.S)


def clean_llm_output(text: str) -> str:
    text = _THINK.sub("", text or "").strip()
    # The model sometimes wraps the answer in quotes or a <target> tag.
    text = re.sub(r"^<target>(.*)</target>$", r"\1", text, flags=re.S).strip()
    quotes = {'"': '"', "'": "'", "“": "”", "「": "」"}
    if len(text) >= 2 and quotes.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text.split("\n\n")[0].strip()


class HYMTTranslator:
    """HY-MT1.5 GGUF via llama-cpp-python (greedy decoding, bounded output)."""

    family = "hy-mt"

    def __init__(self, model_path: str | Path, n_threads: int = 4, n_ctx: int = 1024,
                 max_tokens: int = 256, temperature: float = 0.0, n_threads_batch: int | None = None,
                 warmup: bool = False):
        self.model_path = Path(model_path)
        self.n_threads = int(n_threads)
        # Threads for prompt evaluation (batched); default = n_threads, as before. Reading the
        # prompt scales with the logical cores, token-by-token generation does not: with HY-MT
        # on the 6-core / 12-thread laptop, 12 prompt threads (generation still 4) made a
        # sentence 19 % faster with identical outputs (configs/pairs.yaml). Never more than
        # the machine has.
        self.n_threads_batch = int(n_threads_batch or n_threads)
        if n_threads_batch:
            self.n_threads_batch = max(1, min(self.n_threads_batch, os.cpu_count() or self.n_threads_batch))
        self.n_ctx = int(n_ctx)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.warmup = bool(warmup)
        self._llm = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._llm is not None

    def load(self) -> None:
        if self._llm is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Missing HY-MT GGUF: {self.model_path}")
        from llama_cpp import Llama

        self._llm = Llama(
            model_path=str(self.model_path), n_ctx=self.n_ctx, n_threads=self.n_threads,
            n_threads_batch=self.n_threads_batch, n_batch=256, verbose=False, use_mmap=True,
        )
        if self.warmup:
            self._warm()

    def _warm(self) -> None:
        """One short forward pass at load time (backend option `warmup: true`; off by default).
        The GGUF is memory-mapped, so on a cold disk cache the first sentence also pays for
        reading the weight pages. With the file already in the OS cache it gained nothing
        (first decode 1 152 ms without, 1 171 ms with; 29/11/2026), and a cold start could not
        be measured, so it is not switched on. A warm-up failure never fails the load."""
        try:
            tokens = self._llm.tokenize("Xin chào.".encode("utf-8"), add_bos=True)
            self._llm.create_completion(tokens, max_tokens=1, temperature=0.0, top_k=1)
        except Exception:  # noqa: BLE001
            logger.exception("MT warm-up failed for %s (the model stays loaded)", self.model_path.name)

    def close(self) -> None:
        """Free the model now (switching translation mode / pair); it reloads on demand."""
        with self._lock:
            llm, self._llm = self._llm, None
        if llm is not None and hasattr(llm, "close"):
            try:
                llm.close()
            except Exception:
                pass

    def translate(self, text: str, src: str, tgt: str, glossary=None, num_hypotheses: int = 1,
                  examples=None) -> list[str]:
        self.load()
        prompt = hy_prompt(text, src, tgt, glossary, examples)
        with self._lock:
            out = self._llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature, top_k=1 if self.temperature == 0 else 20,
                top_p=1.0 if self.temperature == 0 else 0.6, repeat_penalty=1.05,
                max_tokens=self.max_tokens,
            )
        choice = out["choices"][0]
        if choice.get("finish_reason") == "length":
            return []  # never serve a truncated clinical sentence
        return [clean_llm_output(choice["message"]["content"])]


_GEMMA_LANG = {"vi": "Vietnamese", "ko": "Korean", "zh": "Chinese", "en": "English"}


def gemma_mt_prompt(text: str, src: str, tgt: str, style: str) -> str:
    """Raw Gemma-3 prompts of two translation fine-tunes (BOS is added by the tokenizer):

    - ``translategemma``: Google TranslateGemma chat template (text entry), copied from the
      GGUF's ``tokenizer.chat_template``;
    - ``rosetta``: YanoljaNEXT-Rosetta-4B-2511 model card (instruction / source /
      translation turns, plain text, no context block).
    """
    s, t = _GEMMA_LANG[src], _GEMMA_LANG[tgt]
    if style == "translategemma":
        return ("<start_of_turn>user\n"
                f"You are a professional {s} ({src}) to {t} ({tgt}) translator. Your goal is to accurately "
                f"convey the meaning and nuances of the original {s} text while adhering to {t} grammar, "
                f"vocabulary, and cultural sensitivities.\nProduce only the {t} translation, without any "
                f"additional explanations or commentary. Please translate the following {s} text into {t}:"
                f"\n\n\n{text.strip()}<end_of_turn>\n<start_of_turn>model\n")
    if style == "rosetta":
        return ("<start_of_turn>instruction\n"
                f"Translate the user's text to {t}.\n"
                "Provide the final translation immediately without any other text.<end_of_turn>\n"
                f"<start_of_turn>source\n{text.strip()}<end_of_turn>\n<start_of_turn>translation\n")
    raise ValueError(f"unknown Gemma MT prompt style {style!r}")


class GemmaMTTranslator(HYMTTranslator):
    """Gemma-3 translation fine-tunes (TranslateGemma, Rosetta) as GGUF via llama-cpp-python,
    greedy, raw prompt with special tokens. No glossary / example support (ignored)."""

    family = "gemma-mt"

    def __init__(self, model_path: str | Path, style: str = "translategemma", **kw):
        super().__init__(model_path, **kw)
        self.style = style

    def translate(self, text: str, src: str, tgt: str, glossary=None, num_hypotheses: int = 1,
                  examples=None) -> list[str]:
        self.load()
        prompt = gemma_mt_prompt(text, src, tgt, self.style)
        with self._lock:
            toks = self._llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
            out = self._llm.create_completion(toks, temperature=0.0, top_k=1, top_p=1.0, repeat_penalty=1.0,
                                              max_tokens=self.max_tokens, stop=["<end_of_turn>", "<eos>"])
        choice = out["choices"][0]
        if choice.get("finish_reason") == "length":
            return []
        return [clean_llm_output(choice["text"])]


class _CT2Seq2Seq:
    """Shared CTranslate2 seq2seq logic for NLLB / M2M100."""

    codes: dict[str, str] = {}

    def __init__(self, model_dir: str | Path, n_threads: int = 4, beam_size: int = 4,
                 compute_type: str = "int8", max_decoding_length: int = 256,
                 repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
                 length_penalty: float = 1.0):
        self.model_dir = Path(model_dir)
        self.n_threads = int(n_threads)
        self.beam_size = int(beam_size)
        self.compute_type = compute_type
        self.max_decoding_length = int(max_decoding_length)
        self.repetition_penalty = float(repetition_penalty)
        self.no_repeat_ngram_size = int(no_repeat_ngram_size)
        self.length_penalty = float(length_penalty)
        self._tr = None
        self._tok = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._tr is not None

    def _load_tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(self.model_dir))

    def load(self) -> None:
        if self._tr is not None:
            return
        if not (self.model_dir / "model.bin").is_file():
            raise FileNotFoundError(f"Missing CTranslate2 model: {self.model_dir / 'model.bin'}")
        import ctranslate2

        self._tr = ctranslate2.Translator(str(self.model_dir), device="cpu", compute_type=self.compute_type,
                                          inter_threads=1, intra_threads=self.n_threads)
        self._tok = self._load_tokenizer()

    def translate(self, text: str, src: str, tgt: str, glossary=None, num_hypotheses: int = 1,
                  examples=None) -> list[str]:
        return self.translate_batch([(text, src, tgt)], num_hypotheses=num_hypotheses)[0]

    def translate_batch(self, items: Sequence[tuple[str, str, str]], num_hypotheses: int = 1) -> list[list[str]]:
        """Translate several (text, src, tgt) segments in one decode; each item keeps its own
        source and target language (NLLB marks both with language tokens). Returns one n-best
        list per item; a hypothesis cut by ``max_decoding_length`` is never returned."""
        self.load()
        with self._lock:
            sources, prefixes = [], []
            for text, src, tgt in items:
                self._tok.src_lang = self.codes[src].strip("_") if self.family == "m2m100" else self.codes[src]
                sources.append(self._tok.convert_ids_to_tokens(self._tok.encode(text)))
                prefixes.append([self.codes[tgt]])
            results = self._tr.translate_batch(
                sources, target_prefix=prefixes, beam_size=max(self.beam_size, num_hypotheses),
                num_hypotheses=num_hypotheses, max_decoding_length=self.max_decoding_length,
                return_end_token=True, repetition_penalty=self.repetition_penalty,
                no_repeat_ngram_size=self.no_repeat_ngram_size, length_penalty=self.length_penalty,
            )
            batch = []
            for res, prefix in zip(results, prefixes):
                outs = []
                for hyp in res.hypotheses:
                    if not hyp or hyp[-1] != self._tok.eos_token:
                        continue
                    body = [t for t in hyp[:-1] if t != prefix[0]]
                    outs.append(self._tok.decode(self._tok.convert_tokens_to_ids(body), skip_special_tokens=True).strip())
                batch.append(outs)
            return batch

    def close(self) -> None:
        with self._lock:
            self._tr = None

    def tokenize(self, text: str) -> list[str]:
        """SentencePiece pieces of ``text`` (NLLB's SPM-200 = sacrebleu's 'flores200')."""
        self.load()
        return self._tok.tokenize(text)


class NLLBTranslator(_CT2Seq2Seq):
    family = "nllb"
    codes = NLLB_CODES


class M2M100Translator(_CT2Seq2Seq):
    family = "m2m100"
    codes = M2M_CODES


class VinAITranslator:
    """VinAI Translate v2 VI<->EN (CTranslate2 int8, the VI<->EN stack's models) used as the
    English leg of a pivot. Reuses ``src.pipeline.ct2_translator.CT2Translator`` unchanged;
    the English output is detokenised ("do n't" -> "don't") before the second leg."""

    family = "vinai"

    def __init__(self, vi_to_en: str | Path, en_to_vi: str | Path, n_threads: int = 4, beam_size: int = 5):
        self.models = {"vi_to_en": str(vi_to_en), "en_to_vi": str(en_to_vi)}
        self.n_threads = int(n_threads)
        self.beam_size = int(beam_size)
        self._tr = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._tr is not None

    def load(self) -> None:
        if self._tr is not None:
            return
        from src.pipeline.ct2_translator import CT2Translator

        tr = CT2Translator("mbart_directional", self.models, cpu_threads=self.n_threads)
        tr.load()
        self._tr = tr

    def translate(self, text: str, src: str, tgt: str, glossary=None, num_hypotheses: int = 1,
                  examples=None) -> list[str]:
        if {src, tgt} != {"vi", "en"}:
            raise ValueError(f"VinAI Translate covers vi<->en only, not {src}->{tgt}")
        self.load()
        from .ensemble import detok_en

        with self._lock:
            hyps = self._tr.translate(text, f"{src}_to_{tgt}", beam_size=max(self.beam_size, num_hypotheses),
                                      num_hypotheses=num_hypotheses)
        outs = [h.text for h in hyps]
        return [detok_en(o) for o in outs] if tgt == "en" else outs


BACKENDS = {"hy-mt": HYMTTranslator, "gemma-mt": GemmaMTTranslator, "nllb": NLLBTranslator,
            "m2m100": M2M100Translator, "vinai": VinAITranslator}


def build_translator(spec: dict, root: Path):
    spec = dict(spec)
    family = spec.pop("family")
    if family == "vinai":
        for key in ("vi_to_en", "en_to_vi"):
            spec[key] = root / spec[key]
        return VinAITranslator(**spec)
    path_key = "model_path" if family in ("hy-mt", "gemma-mt") else "model_dir"
    spec[path_key] = root / spec.pop("path")
    return BACKENDS[family](**spec)


def supported_codes(family: str) -> Iterable[str]:
    return ("vi", "zh", "ko", "en")
