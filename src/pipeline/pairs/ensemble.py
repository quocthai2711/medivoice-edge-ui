"""Consensus (MBR) selection between translations from different MT systems.

For VI<->KO no single offline model wins: HY-MT1.5 (example-guided) is fluent but verbose,
NLLB-200 is close to the references' length but makes more meaning errors, and a pivot
through English (VinAI Translate <-> NLLB) errs differently again. Minimum-Bayes-risk
selection keeps the candidate that agrees most with the others (sentence BLEU against every
candidate, the candidate itself included), i.e. the "median" translation. On the organizer
DEV split this beat every single system by ~3 BLEU in both directions
(docs/submission/PAIRS_RESULTS_2026-11.md, 13/11 section).
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from .memory import _chrf

_EN_DETOK = (
    (re.compile(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", re.I), r"\1"),
    (re.compile(r"(\w)\s+-\s+(\w)"), r"\1-\2"),
    (re.compile(r"\s+([.,?!;:%])"), r"\1"),
)


def detok_en(text: str) -> str:
    """Undo the Moses-style tokenisation VinAI Translate emits ("do n't", "south - facing")."""
    for pat, rep in _EN_DETOK:
        text = pat.sub(rep, text)
    return text.strip()


_BLEU = {}


def _sentence_bleu():
    if "m" not in _BLEU:
        from sacrebleu.metrics import BLEU

        _BLEU["m"] = BLEU(tokenize="none", effective_order=True)
    return _BLEU["m"]


def default_tokenizer(lang: str) -> Callable[[str], str]:
    """Word segmentation for the BLEU utility. Korean should use the NLLB SentencePiece model
    (the 'flores200' tokenisation the scores are reported with); pass it as ``tokenize``."""
    if lang == "zh":
        from sacrebleu.tokenizers.tokenizer_zh import TokenizerZh

        return TokenizerZh()
    if lang in ("ko", "ja"):
        return lambda s: " ".join(ch for ch in s if not ch.isspace())
    from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

    return Tokenizer13a()


def mbr_select(candidates: Sequence[str], tokenize: Callable[[str], str],
               weights: Sequence[float] | None = None) -> tuple[int, list[float]]:
    """Index of the candidate with the highest (weighted) sentence BLEU against all candidates,
    plus the per-candidate expected utility. Ties go to the earliest candidate."""
    if not candidates:
        raise ValueError("no candidates")
    weights = list(weights or [1.0] * len(candidates))
    toks = [tokenize(c) for c in candidates]
    metric = _sentence_bleu()
    scores = []
    for h in toks:
        scores.append(sum(w * metric.sentence_score(h, [r]).score for r, w in zip(toks, weights)))
    best = max(range(len(candidates)), key=lambda i: (scores[i], -i))
    return best, [round(s / max(1e-9, sum(weights)), 2) for s in scores]


_SPLIT = re.compile(r"(?<=[.?!。？！])\s+|\n+")


def llm_hijacked(source: str, llm_text: str, others: Sequence[str],
                 examples: Sequence[tuple[str, str]] = (), min_chrf: float = 0.0) -> dict:
    """Example-hijack guard for the consensus mode, without an extra decode.

    The example-guided LLM output is dropped from the candidate pool when it is empty, answers
    on several lines for a one-line source (it went on to translate the examples), or contains
    one of the example translations verbatim (it translated the context instead of the input).
    Outputs that merely disagree, or split a long clause into two sentences, are left to the
    consensus vote: cross-system chrF is low for many correct short Korean sentences, so a
    chrF threshold (``min_chrf``, default off) or a sentence count would throw away good
    candidates (organizer DEV split, 13/11/2026)."""
    if not (llm_text or "").strip():
        return {"hijacked": True, "reason": "empty", "chrf": 0.0}
    others = [o for o in others if (o or "").strip()]
    score = max((_chrf(llm_text, o) for o in others), default=None)
    if score is not None and score < min_chrf:
        return {"hijacked": True, "reason": "disagree", "chrf": round(score, 1)}
    lines = [p for p in llm_text.strip().splitlines() if p.strip()]
    if len(lines) > max(1, len([p for p in (source or "").strip().splitlines() if p.strip()])):
        return {"hijacked": True, "reason": "extra_line", "chrf": score and round(score, 1)}
    norm = lambda s: re.sub(r"[\W_]+", "", (s or "").lower())  # noqa: E731
    parts = {norm(p) for p in _SPLIT.split(llm_text) if norm(p)}
    for ex_src, ex_tgt in examples or ():
        if len(norm(ex_tgt)) >= 6 and norm(ex_src) != norm(source) and norm(ex_tgt) in parts:
            return {"hijacked": True, "reason": "copied_example", "chrf": score and round(score, 1)}
    return {"hijacked": False, "reason": None, "chrf": score and round(score, 1)}


class ConsensusMT:
    """Three MT candidates + MBR selection for one direction (vi->x or x->vi):

    1. ``llm``: HY-MT1.5 with glossary + translation-memory examples (as in single mode),
    2. ``direct``: NLLB-200 x->y,
    3. pivot through English: VinAI vi->en + NLLB en->x, or NLLB x->en + VinAI en->vi.

    The LLM runs in a worker thread while the CTranslate2 chain (VinAI + one batched NLLB
    decode for the direct and pivot legs) runs in the calling thread, so the latency is
    roughly max(LLM, VinAI + NLLB) rather than the sum. ``load()`` loads every member.
    """

    family = "consensus"

    def __init__(self, llm, direct, en_model=None, parallel: bool = True, guard_min_chrf: float = 0.0,
                 extra_llms=(), direct_nbest: int = 1, names: dict | None = None):
        """``extra_llms``: further (name, LLM translator) members, decoded one after another
        in the LLM thread (the "accurate" mode adds HY-MT1.5-1.8B to a larger LLM).
        ``direct_nbest``: how many NLLB beam hypotheses join the vote. ``names``: config
        backend names of the "llm" / "direct" roles, reported as ``selected_backend``."""
        self.llm, self.direct, self.en_model = llm, direct, en_model
        self.extra_llms = [(str(n), m) for n, m in (extra_llms or ())]
        self.direct_nbest = max(1, int(direct_nbest))
        self.names = {"llm": "llm", "direct": "direct", "pivot": "pivot", **(names or {})}
        self.parallel = bool(parallel)
        self.guard_min_chrf = float(guard_min_chrf)
        self._pool = None

    @property
    def is_ready(self) -> bool:
        return all(getattr(m, "is_ready", True) for m in self.members())

    def members(self):
        return [m for m in (self.llm, self.direct, self.en_model, *(m for _, m in self.extra_llms)) if m is not None]

    def load(self) -> None:
        for m in self.members():
            if hasattr(m, "load"):
                m.load()

    def _tokenizer(self, tgt: str):
        if tgt == "ko" and hasattr(self.direct, "tokenize"):
            return lambda s: " ".join(self.direct.tokenize(s))
        return default_tokenizer(tgt)

    def _ct2_candidates(self, text: str, src: str, tgt: str) -> dict:
        out = {"direct": "", "direct_nbest": [], "pivot": "", "pivot_en": ""}
        pivot_ok = self.en_model is not None and "vi" in (src, tgt) and "en" not in (src, tgt)
        nb = self.direct_nbest
        if pivot_ok and src == "vi":
            en = (self.en_model.translate(text, "vi", "en") or [""])[0]
            items = [(text, src, tgt)] + ([(en, "en", tgt)] if en else [])
            res = self.direct.translate_batch(items, **({"num_hypotheses": nb} if nb > 1 else {}))
            out.update(direct_nbest=list(res[0] or []), pivot=(res[1] or [""])[0] if en else "", pivot_en=en)
        elif pivot_ok:
            res = self.direct.translate_batch([(text, src, tgt), (text, src, "en")],
                                              **({"num_hypotheses": nb} if nb > 1 else {}))
            en = (res[1] or [""])[0]
            out.update(direct_nbest=list(res[0] or []), pivot_en=en,
                       pivot=(self.en_model.translate(en, "en", "vi") or [""])[0] if en else "")
        else:
            out["direct_nbest"] = list(self.direct.translate(text, src, tgt, num_hypotheses=nb) or []) if nb > 1                 else list(self.direct.translate(text, src, tgt) or [])
        out["direct_nbest"] = out["direct_nbest"][:nb]
        out["direct"] = (out["direct_nbest"] or [""])[0]
        return out

    def translate_full(self, text: str, src: str, tgt: str, glossary=None, examples=None,
                       postprocess=None) -> dict:
        """Returns {"text", "candidates": [{"system", "text", "utility"}], "selected",
        "selected_backend", "example_guard", "pivot_en", "ms": {...}}; ``postprocess(text)``
        (e.g. 해요체) is applied to every candidate before the vote."""
        import logging
        import time
        from concurrent.futures import ThreadPoolExecutor

        log = logging.getLogger(__name__)
        post = postprocess or (lambda s: s)
        timings = {}

        def one_llm(model, key):
            t = time.perf_counter()
            try:
                hyps = model.translate(text, src, tgt, glossary=glossary or None, num_hypotheses=1,
                                       **({"examples": examples} if examples else {}))
                if not hyps and (glossary or examples):
                    hyps = model.translate(text, src, tgt, num_hypotheses=1)
                return (hyps or [""])[0]
            except Exception:  # one failing system must not fail the turn
                log.exception("consensus: LLM candidate %s failed", key)
                return ""
            finally:
                timings[key] = round((time.perf_counter() - t) * 1000, 1)

        def llm_job():
            outs = {"llm": one_llm(self.llm, "llm")}
            for name, model in self.extra_llms:
                outs[name] = one_llm(model, name)
            return outs

        fut = None
        if self.parallel:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="consensus-llm")
            fut = self._pool.submit(llm_job)
        t = time.perf_counter()
        try:
            ct2 = self._ct2_candidates(text, src, tgt)
        except Exception:
            log.exception("consensus: CTranslate2 candidates failed")
            ct2 = {"direct": "", "direct_nbest": [], "pivot": "", "pivot_en": ""}
        timings["ct2"] = round((time.perf_counter() - t) * 1000, 1)
        llm_outs = fut.result() if fut is not None else llm_job()

        direct_nbest = [post(h) for h in ct2.get("direct_nbest") or [ct2["direct"]]]
        direct, pivot = (direct_nbest or [""])[0], post(ct2["pivot"])
        guards, cands = {}, []
        for key, raw in llm_outs.items():
            out = post(raw)
            guard = llm_hijacked(text, out, [direct, pivot], examples or (), self.guard_min_chrf)                 if examples else None
            guards[key] = guard
            if out and not (guard and guard["hijacked"]):
                cands.append((key, out))
        cands += [("direct" if i == 0 else f"direct#{i + 1}", c) for i, c in enumerate(direct_nbest) if c]
        if pivot:
            cands.append(("pivot", pivot))
        guard = guards.get("llm")
        if not cands:
            return {"text": "", "candidates": [], "selected": None, "selected_backend": None,
                    "example_guard": guard, "pivot_en": ct2["pivot_en"], "ms": timings}
        best, util = mbr_select([c for _, c in cands], self._tokenizer(tgt))
        ranked = sorted(range(len(cands)), key=lambda i: (-util[i], i))
        sel = cands[best][0]
        return {"text": cands[best][1], "selected": sel,
                "selected_backend": self.names.get(sel.split("#")[0], sel), "example_guard": guard,
                "candidates": [{"system": cands[i][0], "text": cands[i][1], "utility": util[i]} for i in ranked],
                "pivot_en": ct2["pivot_en"], "ms": timings}

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
