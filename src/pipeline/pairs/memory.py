"""Translation memory from the organizer sample pairs (style adaptation without fine-tuning).

For a source sentence, the ``k`` most similar sample sentences in the same direction (character
n-gram cosine on the normalised source) are returned with their reference translations.
HY-MT1.5 receives them through its documented "contextual translation" prompt, which steers
register (e.g. Korean polite 해요체, Vietnamese "anh/chị" address) and number style towards
the organizer references. An exact (normalised) match returns the stored translation directly.

``exclude_ids`` supports leave-one-out evaluation on the samples themselves.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .textnorm import cer_normalize


_SENT_END = re.compile(r"[.?!。？！]+")


def _sentences(text: str) -> int:
    return len([s for s in _SENT_END.split((text or "").strip()) if s.strip()])


def _chrf(hyp: str, ref: str, order: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF, whitespace removed) on a 0-100 scale."""
    h, r = "".join((hyp or "").split()), "".join((ref or "").split())
    if not h or not r:
        return 0.0
    precisions, recalls = [], []
    for n in range(1, order + 1):
        hg = Counter(h[i:i + n] for i in range(len(h) - n + 1))
        rg = Counter(r[i:i + n] for i in range(len(r) - n + 1))
        if not hg or not rg:
            continue
        match = sum((hg & rg).values())
        precisions.append(match / sum(hg.values()))
        recalls.append(match / sum(rg.values()))
    if not precisions:
        return 0.0
    p, rc = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p + rc == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * p * rc / (b2 * p + rc)


def example_hijacked(source: str, guided: str, plain: str, min_chrf: float = 20.0) -> dict:
    """Did the few-shot examples hijack the translation?

    ``guided`` = output with sample examples, ``plain`` = output without. Hijacked when the
    two barely agree (the model translated an example instead of the input) or the guided
    output has more sentences than both the source and the plain output (an appended
    unrelated sentence). Threshold 20 chosen on 4 x 60 held-out organizer samples
    (offset 100): it kept BLEU at the example-guided level while replacing every hijack
    found by hand (docs/submission/PAIRS_RESULTS_2026-11.md)."""
    if not (guided or "").strip():
        return {"hijacked": True, "reason": "empty", "chrf": 0.0}
    score = _chrf(guided, plain)
    if score < min_chrf:
        return {"hijacked": True, "reason": "disagree", "chrf": round(score, 1)}
    if _sentences(guided) > max(_sentences(source), _sentences(plain)):
        return {"hijacked": True, "reason": "extra_sentence", "chrf": round(score, 1)}
    return {"hijacked": False, "reason": None, "chrf": round(score, 1)}


def example_copy_score(output: str, examples) -> float:
    """How much of an example's reference did the output borrow? Highest chrF (0-100)
    between ``output`` and the target side of the (source, target) ``examples``.

    A hijacked translation is by definition close to an example target, so a low score means
    the examples cannot have hijacked this output and the hijack guard's second (example-free)
    decode can be skipped ("lazy" guard). Empty output scores 100 (always check)."""
    if not (output or "").strip():
        return 100.0
    return max((_chrf(output, tgt) for _, tgt in examples or ()), default=0.0)


def _grams(text: str, n: int = 2) -> Counter:
    s = cer_normalize(text)
    if len(s) < n:
        return Counter([s]) if s else Counter()
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    return dot / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))


class TranslationMemory:
    def __init__(self, rows: list[dict]):
        """rows: dicts with "id" and language-code keys (e.g. {"id", "vi", "ko"})."""
        self.rows = rows
        self._grams: dict[tuple[str, str], Counter] = {}

    @classmethod
    def from_jsonl(cls, paths) -> "TranslationMemory":
        rows = []
        for p in paths:
            p = Path(p)
            if p.is_file():
                rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        return cls(rows)

    def _g(self, row: dict, lang: str) -> Counter:
        key = (row.get("id", id(row)), lang)
        if key not in self._grams:
            self._grams[key] = _grams(row[lang])
        return self._grams[key]

    def lookup(self, text: str, src: str, tgt: str, k: int = 2, min_sim: float = 0.2,
               exclude_ids=(), skip_identical: bool = False) -> list[tuple[float, str, str]]:
        """``skip_identical`` drops samples whose normalised source equals ``text``, so a sample
        sentence is translated exactly like an unseen one (no copying of the reference)."""
        q = _grams(text)
        key = cer_normalize(text) if skip_identical else None
        scored = []
        for r in self.rows:
            if not r.get(src) or not r.get(tgt) or r.get("id") in exclude_ids:
                continue
            if key is not None and cer_normalize(r[src]) == key:
                continue
            sim = _cos(q, self._g(r, src))
            if sim >= min_sim:
                scored.append((sim, r[src], r[tgt]))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]

    def exact(self, text: str, src: str, tgt: str, exclude_ids=()) -> str | None:
        key = cer_normalize(text)
        if not key:
            return None
        for r in self.rows:
            if r.get(src) and r.get(tgt) and r.get("id") not in exclude_ids and cer_normalize(r[src]) == key:
                return r[tgt]
        return None
