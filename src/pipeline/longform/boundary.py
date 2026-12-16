"""Sentence-boundary scoring for long passages ("Đoạn dài").

The Vietnamese recogniser (gipformer) emits lower-case words without punctuation, so a
pause alone cannot tell a sentence end from a breath inside a sentence (a doctor reading
discharge advice often pauses 0.5 s mid-sentence and runs two sentences together with a
0.1 s gap). Each gap between two recognised words gets a probability of being a sentence end
from three kinds of evidence:

* **words around the gap** - a hashed-feature logistic regression ("hidden event" model,
  as in classic sentence segmentation of speech transcripts) trained offline on ~150k
  Vietnamese / English sentences (MedEV medical sentences, VIVOS read speech, the app's own
  phrasebook; never the BTC, drug-challenge or user-recording sentences used for evaluation;
  ``scripts/eval_longform.py train-text``). Features: last 1-3 words, next 1-2 words, the word
  pair across the gap, and how long the sentence already is. A "left-only" variant scores
  the end of the audio heard so far (no next word yet);
* **punctuation** from recognisers that produce it (Parakeet, SenseVoice);
* **pause length** measured by the VAD between the two words.

``Combiner`` mixes them: ``logit = a*text + b*pause + c*end_punct + d*comma + bias`` (weights
fitted on development streams with ``scripts/eval_longform.py fit``; defaults otherwise).

Everything is numpy only; the model files are ~1 MB each (``data/boundary_<lang>.npz``).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
DIM = 1 << 19
_PUNCT_STRIP = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)
TERMINAL = (".", "?", "!", "。", "？", "！", "…")
COMMA = (",", ";", ":", "，", "；", "、")


def norm_word(word: str) -> str:
    """Lower-case, NFC, punctuation stripped at both ends ("Không?" -> "không")."""
    w = unicodedata.normalize("NFC", str(word)).casefold()
    return _PUNCT_STRIP.sub("", w)


def length_bucket(n: int) -> str:
    for hi, name in ((1, "1"), (2, "2"), (3, "3"), (5, "4-5"), (8, "6-8"), (12, "9-12"), (18, "13-18"), (25, "19-25")):
        if n <= hi:
            return name
    return "26+"


def gap_features(left: Sequence[str], right: Sequence[str]) -> list[str]:
    """Features of the gap after ``left`` (the words of the sentence so far, normalised)
    and before ``right`` (the next 0-2 normalised words; empty = nothing heard yet)."""
    l1 = left[-1] if left else "<s>"
    l2 = left[-2] if len(left) >= 2 else "<s>"
    l3 = left[-3] if len(left) >= 3 else "<s>"
    lb = length_bucket(len(left))
    feats = ["b", f"l1={l1}", f"l2={l2} {l1}", f"l3={l3} {l2} {l1}", f"len={lb}", f"l1len={l1}|{lb}"]
    if right:
        r1 = right[0]
        r2 = right[1] if len(right) >= 2 else "</s>"
        feats += [f"r1={r1}", f"r2={r1} {r2}", f"x={l1}|{r1}", f"x2={l2} {l1}|{r1}", f"rlen={r1}|{lb}"]
    else:
        feats.append("noright")
    return feats


def hash_index(feature: str) -> int:
    return zlib.crc32(feature.encode("utf-8")) & (DIM - 1)


def feature_indices(feats: Iterable[str]) -> list[int]:
    return [hash_index(f) for f in feats]


class TextBoundaryModel:
    """Two weight vectors over hashed features: ``full`` (next words known) and ``left``
    (end of what has been heard)."""

    def __init__(self, full: np.ndarray, left: np.ndarray, meta: dict | None = None) -> None:
        self.full = np.asarray(full, dtype=np.float32)
        self.left = np.asarray(left, dtype=np.float32)
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, path: Path) -> "TextBoundaryModel":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
            if "full_idx" in z.files:  # sparse storage
                full = np.zeros(DIM, np.float32)
                left = np.zeros(DIM, np.float32)
                full[z["full_idx"]] = z["full_val"].astype(np.float32)
                left[z["left_idx"]] = z["left_val"].astype(np.float32)
            else:
                full, left = z["full"], z["left"]
        return cls(full, left, meta)

    def save(self, path: Path, *, threshold: float = 0.02) -> None:
        """Sparse float16 storage of the weights whose magnitude is >= ``threshold``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fi = np.nonzero(np.abs(self.full) >= threshold)[0].astype(np.int32)
        li = np.nonzero(np.abs(self.left) >= threshold)[0].astype(np.int32)
        np.savez_compressed(
            path,
            full_idx=fi, full_val=self.full[fi].astype(np.float16),
            left_idx=li, left_val=self.left[li].astype(np.float16),
            meta=np.array(json.dumps(self.meta, ensure_ascii=False)),
        )

    def logit(self, left: Sequence[str], right: Sequence[str]) -> float:
        w = self.full if right else self.left
        return float(sum(w[i] for i in feature_indices(gap_features(left, right))))


@lru_cache(maxsize=8)
def load_text_model(lang: str) -> TextBoundaryModel | None:
    path = DATA_DIR / f"boundary_{lang}.npz"
    if not path.is_file():
        return None
    try:
        return TextBoundaryModel.load(path)
    except Exception:  # a broken model file must never stop the app: pause + punctuation only
        return None


@dataclass
class Combiner:
    """logit = a*text + b*min(pause_s, cap) + c*end_punct + d*comma + bias.
    ``left_bias``: extra bias when the next word is not known yet (end of the audio so far)."""

    a: float = 1.0
    b: float = 4.0
    c: float = 3.0
    d: float = -1.0
    bias: float = -0.8
    pause_cap: float = 1.5
    left_bias: float = 0.0
    fitted: dict = field(default_factory=dict)

    def logit(self, text_logit: float, pause_s: float, end_punct: bool, comma: bool, *, has_right: bool = True) -> float:
        x = (self.a * text_logit + self.b * min(max(pause_s, 0.0), self.pause_cap)
             + self.c * float(end_punct) + self.d * float(comma) + self.bias)
        if not has_right:
            x += self.left_bias
        return x


DEFAULT_COMBINERS: dict[str, Combiner] = {
    # Unpunctuated Vietnamese: the text model carries most of the weight.
    "vi": Combiner(a=1.0, b=3.0, c=0.0, d=0.0, bias=-0.6),
    # Parakeet punctuation is reliable; the text model refines it.
    "en": Combiner(a=0.6, b=2.5, c=3.5, d=-1.5, bias=-1.2),
    # SenseVoice (ITN): punctuation and pause only.
    "zh": Combiner(a=0.0, b=3.0, c=4.0, d=-1.5, bias=-2.0),
    "ko": Combiner(a=0.0, b=3.0, c=4.0, d=-1.5, bias=-2.0),
}


@lru_cache(maxsize=8)
def load_combiner(lang: str) -> Combiner:
    path = DATA_DIR / "combiners.json"
    base = DEFAULT_COMBINERS.get(lang, Combiner(a=0.0, b=3.0, c=4.0, d=-1.5, bias=-2.0))
    try:
        data = json.loads(path.read_text(encoding="utf-8")).get(lang)
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        return base
    kw = {k: float(v) for k, v in data.items() if k in ("a", "b", "c", "d", "bias", "pause_cap", "left_bias")}
    return Combiner(**{**base.__dict__, **kw, "fitted": dict(data)})


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class BoundaryScorer:
    """Probability that a sentence ends after word ``i`` of a word list."""

    def __init__(self, lang: str, *, punctuated: bool, text_model: TextBoundaryModel | None = None,
                 combiner: Combiner | None = None, use_text_model: bool = True) -> None:
        self.lang = lang
        self.punctuated = punctuated
        self.text_model = (text_model or load_text_model(lang)) if use_text_model else None
        self.combiner = combiner or load_combiner(lang)

    def text_logit(self, left_norm: Sequence[str], right_norm: Sequence[str]) -> float:
        if self.text_model is None:
            return 0.0
        return self.text_model.logit(left_norm, right_norm)

    def features(self, raw_words: Sequence[str], i: int, since: int, pause_s: float) -> tuple[float, float, bool, bool, bool]:
        """(text_logit, pause_s, end_punct, comma, has_right) for the gap after word i;
        ``since`` = index of the first word of the sentence in progress."""
        normed = [norm_word(w) for w in raw_words]
        left = [w for w in normed[since : i + 1] if w]
        right = [w for w in normed[i + 1 : i + 3] if w]
        last = str(raw_words[i]).rstrip()
        end_punct = self.punctuated and last.endswith(TERMINAL)
        comma = self.punctuated and last.endswith(COMMA)
        return self.text_logit(left, right), pause_s, end_punct, comma, bool(right)

    def prob(self, raw_words: Sequence[str], i: int, since: int, pause_s: float) -> float:
        t, p, e, c, r = self.features(raw_words, i, since, pause_s)
        return sigmoid(self.combiner.logit(t, p, e, c, has_right=r))


# Clause openers used to split an over-long sentence (only beyond the length cap).
CLAUSE_OPENERS = {
    "vi": ("và", "nhưng", "nên", "vì", "nếu", "khi", "sau đó", "rồi", "để", "còn", "hoặc", "tuy nhiên", "do đó"),
    "en": ("and", "but", "so", "because", "if", "when", "then", "or", "which", "while", "after", "before"),
}


def clause_bonus(raw_words: Sequence[str], i: int, lang: str) -> float:
    """> 0 when the gap after word i is a clause boundary (", và" / "; " / before "nhưng")."""
    last = str(raw_words[i]).rstrip()
    if last.endswith(COMMA):
        return 1.0
    nxt = " ".join(norm_word(w) for w in raw_words[i + 1 : i + 3])
    for opener in CLAUSE_OPENERS.get(lang, ()):
        if nxt == opener or nxt.startswith(opener + " "):
            return 0.6
    return 0.0
