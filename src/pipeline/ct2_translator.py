"""CTranslate2 int8 translation backend for the MT engine.

Supports two model layouts, both exported by ``scripts/convert_ct2_models.py``:

- ``mbart_directional`` (VinAI Translate v2): one model per direction. The
  tokenizer appends ``</s> <src_lang>`` to the source and the decoder starts
  from the target language code.
- ``nllb``: one bidirectional model; source and target use FLORES codes.

Only hypotheses that end with EOS are returned, mirroring
``require_completed_generation`` on the Transformers path.

Drug names (``src.pipeline.medical_terms``, off with MEDIVOICE_DRUG_TERMS=0): the
source is tokenized with drug names in the spelling the model knows (VI->EN:
"amoxicilin" -> "amoxicillin"), every hypothesis is repaired so source drug names keep
their target spelling, and when the top hypothesis loses a drug name or dosage-form
phrase the n-best hypothesis that keeps them is returned first.
"""

from __future__ import annotations

import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

LANG_CODES = {
    "mbart_directional": {"vi": "vi_VN", "en": "en_XX"},
    "nllb": {"vi": "vie_Latn", "en": "eng_Latn"},
}
SUPPORTED_FAMILIES = tuple(LANG_CODES)


@dataclass
class CT2Hypothesis:
    text: str
    tokens: int


# ---------------------------------------------------------------- spoken-source clean-up
# Recogniser text is speech, not writing: the Vietnamese recogniser writes no commas, and
# without the comma after a turn-initial reply ("Được, tôi thử trước nhé.") or discourse word
# ("Xin lỗi, tàu này ...") VinAI drops the reply ("Let me try it first.") or reads it into the
# clause ("Cảm ơn chị tôi qua đó nhé." -> "Thank my sister for coming over."). The commas are
# restored in the text the model reads (pairs/textnorm.py); the transcript shown to the user
# and the text the safety gate compares stay as they are. 28/11/2026, 100 organiser VI->EN
# clips from recogniser text: BLEU 35.22 -> 36.43, chrF2 56.04 -> 56.84 (even half +0.95 /
# +0.89, odd half +1.49 / +0.72), 9 sentences change, critical information 27/27 both ways.
# MEDIVOICE_MT_SPOKEN_SOURCE=0 = off.
#
# The recogniser also writes every number in words, and VinAI mistranslates the spelled
# decimals and measures that matter for dosing: "không phẩy năm miligam" -> "non-comma five
# milligrams", "mười ml" -> "eight ounces". A number directly before a measurement unit is
# given to the model in digits ("0,5 miligam", "10 ml"; pairs/textnorm.vi_measure_digits);
# the served English is spelled out again by verbalize_numbers. Drug challenge set, 160
# VI->EN sentences: numbers kept 66/70 -> 69/70, units 47/53 -> 50/53, BLEU 44.96 -> 46.21,
# chrF2 69.93 -> 70.43 (even half +0.36 / +0.07, odd half +2.15 / +0.94); no organiser
# sentence changes. MEDIVOICE_VI_ITN=0 switches only this part off.
_SPOKEN_SOURCE_DEFAULT = "1"


def spoken_source_cleanup_enabled() -> bool:
    return os.environ.get("MEDIVOICE_MT_SPOKEN_SOURCE", _SPOKEN_SOURCE_DEFAULT).strip() != "0"


def spoken_source_cleanup(text: str, direction: str) -> str:
    """The text the MT model reads for a recognised Vietnamese clause (comment above)."""
    if direction != "vi_to_en":
        return text
    from .pairs.textnorm import vi_asr_normalize, vi_measure_digits

    text = vi_asr_normalize(text, question=True, lead_comma=True, reply_comma=True)
    if os.environ.get("MEDIVOICE_VI_ITN", "1").strip() != "0":
        text = vi_measure_digits(text)
    return text


# ---------------------------------------------------------------- hesitation sounds (EN->VI)
# English "um" / "uh" in the source: VinAI usually leaves them out but sometimes copies them
# into the Vietnamese sentence as they are ("Um đặt các bộ phận ...", "... và uh xin vui lòng
# ..."; 5 of 100 organiser clips). A copied English filler is written as the Vietnamese
# hesitation sound instead ("ừm", "ờ"), as the organiser references do. Removing the fillers
# from the SOURCE was measured and rejected: it changed other words of 8 translations and
# lowered BLEU (30.49 -> 30.09). Post-editing the output only: 30.49 -> 30.76 BLEU, chrF2
# 55.65 -> 55.76 (even half +0.10 / +0.02, odd half +0.42 / +0.20). MEDIVOICE_MT_FILLER_OUT=0 = off.
_EN_FILLER = re.compile(r"(?i)(?<![\w'\-])(um+|uh+|uhm+|erm+|hmm+)(?![\w'\-])")
_LEAKED_FILLER = re.compile(r"(?i)(?<![\wà-ỹ'\-])(um+|uh+|uhm+|erm+|hmm+)(?![\wà-ỹ'\-])(?!\s+tùm)")
_FILLER_OUT_DEFAULT = "1"


def filler_out_enabled() -> bool:
    return os.environ.get("MEDIVOICE_MT_FILLER_OUT", _FILLER_OUT_DEFAULT).strip() != "0"


def vietnamese_fillers(output: str, source: str, direction: str) -> str:
    """'Um đặt các bộ phận ...' -> 'Ừm đặt các bộ phận ...' when the English source carries
    the hesitation sound; any other output is returned unchanged."""
    if direction != "en_to_vi" or not output or not _EN_FILLER.search(source or ""):
        return output

    def _vi(match: re.Match) -> str:
        word = match.group(1)
        low = word.lower()
        spoken = "ờ" if low.startswith("uh") and not low.startswith("uhm") else "ừm"
        return spoken.capitalize() if word[:1].isupper() else spoken

    return _LEAKED_FILLER.sub(_vi, output)


# ---------------------------------------------------------------- address prior (VI->EN)
# In a face-to-face turn a Vietnamese sentence that opens with a bare kinship address word
# speaks to the listener: "Anh uống paracetamol ... ngày ba lần" is an instruction ("Take
# ..." / "You take ..."). VinAI, trained on written text, sometimes reads it as a story about
# a third person ("He took paracetamol ... three times a day"): every number and drug name
# is right, so the safety gate cannot see it. When the top hypothesis opens with a
# third-person pronoun and another n-best hypothesis does not, that one is served instead;
# when EVERY hypothesis does (the usual case: 7 of the 8 such sentences of the drug challenge
# set), the clause is decoded once more with the address word written as the unambiguous
# "Bạn" (CT2Translator._address_repair). Not applied when the next word makes the opener a
# noun phrase or a third person ("Anh ấy", "Anh tôi", "Bác sĩ", "Cô giáo", "Em bé", "Chú ý").
# 29/11/2026, second decode alone: drug challenge set (160) 7 sentences ("He took
# paracetamol ..." -> "You take paracetamol ..."), BLEU 44.96 -> 45.44, chrF2 69.93 -> 70.26;
# organiser clips (100) 1 sentence, BLEU 35.22 -> 35.36; no other output changes. Cost: one
# extra decode for a repaired clause only (drug set mean 477 -> 500 ms).
# MEDIVOICE_MT_ADDRESS_PRIOR=0 = off.
_VI_ADDRESS_OPENER = re.compile(
    r"^\W*(?:anh|chị|bạn|ông|bà|em|cô|chú|bác|cháu|cậu)(?:\s+(?:anh|chị|em|bà))?\s+"
    r"(?!(?:ấy|ta|tôi|mình|trai|gái|chồng|vợ|họ|rể|dâu|cả|hai|ba|út|nội|ngoại|sĩ|sỹ|giáo|bé|bè|con|mẹ|chủ|cụ|lão|"
    r"già|y|ý|của|này|kia|đó|nào|ơi|em|chị|anh|bà|ông|cháu)\b)\w",
    re.I,
)
_EN_THIRD_PERSON_OPENER = re.compile(r"^\W*(?:he|she|his|her|him|he's|she's|they|their)\b", re.I)
_VI_ADDRESS_HEAD = re.compile(
    r"^(\W*)(anh|chị|bạn|ông|bà|em|cô|chú|bác|cháu|cậu)(\s+(?:anh|chị|em|bà))?(?=\s)", re.I
)


def address_as_you(clause: str) -> str:
    """'Anh uống paracetamol ...' -> 'Bạn uống paracetamol ...' ('Anh chị ...' -> 'Các bạn
    ...'): the address word of the clause written as the unambiguous second person."""
    return _VI_ADDRESS_HEAD.sub(
        lambda m: m.group(1) + ("Các bạn" if m.group(3) else "Bạn"), clause or "", count=1
    )


def address_prior_enabled() -> bool:
    return os.environ.get("MEDIVOICE_MT_ADDRESS_PRIOR", _ADDRESS_PRIOR_DEFAULT).strip() != "0"


def address_prior_order(hypotheses: List[str], source: str, direction: str) -> List[int]:
    """n-best order with the address prior: model order, except that a top hypothesis that
    opens with a third-person pronoun gives way to the first one that does not, when the
    Vietnamese source opens with a bare address word."""
    order = list(range(len(hypotheses)))
    if direction != "vi_to_en" or len(hypotheses) < 2 or not _VI_ADDRESS_OPENER.match(source or ""):
        return order
    if not _EN_THIRD_PERSON_OPENER.match(hypotheses[0] or ""):
        return order
    for index, text in enumerate(hypotheses):
        if text and not _EN_THIRD_PERSON_OPENER.match(text):
            return [index] + [i for i in order if i != index]
    return order


_ADDRESS_PRIOR_DEFAULT = "1"


class CT2Translator:
    """Load one CTranslate2 model per direction and decode segments."""

    def __init__(
        self,
        family: str,
        models: Dict[str, str],
        cpu_threads: int = 0,
        compute_type: str = "int8",
        repeat_cache: Optional[int] = None,
    ):
        if family not in SUPPORTED_FAMILIES:
            raise ValueError(f"Unsupported CT2 model family: {family}")
        if not models or any(d not in ("vi_to_en", "en_to_vi") for d in models):
            raise ValueError("models must map vi_to_en/en_to_vi to model directories")
        self.family = family
        self.model_dirs = {direction: Path(path) for direction, path in models.items()}
        self.cpu_threads = int(cpu_threads)
        self.compute_type = compute_type
        self._translators: Dict[str, object] = {}
        self._tokenizers: Dict[str, object] = {}
        # Session cache of exact repeats ("Vâng.", "Cảm ơn bác sĩ."): beam search is
        # deterministic, so the model's n-best list for the same source tokens and decoding
        # settings is reused instead of decoded again. Drug-term repair, post-processing and
        # the clinical safety gate still run on every turn. MEDIVOICE_MT_REPEAT_CACHE=0 = off.
        if repeat_cache is None:
            try:
                repeat_cache = int(os.environ.get("MEDIVOICE_MT_REPEAT_CACHE", "64"))
            except ValueError:
                repeat_cache = 64
        self._repeat_max = max(0, int(repeat_cache))
        self._repeat: "OrderedDict[tuple, List[CT2Hypothesis]]" = OrderedDict()
        self.repeat_hits = 0

    @property
    def is_ready(self) -> bool:
        return set(self._translators) == set(self.model_dirs) == set(self._tokenizers)

    def load(self) -> None:
        import ctranslate2
        from transformers import AutoTokenizer

        translators: Dict[str, object] = {}
        tokenizers: Dict[str, object] = {}
        loaded: Dict[Path, object] = {}
        for direction, model_dir in self.model_dirs.items():
            if not (model_dir / "model.bin").is_file():
                raise FileNotFoundError(f"Missing CTranslate2 model: {model_dir / 'model.bin'}")
            if model_dir not in loaded:
                loaded[model_dir] = ctranslate2.Translator(
                    str(model_dir),
                    device="cpu",
                    compute_type=self.compute_type,
                    inter_threads=1,
                    intra_threads=self.cpu_threads,
                )
            translators[direction] = loaded[model_dir]
            tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").is_dir() else model_dir
            src_lang = LANG_CODES[self.family][direction.split("_to_")[0]]
            tokenizers[direction] = AutoTokenizer.from_pretrained(str(tok_dir), src_lang=src_lang)
        self._translators = translators
        self._tokenizers = tokenizers
        logger.info(
            "Loaded CTranslate2 %s models: %s",
            self.family,
            {direction: str(path) for direction, path in self.model_dirs.items()},
        )

    def supports(self, direction: str) -> bool:
        return direction in self._translators

    @staticmethod
    def _model_source(text: str, direction: str) -> str:
        from .medical_terms import drug_terms_enabled, protect_drug_terms

        if spoken_source_cleanup_enabled():
            try:
                text = spoken_source_cleanup(text, direction)
            except Exception:  # never fail a translation because of source clean-up
                logger.exception("Spoken-source clean-up failed; translating the raw source")
        if not drug_terms_enabled():
            return text
        try:
            return protect_drug_terms(text, direction)[0]
        except Exception:  # never fail a translation because of term handling
            logger.exception("Drug-term protection failed; translating the raw source")
            return text

    @staticmethod
    def _finish_hypotheses(
        hypotheses: List["CT2Hypothesis"], text: str, direction: str
    ) -> List["CT2Hypothesis"]:
        from .medical_terms import drug_terms_enabled, fix_drug_terms, rank_hypotheses

        if not hypotheses:
            return hypotheses
        if direction == "en_to_vi" and filler_out_enabled():
            hypotheses = [
                CT2Hypothesis(text=vietnamese_fillers(h.text, text, direction), tokens=h.tokens)
                for h in hypotheses
            ]
        if address_prior_enabled():
            try:
                order = address_prior_order([h.text for h in hypotheses], text, direction)
                hypotheses = [hypotheses[i] for i in order]
            except Exception:  # never fail a translation because of reranking
                logger.exception("Address-prior reranking failed; keeping the model order")
        if not drug_terms_enabled():
            return hypotheses
        try:
            fixed = [
                CT2Hypothesis(text=fix_drug_terms(h.text, text, direction), tokens=h.tokens)
                for h in hypotheses
            ]
            order = rank_hypotheses([h.text for h in fixed], text, direction)
            return [fixed[i] for i in order]
        except Exception:
            logger.exception("Drug-term repair failed; returning model hypotheses")
            return hypotheses

    def source_tokens(self, text: str, direction: str) -> List[str]:
        text = self._model_source(text, direction)
        tokenizer = self._tokenizers[direction]
        tokenizer.src_lang = LANG_CODES[self.family][direction.split("_to_")[0]]
        return tokenizer.convert_ids_to_tokens(tokenizer.encode(text))

    def translate(
        self,
        text: str,
        direction: str,
        beam_size: int = 1,
        num_hypotheses: int = 1,
        max_decoding_length: int = 256,
        source_tokens: Optional[List[str]] = None,
    ) -> List[CT2Hypothesis]:
        return self.translate_many(
            [text],
            direction,
            beam_size=beam_size,
            num_hypotheses=num_hypotheses,
            max_decoding_lengths=[max_decoding_length],
            source_tokens=None if source_tokens is None else [source_tokens],
        )[0]

    def translate_many(
        self,
        texts: List[str],
        direction: str,
        beam_size: int = 1,
        num_hypotheses: int = 1,
        max_decoding_lengths: Optional[List[int]] = None,
        source_tokens: Optional[List[List[str]]] = None,
    ) -> List[List[CT2Hypothesis]]:
        """n-best lists for several clauses of one direction, decoded in a single batch.

        The clauses of one utterance used to be decoded one after another. One padded batch
        is faster (28/11/2026, 100 organiser EN->VI clips, back to back in one process on a
        busy machine: mean 789 -> 695 ms, p50 716 -> 609, p90 1260 -> 1077; VI->EN turns are
        mostly one clause and do not change). INT8 activations are quantised per batch, so
        about 3 % of multi-clause sentences come out as a different, equally valid beam
        result (3 of 100; BLEU 30.49 -> 30.58). Clauses already in the session cache are not
        decoded again. The batch uses the largest of ``max_decoding_lengths`` (a hypothesis
        that completes under its own limit also completes under a larger one).
        MEDIVOICE_MT_BATCH_CLAUSES=0 decodes clause by clause as before."""
        if direction not in self._translators:
            raise ValueError(f"No CTranslate2 model loaded for {direction}")
        if len(texts) > 1 and os.environ.get("MEDIVOICE_MT_BATCH_CLAUSES", "1").strip() == "0":
            limits = list(max_decoding_lengths) if max_decoding_lengths else [256] * len(texts)
            return [
                self.translate_many(
                    [text],
                    direction,
                    beam_size=beam_size,
                    num_hypotheses=num_hypotheses,
                    max_decoding_lengths=[limits[i]],
                    source_tokens=None if source_tokens is None else [source_tokens[i]],
                )[0]
                for i, text in enumerate(texts)
            ]
        token_lists = (
            source_tokens
            if source_tokens is not None
            else [self.source_tokens(text, direction) for text in texts]
        )
        limits = list(max_decoding_lengths) if max_decoding_lengths else [256] * len(texts)
        beams = max(beam_size, num_hypotheses)
        raw = self._decode_cached(direction, token_lists, limits, beams, num_hypotheses)
        if direction == "vi_to_en" and address_prior_enabled():
            for index, text in enumerate(texts):
                try:
                    raw[index] = self._address_repair(
                        raw[index], text, direction, beams, num_hypotheses, limits[index]
                    )
                except Exception:  # never fail a translation because of the repair decode
                    logger.exception("Address repair failed; keeping the model hypotheses")
        return [
            self._finish_hypotheses(hypotheses, text, direction)
            for hypotheses, text in zip(raw, texts)
        ]

    def _address_repair(
        self,
        hypotheses: List[CT2Hypothesis],
        text: str,
        direction: str,
        beams: int,
        num_hypotheses: int,
        limit: int,
    ) -> List[CT2Hypothesis]:
        """Second decode for a clause that speaks to the listener but came out as a story about
        a third person in EVERY hypothesis (so the n-best cannot help): the address word is
        written as the unambiguous "Bạn" for the model, and that n-best is kept when it no
        longer opens with a third-person pronoun. Other clauses are returned untouched."""
        if not hypotheses or not _VI_ADDRESS_OPENER.match(text or ""):
            return hypotheses
        if not all(_EN_THIRD_PERSON_OPENER.match(h.text or "") for h in hypotheses if h.text):
            return hypotheses
        plain = address_as_you(text)
        if plain == text:
            return hypotheses
        repaired = self._decode_cached(
            direction, [self.source_tokens(plain, direction)], [limit], beams, num_hypotheses
        )[0]
        if repaired and repaired[0].text and not _EN_THIRD_PERSON_OPENER.match(repaired[0].text):
            # Tried and rejected (29/11/2026): re-ordering this n-best towards the wording of
            # the first decode fixed "một viên" -> "one capsule" in one sentence of the drug
            # set but dropped "at a time" in another (even half BLEU 43.89 -> 43.47).
            return repaired
        return hypotheses

    def _decode_cached(
        self,
        direction: str,
        token_lists: List[List[str]],
        limits: List[int],
        beams: int,
        num_hypotheses: int,
    ) -> List[List[CT2Hypothesis]]:
        """Model n-best per token list (complete hypotheses only), from the session cache where
        the same source was decoded with the same settings before, else from one batch."""
        tokenizer = self._tokenizers[direction]
        target_code = LANG_CODES[self.family][direction.split("_to_")[1]]
        keys = [
            (direction, tuple(tokens), beams, num_hypotheses, limit)
            for tokens, limit in zip(token_lists, limits)
        ]
        raw: List[Optional[List[CT2Hypothesis]]] = [None] * len(token_lists)
        todo: List[int] = []
        for index, key in enumerate(keys):
            cached = self._repeat.get(key) if self._repeat_max else None
            if cached is not None:
                self._repeat.move_to_end(key)
                self.repeat_hits += 1
                raw[index] = [CT2Hypothesis(text=h.text, tokens=h.tokens) for h in cached]
            elif key in keys[:index] and self._repeat_max:
                continue  # the same clause twice in one utterance: decoded once (filled below)
            else:
                todo.append(index)
        if todo:
            results = self._translators[direction].translate_batch(
                [token_lists[i] for i in todo],
                target_prefix=[[target_code]] * len(todo),
                beam_size=beams,
                num_hypotheses=num_hypotheses,
                max_decoding_length=max(limits[i] for i in todo),
                return_end_token=True,
            )
            for index, result in zip(todo, results):
                hypotheses: List[CT2Hypothesis] = []
                for hyp in result.hypotheses:
                    if not hyp or hyp[-1] != tokenizer.eos_token:
                        # Hit max_decoding_length without EOS: never return truncated clinical text.
                        continue
                    body = [token for token in hyp[:-1] if token != target_code]
                    text_out = tokenizer.decode(
                        tokenizer.convert_tokens_to_ids(body), skip_special_tokens=True
                    ).strip()
                    hypotheses.append(CT2Hypothesis(text=text_out, tokens=len(hyp)))
                raw[index] = hypotheses
                if self._repeat_max and hypotheses:
                    self._repeat[keys[index]] = [
                        CT2Hypothesis(text=h.text, tokens=h.tokens) for h in hypotheses
                    ]
                    while len(self._repeat) > self._repeat_max:
                        self._repeat.popitem(last=False)
        for index, key in enumerate(keys):
            if raw[index] is None:  # duplicate clause inside this utterance
                first = keys.index(key)
                raw[index] = [CT2Hypothesis(text=h.text, tokens=h.tokens) for h in raw[first] or []]
        return [hypotheses or [] for hypotheses in raw]
