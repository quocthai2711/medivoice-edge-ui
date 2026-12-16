"""Drug and medication terminology for MediVoice Edge.

Public API:

* ``correct_asr_terms(text, lang) -> (text, corrections)``: conservative post-ASR
  correction of misrecognised drug names (called on every final transcript).
* ``load_lexicon()``: the curated, language-extensible lexicon
  (``configs/medical_terms/drug_lexicon.json``; keys per language: vi, en, zh, ko).
* ``protect_drug_terms`` / ``restore_drug_terms`` / ``fix_drug_terms``: MT term handling.
* ``drug_term_issues``: safety-gate check that every source drug name survives MT.
"""

import os

from .asr_correction import correct_asr_terms
from .lexicon import DrugLexicon, TermEntry, load_lexicon
from .mt_terms import (
    drug_term_issues,
    fix_drug_terms,
    protect_drug_terms,
    rank_hypotheses,
    restore_drug_terms,
)
from .phonetic import phonetic_key



def drug_terms_enabled() -> bool:
    """MT/safety drug-term handling is on unless MEDIVOICE_DRUG_TERMS=0 (A/B runs)."""
    return os.environ.get("MEDIVOICE_DRUG_TERMS", "1").strip() != "0"


__all__ = [
    "drug_terms_enabled",
    "DrugLexicon",
    "TermEntry",
    "correct_asr_terms",
    "drug_term_issues",
    "fix_drug_terms",
    "load_lexicon",
    "phonetic_key",
    "protect_drug_terms",
    "rank_hypotheses",
    "restore_drug_terms",
]
