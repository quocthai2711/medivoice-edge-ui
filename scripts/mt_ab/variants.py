"""Variant registry for vinai_exp.py: name -> kwargs of VinaiPath.translate."""
from __future__ import annotations

import exp_norm

def _gate_rerank(clause_src, hyps, direction):
    """First n-best hypothesis (served form) that passes the clinical gate, else the top one."""
    from src.desktop import pipeline_client as pc
    from src.utils.text_similarity import TextSimilarityNormalizer

    global _NORM
    try:
        _NORM
    except NameError:
        _NORM = TextSimilarityNormalizer(pc.RUNTIME_NORMALIZATION)
    s, t = direction.split("_to_")
    term = pc._lexicon_terminology(s, t)
    for i, h in enumerate(hyps):
        served = pc.postprocess_clause(h, clause_src, direction, _NORM)
        if served and pc.validate_translation(clause_src, served, s, t, terminology=term).safe:
            return i
    return 0


VARIANTS: dict[str, dict] = {
    "gaterank": {"rerank": _gate_rerank},
    "base": {},
    "vilead": {"pre": exp_norm.pre_vi_lead, "only": "vi_to_en"},
    "vireply": {"pre": exp_norm.pre_vi_reply, "only": "vi_to_en"},
    "enfill": {"pre": exp_norm.pre_en_fill, "only": "en_to_vi"},
    "addr": {"address_repair": exp_norm.vi_address_to_ban, "only": "vi_to_en"},
    "viitn": {"pre": exp_norm.pre_vi_itn, "only": "vi_to_en"},
    "viall": {"pre": exp_norm.pre_vi_all, "address_repair": exp_norm.vi_address_to_ban, "only": "vi_to_en"},
    "vifinal": {"pre": exp_norm.pre_vi_reply, "address_repair": exp_norm.vi_address_to_ban, "only": "vi_to_en"},
    "vifinal_batch": {"pre": exp_norm.pre_vi_reply, "address_repair": exp_norm.vi_address_to_ban, "batch": True},
    "prenorm": {"pre": exp_norm.pre_both},
    "prenorm_batch": {"pre": exp_norm.pre_both, "batch": True},
    "batch": {"batch": True},
    "beam2": {"beam": 2},
    "beam3": {"beam": 3},
    "beam4": {"beam": 4},
    "beam8": {"beam": 8},
    "lp0.8": {"length_penalty": 0.8},
    "lp1.2": {"length_penalty": 1.2},
    "nosplit": {"split": False},
    "noflash": {"use_flash": False, "only_flash": True},
}
