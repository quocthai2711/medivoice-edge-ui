"""In-process copy of the worker's default VI<->EN path (src/desktop/pipeline_client.py, cmd
"translate" with tier vinai_ct2): flash cache -> space_year_ranges -> EN ITN -> clause split ->
VinAI CT2 beam-5 n-best (drug-term handling) -> clause post-processing -> sentence
normalisation -> numbers as words -> advisory safety gate. Only the VinAI models are loaded.

Hooks for A/B (all default to the shipped behaviour):
  pre(text, direction) -> text       source rewrite before everything else
  decode kwargs                      beam, length_penalty, repetition_penalty, no_repeat_ngram, batch
  rerank(clause_src, hyps, direction) -> index   n-best choice (default 0)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# A/B runs compare against the behaviour shipped on 28/11: the switches of the changes under
# test are forced off here and each change is injected through a hook instead. MT_EXP_PROD=1
# leaves the repository defaults alone (final check of the production code path).
if os.environ.get("MT_EXP_PROD", "0") != "1":
    for _name in ("MEDIVOICE_MT_SPOKEN_SOURCE", "MEDIVOICE_MT_ADDRESS_PRIOR", "MEDIVOICE_MT_FILLER_OUT",
                  "MEDIVOICE_MT_REPEAT_CACHE", "MEDIVOICE_VI_ITN"):
        os.environ[_name] = "0"


class VinaiPath:
    def __init__(self, threads: int | None = None) -> None:
        from src.desktop import pipeline_client as pc
        from src.desktop.model_manifest import VINAI_CT2_DIRS
        from src.pipeline.ct2_translator import CT2Hypothesis, CT2Translator, LANG_CODES
        from src.pipeline.flash_cache import FlashCache
        from src.utils.text_similarity import TextSimilarityNormalizer

        self.pc = pc
        self.CT2Hypothesis = CT2Hypothesis
        self.codes = LANG_CODES["mbart_directional"]
        self.threads = int(threads if threads is not None else os.environ.get("MEDIVOICE_MT_THREADS", pc.CPU_THREADS))
        self.tr = CT2Translator("mbart_directional",
                                {d: str(ROOT / "models/mt/ct2" / n) for d, n in VINAI_CT2_DIRS.items()},
                                cpu_threads=self.threads)
        self.tr.load()
        self.tr.translate("Xin chào.", "vi_to_en")
        self.tr.translate("Hello.", "en_to_vi")
        self.normalizer = TextSimilarityNormalizer(pc.RUNTIME_NORMALIZATION)
        self.flash = FlashCache()
        self.flash.load()

    # ------------------------------------------------------------------ decode
    def _decode(self, clauses, tokens_list, direction, *, beam, nhyp, batch=False, **kw):
        tr = self.tr
        tok = tr._tokenizers[direction]
        target_code = self.codes[direction.split("_to_")[1]]
        translator = tr._translators[direction]

        def finish(result, clause):
            hyps = []
            for hyp in result.hypotheses:
                if not hyp or hyp[-1] != tok.eos_token:
                    continue
                body = [t for t in hyp[:-1] if t != target_code]
                hyps.append(self.CT2Hypothesis(text=tok.decode(tok.convert_tokens_to_ids(body), skip_special_tokens=True).strip(),
                                               tokens=len(hyp)))
            return [h.text for h in tr._finish_hypotheses(hyps, clause, direction)] or [""]

        if batch and len(clauses) > 1:
            maxlen = max(self.pc.max_new_tokens_for([t]) for t in tokens_list)
            results = translator.translate_batch(
                tokens_list, target_prefix=[[target_code]] * len(clauses), beam_size=max(beam, nhyp),
                num_hypotheses=nhyp, max_decoding_length=maxlen, return_end_token=True, **kw)
            return [finish(r, c) for r, c in zip(results, clauses)]
        out = []
        for clause, tokens in zip(clauses, tokens_list):
            res = translator.translate_batch(
                [tokens], target_prefix=[[target_code]], beam_size=max(beam, nhyp), num_hypotheses=nhyp,
                max_decoding_length=self.pc.max_new_tokens_for([tokens]), return_end_token=True, **kw)[0]
            out.append(finish(res, clause))
        return out

    # ------------------------------------------------------------------ worker path
    def translate(self, text: str, direction: str, *, pre=None, beam=None, nhyp=None, batch=False,
                  rerank=None, use_flash=True, en_itn=True, split=True, address_repair=None, **decode_kw) -> dict:
        pc = self.pc
        src_lang, tgt_lang = direction.split("_to_")
        text = (text or "").strip()
        if not text:
            return {"out": "", "codes": ["empty_source"], "mt_ms": 0.0, "flash": False}
        t_all = time.perf_counter()
        if use_flash:
            cached = self.flash.lookup(text, src_lang)
            if cached is not None and cached.target_lang == tgt_lang:
                ok, codes = pc.evaluate_clinical_safety(text, cached.translated_text, src_lang, tgt_lang)
                return {"out": cached.translated_text if ok else "", "codes": list(codes), "mt_ms": 0.2,
                        "flash": True, "src": text, "clauses": [text], "nbest": [[cached.translated_text]]}
        model_src = pc.space_year_ranges(text)
        if pre is not None:  # model input only: the gate still compares the original text
            model_src = pre(model_src, direction)
        if direction == "en_to_vi" and en_itn:
            model_src = pc.en_number_words_to_digits(model_src)
        clauses = (pc.split_utterance_sentences(model_src) or [model_src]) if split else [model_src]
        beam = beam or pc.VINAI_NUM_BEAMS
        nhyp = nhyp or beam
        t0 = time.perf_counter()
        tokens_list = [self.tr.source_tokens(c, direction) for c in clauses]
        if any(len(t) > pc.MAX_CLAUSE_TOKENS for t in tokens_list):
            return {"out": "", "codes": ["source_text_too_long"], "mt_ms": 0.0, "flash": False, "src": text}
        nbest = self._decode(clauses, tokens_list, direction, beam=beam, nhyp=nhyp, batch=batch, **decode_kw)
        repaired = []
        if address_repair and direction == "vi_to_en":
            # Address repair: the clause opens with a bare address word, yet every hypothesis
            # opens with a third-person pronoun -> decode once more with the address word
            # written as the unambiguous "Bạn" and keep that n-best if it speaks to the listener.
            from src.pipeline import ct2_translator as ct2

            for i, clause in enumerate(clauses):
                m = ct2._VI_ADDRESS_OPENER.match(clause)
                if not m or not nbest[i] or not all(ct2._EN_THIRD_PERSON_OPENER.match(h or "") for h in nbest[i] if h):
                    continue
                alt = address_repair(clause)
                if alt == clause:
                    continue
                alt_tokens = self.tr.source_tokens(alt, direction)
                alt_nbest = self._decode([clause], [alt_tokens], direction, beam=beam, nhyp=nhyp, **decode_kw)[0]
                if alt_nbest and alt_nbest[0] and not ct2._EN_THIRD_PERSON_OPENER.match(alt_nbest[0]):
                    nbest[i] = alt_nbest
                    repaired.append(i)
        pick = [0] * len(clauses)
        if rerank is not None:
            pick = [rerank(c, h, direction) for c, h in zip(clauses, nbest)]
        raw = [h[i] for h, i in zip(nbest, pick)]
        t_n0 = time.perf_counter()
        norm = [pc.postprocess_clause(r, c, direction, self.normalizer) for c, r in zip(clauses, raw)]
        mt_ms = (time.perf_counter() - t0) * 1000.0
        out = " ".join(c for c in norm if c).strip()
        if out:
            out = self.normalizer.normalize_surface(pc._DEFAULT_LEXICON.post_process(out, direction, text),
                                                    source_text=text, direction=direction)
        if out and pc.numbers_as_words():
            out = pc.verbalize_numbers(out, tgt_lang)
        norm_ms = (time.perf_counter() - t_n0) * 1000.0
        ok, codes = pc.evaluate_clinical_safety(text, out, src_lang, tgt_lang, clause_pairs=list(zip(clauses, norm)))
        return {"out": out if ok else "", "raw": " ".join(raw), "codes": list(codes), "mt_ms": round(mt_ms, 1),
                "norm_ms": round(norm_ms, 2), "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
                "flash": False, "src": text, "clauses": clauses, "nbest": nbest, "pick": pick, "repaired": repaired,
                "src_tokens": [len(t) for t in tokens_list]}
