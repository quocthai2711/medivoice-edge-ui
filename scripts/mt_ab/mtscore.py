"""Shared scoring helpers (same metrics as scripts/score_eval_output.py and score_critical_info.py)."""
from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sacrebleu.metrics import BLEU, CHRF  # noqa: E402

import score_critical_info as sci  # noqa: E402


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tok_for(tgt: str) -> str:
    return "zh" if tgt == "zh" else ("flores200" if tgt == "ko" else "13a")


def mt_scores(hyps, refs, tgt) -> dict:
    if not hyps:
        return {}
    tok = tok_for(tgt)
    hn, rn = [norm(x) for x in hyps], [norm(x) for x in refs]
    b = BLEU(tokenize=tok).corpus_score(hyps, [refs])
    return {
        "n": len(hyps),
        "bleu": round(b.score, 2),
        "bp": round(b.bp, 3),
        "chrf2": round(CHRF().corpus_score(hyps, [refs]).score, 2),
        "chrfpp": round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2),
        "bleu_btc": round(BLEU(tokenize=tok).corpus_score(hn, [rn]).score, 2),
        "chrfpp_btc": round(CHRF(word_order=2).corpus_score(hn, [rn]).score, 2),
    }


def critical(rows, src: str, tgt: str) -> dict:
    """rows: dicts with source (reference source text), ref, hyp. Same rules as score_critical_info.score."""
    keys = ("numbers", "negation", "units", "names")
    cats = {k: [0, 0] for k in keys}
    fails = {k: [] for k in keys}
    for r in rows:
        ref, hyp = r["ref"], r.get("hyp") or ""
        checks = []
        rv = sci.num_values(ref, tgt)
        if rv:
            checks.append(("numbers", Counter(map(float, sci.num_values(hyp, tgt))) == Counter(map(float, rv))))
        if (sci.negated(r["source"], src) if tgt == "vi" else sci.negated(ref, tgt)):
            checks.append(("negation", sci.negated(hyp, tgt)))
        u = sci.units(ref, tgt)
        if u:
            checks.append(("units", u <= sci.units(hyp, tgt)))
        n = sci.names(ref, tgt)
        if n:
            hl = sci.clean(hyp)
            checks.append(("names", all(x.lower() in hl for x in n)))
        for k, ok in checks:
            cats[k][1] += 1
            if ok:
                cats[k][0] += 1
            else:
                fails[k].append(r.get("id"))
    tc = sum(v[0] for v in cats.values())
    tn = sum(v[1] for v in cats.values())
    return {"correct": tc, "items": tn, "acc": round(100 * tc / tn, 1) if tn else None,
            "cats": {k: f"{v[0]}/{v[1]}" for k, v in cats.items()}, "fails": fails}


def pct(xs, q):
    ys = sorted(xs)
    if not ys:
        return None
    return round(ys[min(len(ys) - 1, int(round(q * (len(ys) - 1))))], 1)


def fmt(s: dict) -> str:
    if not s:
        return "-"
    return f"BLEU {s['bleu']:5.2f} chrF2 {s['chrf2']:5.2f} chrF++ {s['chrfpp']:5.2f} | btc BLEU {s['bleu_btc']:5.2f} chrF++ {s['chrfpp_btc']:5.2f} (BP {s['bp']}, n={s['n']})"
