"""How often does a spoken organiser sentence get ITS OWN sample pair as a style example?
(the app has no ids: only an exactly identical normalised source is skipped)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402,F401

from src.pipeline.pairs import PairEngines, load_config  # noqa: E402
from src.pipeline.pairs.memory import _cos, _grams  # noqa: E402
from src.pipeline.pairs.samples import load_samples  # noqa: E402
from src.pipeline.pairs.textnorm import cer_normalize  # noqa: E402

eng = PairEngines(load_config())
for pair, foreign, trace in (("vi_zh", "zh", r"D:\QBao projects\_tmp\ovac_selftest\final_vi_zh\trace_run1.jsonl"),
                             ("vi_ko", "ko", r"D:\QBao projects\_tmp\ovac_selftest\final_vi_ko\trace_run1.jsonl")):
    rows = load_samples(pair)
    by_id = {r["id"]: (i, r) for i, r in enumerate(rows)}
    asr = {}
    for line in Path(trace).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            asr[t["id"]] = (t.get("asr_text") or "").strip()
    for src, tgt, suffix in (("vi", foreign, "_V"), (foreign, "vi", "_" + foreign.upper())):
        for split, par in (("DEV", 0), ("TEST", 1), ("ALL", None)):
            n = own = exact = with_ex = 0
            sims = []
            for rid, (i, r) in by_id.items():
                if par is not None and i % 2 != par:
                    continue
                text = asr.get(rid.replace("-", "_") + suffix, "")
                if not text:
                    continue
                n += 1
                if cer_normalize(text) == cer_normalize(r[src]):
                    exact += 1
                ex = eng.memory.lookup(text, src, tgt, k=2, min_sim=0.3, skip_identical=True)
                with_ex += bool(ex)
                if any(s == r[src] for _, s, _ in ex):
                    own += 1
                    sims.append(_cos(_grams(text), _grams(r[src])))
            lo = f"{min(sims):.2f}" if sims else "-"
            print(f"{src}->{tgt} {split:4s} n={n}: recogniser text identical to the sample {exact}; sentences with examples {with_ex}; "
                  f"own sample pair among the examples {own} (similarity min {lo})")
