"""HY-MT / Rosetta decode grid on the organiser samples (leave-one-out examples), with a
persistent decode cache so variants can be added without repeating decodes (greedy =
deterministic).

    hy_exp.py --direction vi-zh --split dev --input text --rps 1.05 --ks 0 2 --out X.jsonl

Each output row: id, idx, src (the text given to MT), ref, outs[variant] = {text, ms, pt, ct, finish}.
variant = f"k{k}_rp{rp}_{norm}" (+ f"_{tmpl}" when tmpl != card, + "_"+backend when not hy-mt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SCRATCH = ROOT / "data" / "reports" / "mt_2026_11"
(SCRATCH / "out").mkdir(parents=True, exist_ok=True)
TRACE = {"zh": Path(r"D:\QBao projects\_tmp\ovac_selftest\final_vi_zh\trace_run1.jsonl"),
         "ko": Path(r"D:\QBao projects\_tmp\ovac_selftest\final_vi_ko\trace_run1.jsonl")}
_ZH = {"zh": "中文", "vi": "越南语", "ko": "韩语", "en": "英语"}
ROSETTA_EXTRA = {
    "card": None,
    "tone": ["Tone: Polite and conversational"],
    "ctx": ["Context: A face-to-face spoken conversation; the speaker is talking to the listener."],
    "ctxtone": ["Context: A face-to-face spoken conversation; the speaker is talking to the listener.",
                "Tone: Polite and conversational"],
    "gloss": ["{glossary}"],
}


def load_cache(path: Path) -> dict:
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def build_prompt(tmpl, text, src, tgt, terms, examples):
    from src.pipeline.pairs.mt import hy_prompt

    if tmpl == "concise":
        # card templates + one style clause ("the translation should be concise and colloquial")
        base = hy_prompt(text, src, tgt, terms or None, examples or None)
        if examples:
            return base.replace("，注意不需要翻译上文", "，译文要简洁口语化，注意不需要翻译上文", 1)
        if "注意只需要输出" in base:
            return base.replace("，注意只需要输出", "，译文要简洁口语化，注意只需要输出", 1)
        return base
    if tmpl == "card" or not examples:
        return hy_prompt(text, src, tgt, terms or None, examples or None)
    if tmpl == "fewterms":
        # examples through the terminology-intervention template (explicit source -> target lines)
        return hy_prompt(text, src, tgt, list(terms or []) + list(examples), None)
    if tmpl == "ctxterms":
        # contextual template, but each example as an explicit "source 翻译成 target" line
        ctx = "\n".join(f"{s} 翻译成 {t}" for s, t in examples)
        head = ""
        if terms:
            head = "参考下面的翻译：\n" + "\n".join(f"{s} 翻译成 {t}" for s, t in terms) + "\n\n"
        return (f"{head}{ctx}\n参考上面的信息，把下面的文本翻译成{_ZH[tgt]}，"
                f"注意不需要翻译上文，也不要额外解释：\n{text}")
    raise SystemExit(f"unknown tmpl {tmpl}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True)
    ap.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    ap.add_argument("--input", default="text", choices=("text", "asr", "drugs"))
    ap.add_argument("--rps", nargs="+", type=float, default=[1.05])
    ap.add_argument("--ks", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--norms", nargs="+", default=["none"])
    ap.add_argument("--tmpls", nargs="+", default=["card"])
    ap.add_argument("--min-sim", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--backend", default="hy-mt", help="hy-mt | rosetta-4b")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from src.pipeline.pairs import PairEngines, load_config
    from src.pipeline.pairs.mt import clean_llm_output, gemma_mt_prompt
    from src.pipeline.pairs.samples import load_samples
    from src.pipeline.pairs.textnorm import ko_join_syllables, vi_asr_normalize

    src, tgt = a.direction.split("-")
    foreign = tgt if src == "vi" else src
    if a.input == "drugs":
        rows = []
        fn, key = ("vi_to_en_drugs.jsonl", "vi") if src == "vi" else ("en_to_vi_drugs.jsonl", "en")
        for i, line in enumerate((ROOT / "data/challenge/drugs" / fn).read_text(encoding="utf-8").splitlines()):
            if line.strip():
                r = json.loads(line)
                rows.append({"id": r["id"], "idx": i, src: r[key], tgt: ""})
    else:
        rows = load_samples("vi_" + foreign)
        rows = [dict(r, idx=i) for i, r in enumerate(rows)]
    if a.split != "all":
        rows = [r for r in rows if r["idx"] % 2 == (0 if a.split == "dev" else 1)]
    if a.limit:
        rows = rows[: a.limit]
    asr = {}
    if a.input == "asr":
        suffix = "_V" if src == "vi" else ("_ZH" if src == "zh" else "_KO")
        for line in TRACE[foreign].read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                if t["id"].endswith(suffix):
                    asr[t["id"][: -len(suffix)].replace("_", "-")] = (t.get("asr_text") or "").strip()

    cfg = load_config()
    if a.threads:
        cfg["mt"]["backends"][a.backend]["n_threads"] = a.threads
    eng = PairEngines(cfg)
    tr = eng._backend(a.backend)
    t0 = time.perf_counter()
    tr.load()
    print(f"loaded {a.backend} in {time.perf_counter() - t0:.1f}s threads={tr.n_threads}", flush=True)
    llm = tr._llm
    cache_path = SCRATCH / "out" / ("hy_cache.jsonl" if a.backend == "hy-mt" else f"{a.backend}_cache.jsonl")
    cache = load_cache(cache_path)
    cache_fh = open(cache_path, "a", encoding="utf-8")
    stats = {"decodes": 0, "cached": 0}
    gemma = getattr(tr, "family", "") == "gemma-mt"

    def decode(prompt: str, rp: float) -> dict:
        key = hashlib.sha1(json.dumps([prompt, rp, a.max_tokens], ensure_ascii=False).encode("utf-8")).hexdigest()
        if key in cache:
            stats["cached"] += 1
            return cache[key]
        t = time.perf_counter()
        if gemma:
            toks = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
            out = llm.create_completion(toks, temperature=0.0, top_k=1, top_p=1.0, repeat_penalty=1.0,
                                        max_tokens=a.max_tokens, stop=["<end_of_turn>", "<eos>"])
            raw = out["choices"][0]["text"]
        else:
            out = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}], temperature=0.0, top_k=1,
                                             top_p=1.0, repeat_penalty=rp, max_tokens=a.max_tokens)
            raw = out["choices"][0]["message"]["content"]
        ms = (time.perf_counter() - t) * 1000
        usage = out.get("usage") or {}
        rec = {"key": key, "raw": raw, "text": clean_llm_output(raw), "finish": out["choices"][0].get("finish_reason"),
               "ms": round(ms, 1), "pt": usage.get("prompt_tokens"), "ct": usage.get("completion_tokens"),
               "threads": tr.n_threads}
        cache[key] = rec
        cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cache_fh.flush()
        stats["decodes"] += 1
        return rec

    if gemma:
        decode(gemma_mt_prompt("Xin chào.", "vi", "zh", tr.style), 1.0)
    else:
        decode("将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nXin chào.", 1.05)  # warm-up
    out_fh = open(a.out, "w", encoding="utf-8")
    sfx = "" if a.backend == "hy-mt" else "_" + a.backend
    for n, r in enumerate(rows):
        text = r[src] if a.input in ("text", "drugs") else asr.get(r["id"], "")
        item = {"id": r["id"], "idx": r["idx"], "src_ref": r[src], "src": text, "ref": r[tgt], "outs": {}, "ex": {}}
        if not text:
            out_fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            continue
        for norm in a.norms:
            t_in = text
            if norm == "vinorm" and src == "vi":
                t_in = vi_asr_normalize(t_in, question=True, lead_comma=True)
            elif norm == "kojoin" and src == "ko":
                t_in = ko_join_syllables(t_in)
            elif norm.startswith("py:"):
                import importlib

                mod = importlib.import_module(norm[3:].split(":")[0])
                t_in = getattr(mod, norm[3:].split(":")[1])(t_in, src)
            item.setdefault("norm_src", {})[norm] = t_in
            terms = eng.glossary.match(t_in, src, tgt)
            if gemma:
                for tmpl in a.tmpls:
                    prompt = gemma_mt_prompt(t_in, src, tgt, tr.style)
                    extra = ROSETTA_EXTRA.get(tmpl)
                    if extra:  # optional instruction lines of the Rosetta model card (Context / Tone / Glossary)
                        lines = list(extra)
                        if "{glossary}" in lines:
                            lines.remove("{glossary}")
                            if terms:
                                lines += ["Glossary:"] + [f"- {s} -> {t}" for s, t in terms]
                        marker = "Provide the final translation immediately"
                        prompt = prompt.replace(marker, "".join(l + "\n" for l in lines) + marker, 1)
                    rec = decode(prompt, 1.0)
                    name = f"k0_rp1.0_{norm}{sfx}" + ("" if tmpl == "card" else f"_{tmpl}")
                    item["outs"][name] = {x: rec[x] for x in ("text", "ms", "pt", "ct", "finish")}
                continue
            for k in a.ks:
                examples = []
                if k > 0:
                    examples = [(s, t) for _, s, t in eng.memory.lookup(
                        t_in, src, tgt, k=k, min_sim=a.min_sim, exclude_ids={r["id"]}, skip_identical=True)]
                item["ex"][f"k{k}_{norm}"] = examples
                for tmpl in (a.tmpls if k > 0 else [t for t in a.tmpls if t in ("card", "concise")] or ["card"]):
                    prompt = build_prompt(tmpl, t_in, src, tgt, terms, examples)
                    for rp in a.rps:
                        rec = decode(prompt, rp)
                        name = f"k{k}_rp{rp}_{norm}" + ("" if tmpl == "card" else f"_{tmpl}")
                        item["outs"][name] = {x: rec[x] for x in ("text", "ms", "pt", "ct", "finish")}
        out_fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        out_fh.flush()
        if n % 10 == 0:
            print(n, item["id"], {k: v["text"][:40] for k, v in item["outs"].items()}, flush=True)
    out_fh.close()
    cache_fh.close()
    print("done", stats, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
