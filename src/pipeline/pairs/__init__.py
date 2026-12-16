"""Offline ASR / MT / TTS engines for the VI<->ZH and VI<->KO pairs.

One ``PairEngines`` per process. Models load lazily on first use and are shared between
directions (one MT model serves vi->zh, zh->vi, vi->ko and ko->vi when the config says so;
one SenseVoice model serves zh and ko ASR). Configuration: ``configs/pairs.yaml``.

    eng = PairEngines()
    eng.transcribe(audio_16k_float32, "ko")   # {"text", "confidence", "avg_logprob", "ms", "language"}
    eng.translate("Anh đau ở đâu?", "vi", "ko")  # {"text", "ms", "n_best", "backend", "glossary"}
    audio, sr = eng.synthesize("어디가 아프세요?", "ko")
    for chunk, sr in eng.synthesize_stream(text, "zh"): ...
    eng.supported()

Vietnamese ASR / TTS delegate to the VI<->EN stack (PhoWhisper through ``FastWhisper`` and
VieNeu through ``VieNeuClient``) unless the caller injects its own engines with
``PairEngines(delegates={"asr": {"vi": obj}, "tts": {"vi": obj}})``: an ASR delegate needs
``transcribe(audio, lang) -> dict`` and a TTS delegate ``stream(text) -> Iterator[ndarray]``
plus ``sample_rate``.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterator

import numpy as np

from .glossary import Glossary
from .ko_style import to_haeyo
from .memory import TranslationMemory, example_copy_score, example_hijacked
from .numbers import tts_text
from .textnorm import ko_join_syllables, vi_asr_normalize

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "pairs.yaml"
LANGS = ("vi", "zh", "ko")


def load_config(path: str | Path | None = None) -> dict:
    import yaml

    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _spec_key(spec: dict) -> tuple:
    return tuple(sorted((k, str(v)) for k, v in spec.items()))


def _consensus_members(cons: dict) -> list[str]:
    return [n for n in [cons.get("llm"), cons.get("direct"), cons.get("pivot_en"), *(cons.get("extra_llms") or [])] if n]


def _model_present(spec: dict, root: Path) -> bool:
    if spec.get("family") == "vieneu":
        return (root / "models" / "tts" / "vieneu_hf").is_dir() and (root / ".venv-tts").is_dir()
    if spec.get("family") == "vinai":
        return all(spec.get(k) and (root / spec[k] / "model.bin").is_file() for k in ("vi_to_en", "en_to_vi"))
    path = spec.get("path")
    return bool(path) and (root / path).exists()


class _VieNeuVoice:
    """Adapter: VieNeu streaming client -> ``stream(text)`` / ``sample_rate``."""

    def __init__(self, voice: str | None = None):
        from src.pipeline.vieneu_client import VieNeuClient

        self.voice = voice
        self._client = VieNeuClient()

    def load(self) -> None:
        self._client.start()

    @property
    def sample_rate(self) -> int:
        self.load()
        return int(self._client.sample_rate)

    def stream(self, text: str):
        self.load()
        yield from self._client.stream(text, voice=self.voice)

    def close(self) -> None:
        self._client.close()


class _LangVoice:
    """A multilingual voice bound to one language (``stream(text)`` / ``sample_rate``)."""

    def __init__(self, voice, lang: str):
        self.voice = voice
        self.lang = lang

    def load(self) -> None:
        self.voice.load()

    @property
    def sample_rate(self) -> int:
        return self.voice.sample_rate

    def stream(self, text: str):
        return self.voice.stream(text, lang=self.lang)


class PairEngines:
    def __init__(self, config: dict | str | Path | None = None, root: str | Path | None = None,
                 delegates: dict | None = None):
        self.cfg = config if isinstance(config, dict) else load_config(config)
        self.root = Path(root) if root else ROOT
        self.delegates = {"asr": {}, "tts": {}, **(delegates or {})}
        self._instances: dict[tuple, object] = {}
        self._lock = threading.RLock()
        gl = self.cfg.get("glossary") or {}
        self.glossary = Glossary.from_file(self.root / gl["path"], max_terms=gl.get("max_terms", 8)) \
            if gl.get("path") and (self.root / gl["path"]).is_file() else Glossary([])
        tm = self.cfg.get("memory") or {}
        self.memory_cfg = {"k": int(tm.get("k", 2)), "min_sim": float(tm.get("min_sim", 0.3)),
                           "exact": bool(tm.get("exact", True)), "enabled": bool(tm.get("paths")),
                           "guard": bool(tm.get("guard", True)),
                           "guard_min_chrf": float(tm.get("guard_min_chrf", 20.0)),
                           # "always": every example-guided sentence is decoded a second time
                           # without examples; "lazy": only when the output borrows from an
                           # example target (memory.example_copy_score >= guard_lazy_min).
                           # One mode for every direction, or a mapping per direction:
                           # {default: always, vi-zh: lazy} (see _guard_mode).
                           "guard_mode": tm.get("guard_mode", "always"),
                           "guard_lazy_min": float(tm.get("guard_lazy_min", 20.0)),
                           "guard_copy_chrf": float(tm.get("guard_copy_chrf", 60.0)),
                           "guard_copy_agree": float(tm.get("guard_copy_agree", 50.0))}
        self.memory = TranslationMemory.from_jsonl([self.root / p for p in tm.get("paths", [])]) \
            if self.memory_cfg["enabled"] else TranslationMemory([])
        # Translation mode per foreign language ("fast" | "accurate", mt.modes in the config).
        self._active_modes: dict[str, str] = {
            lang: str((spec or {}).get("default", "fast"))
            for lang, spec in ((self.cfg.get("mt") or {}).get("modes") or {}).items()}
        # Session cache of exact repeats ("Vâng.", "Cảm ơn."): the last mt.repeat_cache results
        # per (text, direction, mode); 0 = off. Decoding is greedy / beam, so a repeat would
        # produce the same text again; the caller's safety gate still runs on every result.
        self._repeat_max = int((self.cfg.get("mt") or {}).get("repeat_cache", 0) or 0)
        self._repeat: OrderedDict = OrderedDict()

    def _guard_mode(self, src: str, tgt: str) -> str:
        """Example-hijack guard mode of one direction: "always" | "lazy". memory.guard_mode is
        either one mode for every direction or a mapping {default: ..., "vi-zh": ...}."""
        mode = self.memory_cfg.get("guard_mode", "always")
        if isinstance(mode, dict):
            mode = mode.get(f"{src}-{tgt}", mode.get("default", "always"))
        return "lazy" if str(mode).strip().lower() == "lazy" else "always"

    # ------------------------------------------------------------------ modes
    def _modes_cfg(self, lang: str) -> dict:
        spec = ((self.cfg.get("mt") or {}).get("modes") or {}).get(lang) or {}
        return {k: (v or {}) for k, v in spec.items() if k != "default" and isinstance(v, (dict, type(None)))}

    def modes(self, lang: str, installed_only: bool = True) -> list[str]:
        """Translation modes of the pair vi<->``lang`` in config order ("fast" first);
        ``installed_only`` drops a mode whose models are not on disk. A language without
        ``mt.modes`` has the single mode "fast"."""
        names = list(self._modes_cfg(lang)) or ["fast"]
        if not installed_only:
            return names
        out = []
        for name in names:
            try:
                ok = all(self._mt_present(s, t, name) for s, t in self.pairs() if lang in (s, t))
            except ValueError:
                ok = False
            if ok:
                out.append(name)
        return out or names[:1]

    def mode(self, lang: str) -> str:
        """Active translation mode of the pair vi<->``lang``."""
        return getattr(self, "_active_modes", {}).get(lang, "fast")

    def set_mode(self, lang: str, mode: str) -> list[str]:
        """Select ``mode`` for vi<->``lang`` (ValueError when unknown). MT models used only by
        the previous mode are freed now; the new mode's models load on first use (or call
        ``preload_mode``). Returns the released backend names."""
        mode = str(mode)
        if mode not in self.modes(lang, installed_only=False):
            raise ValueError(f"unknown translation mode {mode!r} for {lang} "
                             f"(have {self.modes(lang, installed_only=False)})")
        old = self.mode(lang)
        if old == mode:
            return []
        directions = [(s, t) for s, t in self.pairs() if lang in (s, t)]
        before = set().union(*(self._mt_names(s, t, old) for s, t in directions)) if directions else set()
        if not hasattr(self, "_active_modes"):
            self._active_modes = {}
        self._active_modes[lang] = mode
        keep = set()
        for s, t in self.pairs():
            other = t if s == "vi" else s
            keep |= self._mt_names(s, t, self.mode(other))
        return self._drop_backends(before - keep, drop_consensus=True)

    def preload_mode(self, lang: str, mode: str | None = None) -> None:
        """Load the MT models of ``mode`` (default: active) for both directions of vi<->lang."""
        for s, t in self.pairs():
            if lang in (s, t):
                self._mt(s, t, mode)[1].load()

    def _mode_for(self, src: str, tgt: str, mode: str | None) -> str:
        foreign = tgt if src == "vi" else src
        if mode is None:
            return self.mode(foreign)
        if mode not in self.modes(foreign, installed_only=False):
            raise ValueError(f"unknown translation mode {mode!r} for {foreign}")
        return mode

    def _mt_cfg(self, src: str, tgt: str, mode: str | None = None) -> dict:
        """``mt`` config with the overrides of the direction's mode (mt.modes.<lang>.<mode>:
        ``directions`` merged, ``consensus`` / ``term_backend`` replaced)."""
        mt = dict(self.cfg.get("mt") or {})
        foreign = tgt if src == "vi" else src
        over = self._modes_cfg(foreign).get(self._mode_for(src, tgt, mode)) or {}
        if over.get("directions"):
            mt["directions"] = {**(mt.get("directions") or {}), **over["directions"]}
        for key in ("consensus", "term_backend"):
            if key in over:
                mt[key] = over[key]
        return mt

    # ------------------------------------------------------------------ plumbing
    def _shared(self, kind: str, spec: dict, builder):
        key = (kind, _spec_key(spec))
        with self._lock:
            inst = self._instances.get(key)
            if inst is None:
                inst = builder(spec)
                self._instances[key] = inst
            return inst

    def _asr(self, lang: str):
        if lang in self.delegates.get("asr", {}):
            return self.delegates["asr"][lang]
        spec = (self.cfg.get("asr") or {}).get(lang)
        if not spec:
            raise ValueError(f"no ASR configured for {lang}")
        from .asr import build_asr

        return self._shared("asr", spec, lambda s: build_asr(s, self.root))

    def _mt_spec(self, src: str, tgt: str, mode: str | None = None) -> tuple[str, dict]:
        mt = self._mt_cfg(src, tgt, mode)
        name = (mt.get("directions") or {}).get(f"{src}-{tgt}") or mt.get("default")
        if not name or name not in (mt.get("backends") or {}):
            raise ValueError(f"no MT backend configured for {src}->{tgt}")
        return name, mt["backends"][name]

    def _mt_present(self, src: str, tgt: str, mode: str | None = None) -> bool:
        """Every model the direction needs in ``mode`` is on disk (consensus: all members)."""
        backends = (self.cfg.get("mt") or {}).get("backends") or {}
        cons = self._consensus_spec(src, tgt, mode)
        if cons:
            return all(n in backends and _model_present(backends[n], self.root) for n in _consensus_members(cons))
        return _model_present(self._mt_spec(src, tgt, mode)[1], self.root)

    def _backend(self, name: str):
        from .mt import build_translator

        spec = ((self.cfg.get("mt") or {}).get("backends") or {}).get(name)
        if not spec:
            raise ValueError(f"unknown MT backend {name!r}")
        return self._shared("mt", spec, lambda s: build_translator(s, self.root))

    def _consensus_spec(self, src: str, tgt: str, mode: str | None = None) -> dict | None:
        cons = self._mt_cfg(src, tgt, mode).get("consensus") or {}
        return cons if f"{src}-{tgt}" in (cons.get("directions") or []) else None

    def _consensus_cfg(self, src: str, tgt: str, mode: str | None = None) -> dict | None:
        """The consensus config when it covers src->tgt (in ``mode``) and every member model
        is on disk, else None (the direction then falls back to its single backend)."""
        cons = self._consensus_spec(src, tgt, mode)
        if not cons:
            return None
        backends = (self.cfg.get("mt") or {}).get("backends") or {}
        if not all(n in backends and _model_present(backends[n], self.root) for n in _consensus_members(cons)):
            if not getattr(self, "_consensus_warned", False):
                logger.warning("MT consensus disabled for %s->%s: a member model is missing", src, tgt)
                self._consensus_warned = True
            return None
        return cons

    def _mt(self, src: str, tgt: str, mode: str | None = None):
        cons = self._consensus_cfg(src, tgt, mode)
        if cons:
            from .ensemble import ConsensusMT

            def build(_spec):
                extra = [(n, self._backend(n)) for n in cons.get("extra_llms") or []]
                return ConsensusMT(self._backend(cons["llm"]), self._backend(cons["direct"]),
                                   self._backend(cons["pivot_en"]) if cons.get("pivot_en") else None,
                                   parallel=cons.get("parallel", True),
                                   guard_min_chrf=cons.get("guard_min_chrf", 0.0),
                                   extra_llms=extra, direct_nbest=int(cons.get("direct_nbest", 1)),
                                   names={"llm": cons["llm"], "direct": cons["direct"]})

            key = {k: v for k, v in cons.items() if k != "directions"}
            return "consensus", self._shared("mt-consensus", key, build)
        name, _ = self._mt_spec(src, tgt, mode)
        return name, self._backend(name)

    def _tts(self, lang: str):
        if lang in self.delegates.get("tts", {}):
            return self.delegates["tts"][lang]
        spec = (self.cfg.get("tts") or {}).get(lang)
        if not spec:
            raise ValueError(f"no TTS configured for {lang}")
        if spec.get("family") == "vieneu" and getattr(self, "_vieneu_failed", False):
            spec = spec["fallback"]
        if spec.get("family") == "vieneu":
            try:
                if not _model_present(spec, self.root):
                    raise FileNotFoundError("VieNeu bundle missing")
                voice = self._shared("tts", spec, lambda s: _VieNeuVoice(s.get("voice")))
                voice.load()
                return voice
            except (FileNotFoundError, OSError, RuntimeError) as exc:
                fb = spec.get("fallback")
                if not fb:
                    raise
                logger.warning("VieNeu unavailable (%s); using %s for vi", exc, fb.get("family"))
                self._vieneu_failed = True
                spec = fb
        from .tts import build_tts

        if spec.get("family") == "supertonic":
            # One multilingual Supertonic model serves every language that uses it (ko, vi).
            shared = {k: v for k, v in spec.items() if k != "lang"}
            voice = self._shared("tts", shared, lambda s: build_tts(s, self.root))
            return _LangVoice(voice, spec.get("lang") or lang)
        return self._shared("tts", spec, lambda s: build_tts(s, self.root))

    # ------------------------------------------------------------------ API
    def transcribe(self, audio_16k_float32, lang: str) -> dict:
        audio = np.asarray(audio_16k_float32, dtype=np.float32).reshape(-1)
        res = dict(self._asr(lang).transcribe(audio, lang))
        res.setdefault("language", lang)
        return res

    def translate(self, text: str, src: str, tgt: str, n_best: int = 1, exclude_ids=(),
                  mode: str | None = None) -> dict:
        """``exclude_ids``: translation-memory rows to ignore (leave-one-out evaluation).
        ``mode``: "fast" | "accurate" (mt.modes); None = the pair's active mode. If a
        non-default mode's model fails on a sentence (e.g. llama.cpp out of memory), that
        sentence is translated in the pair's first ("fast") mode and ``fallback_from`` says so."""
        if src == tgt:
            return {"text": text, "ms": 0.0, "n_best": [text], "backend": "identity", "glossary": []}
        started = time.perf_counter()
        mode = self._mode_for(src, tgt, mode)
        foreign = tgt if src == "vi" else src
        first = self.modes(foreign, installed_only=False)[0]
        # Leave-one-out evaluation (exclude_ids) never reads or fills the session cache.
        key = None if exclude_ids or getattr(self, "_repeat_max", 0) <= 0 \
            else (" ".join((text or "").split()), src, tgt, mode, int(n_best))
        if key is not None:
            hit = self._repeat.get(key)
            if hit is not None:
                self._repeat.move_to_end(key)
                res = copy.deepcopy(hit)
                res.update(ms=(time.perf_counter() - started) * 1000, repeat=True)
                return res
        if mode == first:
            res = self._translate(text, src, tgt, n_best, exclude_ids, mode)
        else:
            try:
                res = self._translate(text, src, tgt, n_best, exclude_ids, mode)
            except Exception as exc:  # noqa: BLE001 - one sentence must not be lost
                logger.exception("MT %s mode failed for %s->%s; using %s", mode, src, tgt, first)
                res = self._translate(text, src, tgt, n_best, exclude_ids, first)
                res["fallback_from"] = {"mode": mode, "error": f"{type(exc).__name__}: {exc}"}
        if key is not None and res.get("text") and "fallback_from" not in res:
            self._repeat[key] = copy.deepcopy(res)
            while len(self._repeat) > self._repeat_max:
                self._repeat.popitem(last=False)
        return res

    def _translate(self, text: str, src: str, tgt: str, n_best: int, exclude_ids, mode: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {"text": "", "ms": 0.0, "n_best": [], "backend": None, "glossary": [], "mode": mode}
        start = time.perf_counter()
        if self.memory_cfg["enabled"] and self.memory_cfg["exact"]:
            hit = self.memory.exact(text, src, tgt, exclude_ids=exclude_ids)
            if hit:
                return {"text": hit, "ms": (time.perf_counter() - start) * 1000, "n_best": [hit],
                        "backend": "memory", "glossary": [], "examples": 0, "mode": mode}
        name, tr = self._mt(src, tgt, mode)
        term_backend = self._mt_cfg(src, tgt, mode).get("term_backend")
        if term_backend and getattr(tr, "family", "") not in ("hy-mt", "consensus") \
                and term_backend != name and self.glossary.match(text, src, tgt):
            # A drug name from the lexicon: NLLB has no terminology control, so this sentence
            # goes to the LLM backend with its glossary prompt (loaded on first use).
            name, tr = term_backend, self._backend(term_backend)
        llm = getattr(tr, "family", "") in ("hy-mt", "consensus")
        pre = self.cfg.get("preprocess") or {}
        if src == "vi" and getattr(tr, "family", "") != "hy-mt" \
                and (pre.get("vi_question_hint") or pre.get("vi_lead_comma") or pre.get("vi_reply_comma")):
            # Recogniser text: "Vâng anh dùng gì ạ." -> "Vâng, anh dùng gì ạ?" (textnorm).
            # Not for HY-MT alone (VI->ZH): measured with NLLB / the vote only.
            text = vi_asr_normalize(text, question=bool(pre.get("vi_question_hint")),
                                    lead_comma=bool(pre.get("vi_lead_comma")),
                                    reply_comma=bool(pre.get("vi_reply_comma")))
        if src == "ko" and pre.get("ko_join_syllables"):
            # Recogniser text "전 화가 왔어요." -> "전화가 왔어요." (textnorm.ko_join_syllables)
            text = ko_join_syllables(text)
        terms = self.glossary.match(text, src, tgt) if llm else []
        examples = []
        if llm and self.memory_cfg["enabled"] and self.memory_cfg["k"] > 0:
            examples = [(s, t) for _, s, t in self.memory.lookup(
                text, src, tgt, k=self.memory_cfg["k"], min_sim=self.memory_cfg["min_sim"], exclude_ids=exclude_ids,
                skip_identical=not self.memory_cfg["exact"])]
        haeyo = tgt == "ko" and (self.cfg.get("postprocess") or {}).get("ko_style") == "haeyo"
        if getattr(tr, "family", "") == "consensus":
            # HY-MT + NLLB + English pivot, MBR vote (pairs/ensemble.py). The example-hijack
            # guard runs inside the vote (no extra decode): a hijacked LLM output is dropped.
            res = tr.translate_full(text, src, tgt, glossary=terms, examples=examples,
                                    postprocess=to_haeyo if haeyo else None)
            hyps = [c["text"] for c in res["candidates"]][: max(1, n_best)]
            return {"text": res["text"], "ms": (time.perf_counter() - start) * 1000, "n_best": hyps,
                    "backend": f"consensus:{res.get('selected_backend') or res['selected']}",
                    "glossary": [list(t) for t in terms], "mode": mode,
                    "examples": len(examples), "example_guard": res["example_guard"],
                    "candidates": res["candidates"], "pivot_en": res["pivot_en"], "stage_ms": res["ms"]}
        kwargs = {"examples": examples} if examples else {}
        hyps = tr.translate(text, src, tgt, glossary=terms or None, num_hypotheses=n_best, **kwargs)
        guard = None
        if examples and self.memory_cfg["guard"]:
            # Example hijack guard: the style examples sometimes make HY-MT translate an
            # example instead of the input or append an unrelated sentence. Translate once
            # more without examples; keep the example-guided output only when it agrees.
            # "lazy" mode spends that second decode only on outputs that borrow from an
            # example's reference (a hijack must), and asks for closer agreement when the
            # output is nearly a copy of one.
            cfg = self.memory_cfg
            lazy = self._guard_mode(src, tgt) == "lazy"
            borrowed = example_copy_score(hyps[0] if hyps else "", examples) if lazy else None
            if lazy and borrowed < cfg["guard_lazy_min"]:
                guard = {"hijacked": False, "reason": None, "chrf": None, "copy": round(borrowed, 1),
                         "checked": False}
            else:
                plain = tr.translate(text, src, tgt, glossary=terms or None, num_hypotheses=n_best)
                if plain:
                    min_chrf = cfg["guard_min_chrf"]
                    if lazy and borrowed >= cfg["guard_copy_chrf"]:
                        min_chrf = max(min_chrf, cfg["guard_copy_agree"])
                    guard = example_hijacked(text, hyps[0] if hyps else "", plain[0], min_chrf)
                    if lazy:
                        guard.update(copy=round(borrowed, 1), checked=True)
                    if guard["hijacked"]:
                        hyps = plain
        if not hyps and (terms or examples):
            hyps = tr.translate(text, src, tgt, num_hypotheses=n_best)
        if haeyo:
            hyps = [to_haeyo(h) for h in hyps]
        ms = (time.perf_counter() - start) * 1000
        return {"text": hyps[0] if hyps else "", "ms": ms, "n_best": hyps, "backend": name, "mode": mode,
                "glossary": [list(t) for t in terms], "examples": len(examples), "example_guard": guard}

    def synthesize_stream(self, text: str, lang: str) -> Iterator[tuple[np.ndarray, int]]:
        """Yield (float32 chunk, sample_rate) clause by clause; the first chunk can play at once."""
        voice = self._tts(lang)
        spoken = tts_text(text, lang)
        rate = int(voice.sample_rate)
        for chunk in voice.stream(spoken):
            yield np.asarray(chunk, dtype=np.float32), rate

    def synthesize(self, text: str, lang: str) -> tuple[np.ndarray, int]:
        chunks, rate = [], None
        for chunk, rate in self.synthesize_stream(text, lang):
            chunks.append(chunk)
        if not chunks:
            raise RuntimeError(f"TTS produced no audio for lang={lang}")
        return np.concatenate(chunks), int(rate)

    def warmup(self, langs=LANGS) -> dict:
        """Load every configured model now (startup) and return per-stage load seconds."""
        out = {}
        for lang in langs:
            for stage, fn in (("asr", lambda: self._asr(lang)), ("tts", lambda: self._tts(lang))):
                t = time.perf_counter()
                try:
                    eng = fn()
                    if hasattr(eng, "load"):
                        eng.load()
                    out[f"{stage}:{lang}"] = round(time.perf_counter() - t, 2)
                except Exception as exc:  # report, keep going
                    out[f"{stage}:{lang}"] = f"error: {exc}"
        for src, tgt in self.pairs():
            t = time.perf_counter()
            try:
                self._mt(src, tgt)[1].load()  # active mode
                out[f"mt:{src}-{tgt}"] = round(time.perf_counter() - t, 2)
            except Exception as exc:
                out[f"mt:{src}-{tgt}"] = f"error: {exc}"
        return out

    def _mt_names(self, src: str, tgt: str, mode: str | None = None) -> set[str]:
        cons = self._consensus_cfg(src, tgt, mode)
        if cons:
            return set(_consensus_members(cons))
        try:
            return {self._mt_spec(src, tgt, mode)[0]}
        except ValueError:
            return set()

    def _drop_backends(self, names, drop_consensus: bool = False) -> list[str]:
        """Close and forget the loaded MT backends ``names`` (and, with ``drop_consensus``,
        every consensus wrapper that is not the active one of some direction)."""
        backends = (self.cfg.get("mt") or {}).get("backends") or {}
        released = []
        with self._lock:
            if drop_consensus:
                active = set()
                for s, t in self.pairs():
                    cons = self._consensus_cfg(s, t)
                    if cons:
                        active.add(("mt-consensus", _spec_key({k: v for k, v in cons.items() if k != "directions"})))
                for key in [k for k in self._instances if k[0] == "mt-consensus" and k not in active]:
                    inst = self._instances.pop(key)
                    if hasattr(inst, "close"):
                        inst.close()
            for name in sorted(names):
                if name in backends:
                    inst = self._instances.pop(("mt", _spec_key(backends[name])), None)
                    if inst is not None:
                        released.append(name)
                        if hasattr(inst, "close"):
                            try:
                                inst.close()
                            except Exception:
                                pass
        if released:
            import gc

            gc.collect()
        return released

    def release_mt(self, language: str) -> list[str]:
        """Free MT models that only directions touching ``language`` use, in any of its modes
        (e.g. NLLB of VI<->KO when the app switches to VI<->ZH); models another pair's active
        mode uses (HY-MT) stay. Returns the backend names that are no longer needed; they
        reload on demand."""
        mine, others = set(), set()
        for src, tgt in self.pairs():
            if language in (src, tgt) and language != "vi":
                for m in self.modes(language, installed_only=False):
                    mine |= self._mt_names(src, tgt, m)
            else:
                others |= self._mt_names(src, tgt)
        drop = mine - others
        backends = (self.cfg.get("mt") or {}).get("backends") or {}
        with self._lock:
            for key in [k for k in self._instances if k[0] == "mt-consensus"]:
                if not any(self._consensus_cfg(s, t) for s, t in self.pairs() if language not in (s, t)):
                    inst = self._instances.pop(key)
                    if hasattr(inst, "close"):
                        inst.close()
        self._drop_backends({n for n in drop if n in backends})
        return sorted(drop)

    def pairs(self) -> list[tuple[str, str]]:
        return [tuple(p.split("-")) for p in (self.cfg.get("pairs") or [])]

    def supported(self) -> dict:
        """Which languages / directions have their model files on disk (nothing is loaded)."""
        asr = {l: (l in self.delegates.get("asr", {})) or _model_present((self.cfg.get("asr") or {}).get(l, {}), self.root)
               for l in LANGS}
        tts = {}
        for l in LANGS:
            spec = (self.cfg.get("tts") or {}).get(l, {})
            ok = (l in self.delegates.get("tts", {})) or _model_present(spec, self.root) or \
                bool(spec.get("fallback") and _model_present(spec["fallback"], self.root))
            tts[l] = ok
        mt = {}
        for src, tgt in self.pairs():
            try:
                # the default (first) mode decides whether the direction can be offered
                foreign = tgt if src == "vi" else src
                mt[f"{src}-{tgt}"] = self._mt_present(src, tgt, self.modes(foreign, installed_only=False)[0])
            except ValueError:
                mt[f"{src}-{tgt}"] = False
        ready = [f"{s}-{t}" for s, t in self.pairs() if asr.get(s) and mt.get(f"{s}-{t}") and tts.get(t)]
        modes = {l: {"available": self.modes(l), "active": self.mode(l),
                     "notes": {m: str(spec["note"]) for m, spec in self._modes_cfg(l).items() if spec.get("note")}}
                 for l in LANGS if l != "vi" and any(l in p for p in self.pairs())}
        return {"languages": list(LANGS), "asr": asr, "mt": mt, "tts": tts, "ready_pairs": ready,
                "modes": modes}

    def close(self) -> None:
        for inst in list(self._instances.values()):
            if hasattr(inst, "close"):
                try:
                    inst.close()
                except Exception:
                    pass
        self._instances.clear()


__all__ = ["PairEngines", "load_config"]
