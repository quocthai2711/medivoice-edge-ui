"""Long-passage mode ("Đoạn dài"): train the text boundary model, build long test streams,
measure sentence segmentation / WER / BLEU / real-time factor / lag against the Hội thoại
pause-only endpointing.

Commands (run from the repo root with the app's venv):

  train-text  Train the hashed-feature sentence-boundary model per language from local text
              (MedEV, VIVOS, phrasebook, in-style dev scenarios of the Onevoice repo; the
              evaluation sentences are excluded) -> src/pipeline/longform/data/boundary_<lang>.npz
                python scripts/eval_longform.py train-text --lang vi en
  fit         Fit the combiner (text model + pause + punctuation) on development streams
              (drug-challenge TTS sentences, never the test sets)
                python scripts/eval_longform.py fit --lang vi
  run         Build test streams and evaluate the long-form segmenter and the baseline
                python scripts/eval_longform.py run --set btc_vi --streams 6 --per-stream 25 --mt
  passage     Write one long WAV passage (+ truth JSON) for the app's "Nạp file" / demo
                python scripts/eval_longform.py passage --set user_vi --minutes 2.5 --out data/user_recordings/longform/bao_passage_vi.wav

Stream construction (all sets): sentence clips are trimmed to their speech (-35 dB), scaled
to a random level, joined with gaps of ``--gaps`` seconds (default 0.1-0.8 s, i.e. often
SHORTER than the pauses inside sentences), and ``--pause-prob`` of the sentences get an
inserted pause of ``--pauses`` seconds (default 0.2-0.8 s) at their quietest point between
30 % and 70 % of the clip; a noise floor of ``--noise-dbfs`` (default -50 dBFS) is added.

Metrics:
  boundary P/R/F1  a detected sentence end matches a true one within --tol seconds
                   (default 0.6 s; one-to-one, nearest first);
  WER              normalised words of the whole passage (eval_asr.norm) vs the references;
  BLEU / chrF2     translations of the detected sentences, concatenated and re-segmented to the
                   reference sentences by word alignment (mwerSegmenter-style), sacreBLEU on
                   the BTC form (lower case, no punctuation) as eval_asr.py does;
  RTF              (ASR + VAD + boundary scoring compute) / audio duration, and with MT;
  lag              time from the true end of a sentence in the audio to its translation being
                   available, simulated with a real-time clock (audio arrives in real time; ASR
                   runs in its thread, MT in the worker, each when free).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

ONEVOICE = REPO.parent / "Onevoice" / "data"
OUT = REPO / "data" / "reports" / "longform"
SR = 16000


# ----------------------------------------------------------------------------- text data
def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", str(s or ""))


def _norm_sentence_words(text: str) -> list[str]:
    from src.pipeline.longform.boundary import norm_word

    return [w for w in (norm_word(x) for x in _nfc(text).split()) if w]


def eval_sentences() -> dict[str, set[str]]:
    """Normalised sentences of every evaluation set (excluded from training)."""
    out: dict[str, set[str]] = {"vi": set(), "en": set()}

    def add(lang: str, text: str) -> None:
        out[lang].add(" ".join(_norm_sentence_words(text)))

    for f, keys in (("data/phase3_sample/vi_to_en_samples_100.jsonl", (("vi", "vi"), ("en", "en_ref"))),
                    ("data/phase3_sample/en_to_vi_samples_100_official.jsonl", (("en", "en"), ("vi", "vi_ref"))),
                    ("data/challenge/drugs/vi_to_en_drugs.jsonl", (("vi", "vi"), ("en", "en_ref"))),
                    ("data/challenge/drugs/en_to_vi_drugs.jsonl", (("en", "en"), ("vi", "vi_ref")))):
        for line in (REPO / f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                for lang, k in keys:
                    add(lang, r.get(k, ""))
    man = REPO / "data/user_recordings/bao/manifest.jsonl"
    if man.is_file():
        for line in man.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("lang") in out:
                    add(r["lang"], r.get("text", ""))
    return out


def training_sentences(lang: str, limit: int, seed: int) -> list[tuple[str, int]]:
    """(sentence, weight) pairs; in-style conversational sentences weigh more."""
    rng = random.Random(seed)
    banned = eval_sentences()[lang]
    out: list[tuple[str, int]] = []
    digits = re.compile(r"\d")

    def ok(text: str) -> bool:
        if not text or digits.search(text):
            return False
        words = _norm_sentence_words(text)
        return 2 <= len(words) <= 60 and " ".join(words) not in banned

    # Conversational, in-style (weight 5).
    book = json.loads((REPO / "data/phrasebook/phrasebook.json").read_text(encoding="utf-8"))
    for p in book.get("phrases", []):
        if ok(p.get(lang, "")):
            out.append((p[lang], 5))
    inst = ONEVOICE / "eval" / "instyle_dev_scenarios.jsonl"
    if inst.is_file():
        for line in inst.read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            for side in ("source", "target"):
                if r.get(f"{side}_lang") == lang and ok(r.get(f"{side}_text", "")):
                    out.append((r[f"{side}_text"], 5))
    # In-style conversational sentences of the Onevoice expanded set: scenarios 1-180 only
    # (181-360 have audio and are the development streams of ``fit``); the rows copied from
    # the official BTC samples are skipped.
    scen = ONEVOICE / "phase3_expanded" / "bidirectional_scenarios_360.jsonl"
    if scen.is_file():
        for line in scen.read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            if int(str(r.get("id", "SCEN-9999")).split("-")[1]) <= 180 and ok(r.get(lang, "")):
                out.append((r[lang], 5))
    exp = ONEVOICE / "phase3_expanded" / "mt_bidirectional_expanded_train.jsonl"
    if exp.is_file():
        code = {"vi": "vie_Latn", "en": "eng_Latn"}[lang]
        for line in exp.read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            dom = str(r.get("domain", ""))
            if "official" in dom or dom.startswith("F"):
                continue  # BTC copies / the scenarios (handled above)
            for side in ("source", "target"):
                if r.get(f"{side}_lang") == code and ok(r.get(f"{side}_text", "")):
                    out.append((r[f"{side}_text"], 5))
    if lang == "vi":
        # Hand-written doctor-explanation sentences (pronoun slot expanded 3x); any that
        # come close to an evaluation sentence (>= 60 % shared word bigrams) are dropped.
        clin = REPO / "src/pipeline/longform/data/clinical_speech_vi.txt"
        if clin.is_file():
            def bigrams(words: list[str]) -> set[tuple[str, str]]:
                return set(zip(words, words[1:]))

            banned_bg = [bigrams(s.split()) for s in banned]
            pron = ["bác", "anh", "chị", "cô", "chú", "ông", "bà", "em", "cháu", "con"]
            for line in clin.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                for p in (rng.sample(pron, 3) if "{X}" in line else [""]):
                    text = line.replace("{X}", p)
                    bg = bigrams(_norm_sentence_words(text))
                    if bg and any(len(bg & b) >= 0.6 * len(bg) for b in banned_bg if b):
                        continue
                    if ok(text):
                        out.append((text, 5))
        asr = ONEVOICE / "processed" / "manifests" / "asr--train.jsonl"
        if asr.is_file():
            with asr.open(encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r.get("source") == "vivos" and ok(r.get("text", "")):
                        out.append((r["text"], 1))
    medev: list[str] = []
    mt = ONEVOICE / "processed" / "manifests" / "mt--train.jsonl"
    with mt.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for side in ("source", "target"):
                if r.get(f"{side}_language") == lang:
                    medev.append(r[f"{side}_text"])
    rng.shuffle(medev)
    seen: set[str] = set()
    for text in medev:
        if len(seen) >= limit:
            break
        key = " ".join(_norm_sentence_words(text))
        if key in seen or not ok(text):
            continue
        seen.add(key)
        out.append((text, 1))
    rng.shuffle(out)
    return out


def _examples(sentences: list[tuple[str, int]], seed: int, neg_rate: float):
    """Gap examples from documents of 3-25 consecutive sentences:
    (features_full_or_left, label, weight, is_left)."""
    from src.pipeline.longform.boundary import gap_features

    rng = random.Random(seed)
    docs: list[list[list[str]]] = []
    i = 0
    while i < len(sentences):
        n = rng.randint(3, 25)
        docs.append([_norm_sentence_words(s) for s, _w in sentences[i : i + n]])
        i += n
    for doc in docs:
        flat: list[str] = []
        ends: set[int] = set()
        starts: list[int] = []
        for sent in doc:
            starts.append(len(flat))
            flat += sent
            ends.add(len(flat) - 1)
        sent_start = 0
        for k in range(len(flat)):
            if k in ends or rng.random() < neg_rate:
                label = 1 if k in ends else 0
                w = 1.0 if label else 1.0 / neg_rate
                left = flat[sent_start : k + 1]
                right = flat[k + 1 : k + 3]
                if right:
                    yield gap_features(left, right), label, w, False
                if label or rng.random() < 0.35:
                    yield gap_features(left, []), label, (w if label else w / 0.35), True
            if k in ends:
                sent_start = k + 1


def cmd_train_text(args: argparse.Namespace) -> int:
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import SGDClassifier

    from src.pipeline.longform.boundary import DATA_DIR, DIM, TextBoundaryModel, feature_indices

    for lang in args.lang:
        t0 = time.perf_counter()
        sents = training_sentences(lang, args.limit, args.seed)
        n_dev = max(200, len(sents) // 40)
        dev, train = sents[:n_dev], sents[n_dev:]
        # In-style sentences weigh more: repeat them.
        train_rep = [s for s in train for _ in range(s[1] * args.instyle_mult if s[1] > 1 else 1)]
        random.Random(args.seed).shuffle(train_rep)
        print(f"[{lang}] {len(train)} training sentences ({len(train_rep)} with repeats), {len(dev)} held out", flush=True)
        models = {}
        stats: dict[str, Any] = {}
        for is_left in (False, True):
            rows, labels, wts = [], [], []
            for feats, label, w, left in _examples(train_rep, args.seed, args.neg_rate):
                if left == is_left:
                    rows.append(feature_indices(feats))
                    labels.append(label)
                    wts.append(w)
            indptr = np.cumsum([0] + [len(r) for r in rows])
            X = csr_matrix((np.ones(indptr[-1], np.float32), np.concatenate(rows).astype(np.int32), indptr), shape=(len(rows), DIM))
            y = np.asarray(labels)
            clf = SGDClassifier(loss="log_loss", alpha=args.alpha, max_iter=args.epochs, tol=None, random_state=args.seed,
                                fit_intercept=False, average=True)
            clf.fit(X, y, sample_weight=np.asarray(wts))
            name = "left" if is_left else "full"
            models[name] = clf.coef_.reshape(-1).astype(np.float32)
            # Held-out gap-level F1 at p >= 0.5.
            tp = fp = fn = 0
            for feats, label, _w, left in _examples(dev, args.seed + 1, 1.0):
                if left != is_left:
                    continue
                s = float(models[name][feature_indices(feats)].sum())
                pred = s >= 0
                tp += int(pred and label)
                fp += int(pred and not label)
                fn += int(label and not pred)
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            stats[name] = {"examples": len(rows), "dev_precision": round(p, 3), "dev_recall": round(r, 3),
                           "dev_f1": round(2 * p * r / max(p + r, 1e-9), 3)}
            print(f"[{lang}] {name}: {stats[name]}", flush=True)
            del X, rows
        meta = {"lang": lang, "trained": time.strftime("%Y-%m-%d %H:%M"), "sentences": len(train),
                "sources": "MedEV train (random sample), VIVOS train (vi), phrasebook, Onevoice in-style dev scenarios (x5)",
                "excluded": "BTC vi/en samples, drug challenge, user recordings", "alpha": args.alpha,
                "epochs": args.epochs, "neg_rate": args.neg_rate, "dim": DIM, **stats}
        model = TextBoundaryModel(models["full"], models["left"], meta)
        path = DATA_DIR / f"boundary_{lang}.npz"
        model.save(path, threshold=args.prune)
        print(f"[{lang}] saved {path} ({path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


def _train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--lang", nargs="+", default=["vi", "en"])
    p.add_argument("--limit", type=int, default=120000, help="MedEV sentences per language")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--neg-rate", type=float, default=0.35)
    p.add_argument("--alpha", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--prune", type=float, default=0.01)
    p.add_argument("--instyle-mult", type=int, default=2, help="extra repeats of in-style sentences (x5 each)")


# ----------------------------------------------------------------------------- audio sets
def _read_wav(path: Path):
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly

        g = np.gcd(int(sr), SR)
        mono = resample_poly(mono, SR // g, int(sr) // g)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_set(name: str) -> list[dict[str, Any]]:
    """Items {id, lang, path, gold, ref (translation reference or None)}."""
    items: list[dict[str, Any]] = []
    if name in ("btc_vi", "btc_en"):
        lang = name[-2:]
        f, folder, gk, rk = {
            "vi": ("data/phase3_sample/vi_to_en_samples_100.jsonl", "vi_to_en", "vi", "en_ref"),
            "en": ("data/phase3_sample/en_to_vi_samples_100_official.jsonl", "en_to_vi", "en", "vi_ref"),
        }[lang]
        for r in _jsonl(REPO / f):
            items.append({"id": r["id"], "lang": lang, "path": REPO / "data/phase3_sample/audio" / folder / r["audio_filename"],
                          "gold": r[gk], "ref": r[rk]})
    elif name in ("drugs_vi", "drugs_en"):
        lang = name[-2:]
        f, folder, gk, rk = {
            "vi": ("vi_to_en_drugs.jsonl", "vi_to_en", "vi", "en_ref"),
            "en": ("en_to_vi_drugs.jsonl", "en_to_vi", "en", "vi_ref"),
        }[lang]
        for r in _jsonl(REPO / "data/challenge/drugs" / f):
            p = REPO / "data/challenge/drugs/audio" / folder / f"{r['id']}.wav"
            if p.is_file():
                items.append({"id": r["id"], "lang": lang, "path": p, "gold": r[gk], "ref": r[rk]})
    elif name in ("user_vi", "user_en"):
        lang = name[-2:]
        seen: set[str] = set()
        for r in _jsonl(REPO / "data/user_recordings/bao/manifest.jsonl"):
            if r.get("lang") != lang or r["id"] in seen:
                continue
            seen.add(r["id"])  # one take per sentence (take 1)
            items.append({"id": f"{r['id']}_t{r['take']}", "lang": lang, "path": REPO / "data/user_recordings/bao" / r["wav"],
                          "gold": r["text"], "ref": None})
    elif name in ("scen_vi_dev", "scen_en_dev"):
        lang = name[5:7]
        base = ONEVOICE / "phase3_expanded"
        f = "asr_mt_vi_to_en_expanded.jsonl" if lang == "vi" else "asr_mt_en_to_vi_expanded.jsonl"
        folder = "vi_to_en" if lang == "vi" else "en_to_vi"
        for r in _jsonl(base / f):
            if int(r["scenario_id"].split("-")[1]) > 180:
                items.append({"id": r["id"], "lang": lang, "path": base / "audio" / folder / r["audio_filename"],
                              "gold": r["source_text"], "ref": r["target_text"]})
    else:
        raise SystemExit(f"unknown set {name}")
    return items


def build_streams(items: list[dict[str, Any]], *, n_streams: int, per_stream: int, seed: int,
                  gaps=(0.1, 0.8), pauses=(0.2, 0.8), pause_prob: float = 0.5, noise_dbfs: float = -50.0):
    """Long single-speaker streams: (audio, truth) with truth = [{start_s, end_s, gold, ref,
    id, pause_s, gap_after_s}] (seconds)."""
    import numpy as np

    from eval_asr import _insert_pause, _speech_bounds

    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    amp = 10 ** (noise_dbfs / 20)

    def noise(n: int):
        return (amp * nrng.standard_normal(n)).astype(np.float32)

    pool = list(items)
    rng.shuffle(pool)
    streams = []
    k = 0
    for _s in range(n_streams):
        pieces = [noise(int(0.6 * SR))]
        pos = pieces[0].size
        truth = []
        for _j in range(per_stream):
            if k >= len(pool):
                break
            it = pool[k]
            k += 1
            audio = _read_wav(it["path"])
            a, b = _speech_bounds(audio)
            clip = audio[a:b]
            peak = float(np.abs(clip).max()) or 1.0
            clip = clip * (rng.uniform(0.3, 0.8) / peak)
            pause_s = 0.0
            if rng.random() < pause_prob:
                pause_s = rng.uniform(*pauses)
                clip, at = _insert_pause(clip, pause_s, rng, lambda n: np.zeros(n, np.float32))
                if at < 0:
                    pause_s = 0.0
            clip = clip + noise(clip.size)
            truth.append({"id": it["id"], "start_s": pos / SR, "end_s": (pos + clip.size) / SR, "gold": it["gold"],
                          "ref": it.get("ref"), "pause_s": round(pause_s, 2)})
            pieces.append(clip.astype(np.float32))
            pos += clip.size
            gap = noise(int(rng.uniform(*gaps) * SR))
            truth[-1]["gap_after_s"] = round(gap.size / SR, 2)
            pieces.append(gap)
            pos += gap.size
        pieces.append(noise(int(1.5 * SR)))
        if truth:
            streams.append((np.concatenate(pieces).astype(np.float32), truth))
        if k >= len(pool):
            break
    return streams


# ----------------------------------------------------------------------------- metrics
def boundary_times(truth: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """True sentence boundaries as intervals: from the end of a sentence's clip to the start
    of the next one (the gap; a clip may keep a little of the speaker's own silence)."""
    return [(truth[i]["end_s"], truth[i + 1]["start_s"]) for i in range(len(truth) - 1)]


def _dist(h: float, r: tuple[float, float]) -> float:
    a, b = r
    return 0.0 if a <= h <= b else min(abs(h - a), abs(h - b))


def match_boundaries(hyp: list[float], ref: list[tuple[float, float]], tol: float) -> tuple[int, int, int]:
    """(tp, fp, fn): a detected boundary (middle of the detected gap between two sentences)
    matches a true one when it lies in the true gap or within ``tol`` s of it; one-to-one,
    closest pairs first."""
    pairs = sorted((_dist(h, r), i, j) for i, h in enumerate(hyp) for j, r in enumerate(ref) if _dist(h, r) <= tol)
    used_h: set[int] = set()
    used_r: set[int] = set()
    tp = 0
    for _d, i, j in pairs:
        if i in used_h or j in used_r:
            continue
        used_h.add(i)
        used_r.add(j)
        tp += 1
    return tp, len(hyp) - tp, len(ref) - tp


def resegment(hyp_sents: list[str], refs: list[str]) -> list[str]:
    """mwerSegmenter-style: align the concatenated hypothesis words to the concatenated
    reference words (Levenshtein) and cut the hypothesis where the references are cut."""
    import numpy as np

    from eval_asr import btc_form

    H = btc_form(" ".join(hyp_sents)).split()
    ref_words = [btc_form(r).split() for r in refs]
    R = [w for r in ref_words for w in r]
    n, m = len(H), len(R)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        hi = H[i - 1]
        row, prev = D[i], D[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (hi != R[j - 1]))
    # Backtrace: for each reference position j, the hypothesis position aligned to it.
    hyp_at = [0] * (m + 1)
    i, j = n, m
    hyp_at[m] = n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (H[i - 1] != R[j - 1]):
            i, j = i - 1, j - 1
        elif j > 0 and D[i, j] == D[i, j - 1] + 1:
            j -= 1
        else:
            i -= 1
        hyp_at[j] = i if hyp_at[j] == 0 or j == 0 else min(hyp_at[j], i)
    hyp_at[0] = 0
    out, pos = [], 0
    for r in ref_words:
        pos += len(r)
        out.append(pos)
    segs, last = [], 0
    for k, end in enumerate(out):
        cut = n if k == len(out) - 1 else max(last, hyp_at[end])
        segs.append(" ".join(H[last:cut]))
        last = cut
    return segs


def wer_counts(hyp: str, ref: str, lang: str) -> tuple[int, int]:
    from eval_asr import edit_distance, norm

    r = norm(ref, lang)
    return edit_distance(r, norm(hyp, lang)), len(r)


# ----------------------------------------------------------------------------- runners
class ReplayVAD:
    kind = "replay"

    def __init__(self, probs: list[float]) -> None:
        self.probs = probs
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    def prob(self, _frame) -> float:
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return p


def vad_probs(audio) -> tuple[list[float], float]:
    from src.pipeline.asr.endpoint import FRAME, load_vad

    vad = load_vad("silero")
    t0 = time.perf_counter()
    probs = [vad.prob(audio[i : i + FRAME]) for i in range(0, audio.size - FRAME + 1, FRAME)]
    return probs, time.perf_counter() - t0


class MT:
    """Translations through the app's worker (eval_asr.Worker), cached by (text, direction)."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.worker = None
        self.cache: dict[tuple[str, str], tuple[str, float]] = {}
        path = OUT / "mt_cache.jsonl"
        if path.is_file():
            for r in _jsonl(path):
                self.cache[(r["text"], r["dir"])] = (r["out"], r["ms"])

    def __call__(self, text: str, direction: str) -> tuple[str, float]:
        if not self.enabled:
            return "", 0.0
        key = (text, direction)
        if key not in self.cache:
            if self.worker is None:
                from eval_asr import Worker

                self.worker = Worker(preload_asr=False)
            res = self.worker.translate(text or ".", direction)
            out = res.get("normalized_output") or res.get("raw_output") or ""
            ms = float(res.get("mt_ms") or 0.0)
            self.cache[key] = (out, ms)
            OUT.mkdir(parents=True, exist_ok=True)
            with (OUT / "mt_cache.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"text": text, "dir": direction, "out": out, "ms": ms}, ensure_ascii=False) + "\n")
        return self.cache[key]

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()


def finalize(words: list[str], lang: str, punctuated: bool) -> str:
    from src.pipeline.asr.postprocess import finalize_transcript
    from src.pipeline.longform.decoders import join_units

    return finalize_transcript(join_units(words, lang), lang, punctuated=punctuated)[0]


def run_longform(audio, probs, decoder, *, use_text: bool, block_s: float = 0.1, record_gaps: list | None = None,
                 cfg_over: dict | None = None) -> dict[str, Any]:
    """Feed a stream as if it came from the microphone in real time; the segmenter runs
    when it is free (simulated clock: real decode times, real-time audio arrival)."""
    from src.pipeline.longform.boundary import BoundaryScorer
    from src.pipeline.longform.segmenter import LongFormSegmenter, SegmenterConfig

    scorer = BoundaryScorer(decoder.lang, punctuated=decoder.punctuated, use_text_model=use_text)
    cfg_over = dict(cfg_over or {})
    comb = {k[2:]: cfg_over.pop(k) for k in list(cfg_over) if k.startswith("c_")}  # c_a=1.0 -> combiner.a
    if comb:
        import dataclasses

        scorer.combiner = dataclasses.replace(scorer.combiner, **comb)
    cfg = SegmenterConfig(**cfg_over)
    seg = LongFormSegmenter(decoder, vad=ReplayVAD(probs), config=cfg, scorer=scorer)
    if record_gaps is not None:
        orig_gap = seg._gap

        def _gap(words, i, since, _orig=orig_gap):
            g = _orig(words, i, since)
            feats = scorer.features([w.text for w in words], i, since, g.pause)
            b = words[i + 1].start if i + 1 < len(words) else seg._now_s()
            record_gaps.append((feats, words[i].start, b))
            return g

        seg._gap = _gap  # type: ignore[method-assign]
    n = audio.size
    block = int(block_s * SR)
    pos, vt = 0, 0.0
    versions: dict[int, dict[str, Any]] = {}  # sentence id -> latest version
    compute = 0.0
    while pos < n:
        t_avail = max(vt, (pos + block) / SR)
        end = min(n, max(pos + block, int(t_avail * SR)))
        t0 = time.perf_counter()
        events = seg.feed(audio[pos:end])
        dt = time.perf_counter() - t0
        compute += dt
        vt = t_avail + dt
        pos = end
        _note(events, versions, vt)
    t0 = time.perf_counter()
    events = seg.flush()
    dt = time.perf_counter() - t0
    compute += dt
    vt = max(vt, n / SR) + dt
    _note(events, versions, vt)
    finals = sorted((v for v in versions.values() if v["status"] == "final"), key=lambda v: v["end_s"])
    return {"sentences": finals, "compute_s": compute, "decodes": seg.decodes, "decode_ms": seg.decode_ms_total,
            "audio_s": n / SR, "revised": sum(1 for v in versions.values() if v["revision"] > 0),
            "provisional": sum(1 for v in versions.values() if v.get("was_prov"))}


def _note(events, versions, vt: float) -> None:
    for kind, s in events:
        v = versions.get(s.id)
        if kind == "retract":
            versions.pop(s.id, None)
            continue
        if kind == "reopen":
            if v:
                v["status"] = "open"
            continue
        changed = v is None or v["words"] != list(s.words)
        nv = {"id": s.id, "words": list(s.words), "status": s.status, "end_s": s.end_s, "start_s": s.start_s,
              "revision": s.revision, "reason": s.reason, "was_prov": (v or {}).get("was_prov") or s.status == "provisional",
              # time the text of this version was ready for translation (simulated clock)
              "ready_t": vt if changed or v is None else v["ready_t"]}
        versions[s.id] = nv


def run_baseline(audio, probs, decoder, *, semantic: bool = True) -> dict[str, Any]:
    """Hội thoại: pause-only endpointing (0.9 s, 1.6 s when the probe transcript looks
    unfinished), each segment transcribed whole and translated as one turn."""
    from src.pipeline.asr.completeness import looks_complete
    from src.pipeline.asr.endpoint import EndpointConfig, segment_offline

    advisor = None
    probe_ms = []
    if semantic:
        def advisor(piece):
            t0 = time.perf_counter()
            r = decoder.decode(piece, 0.0)
            probe_ms.append((time.perf_counter() - t0) * 1000)
            return looks_complete(r.text, decoder.lang)
    segs = segment_offline(audio, ReplayVAD(probs), EndpointConfig(), advisor=advisor)
    out = []
    compute = sum(probe_ms) / 1000.0
    for a, b, reason, decision in segs:
        t0 = time.perf_counter()
        r = decoder.decode(audio[a:b], a / SR)
        dt = time.perf_counter() - t0
        compute += dt
        out.append({"words": [w.text for w in r.words], "start_s": a / SR, "end_s": b / SR, "status": "final",
                    "ready_t": decision / SR + dt, "reason": reason})
    return {"sentences": out, "compute_s": compute, "decodes": len(segs) + len(probe_ms), "audio_s": audio.size / SR}


def run_oracle(audio, truth, decoder) -> dict[str, Any]:
    out = []
    compute = 0.0
    for t in truth:
        a, b = int(t["start_s"] * SR), int(t["end_s"] * SR)
        t0 = time.perf_counter()
        r = decoder.decode(audio[a:b], t["start_s"])
        compute += time.perf_counter() - t0
        out.append({"words": [w.text for w in r.words], "start_s": t["start_s"], "end_s": t["end_s"], "status": "final",
                    "ready_t": t["end_s"]})
    return {"sentences": out, "compute_s": compute, "decodes": len(truth), "audio_s": audio.size / SR}


def score_run(res: dict[str, Any], truth: list[dict[str, Any]], lang: str, punctuated: bool, mt: MT, tol: float,
              baseline: bool = False) -> dict[str, Any]:
    sents = res["sentences"]
    # Detected boundary = middle of the detected gap (baseline segments carry 0.2 s post-roll
    # and 0.45 s pre-roll; long-form sentences end at the cut / end of speech and start at
    # their first word).
    if baseline:
        hyp_b = [(sents[i]["end_s"] - 0.2 + sents[i + 1]["start_s"] + 0.45) / 2 for i in range(len(sents) - 1)]
    else:
        hyp_b = [(sents[i]["end_s"] + max(sents[i]["end_s"], sents[i + 1]["start_s"])) / 2 for i in range(len(sents) - 1)]
    with (OUT / "hyps.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"lang": lang, "baseline": baseline, "hyp_b": [round(x, 2) for x in hyp_b],
                             "sentences": [{"start_s": round(s["start_s"], 2), "end_s": round(s["end_s"], 2),
                                            "text": " ".join(s["words"])} for s in sents],
                             "truth": [{"start_s": round(t["start_s"], 2), "end_s": round(t["end_s"], 2), "id": t["id"]}
                                       for t in truth]}, ensure_ascii=False) + "\n")
    ref_b = boundary_times(truth)
    tp, fp, fn = match_boundaries(hyp_b, ref_b, tol)
    texts = [finalize(s["words"], lang, punctuated) for s in sents]
    errs, n = wer_counts(" ".join(texts), " ".join(t["gold"] for t in truth), lang)
    out: dict[str, Any] = {"tp": tp, "fp": fp, "fn": fn, "wer_errs": errs, "wer_n": n, "sentences_hyp": len(sents),
                           "sentences_ref": len(truth), "compute_s": res["compute_s"], "audio_s": res["audio_s"],
                           "decodes": res["decodes"], "revised": res.get("revised", 0), "provisional": res.get("provisional", 0)}
    tgt = {"vi": "en", "en": "vi"}.get(lang, "en")
    direction = f"{lang}_to_{tgt}"
    if mt.enabled and all(t.get("ref") for t in truth):
        hyps, lags, mt_free, mt_ms_all = [], [], 0.0, []
        for s, text in zip(sents, texts):
            tr, ms = mt(text, direction)
            hyps.append(tr)
            start = max(s["ready_t"], mt_free)
            done = start + ms / 1000.0
            mt_free = done
            mt_ms_all.append(ms)
            s["done_t"] = done
        # Lag: true end of a sentence -> translation of the detected sentence containing it.
        for t in truth:
            owner = None
            for s in sents:
                if s["start_s"] - 0.3 <= t["end_s"] <= s["end_s"] + 0.6:
                    owner = s
            if owner is not None and "done_t" in owner:
                lags.append(owner["done_t"] - t["end_s"])
        refs = [t["ref"] for t in truth]
        seg_hyps = resegment(hyps, refs)
        out.update(hyps=seg_hyps, refs=refs, lags=lags, mt_s=sum(mt_ms_all) / 1000.0)
    return out


def summarize(name: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(p["tp"] for p in parts)
    fp = sum(p["fp"] for p in parts)
    fn = sum(p["fn"] for p in parts)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    audio = sum(p["audio_s"] for p in parts)
    line: dict[str, Any] = {
        "variant": name, "streams": len(parts), "audio_min": round(audio / 60, 1),
        "sentences": sum(p["sentences_ref"] for p in parts), "hyp_sentences": sum(p["sentences_hyp"] for p in parts),
        "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
        "wer": round(100 * sum(p["wer_errs"] for p in parts) / max(sum(p["wer_n"] for p in parts), 1), 2),
        "asr_rtf": round(sum(p["compute_s"] for p in parts) / audio, 3),
        "decodes_per_min": round(sum(p["decodes"] for p in parts) / (audio / 60), 1),
        "revised": sum(p.get("revised", 0) for p in parts), "provisional": sum(p.get("provisional", 0) for p in parts),
    }
    if all("hyps" in p for p in parts):
        import sacrebleu

        from eval_asr import btc_form

        hyps = [h for p in parts for h in p["hyps"]]
        refs = [btc_form(r) for p in parts for r in p["refs"]]
        line["bleu"] = round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2)
        line["chrf2"] = round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2)
        lags = sorted(x for p in parts for x in p["lags"])
        if lags:
            line["lag_p50_s"] = round(statistics.median(lags), 2)
            line["lag_p90_s"] = round(lags[min(len(lags) - 1, int(0.9 * (len(lags) - 1)))], 2)
        line["rtf_with_mt"] = round((sum(p["compute_s"] for p in parts) + sum(p["mt_s"] for p in parts)) / audio, 3)
    return line


def cmd_run(args: argparse.Namespace) -> int:
    from src.pipeline.longform.decoders import build_transducer_decoder

    OUT.mkdir(parents=True, exist_ok=True)
    mt = MT(args.mt)
    results = []
    try:
        for set_name in args.set:
            items = load_set(set_name)
            if args.limit:
                items = items[: args.limit]
            lang = items[0]["lang"]
            decoder = build_transducer_decoder(lang, REPO, threads=args.threads)
            if decoder is None:
                raise SystemExit(f"no in-process ASR for {lang}")
            decoder.decode(_read_wav(items[0]["path"]), 0.0)  # warm-up
            streams = build_streams(items, n_streams=args.streams, per_stream=args.per_stream, seed=args.seed,
                                    gaps=tuple(args.gaps), pauses=tuple(args.pauses), pause_prob=args.pause_prob,
                                    noise_dbfs=args.noise_dbfs)
            total = sum(a.size for a, _t in streams) / SR
            print(f"{set_name}: {len(streams)} streams, {sum(len(t) for _a, t in streams)} sentences, {total / 60:.1f} min", flush=True)
            parts: dict[str, list[dict[str, Any]]] = {v: [] for v in args.variants}
            vad_s = 0.0
            for audio, truth in streams:
                probs, dv = vad_probs(audio)
                vad_s += dv
                for v in args.variants:
                    if v.startswith("longform@"):
                        # longform@key=val,key=val : segmenter config variant (dev sweeps)
                        over = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in v.split("@", 1)[1].split(",")}
                        over = {k: (int(x) if k in ("right_words", "min_words", "max_words") else x) for k, x in over.items()}
                        res = run_longform(audio, probs, decoder, use_text=True, cfg_over=over)
                    elif v == "longform":
                        res = run_longform(audio, probs, decoder, use_text=True)
                    elif v == "longform-notext":
                        res = run_longform(audio, probs, decoder, use_text=False)
                    elif v == "baseline":
                        res = run_baseline(audio, probs, decoder)
                    elif v == "oracle":
                        res = run_oracle(audio, truth, decoder)
                    else:
                        raise SystemExit(f"unknown variant {v}")
                    parts[v].append(score_run(res, truth, lang, decoder.punctuated, mt, args.tol, baseline=(v == "baseline")))
                    if args.dump and v.startswith("longform"):
                        dump = OUT / f"dump_{set_name}.txt"
                        with dump.open("a", encoding="utf-8") as fh:
                            fh.write("=== stream\n")
                            for s in res["sentences"]:
                                fh.write(f"{s['start_s']:7.2f}-{s['end_s']:7.2f} [{s['reason']}] {' '.join(s['words'])}\n")
                            fh.write("--- truth\n")
                            for t in truth:
                                fh.write(f"{t['start_s']:7.2f}-{t['end_s']:7.2f} (pause {t['pause_s']}, gap {t.get('gap_after_s')}) {t['gold']}\n")
            for v in args.variants:
                line = summarize(v, parts[v])
                line.update(set=set_name, lang=lang, engine=decoder.name, vad_rtf=round(vad_s / total, 4),
                            gaps=args.gaps, pauses=args.pauses, pause_prob=args.pause_prob, noise_dbfs=args.noise_dbfs,
                            seed=args.seed, tol=args.tol, at=time.strftime("%Y-%m-%d %H:%M"))
                results.append(line)
                print(json.dumps(line, ensure_ascii=False), flush=True)
    finally:
        mt.close()
    with (OUT / "summary.jsonl").open("a", encoding="utf-8") as fh:
        for line in results:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    return 0


def _run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", nargs="+", default=["btc_vi"])
    p.add_argument("--variants", nargs="+", default=["longform", "longform-notext", "baseline"])
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--per-stream", type=int, default=25)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--gaps", type=float, nargs=2, default=[0.1, 0.8])
    p.add_argument("--pauses", type=float, nargs=2, default=[0.2, 0.8])
    p.add_argument("--pause-prob", type=float, default=0.5)
    p.add_argument("--noise-dbfs", type=float, default=-50.0)
    p.add_argument("--tol", type=float, default=0.4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--mt", action="store_true", help="translate through the app's worker (BLEU, lag)")
    p.add_argument("--dump", action="store_true")


# ----------------------------------------------------------------------------- fit
def cmd_fit(args: argparse.Namespace) -> int:
    """Fit the combiner weights on development streams (scenarios 181-360 of the Onevoice
    expanded set, cloned-voice TTS; never the test sets)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    from src.pipeline.longform.boundary import DATA_DIR, Combiner, DEFAULT_COMBINERS
    from src.pipeline.longform.decoders import build_transducer_decoder

    path = DATA_DIR / "combiners.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for lang in args.lang:
        items = load_set(f"scen_{lang}_dev")
        decoder = build_transducer_decoder(lang, REPO, threads=args.threads)
        streams = build_streams(items, n_streams=args.streams, per_stream=args.per_stream, seed=args.seed)
        X, y = [], []
        for audio, truth in streams:
            probs, _ = vad_probs(audio)
            gaps: list = []
            run_longform(audio, probs, decoder, use_text=True, record_gaps=gaps)
            ends = [t["end_s"] for t in truth]
            starts = [t["start_s"] for t in truth]
            for (tl, pause, e, c, has_right), a, b in gaps:
                X.append([tl, min(pause, 1.5), float(e), float(c), float(not has_right)])
                y.append(_gap_label(a, b, has_right, starts, ends))
        X = np.asarray(X, np.float64)
        y = np.asarray(y)
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X, y)
        a, b, c, d, lb = clf.coef_[0].tolist()
        base = DEFAULT_COMBINERS.get(lang, Combiner())
        fitted = {"a": round(a, 3), "b": round(b, 3), "c": round(c, 3) if decoder.punctuated else 0.0,
                  "d": round(d, 3) if decoder.punctuated else 0.0, "bias": round(float(clf.intercept_[0]), 3),
                  "left_bias": round(lb, 3), "pause_cap": base.pause_cap,
                  "n_gaps": int(len(y)), "positives": int(y.sum()), "dev": f"scen_{lang}_dev x{len(streams)} streams",
                  "fitted_at": time.strftime("%Y-%m-%d %H:%M")}
        data[lang] = fitted
        print(lang, json.dumps(fitted), flush=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _gap_label(a: float, b: float, has_right: bool, starts: list[float], ends: list[float]) -> int:
    """1 when a true sentence ends after the word starting at ``a`` and (with a next word)
    the next sentence starts at the word starting at ``b``."""
    for k, e in enumerate(ends):
        if a + 0.05 < e <= b + 0.15:
            if not has_right:
                return 1
            if k + 1 < len(starts) and abs(starts[k + 1] - b) <= 0.35:
                return 1
    return 0


def _fit_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--lang", nargs="+", default=["vi"])
    p.add_argument("--streams", type=int, default=6)
    p.add_argument("--per-stream", type=int, default=30)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)


# ----------------------------------------------------------------------------- passage
def cmd_passage(args: argparse.Namespace) -> int:
    """One long WAV (default: the user's own Vietnamese recordings, one take per sentence)
    with short gaps and inserted pauses, plus its truth JSON (for the app's file input)."""
    import soundfile as sf

    items = load_set(args.set)
    streams = build_streams(items, n_streams=1, per_stream=10_000, seed=args.seed, gaps=tuple(args.gaps),
                           pauses=tuple(args.pauses), pause_prob=args.pause_prob, noise_dbfs=args.noise_dbfs)
    audio, truth = streams[0]
    if args.minutes:
        cut = int(args.minutes * 60 * SR)
        keep = [t for t in truth if t["end_s"] * SR <= cut]
        audio = audio[: int((keep[-1]["end_s"] + 1.2) * SR)]
        truth = keep
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, SR, subtype="PCM_16")
    out.with_suffix(".truth.json").write_text(json.dumps(
        {"set": args.set, "seconds": round(audio.size / SR, 1), "gaps": args.gaps, "pauses": args.pauses,
         "sentences": [{k: (str(v) if isinstance(v, Path) else v) for k, v in t.items()} for t in truth]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out} {audio.size / SR:.1f} s, {len(truth)} sentences", flush=True)
    return 0


def _passage_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", default="user_vi")
    p.add_argument("--minutes", type=float, default=2.5)
    p.add_argument("--out", default="data/user_recordings/longform/bao_passage_vi.wav")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--gaps", type=float, nargs=2, default=[0.1, 0.8])
    p.add_argument("--pauses", type=float, nargs=2, default=[0.2, 0.8])
    p.add_argument("--pause-prob", type=float, default=0.5)
    p.add_argument("--noise-dbfs", type=float, default=-50.0)


# ----------------------------------------------------------------------------- screenshots
def cmd_screens(args: argparse.Namespace) -> int:
    """docs/submission/ui/3x_doan_dai_*.png: the fake backend's simulated passage (labelled
    GIẢ LẬP), or with --real-file a real-model run of a long WAV (file input, real models)."""
    import os
    import subprocess
    import tempfile
    import urllib.request

    sys.path.insert(0, str(REPO / "web" / "tools"))
    from capture_screens import shot  # headless Edge, same as the other UI screenshots

    out = REPO / args.out
    port = args.port
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, MEDIVOICE_WEB_SETTINGS=str(Path(tempfile.gettempdir()) / f"mv-lf-settings-{time.time_ns()}.json"))
    cmd = [sys.executable, "-m", "src.web", "--port", str(port)]
    if not args.real_file:
        cmd.append("--fake")
    server = subprocess.Popen(cmd, cwd=REPO, env=env)
    profile = Path(tempfile.mkdtemp(prefix="mv-lf-edge-"))

    def get(path: str) -> dict[str, Any]:
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def post(path: str, body: Any = None, raw: bytes | None = None, timeout: float = 600) -> dict[str, Any]:
        data = raw if raw is not None else json.dumps(body or {}).encode()
        req = urllib.request.Request(base + path, data=data, method="POST")
        req.add_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def wait(pred, timeout: float = 600) -> dict[str, Any]:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                s = get("/api/longform/state")
                if pred(s):
                    return s
            except Exception:
                pass
            time.sleep(0.3)
        raise SystemExit("timeout waiting for the long-form state")

    D, S = (1440, 900), (1366, 768)
    url = f"{base}/?static=1&mode=longform#/dich"
    try:
        wait(lambda s: True, 120)
        if args.real_file:
            wav = (REPO / args.real_file).read_bytes()
            # Real models: wait for the MT model, then play the file at speaking pace.
            end = time.monotonic() + 300
            while time.monotonic() < end and get("/api/state")["models"].get("vinai_ct2") != "READY":
                time.sleep(1.0)
            post(f"/api/longform/file?name={Path(args.real_file).name}&lang=vi&speed=1", raw=wav)
            wait(lambda s: s["phase"] == "listening" and len(s["sentences"]) >= 6, 600)
            shot(url, out / "34_doan_dai_model_that_dang_nghe.png", D, profile)
            s = wait(lambda s: s["phase"] == "done", 900)
            shot(url, out / "35_doan_dai_model_that_xong.png", D, profile)
            (OUT / "real_file_session.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
            with urllib.request.urlopen(base + "/api/longform/export.txt", timeout=30) as r:
                (OUT / "real_file_session.txt").write_bytes(r.read())
            print(json.dumps(s["stats"], ensure_ascii=False), flush=True)
        else:
            shot(url, out / "30_doan_dai_cho.png", D, profile)
            post("/api/longform/start", {"lang": "vi"})
            wait(lambda s: len(s["sentences"]) >= 4 and bool(s["tail"]), 120)
            shot(url, out / "31_doan_dai_dang_nghe.png", D, profile)
            wait(lambda s: s["phase"] == "done", 180)
            shot(url, out / "32_doan_dai_xong.png", D, profile)
            shot(url, out / "33_doan_dai_1366x768.png", S, profile)
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except Exception:
            server.kill()
    return 0


def _screens_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", default="docs/submission/ui")
    p.add_argument("--port", type=int, default=8797)
    p.add_argument("--real-file", default="", help="long WAV for a real-model run (e.g. data/user_recordings/longform/bao_passage_vi.wav)")


COMMANDS: dict[str, tuple[Any, Any]] = {
    "screens": (_screens_args, cmd_screens),
    "train-text": (_train_args, cmd_train_text),
    "run": (_run_args, cmd_run),
    "fit": (_fit_args, cmd_fit),
    "passage": (_passage_args, cmd_passage),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, (add, _fn) in COMMANDS.items():
        add(sub.add_parser(name))
    args = ap.parse_args()
    return COMMANDS[args.cmd][1](args)


if __name__ == "__main__":
    raise SystemExit(main())
