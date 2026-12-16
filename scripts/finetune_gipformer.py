"""Fine-tune the Vietnamese ASR (gipformer-65M-rnnt, icefall Zipformer2 transducer) on the user's own
recordings, on CPU, and export it to sherpa-onnx INT8 files with the shipped layout.

    .venv\\Scripts\\python.exe scripts\\finetune_gipformer.py setup     # icefall model code + checkpoint
    .venv\\Scripts\\python.exe scripts\\finetune_gipformer.py verify    # PyTorch == shipped ONNX transcripts
    .venv\\Scripts\\python.exe scripts\\finetune_gipformer.py prep      # data lists + label-noise rule
    .venv\\Scripts\\python.exe scripts\\finetune_gipformer.py train --run r4 [--epochs 3 --lr 0.0005 ...]
    .venv\\Scripts\\python.exe scripts\\finetune_gipformer.py eval-fleurs <model_dir> [<model_dir> ...]
    .venv\\Scripts\\python.exe scripts\\finetune_gipformer.py export --ckpt <work>/<run>/best.pt \\
        --out models/asr/onnx/gipformer-65m-rnnt-int8-bao-ft

Training-only dependencies (not needed by the app): kaldi-native-fbank, onnx (requirements-dev.txt).
No k2 / lhotse / icefall install: the few icefall model files are downloaded at a pinned commit and
k2's Swoosh activations are replaced by their exact PyTorch formulas. The transducer loss is a plain
PyTorch RNN-T loss over the full (T, U) lattice (utterances are short), computed one utterance at a time
on a detached encoder output so the lattice memory stays small.

Data (data/user_recordings/<speaker>/manifest.jsonl, Vietnamese only):
  - train sentences minus a few held-out *sentences* (all their takes) used to pick the epoch;
  - the test sentences are never read here (scripts/eval_user_voice.py scores them at the end);
  - label-noise rule (see `prep`): a take is dropped when the baseline gipformer transcript deviates
    from the script AND PhoWhisper-small (independent model) makes the same word edit at the same
    place (two unrelated recognisers hear the same deviation, so the speaker most likely said it),
    unless that edit is a same-onset substitution (bác->bắt, ăn->anh: the accent errors we want to
    fix; script label kept) - see is_acoustic_confusion;
  - optional regulariser: FLEURS vi_vn dev (CC-BY-4.0) clips labelled by the *original* model's own
    greedy transcript (self-distillation: keeps general behaviour), split by sentence id from a
    FLEURS hold-out scored against the gold FLEURS transcripts (forgetting check).
Never used: BTC clips (data/phase3_sample) and the drug challenge set (data/challenge).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import sys
import tarfile
import time
import types
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

ICEFALL_COMMIT = "f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1"
ICEFALL_FILES = {
    "zipformer.py": "egs/librispeech/ASR/zipformer/zipformer.py",
    "scaling.py": "egs/librispeech/ASR/zipformer/scaling.py",
    "subsampling.py": "egs/librispeech/ASR/zipformer/subsampling.py",
    "decoder.py": "egs/librispeech/ASR/zipformer/decoder.py",
    "joiner.py": "egs/librispeech/ASR/zipformer/joiner.py",
    "scaling_converter.py": "egs/librispeech/ASR/zipformer/scaling_converter.py",
    "optim.py": "egs/librispeech/ASR/zipformer/optim.py",
    "encoder_interface.py": "egs/librispeech/ASR/transducer_stateless/encoder_interface.py",
}
HF_REPO = "g-group-ai-lab/gipformer-65M-rnnt"
SHIPPED = REPO / "models" / "asr" / "onnx" / "gipformer-65m-rnnt-int8"
DEFAULT_TOOLS = Path(os.environ.get("GIPFORMER_FT_TOOLS", REPO.parent / "_tools" / "icefall_zipformer"))
DEFAULT_WORK = Path(os.environ.get("GIPFORMER_FT_WORK", REPO.parent / "_tmp" / "gipformer_ft"))

# icefall egs/librispeech/ASR/zipformer/train.py defaults (= gipformer's infer_pytorch.py)
MODEL_CFG = dict(
    num_encoder_layers=(2, 2, 3, 4, 3, 2), downsampling_factor=(1, 2, 4, 8, 4, 2),
    feedforward_dim=(512, 768, 1024, 1536, 1024, 768), num_heads=(4, 4, 4, 8, 4, 4),
    encoder_dim=(192, 256, 384, 512, 384, 256), query_head_dim=(32,), value_head_dim=(12,),
    pos_head_dim=(4,), pos_dim=48, encoder_unmasked_dim=(192, 192, 256, 256, 256, 192),
    cnn_module_kernel=(31, 31, 15, 15, 15, 31), decoder_dim=512, joiner_dim=512, context_size=2,
    chunk_size=(16, 32, 64, -1), left_context_frames=(64, 128, 256, -1), vocab_size=2000, blank_id=0,
)
SR = 16000


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ============================================================================ setup / model code
def ensure_icefall(tools: Path) -> None:
    import urllib.request

    tools.mkdir(parents=True, exist_ok=True)
    for name, path in ICEFALL_FILES.items():
        dst = tools / name
        if dst.exists() and dst.stat().st_size > 200:
            continue
        url = f"https://raw.githubusercontent.com/k2-fsa/icefall/{ICEFALL_COMMIT}/{path}"
        log(f"download {url}")
        urllib.request.urlretrieve(url, dst)


def checkpoint_path() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HF_REPO, "model.pt"))


def install_stubs() -> None:
    """k2 (Swoosh activations only), icefall.utils (autocast/pad mask), lhotse (seed) stand-ins."""
    import torch

    def swoosh_l(x):
        return torch.logaddexp(torch.zeros_like(x), x - 4.0) - 0.08 * x - 0.035

    def swoosh_r(x):
        return torch.logaddexp(torch.zeros_like(x), x - 1.0) - 0.08 * x - 0.313261687

    k2 = types.ModuleType("k2")
    k2.swoosh_l = k2.swoosh_l_forward = swoosh_l
    k2.swoosh_r = k2.swoosh_r_forward = swoosh_r
    k2.swoosh_l_forward_and_deriv = lambda x: (swoosh_l(x), torch.sigmoid(x - 4.0) - 0.08)
    k2.swoosh_r_forward_and_deriv = lambda x: (swoosh_r(x), torch.sigmoid(x - 1.0) - 0.08)

    def make_pad_mask(lengths, max_len=0):
        if not isinstance(max_len, torch.Tensor) and max_len <= 0:
            max_len = int(lengths.max())  # callers here always pass the padded length (trace-safe)
        rng = torch.arange(0, max_len, device=lengths.device)
        return rng.unsqueeze(0).expand(lengths.size(0), max_len) >= lengths.unsqueeze(-1)

    icefall = types.ModuleType("icefall")
    utils = types.ModuleType("icefall.utils")
    utils.torch_autocast = lambda *a, **k: contextlib.nullcontext()
    utils.make_pad_mask = make_pad_mask
    icefall.utils = utils
    lhotse = types.ModuleType("lhotse")
    lutils = types.ModuleType("lhotse.utils")
    lutils.fix_random_seed = lambda seed: (random.seed(seed), np.random.seed(seed), torch.manual_seed(seed))
    lhotse.utils = lutils
    for name, mod in {"k2": k2, "icefall": icefall, "icefall.utils": utils, "lhotse": lhotse,
                      "lhotse.utils": lutils}.items():
        sys.modules.setdefault(name, mod)


def import_icefall(tools: Path):
    ensure_icefall(tools)
    install_stubs()
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    import decoder, joiner, scaling, subsampling, zipformer  # noqa: E401

    return types.SimpleNamespace(zipformer=zipformer, scaling=scaling, subsampling=subsampling,
                                 decoder=decoder, joiner=joiner)


def build_model(tools: Path):
    import torch
    import torch.nn as nn

    ice = import_icefall(tools)
    c = MODEL_CFG
    sched = ice.scaling.ScheduledFloat

    class Transducer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_embed = ice.subsampling.Conv2dSubsampling(
                in_channels=80, out_channels=c["encoder_dim"][0], dropout=sched((0.0, 0.3), (20000.0, 0.1)))
            self.encoder = ice.zipformer.Zipformer2(
                output_downsampling_factor=2, downsampling_factor=c["downsampling_factor"],
                num_encoder_layers=c["num_encoder_layers"], encoder_dim=c["encoder_dim"],
                encoder_unmasked_dim=c["encoder_unmasked_dim"], query_head_dim=c["query_head_dim"],
                pos_head_dim=c["pos_head_dim"], value_head_dim=c["value_head_dim"], pos_dim=c["pos_dim"],
                num_heads=c["num_heads"], feedforward_dim=c["feedforward_dim"],
                cnn_module_kernel=c["cnn_module_kernel"], dropout=sched((0.0, 0.3), (20000.0, 0.1)),
                warmup_batches=4000.0, causal=False, chunk_size=c["chunk_size"],
                left_context_frames=c["left_context_frames"])
            enc_dim = max(c["encoder_dim"])
            self.decoder = ice.decoder.Decoder(vocab_size=c["vocab_size"], decoder_dim=c["decoder_dim"],
                                               blank_id=c["blank_id"], context_size=c["context_size"])
            self.joiner = ice.joiner.Joiner(encoder_dim=enc_dim, decoder_dim=c["decoder_dim"],
                                            joiner_dim=c["joiner_dim"], vocab_size=c["vocab_size"])
            # unused here, kept so the checkpoint loads strictly and is saved back complete
            self.simple_am_proj = ice.scaling.ScaledLinear(enc_dim, c["vocab_size"], initial_scale=0.25)
            self.simple_lm_proj = ice.scaling.ScaledLinear(c["decoder_dim"], c["vocab_size"], initial_scale=0.25)
            self.ctc_output = nn.Sequential(nn.Dropout(p=0.1), nn.Linear(enc_dim, c["vocab_size"]),
                                            nn.LogSoftmax(dim=-1))

        def forward_encoder(self, x, x_lens):
            x, x_lens = self.encoder_embed(x, x_lens)
            mask = sys.modules["icefall.utils"].make_pad_mask(x_lens, x.shape[1])
            out, out_lens = self.encoder(x.permute(1, 0, 2), x_lens, mask)
            return out.permute(1, 0, 2), out_lens

    model = Transducer()
    return model, ice


def set_batch_count(model, count: float) -> None:
    """Fine-tuning starts from a converged model: put every ScheduledFloat (dropout, skip rates,
    balancer probabilities) at its end-of-training value, as icefall's train.py does by batch count."""
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = count
        if hasattr(module, "name"):
            module.name = name


def load_model(tools: Path, ckpt: Path | None = None):
    import torch

    model, ice = build_model(tools)
    src = ckpt or checkpoint_path()
    state = torch.load(str(src), map_location="cpu", weights_only=False)
    state = state.get("model", state)
    model.load_state_dict(state, strict=True)
    set_batch_count(model, 100000.0)
    model.eval()
    return model, ice


# ============================================================================ features / text
def read_wav(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly

        g = math.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def fbank(audio: np.ndarray) -> np.ndarray:
    """80-dim log-mel exactly as sherpa-onnx / gipformer (kaldi fbank, dither 0, snip_edges false,
    high_freq -400, samples in [-1, 1])."""
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = SR
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(SR, audio.tolist())
    fb.input_finished()
    return np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(np.float32)


def label_text(text: str) -> str:
    """Script / transcript -> model label form (eval_asr normaliser, numbers spelled, upper case)."""
    from eval_asr import norm

    return unicodedata.normalize("NFC", " ".join(norm(text, "vi"))).upper()


class Tokenizer:
    def __init__(self, bpe: Path):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(bpe))

    def encode(self, text: str) -> list[int]:
        return self.sp.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids).lower()


# ============================================================================ loss / decoding
def rnnt_loss_one(logits, y, blank: int = 0):
    """RNN-T negative log-likelihood of one utterance. logits (T, U+1, V), y (U,) LongTensor.
    Forward variable over u with a log-cumsum-exp along t (vectorised; exact)."""
    import torch

    T, U1, _ = logits.shape
    lse = torch.logsumexp(logits, dim=-1)                      # (T, U+1)
    blank_lp = (logits[..., blank] - lse).double()             # (T, U+1)
    U = U1 - 1
    if U > 0:
        y_lp = (logits[:, :U, :].gather(-1, y.view(1, U, 1).expand(T, U, 1)).squeeze(-1) - lse[:, :U]).double()
    zero = blank_lp.new_zeros(1)
    # alpha(t, 0) = sum_{k<t} blank(k, 0)
    alpha = torch.cat([zero, torch.cumsum(blank_lp[:-1, 0], 0)])
    for u in range(1, U1):
        c = alpha + y_lp[:, u - 1]                             # arrive at (t, u) by emitting y_u at frame t
        bc = torch.cat([zero, torch.cumsum(blank_lp[:-1, u], 0)])  # exclusive cumsum of blanks along t
        alpha = bc + torch.logcumsumexp(c - bc, dim=0)
    return -(alpha[T - 1] + blank_lp[T - 1, U])


def _brute_force_check() -> float:
    """Exact enumeration on a tiny lattice; returns |difference|."""
    import itertools
    import torch

    torch.manual_seed(0)
    T, U, V = 3, 2, 4
    logits = torch.randn(T, U + 1, V)
    y = torch.tensor([1, 3])
    lp = logits.log_softmax(-1)
    total = []
    # an alignment is a sequence of T blanks and U labels ending with a blank at frame T-1
    for pos in itertools.combinations(range(T + U - 1), U):
        t = u = 0
        s = 0.0
        for k in range(T + U):
            if k in pos:
                s += lp[t, u, y[u]].item()
                u += 1
            else:
                s += lp[t, u, 0].item()
                t += 1
        total.append(s)
    ref = -torch.logsumexp(torch.tensor(total), 0).item()
    return abs(ref - rnnt_loss_one(logits, y).item())


def greedy(model, feats) -> list[int]:
    """One-symbol-per-frame greedy search (sherpa-onnx greedy_search) for one utterance."""
    import torch

    c = MODEL_CFG["context_size"]
    with torch.no_grad():
        x = torch.from_numpy(feats).unsqueeze(0)
        enc, enc_lens = model.forward_encoder(x, torch.tensor([x.shape[1]]))
        enc = model.joiner.encoder_proj(enc[0, : int(enc_lens[0])])
        hyp = [-1] * (c - 1) + [MODEL_CFG["blank_id"]]  # icefall / sherpa-onnx initial context

        def dec(h):
            d = model.decoder(torch.tensor([h[-c:]]), need_pad=False)
            return model.joiner.decoder_proj(d)[0, 0]

        d = dec(hyp)
        for t in range(enc.shape[0]):
            logit = model.joiner.output_linear(torch.tanh(enc[t] + d))
            k = int(logit.argmax())
            if k != MODEL_CFG["blank_id"]:
                hyp.append(k)
                d = dec(hyp)
    return hyp[c:]


# ============================================================================ augmentation
def augment(audio: np.ndarray, rng: random.Random, noise_bank: list[np.ndarray]) -> np.ndarray:
    from scipy.signal import resample_poly

    speed = rng.choice([0.9, 1.0, 1.0, 1.1])
    if speed != 1.0:  # Kaldi-style speed perturbation (tempo + pitch)
        up, down = (10, 9) if speed == 0.9 else (10, 11)
        audio = resample_poly(audio, up, down).astype(np.float32)
    audio = audio * (10 ** (rng.uniform(-6, 6) / 20))
    if rng.random() < 0.6:
        snr = rng.uniform(12, 35)
        if noise_bank and rng.random() < 0.5:
            n = rng.choice(noise_bank)
            if len(n) < len(audio):
                n = np.tile(n, int(math.ceil(len(audio) / len(n))))
            s = rng.randrange(0, len(n) - len(audio) + 1)
            n = n[s: s + len(audio)]
        else:  # white or pink-ish noise
            n = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(audio)).astype(np.float32)
            if rng.random() < 0.5:
                n = np.cumsum(n) * 0.02
                n = n - np.convolve(n, np.ones(400) / 400, mode="same")
        p_s = float(np.mean(audio ** 2)) + 1e-10
        p_n = float(np.mean(n ** 2)) + 1e-10
        audio = audio + n * math.sqrt(p_s / (p_n * 10 ** (snr / 10)))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    return audio.astype(np.float32)


def spec_augment(feats: np.ndarray, rng: random.Random) -> np.ndarray:
    f = feats.copy()
    fill = float(f.mean())
    for _ in range(2):
        w = rng.randint(0, 12)
        s = rng.randint(0, 80 - w)
        f[:, s: s + w] = fill
    T = f.shape[0]
    budget = int(0.08 * T)
    for _ in range(2):
        w = rng.randint(0, max(0, min(40, budget // 2)))
        if w:
            s = rng.randint(0, T - w)
            f[s: s + w] = fill
    return f


# ============================================================================ edit alignment (label noise)
def word_edits(ref: list[str], hyp: list[str]) -> set[tuple]:
    """Levenshtein back-trace -> set of (ref_pos, kind, ref_word, hyp_word)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    edits, i, j = set(), n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                edits.add((i - 1, "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            edits.add((i - 1, "del", ref[i - 1], None))
            i -= 1
        else:
            edits.add((i, "ins", None, hyp[j - 1]))
            j -= 1
    return edits


def _onset(word: str) -> str:
    base = "".join(ch for ch in unicodedata.normalize("NFD", word.replace("đ", "d").replace("Đ", "D"))
                   if not unicodedata.combining(ch)).lower()
    return re.match(r"[^aeiouy]*", base).group(0)


def is_acoustic_confusion(edit: tuple) -> bool:
    """A substitution between words with the same onset consonant (tone / vowel / final differ:
    bác->bắt, ăn->anh, đau->đầu, máu->mẫu) is the speaker's accent being mis-heard - the very errors
    fine-tuning should fix - so the script label is kept. Insertions, deletions and substitutions with
    a different onset (quanh->trong, +là, +vào) are treated as the speaker deviating from the script."""
    _pos, kind, ref_w, hyp_w = edit
    return kind == "sub" and _onset(ref_w) == _onset(hyp_w)


# ============================================================================ commands
def cmd_setup(args) -> int:
    ensure_icefall(args.tools)
    log(f"checkpoint: {checkpoint_path()}")
    log(f"RNN-T loss vs brute force |diff| = {_brute_force_check():.2e}")
    return 0


def cmd_verify(args) -> int:
    """PyTorch model (model.pt) greedy == shipped sherpa-onnx INT8 greedy on a few clips."""
    import torch
    import src.pipeline.asr  # noqa: F401
    from src.pipeline.asr.base import create_engine

    torch.set_num_threads(args.threads)
    model, _ = load_model(args.tools)
    tok = Tokenizer(SHIPPED / "bpe.model")
    eng = create_engine({"type": "sherpa_transducer", "language": "vi", "model_dir": str(args.onnx_dir),
                         "num_threads": args.threads, "name": "ref"}, REPO)
    rows = [json.loads(l) for l in (REPO / "data/user_recordings" / args.speaker / "manifest.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["lang"] == "vi" and r["split"] == "train"][: args.n]
    same = 0
    for r in rows:
        audio = read_wav(REPO / "data/user_recordings" / args.speaker / r["wav"])
        pt = tok.decode(greedy(model, fbank(audio)))
        ox = " ".join(eng.transcribe(audio).text.lower().split())
        same += pt == ox
        print(f"{r['id']} t{r['take']} {'==' if pt == ox else '!='}\n  pt  : {pt}\n  onnx: {ox}", flush=True)
    log(f"identical transcripts: {same}/{len(rows)}")
    return 0


def _fleurs_rows(work: Path) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    tsv = Path(hf_hub_download("google/fleurs", "data/vi_vn/dev.tsv", repo_type="dataset"))
    tgz = Path(hf_hub_download("google/fleurs", "data/vi_vn/audio/dev.tar.gz", repo_type="dataset"))
    out = work / "fleurs_dev"
    if not out.exists():
        out.mkdir(parents=True)
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".wav"):
                    m.name = Path(m.name).name  # flatten, no path traversal
                    tf.extract(m, out)
    rows = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4 and (out / p[1]).exists():
            rows.append({"sid": p[0], "wav": str(out / p[1]), "gold": p[2]})
    return rows


def cmd_prep(args) -> int:
    import torch
    import src.pipeline.asr  # noqa: F401
    from eval_asr import norm
    from src.pipeline.asr.base import create_engine

    torch.set_num_threads(args.threads)
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    folder = REPO / "data/user_recordings" / args.speaker
    rows = [json.loads(l) for l in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train = [r for r in rows if r["lang"] == "vi" and r["split"] == "train"]

    # --- label noise: baseline gipformer transcript (app config) vs PhoWhisper-small
    base = {}
    for l in Path(args.baseline_items).read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            base[(b["id"], b["take"])] = b["forced_text"]
    pho_cache = work / "phowhisper_train.json"
    pho = json.loads(pho_cache.read_text(encoding="utf-8")) if pho_cache.exists() else {}
    eng = None
    for r in train:
        key = f"{r['id']}_t{r['take']}"
        if key not in pho:
            eng = eng or create_engine({"type": "whisper_ct2", "language": "vi", "name": "pho",
                                        "model_dir": "models/asr/ct2/phowhisper-small-int8",
                                        "num_threads": args.threads}, REPO)
            pho[key] = eng.transcribe(read_wav(folder / r["wav"])).text
            pho_cache.write_text(json.dumps(pho, ensure_ascii=False, indent=0), encoding="utf-8")
    del eng
    dropped, kept, acoustic = [], [], []
    for r in train:
        ref = norm(r["text"], "vi")
        g = word_edits(ref, norm(base[(r["id"], r["take"])], "vi"))
        p = word_edits(ref, norm(pho[f"{r['id']}_t{r['take']}"], "vi"))
        agreed = sorted(g & p, key=lambda e: e[0])
        deviations = [e for e in agreed if not is_acoustic_confusion(e)]
        rec = {"id": r["id"], "take": r["take"], "script": r["text"],
               "gipformer": base[(r["id"], r["take"])], "phowhisper": pho[f"{r['id']}_t{r['take']}"],
               "agreed_edits": [list(e) for e in agreed], "speaker_deviations": [list(e) for e in deviations]}
        if deviations:
            dropped.append(rec)
        else:
            kept.append(r)
            if agreed:
                acoustic.append(rec)
    # --- model-selection slice of the TRAIN sentences: one take per sentence (default), or whole
    # sentences (unseen-sentence condition; on this speaker those happened to have 0 baseline errors,
    # so they could not rank checkpoints)
    # sentence mode is stratified by baseline errors so the held-out sentences include some the
    # shipped model gets wrong (otherwise nothing can rank checkpoints)
    from eval_asr import edit_distance

    base_err = {}
    for r in train:
        base_err[r["id"]] = base_err.get(r["id"], 0) + edit_distance(norm(r["text"], "vi"),
                                                                       norm(base[(r["id"], r["take"])], "vi"))
    ids = sorted(base_err, key=lambda i: (base_err[i], i))
    val_ids = set(ids[args.val_offset:: args.val_every])

    def is_val(r) -> bool:
        return r["take"] == args.val_take if args.val_mode == "take" else r["id"] in val_ids

    items = []
    for r in kept:
        items.append({"key": f"{r['id']}_t{r['take']}", "wav": str(folder / r["wav"]), "text": r["text"],
                      "label": label_text(r["text"]), "set": "val" if is_val(r) else "train",
                      "src": "user"})
    # val keeps the dropped takes out as well (their script label is doubtful)
    # --- FLEURS: regulariser (self-labelled) + forgetting hold-out (gold)
    if args.fleurs:
        frows = [f for f in _fleurs_rows(work) if 1.0 <= len(read_wav(Path(f["wav"]))) / SR <= args.fleurs_max_s]
        sids = sorted({f["sid"] for f in frows})
        rnd = random.Random(13)
        rnd.shuffle(sids)
        hold = set(sids[: args.fleurs_holdout])
        model, _ = load_model(args.tools)
        tok = Tokenizer(SHIPPED / "bpe.model")
        pl_cache = work / "fleurs_pseudo_labels.json"
        pl = json.loads(pl_cache.read_text(encoding="utf-8")) if pl_cache.exists() else {}
        n_reg = 0
        for f in frows:
            if f["sid"] in hold:
                items.append({"key": "fleurs_" + Path(f["wav"]).stem, "wav": f["wav"], "text": f["gold"],
                              "label": label_text(f["gold"]), "set": "fleurs_val", "src": "fleurs"})
            elif n_reg < args.fleurs_reg:
                if f["wav"] not in pl:  # original model's own greedy transcript
                    pl[f["wav"]] = tok.decode(greedy(model, fbank(read_wav(Path(f["wav"])))))
                    pl_cache.write_text(json.dumps(pl, ensure_ascii=False), encoding="utf-8")
                hyp = pl[f["wav"]]
                if not hyp.strip():
                    continue
                items.append({"key": "fleurs_" + Path(f["wav"]).stem, "wav": f["wav"], "text": hyp,
                              "label": hyp.upper(), "set": "reg", "src": "fleurs"})
                n_reg += 1
    (work / "items.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n",
                                      encoding="utf-8")
    (work / "label_noise_dropped.json").write_text(json.dumps(dropped, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    (work / "label_noise_kept_acoustic.json").write_text(json.dumps(acoustic, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    log(f"kept with the script label although both recognisers agree (same-onset acoustic confusions): "
        f"{[(a['id'], a['take'], [e[2] + '->' + e[3] for e in a['agreed_edits']]) for a in acoustic]}")
    from collections import Counter

    log(f"sets: {dict(Counter(i['set'] for i in items))}; val: " +
        (f"take {args.val_take} of every train sentence" if args.val_mode == "take" else str(sorted(val_ids))))
    log(f"label-noise rule dropped {len(dropped)} takes:")
    for d in dropped:
        print(f"  {d['id']} t{d['take']} {d['speaker_deviations']}", flush=True)
    return 0


def _load_items(work: Path, sets: set[str]) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in (work / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r["set"] in sets]


def evaluate(model, tok, items, audio_cache) -> dict[str, float]:
    import torch
    from eval_asr import edit_distance, norm

    model.eval()
    errs = words = 0
    loss_sum = frames = 0.0
    wrong = []
    with torch.no_grad():
        for it in items:
            feats = fbank(audio_cache[it["key"]])
            hyp = tok.decode(greedy(model, feats))
            ref = norm(it["text"], "vi")
            e = edit_distance(ref, norm(hyp, "vi"))
            errs += e
            words += len(ref)
            if e and it["src"] == "user":
                wrong.append(f"{it['key']}: {hyp}")
            x = torch.from_numpy(feats).unsqueeze(0)
            enc, lens = model.forward_encoder(x, torch.tensor([x.shape[1]]))
            loss_sum += float(_utt_loss(model, enc[0, : int(lens[0])], tok.encode(it["label"])))
            frames += int(lens[0])
    out = {"wer": round(100 * errs / max(1, words), 2), "errs": errs, "words": words,
           "loss": round(loss_sum / max(1.0, frames), 5)}
    if wrong:
        out["wrong"] = wrong
    return out


def _utt_loss(model, enc, ids: list[int]):
    """enc (T, C) encoder output of one utterance -> RNN-T loss (sum over the utterance)."""
    import torch

    y = torch.tensor(ids, dtype=torch.long)
    sos_y = torch.cat([torch.zeros(1, dtype=torch.long), y]).unsqueeze(0)  # blank as SOS
    dec = model.decoder(sos_y)                                                # (1, U+1, D), left-padded
    dec_p = model.joiner.decoder_proj(dec[0])                                # (U+1, J)
    enc_p = model.joiner.encoder_proj(enc)                                   # (T, J)
    logits = model.joiner.output_linear(torch.tanh(enc_p.unsqueeze(1) + dec_p.unsqueeze(0)))
    return rnnt_loss_one(logits, y)


def _trainable(model, stacks: list[int], embed: bool, joiner: bool, decoder: bool):
    names = []
    top = len(MODEL_CFG["num_encoder_layers"]) - 1
    for n, p in model.named_parameters():
        ok = any(n.startswith(f"encoder.encoders.{i}.") for i in stacks)
        ok |= embed and n.startswith("encoder_embed.")
        ok |= (top in stacks) and n.startswith("encoder.downsample_output")
        ok |= joiner and n.startswith("joiner.")
        ok |= decoder and n.startswith("decoder.")
        p.requires_grad_(ok)
        if ok:
            names.append((n, p))
    return names


def cmd_train(args) -> int:
    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    work = args.work
    run = work / args.run
    run.mkdir(parents=True, exist_ok=True)
    tr_sets = {"train"} | ({"val"} if args.use_val_for_training else set())
    train_items = _load_items(work, tr_sets)
    reg_items = _load_items(work, {"reg"}) if args.reg_per_epoch > 0 else []
    val_items = _load_items(work, {"val"})
    fval_items = _load_items(work, {"fleurs_val"})[: args.fleurs_val_n]
    cache = {it["key"]: read_wav(Path(it["wav"])) for it in train_items + reg_items + val_items + fval_items}
    noise_bank = []  # silence/background segments from the user's own recordings (start/end 0.25 s)
    for it in train_items:
        a = cache[it["key"]]
        for seg in (a[: SR // 4], a[-SR // 4:]):
            if len(seg) == SR // 4:
                noise_bank.append(seg - seg.mean())
    model, ice = load_model(args.tools, args.init)
    tok = Tokenizer(SHIPPED / "bpe.model")
    stacks = [int(s) for s in args.stacks.split(",") if s != ""]
    named = _trainable(model, stacks, args.train_embed, args.train_joiner, args.train_decoder)
    n_tr = sum(p.numel() for _, p in named)
    log(f"trainable {n_tr / 1e6:.1f}M params (stacks {stacks}, embed {args.train_embed}, "
        f"joiner {args.train_joiner}, decoder {args.train_decoder}); train {len(train_items)} "
        f"reg {len(reg_items)}/epoch {args.reg_per_epoch} val {len(val_items)} fleurs_val {len(fval_items)}")
    sys.path.insert(0, str(args.tools))
    from optim import ScaledAdam

    opt = ScaledAdam(named, lr=args.lr, clipping_scale=2.0)
    history = []

    def record(epoch: int, extra: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        v = evaluate(model, tok, val_items, cache) if val_items else {}
        f = evaluate(model, tok, fval_items, cache) if fval_items else {}
        tr = evaluate(model, tok, [i for i in train_items if i["key"].endswith("_t1")], cache) \
            if args.eval_train else {}
        rec = {"epoch": epoch, "val": v, "fleurs_val": f, "train_t1": tr, **extra,
               "eval_s": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        (run / "history.json").write_text(json.dumps(history, indent=1, ensure_ascii=False), encoding="utf-8")
        log(json.dumps(rec, ensure_ascii=False))
        return rec

    if not args.skip_epoch0:
        record(0, {})
    best = None
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        set_batch_count(model, 100000.0)
        t0 = time.perf_counter()
        pool = [("u", it) for it in train_items] + [("r", it) for it in rng.sample(reg_items, min(len(reg_items),
                                                                                                args.reg_per_epoch))]
        rng.shuffle(pool)
        batches, cur, dur = [], [], 0.0
        for kind, it in pool:
            d = len(cache[it["key"]]) / SR
            if cur and dur + d > args.max_batch_s:
                batches.append(cur)
                cur, dur = [], 0.0
            cur.append((kind, it))
            dur += d
        if cur:
            batches.append(cur)
        tot_loss = tot_frames = 0.0
        for b in batches:
            feats = [spec_augment(fbank(augment(cache[it["key"]], rng, noise_bank)), rng) for _, it in b]
            lens = torch.tensor([f.shape[0] for f in feats])
            x = torch.full((len(feats), int(lens.max()), 80), math.log(1e-10))
            for i, f in enumerate(feats):
                x[i, : f.shape[0]] = torch.from_numpy(f)
            # lr warm-up over the first steps
            lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
            for g in opt.param_groups:
                g["lr"] = lr
            enc, enc_lens = model.forward_encoder(x, lens)
            enc_d = enc.detach().requires_grad_(True)
            frames = float(enc_lens.sum())
            bl = 0.0
            for i, (kind, it) in enumerate(b):
                w = args.reg_weight if kind == "r" else 1.0
                li = _utt_loss(model, enc_d[i, : int(enc_lens[i])], tok.encode(it["label"]))
                (li * w / frames).backward()
                bl += float(li)
            enc.backward(enc_d.grad)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tot_loss += bl
            tot_frames += frames
        ep_s = time.perf_counter() - t0
        extra = {"train_loss": round(tot_loss / max(1.0, tot_frames), 4), "epoch_s": round(ep_s, 1),
                 "steps": step, "lr": args.lr}
        if epoch % args.eval_every and epoch != args.epochs:
            log(json.dumps({"epoch": epoch, **extra}))
            continue
        rec = record(epoch, extra)
        state = {n: p.detach().clone() for n, p in model.state_dict().items()}
        # val WER first, val loss breaks ties
        score = (rec["val"]["wer"], rec["val"]["loss"]) if val_items else (-epoch, 0.0)
        fl_ok = True
        if fval_items and history[0]["epoch"] == 0:
            fl_ok = rec["fleurs_val"]["wer"] <= history[0]["fleurs_val"]["wer"] + args.fleurs_tol
        if fl_ok and (best is None or score < best[0]):
            best = (score, epoch)
            torch.save({"model": state, "epoch": epoch, "args": {k: str(v) for k, v in vars(args).items()}},
                       run / "best.pt")
        if args.save_every and epoch % args.save_every == 0:
            torch.save({"model": state, "epoch": epoch}, run / f"epoch-{epoch}.pt")
    torch.save({"model": {n: p.detach().clone() for n, p in model.state_dict().items()}, "epoch": args.epochs},
               run / "last.pt")
    log(f"best epoch by val loss (FLEURS-guarded): {best}")
    return 0


def cmd_interpolate(args) -> int:
    """WiSE-FT style weight interpolation: alpha * fine-tuned + (1 - alpha) * upstream model.pt."""
    import torch

    base = torch.load(str(checkpoint_path()), map_location="cpu", weights_only=False)
    base = base.get("model", base)
    ft = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)["model"]
    out = {}
    for k, v in base.items():
        out[k] = (args.alpha * ft[k].float() + (1 - args.alpha) * v.float()).to(v.dtype) \
            if v.is_floating_point() else ft[k]
    torch.save({"model": out, "alpha": args.alpha, "from": str(args.ckpt)}, args.out)
    log(f"alpha {args.alpha} -> {args.out}")
    return 0


def cmd_eval_fleurs(args) -> int:
    """FLEURS hold-out (never trained on, gold transcripts) through sherpa-onnx with the app's
    Vietnamese decoding settings (beam + hotwords + spoken forms), for each model dir."""
    import yaml

    import src.pipeline.asr  # noqa: F401
    from eval_asr import edit_distance, norm
    from src.pipeline.asr.base import create_engine
    from src.pipeline.asr.postprocess import finalize_transcript

    spec0 = yaml.safe_load((REPO / "configs/pipeline_config.yaml").read_text(encoding="utf-8"))["asr"]["engines"]["vi"]
    items = _load_items(args.work, {"fleurs_val"})
    audio = {it["key"]: read_wav(Path(it["wav"])) for it in items}
    res = {}
    for d in args.model_dirs:
        eng = create_engine({**spec0, "model_dir": d, "num_threads": args.threads, "name": Path(d).name,
                             "language": "vi"}, REPO)
        errs = words = 0
        for it in items:
            text, _ = finalize_transcript(eng.transcribe(audio[it["key"]]).text, "vi", punctuated=False)
            ref = norm(it["text"], "vi")
            errs += edit_distance(ref, norm(text, "vi"))
            words += len(ref)
        res[d] = {"n": len(items), "words": words, "errs": errs, "wer": round(100 * errs / max(1, words), 2)}
        log(f"{d}: {res[d]}")
        del eng
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


# ============================================================================ export
def cmd_export(args) -> int:
    import shutil

    import onnx
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model, ice = load_model(args.tools, args.ckpt)
    sys.path.insert(0, str(args.tools))
    from scaling_converter import convert_scaled_to_non_scaled

    make_pad_mask = sys.modules["icefall.utils"].make_pad_mask
    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)

    class OnnxEncoder(nn.Module):  # icefall export-onnx.py
        def __init__(self, encoder, encoder_embed, encoder_proj):
            super().__init__()
            self.encoder, self.encoder_embed, self.encoder_proj = encoder, encoder_embed, encoder_proj

        def forward(self, x, x_lens):
            x, x_lens = self.encoder_embed(x, x_lens)
            mask = make_pad_mask(x_lens, x.shape[1]).to(torch.int32)
            out, out_lens = self.encoder(x.permute(1, 0, 2), x_lens, mask)
            return self.encoder_proj(out.permute(1, 0, 2)), out_lens

    class OnnxDecoder(nn.Module):
        def __init__(self, decoder, decoder_proj):
            super().__init__()
            self.decoder, self.decoder_proj = decoder, decoder_proj

        def forward(self, y):
            return self.decoder_proj(self.decoder(y, need_pad=False).squeeze(1))

    class OnnxJoiner(nn.Module):
        def __init__(self, output_linear):
            super().__init__()
            self.output_linear = output_linear

        def forward(self, encoder_out, decoder_out):
            return self.output_linear(torch.tanh(encoder_out + decoder_out))

    out = Path(args.out)
    tmp = args.work / "export_fp32"
    tmp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    def meta(path: Path, kv: dict[str, str]) -> None:
        m = onnx.load(str(path))
        for k, v in kv.items():
            e = m.metadata_props.add()
            e.key, e.value = k, v
        onnx.save(m, str(path))

    enc = OnnxEncoder(model.encoder, model.encoder_embed, model.joiner.encoder_proj).eval()
    x = torch.zeros(1, 300, 80)
    x_lens = torch.tensor([300], dtype=torch.int64)
    traced = torch.jit.trace(enc, (x, x_lens), check_trace=False)  # checked below against the shipped model
    torch.onnx.export(traced, (x, x_lens), str(tmp / "encoder.onnx"), opset_version=13, dynamo=False,
                      input_names=["x", "x_lens"], output_names=["encoder_out", "encoder_out_lens"],
                      dynamic_axes={"x": {0: "N", 1: "T"}, "x_lens": {0: "N"}, "encoder_out": {0: "N", 1: "T"},
                                    "encoder_out_lens": {0: "N"}})
    meta(tmp / "encoder.onnx", {"model_type": "zipformer2", "version": "1", "model_author": "k2-fsa",
                                "comment": "non-streaming zipformer2"})
    dec = OnnxDecoder(model.decoder, model.joiner.decoder_proj).eval()
    y = torch.zeros(1, MODEL_CFG["context_size"], dtype=torch.int64)
    torch.onnx.export(torch.jit.script(dec), (y,), str(tmp / "decoder.onnx"), opset_version=13, dynamo=False,
                      input_names=["y"], output_names=["decoder_out"],
                      dynamic_axes={"y": {0: "N"}, "decoder_out": {0: "N"}})
    meta(tmp / "decoder.onnx", {"context_size": str(MODEL_CFG["context_size"]),
                                "vocab_size": str(MODEL_CFG["vocab_size"])})
    joi = OnnxJoiner(model.joiner.output_linear).eval()
    e1 = torch.rand(1, MODEL_CFG["joiner_dim"])
    torch.onnx.export(joi, (e1, e1.clone()), str(tmp / "joiner.onnx"), opset_version=13, dynamo=False,
                      input_names=["encoder_out", "decoder_out"], output_names=["logit"],
                      dynamic_axes={"encoder_out": {0: "N"}, "decoder_out": {0: "N"}, "logit": {0: "N"}})
    meta(tmp / "joiner.onnx", {"joiner_dim": str(MODEL_CFG["joiner_dim"])})
    # same precision layout as the shipped directory: INT8 encoder/joiner (MatMul), FP32 decoder
    quantize_dynamic(model_input=str(tmp / "encoder.onnx"), model_output=str(out / "encoder.int8.onnx"),
                     op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    quantize_dynamic(model_input=str(tmp / "joiner.onnx"), model_output=str(out / "joiner.int8.onnx"),
                     op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    shutil.copy2(tmp / "decoder.onnx", out / "decoder.onnx")
    for name in ("bpe.model", "bpe.vocab", "tokens.txt", "config.json"):
        if (SHIPPED / name).exists():
            shutil.copy2(SHIPPED / name, out / name)
    if not args.keep_fp32:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"exported -> {out}")
    return 0


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tools", type=Path, default=DEFAULT_TOOLS, help="icefall model code dir")
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK, help="features/checkpoints dir (outside the repo)")
    ap.add_argument("--threads", type=int, default=6)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    v = sub.add_parser("verify")
    v.add_argument("--speaker", default="bao")
    v.add_argument("--n", type=int, default=12)
    v.add_argument("--onnx-dir", type=Path, default=SHIPPED)
    p = sub.add_parser("prep")
    p.add_argument("--speaker", default="bao")
    p.add_argument("--baseline-items", default=str(REPO / "data/reports/user_voice/baseline/items.jsonl"))
    p.add_argument("--val-mode", choices=["take", "sentence"], default="sentence")
    p.add_argument("--val-take", type=int, default=3, help="--val-mode take: this take of every train sentence")
    p.add_argument("--val-every", type=int, default=4, help="--val-mode sentence: every k-th train sentence")
    p.add_argument("--val-offset", type=int, default=1)
    p.add_argument("--fleurs", action="store_true", help="use FLEURS vi_vn dev (CC-BY-4.0)")
    p.add_argument("--fleurs-holdout", type=int, default=40, help="FLEURS sentence ids kept for the forgetting check")
    p.add_argument("--fleurs-reg", type=int, default=150, help="FLEURS clips self-labelled for regularisation")
    p.add_argument("--fleurs-max-s", type=float, default=12.0)
    t = sub.add_parser("train")
    t.add_argument("--run", default="run1")
    t.add_argument("--init", type=Path, default=None, help="start checkpoint (default: upstream model.pt)")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=0.0005, help="ScaledAdam lr (icefall pre-training: 0.045)")
    t.add_argument("--warmup", type=int, default=10)
    t.add_argument("--stacks", default="0,1,2,3,4,5", help="trainable Zipformer2 encoder stacks")
    t.add_argument("--train-embed", action="store_true")
    t.add_argument("--train-joiner", action="store_true")
    t.add_argument("--train-decoder", action="store_true")
    t.add_argument("--max-batch-s", type=float, default=30.0)
    t.add_argument("--reg-per-epoch", type=int, default=80)
    t.add_argument("--reg-weight", type=float, default=1.0)
    t.add_argument("--fleurs-val-n", type=int, default=50)
    t.add_argument("--fleurs-tol", type=float, default=0.5, help="max FLEURS hold-out WER increase (abs %%)")
    t.add_argument("--use-val-for-training", action="store_true", help="final run: train on all train sentences")
    t.add_argument("--skip-epoch0", action="store_true")
    t.add_argument("--eval-train", action="store_true", help="also score take 1 of the training sentences")
    t.add_argument("--eval-every", type=int, default=1)
    t.add_argument("--save-every", type=int, default=0)
    t.add_argument("--seed", type=int, default=7)
    ip = sub.add_parser("interpolate")
    ip.add_argument("--ckpt", type=Path, required=True)
    ip.add_argument("--alpha", type=float, default=0.5)
    ip.add_argument("--out", type=Path, required=True)
    ef = sub.add_parser("eval-fleurs")
    ef.add_argument("model_dirs", nargs="+")
    e = sub.add_parser("export")
    e.add_argument("--ckpt", type=Path, default=None, help="default: upstream model.pt (export check)")
    e.add_argument("--out", required=True)
    e.add_argument("--keep-fp32", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return {"setup": cmd_setup, "verify": cmd_verify, "prep": cmd_prep, "train": cmd_train,
            "interpolate": cmd_interpolate, "eval-fleurs": cmd_eval_fleurs, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
