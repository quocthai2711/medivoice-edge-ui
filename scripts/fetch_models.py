"""Download (and where needed convert) every model the app loads at runtime.

Judges who received the offline package do NOT need this: ``models/`` is already inside
it. This script rebuilds ``models/`` from the original public sources at pinned
revisions and checks SHA-256 digests where the upstream file is stored in Git LFS (or,
for release tarballs, against the digests of the copy we tested).

Only models the runtime actually loads are listed (configs/pipeline_config.yaml,
configs/pairs.yaml, src/pipeline/**). Candidates that were measured and rejected
(NLLB-200 600M / 3.3B, MADLAD-400, HY-MT1.5-7B, TranslateGemma-4B, VietASR zipformer, Kokoro,
Piper medium voices, whisper-small/-medium, ...)
are deliberately absent: see docs/submission/MODEL_SELECTION_AND_LICENSES.md.

Usage (repository root):
  .venv\\Scripts\\python.exe scripts\\fetch_models.py              # fetch whatever is missing
  .venv\\Scripts\\python.exe scripts\\fetch_models.py --list       # manifest, presence, size (no network)
  .venv\\Scripts\\python.exe scripts\\fetch_models.py --verify     # SHA-256 of pinned files (no network)
  .venv\\Scripts\\python.exe scripts\\fetch_models.py --package-paths   # paths for build_offline_package.ps1
  .venv\\Scripts\\python.exe scripts\\fetch_models.py --only hy-mt sensevoice
  .venv\\Scripts\\python.exe scripts\\fetch_models.py --only mediapipe-hand mediapipe-pose mediapipe-wasm-js mediapipe-wasm
  .venv\\Scripts\\python.exe scripts\\fetch_models.py --no-fallback   # skip PhoWhisper / distil-small.en
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
TTS_PY = REPO / ".venv-tts" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


@dataclass
class Model:
    key: str
    role: str
    dest: str                      # directory (or single file for kind="url") relative to REPO
    kind: str                      # hf_files | ct2_convert | url | github_tarball | piper | vieneu
    source: str                    # HF repo id or URL
    revision: str = ""
    license: str = ""
    files: dict[str, str | None] = field(default_factory=dict)   # file -> sha256 (None = not pinned)
    fallback: bool = False         # only used when the primary engine is missing / fails
    exclude: tuple[str, ...] = ()  # files present on disk that must not be packaged
    # License texts the upstream package does not carry (saved next to the weights so they
    # ship with them): local file name -> pinned URL.
    license_files: dict[str, str] = field(default_factory=dict)
    notice: str = ""               # written to <dest>/NOTICE.txt when the licence requires a notice file


PIPER_REVISION = "b4e358ffcb232591bf73a540e70f7de528e4174a"

MODELS: list[Model] = [
    # ---------------- ASR ----------------
    Model("gipformer", "ASR vi (primary)", "models/asr/onnx/gipformer-65m-rnnt-int8", "hf_files",
          "g-group-ai-lab/gipformer-65M-rnnt", "318322b009200f8e77a3751fa64638e5cc85a7dc", "MIT",
          {"encoder.int8.onnx": "3cc1a719f04d6051210e03833eef0d42939352c6f4704b67c34655ceecb98809",
           "decoder.onnx": "5bdf7caccf9acabf5fb1236eb97ba7e5457cbc47035c203a56402ecb01217d9e",
           "joiner.int8.onnx": "eb74e2ead853d64161ee7af2aa2bce5fcc64752d07f72e0683926b238296d58f",
           "bpe.model": "289dbb44527c13c419ae3a4d8ce6a349f01a97f8777e69934a77e3692d2f10db",
           "tokens.txt": None, "config.json": None, "README.md": None}),
    Model("parakeet", "ASR en (primary)", "models/asr/onnx/parakeet-tdt-0.6b-v2-int8", "hf_files",
          "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", "84b478d541cdbf0c296a7ab5f1e20a6f8f998114",
          "CC-BY-4.0 (NVIDIA parakeet-tdt-0.6b-v2)",
          {"encoder.int8.onnx": "92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b",
           "decoder.int8.onnx": "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41",
           "joiner.int8.onnx": "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428",
           "tokens.txt": None, "README.md": None}),
    Model("sensevoice", "ASR zh + ko", "models/asr/sherpa/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
          "hf_files", "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
          "2365baeacb507f821a0c8120fcee3d484dba7a07", "FunASR Model Open Source License v1.1",
          {"model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
           "tokens.txt": None, "LICENSE": None, "README.md": None},
          exclude=("test_wavs",),
          # the packaged LICENSE only points to FunASR; ship the actual model licence text
          license_files={"MODEL_LICENSE_FunASR.txt": "https://raw.githubusercontent.com/modelscope/FunASR/"
                         "0e52c3cf51fe5fb95e789eb6d325d5af98cd3365/MODEL_LICENSE"}),
    Model("silero-vad", "VAD / endpointing", "models/asr/vad/silero_vad.onnx", "url",
          "https://github.com/snakers4/silero-vad/raw/v6.2/src/silero_vad/data/silero_vad.onnx", "v6.2", "MIT",
          {"silero_vad.onnx": "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"}),
    # ---------------- Health station ----------------
    Model("ppocrv4-rec", "BP-monitor photo: second digit reader (src/health/digit_ocr.py)",
          "models/health/ppocrv4_rec.onnx", "url",
          "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
          "PP-OCRv4 (RapidOCR export)", "Apache-2.0 (PaddleOCR PP-OCRv4; RapidOCR ONNX export)",
          {"ppocrv4_rec.onnx": "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"}),
    # ---------------- Sign language (camera, runs in the browser) ----------------
    # Served offline by src/web/sign_routes.py from models/mediapipe/ (web/src/sign/engine.ts).
    Model("mediapipe-hand", "sign language: hand landmarks (21 points x 2 hands)",
          "models/mediapipe/hand_landmarker.task", "url",
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          "float16/1", "Apache-2.0 (Google MediaPipe)",
          {"hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"}),
    Model("mediapipe-pose", "sign language: upper-body landmarks (reference frame)",
          "models/mediapipe/pose_landmarker_lite.task", "url",
          "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
          "float16/1", "Apache-2.0 (Google MediaPipe)",
          {"pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"}),
    Model("mediapipe-wasm-js", "sign language: MediaPipe vision WASM loader (@mediapipe/tasks-vision 1.2.3)",
          "models/mediapipe/wasm/vision_wasm_internal.js", "url",
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.js",
          "npm 1.2.3", "Apache-2.0 (Google MediaPipe)",
          {"vision_wasm_internal.js": "2aa5fd3fdd3d8208cd7587df0bb19fb6925c4ea16a76dd025aedc1f64d6a6309"}),
    Model("mediapipe-wasm", "sign language: MediaPipe vision WASM runtime (@mediapipe/tasks-vision 1.2.3)",
          "models/mediapipe/wasm/vision_wasm_internal.wasm", "url",
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.wasm",
          "npm 1.2.3", "Apache-2.0 (Google MediaPipe)",
          {"vision_wasm_internal.wasm": "225bc06c0f51a9cf31fea0e9e0b0243e9e01fb5ef332cc1a7fa6656dbdfdaabf"}),
    Model("ort-wasm", "sign language: ONNX Runtime Web wasm backend (onnxruntime-web 1.31.1)",
          "models/ort/ort-wasm-simd-threaded.wasm", "url",
          "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm",
          "npm 1.31.1", "MIT (Microsoft ONNX Runtime)",
          {"ort-wasm-simd-threaded.wasm": "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d"}),
    Model("ort-wasm-js", "sign language: ONNX Runtime Web wasm loader (onnxruntime-web 1.31.1)",
          "models/ort/ort-wasm-simd-threaded.mjs", "url",
          "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.mjs",
          "npm 1.31.1", "MIT (Microsoft ONNX Runtime)",
          {"ort-wasm-simd-threaded.mjs": "30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3"}),
    Model("whisper-tiny-lid", "spoken language ID", "models/asr/ct2/whisper-tiny-lid", "hf_files",
          "Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356",
          "MIT (CTranslate2 export of openai/whisper-tiny)",
          {"model.bin": "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1",
           "config.json": None, "tokenizer.json": None, "vocabulary.txt": None}),
    Model("phowhisper-small", "ASR vi fallback; vi ASR of configs/pairs.yaml", "models/asr/ct2/phowhisper-small-int8",
          "ct2_convert", "vinai/PhoWhisper-small", "a86b604c346caf7148c37512eafe783a16420adb", "BSD-3-Clause",
          {"model.bin": None}, fallback=True),
    Model("distil-small-en", "ASR en fallback", "models/asr/ct2/distil-small-en-int8", "ct2_convert",
          "distil-whisper/distil-small.en", "9e4a67ca4569c30be43a3fe7fba1621e504f0093", "MIT",
          {"model.bin": None}, fallback=True),
    # ---------------- MT ----------------
    Model("vinai-vi2en", "MT vi->en", "models/mt/ct2/vinai-vi2en-v2-int8", "ct2_convert",
          "vinai/vinai-translate-vi2en-v2", "ae7baa85da07dbe8e23ac26a9f5ef560c17e2138", "AGPL-3.0",
          {"model.bin": None, "tokenizer/tokenizer_config.json": None}),
    Model("vinai-en2vi", "MT en->vi", "models/mt/ct2/vinai-en2vi-v2-int8", "ct2_convert",
          "vinai/vinai-translate-en2vi-v2", "82f8c91bd22e82085186b45a8a76373f5a79f667", "AGPL-3.0",
          {"model.bin": None, "tokenizer/tokenizer_config.json": None}),
    Model("hy-mt", "MT vi<->zh, vi<->ko", "models/mt/gguf/hy-mt1.5-1.8b", "hf_files",
          "tencent/HY-MT1.5-1.8B-GGUF", "265b2e615a7dc9b06c435dc878829ad99a512ba2",
          "Tencent HY Community License (not licensed in EU, UK, South Korea)",
          {"HY-MT1.5-1.8B-Q4_K_M.gguf": "4383ac0c3c8e476de98ff979c2a3f069f8c4fb385e7860cf2d28da896cc477c7",
           "License.txt": None, "README.md": None},
          # Tencent HY Community License s.3(d): distributions must carry this notice text file.
          notice=("Tencent HY is licensed under the Tencent HY Community License Agreement, "
                  "Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "
                  "“Tencent HY” are owned by Tencent or its affiliate.\n")),
    # VI<->KO "Nhanh" (fast, default) mode: configs/pairs.yaml mt.directions (also the direct /
    # English-pivot leg of the optional mt.consensus vote).
    Model("nllb-1.3b", "MT vi<->ko fast mode (NLLB-200 distilled 1.3B)", "models/mt/ct2/nllb-1.3b-int8", "hf_files",
          "OpenNMT/nllb-200-distilled-1.3B-ct2-int8", "70f572adafa4794890ce7826156a4209717855af",
          "CC-BY-NC-4.0 (Meta NLLB-200)",
          {"model.bin": "89dc4b9eb7f4dcd3ff36023c9b1c55fcecb47ddc0df97ab31b068ef9cf194940",
           "tokenizer.json": "e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665",
           "config.json": None, "generation_config.json": None, "shared_vocabulary.json": None,
           "special_tokens_map.json": None, "tokenizer_config.json": None, "README.md": None}),
    # VI<->KO "Chính xác" (accurate) mode, configs/pairs.yaml mt.modes.ko.accurate (13/11/2026):
    # KO->VI alone, VI->KO inside the MBR vote with HY-MT1.5-1.8B + NLLB. Static Q4_K_M quant of
    # yanolja/YanoljaNEXT-Rosetta-4B-2511 @ 59b3477d (Gemma-3 4B fine-tune) by mradermacher.
    Model("rosetta-4b", "MT vi<->ko accurate mode (YanoljaNEXT-Rosetta-4B-2511)", "models/mt/gguf/rosetta-4b-2511",
          "hf_files", "mradermacher/YanoljaNEXT-Rosetta-4B-2511-GGUF", "101714792b0d6567547f8bf869d21c5aa3800199",
          "Gemma Terms of Use + Gemma Prohibited Use Policy (base google/gemma-3-4b-pt)",
          {"YanoljaNEXT-Rosetta-4B-2511.Q4_K_M.gguf": "f4fea794964ef9127905caf7ec5fda2cffe8c56548bf07fe37478387382a60f7",
           "README.md": None},
          # Gemma Terms s.3.1: redistributions carry the use restrictions and this notice.
          notice=("Gemma is provided under and subject to the Gemma Terms of Use found at "
                  "ai.google.dev/gemma/terms. Use is subject to the Gemma Prohibited Use Policy "
                  "(ai.google.dev/gemma/prohibited_use_policy). Model: YanoljaNEXT-Rosetta-4B-2511 "
                  "by Yanolja NEXT Co., Ltd., fine-tuned from google/gemma-3-4b-pt; GGUF quantisation "
                  "by mradermacher. Modified (quantised) weights.\n")),
    # ---------------- TTS ----------------
    Model("vieneu", "TTS vi (VieNeu-TTS v3 Turbo INT8 + MOSS codec, offline HF cache)", "models/tts/vieneu_hf",
          "vieneu", "pnnbao-ump/VieNeu-TTS-v3-Turbo", "61b85e3d937fbbacb387714180e8182823512523",
          "Apache-2.0 (codec OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX @ ceff0d07, Apache-2.0)",
          {"hub/models--pnnbao-ump--VieNeu-TTS-v3-Turbo/refs/main": None,
           "hub/models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX/refs/main": None}),
    Model("piper-vi", "TTS vi fallback (Piper vais1000)", "models/tts", "piper",
          "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium", PIPER_REVISION, "CC-BY-4.0 (VAIS-1000 dataset)",
          {"vi_VN-vais1000-medium.onnx": "ec7c89e2c85f4d1edc24b6120c18aaf1bda614f06b511567eb9c7c0de15e2dab",
           "vi_VN-vais1000-medium.onnx.json": None}),
    Model("piper-cori", "TTS en female (Piper cori-high)", "models/tts", "piper",
          "en/en_GB/cori/high/en_GB-cori-high", PIPER_REVISION, "Public domain (LibriVox recordings)",
          {"en_GB-cori-high.onnx": "470b4dd634c98f8a4850d7626ffc3dfc90774628eeef6605a6dd8f88f30a5903",
           "en_GB-cori-high.onnx.json": None}),
    Model("piper-john", "TTS en male (Piper john-medium)", "models/tts", "piper",
          "en/en_US/john/medium/en_US-john-medium", PIPER_REVISION,
          "Public domain (LibriVox recordings); replaces ryan-high (CC BY-NC-SA, non-commercial) on 13/11/2026",
          {"en_US-john-medium.onnx": "789c6c875726e627ddee93d51d8727859abe9c091c3d141591f4b83c2072e988",
           "en_US-john-medium.onnx.json": None}),
    Model("melo-zh", "TTS zh (MeloTTS zh_en VITS)", "models/tts/sherpa/vits-melo-tts-zh_en", "hf_files",
          "csukuangfj/vits-melo-tts-zh_en", "a0d5c6a264c0ef92d70d8661d8cc502d79627cd6", "MIT (MyShell.ai)",
          {"model.onnx": "bf30582eb1b012250a35b1a4a80e7dfbcf8485e7bb9de0d95efbbeef0e4ad86d",
           "lexicon.txt": None, "tokens.txt": None, "date.fst": None, "number.fst": None, "phone.fst": None,
           "new_heteronym.fst": None, "LICENSE": None, "README.md": None,
           "dict/README.md": None, "dict/hmm_model.utf8": None, "dict/idf.utf8": None, "dict/jieba.dict.utf8": None,
           "dict/pos_dict/char_state_tab.utf8": None, "dict/pos_dict/prob_emit.utf8": None,
           "dict/pos_dict/prob_start.utf8": None, "dict/pos_dict/prob_trans.utf8": None,
           "dict/stop_words.utf8": None, "dict/user.dict.utf8": None},
          exclude=("model.int8.onnx",)),   # not loaded (src/pipeline/pairs/tts.py uses model.onnx)
    Model("supertonic3", "TTS ko (+ vi fallback of the pairs stack)",
          "models/tts/sherpa/sherpa-onnx-supertonic-3-tts-int8-2026-05-11", "github_tarball",
          "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
          "sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2", "tts-models release, 2026-05-11",
          "OpenRAIL-M (weights, Supertone/supertonic-3) + MIT (code)",
          {"duration_predictor.int8.onnx": "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
           "text_encoder.int8.onnx": "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
           "vector_estimator.int8.onnx": "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd",
           "vocoder.int8.onnx": "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152",
           "tts.json": "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09",
           "unicode_indexer.bin": "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30",
           "voice.bin": "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8",
           "LICENSE": None, "README.md": None},
          # the tarball's LICENSE is the MIT code licence; the weights are OpenRAIL-M
          license_files={"LICENSE_OpenRAIL-M_weights.txt": "https://huggingface.co/Supertone/supertonic-3/resolve/"
                         "3cadd1ee6394adea1bd021217a0e650ede09a323/LICENSE"}),
]

VIENEU_CODEC = ("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX", "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae",
                ["codec_browser_onnx_meta.json", "moss_audio_tokenizer_*"])
VIENEU_PATTERNS = ["config.json", "denoiser.onnx", "onnx_int8/*"]


# ---------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def file_path(m: Model, name: str) -> Path:
    return REPO / m.dest if m.kind == "url" else REPO / m.dest / name


def package_paths(m: Model) -> list[str]:
    """Relative paths build_offline_package.ps1 copies for this model."""
    if m.kind in ("piper", "url"):
        return [m.dest] if m.kind == "url" else [f"{m.dest}/{n}" for n in m.files]
    return [m.dest]


def disk_bytes(m: Model) -> int:
    total = 0
    for rel in package_paths(m):
        p = REPO / rel
        if p.is_file():
            total += p.stat().st_size
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and ".cache" not in f.parts and not any(x in f.parts or f.name == x for x in m.exclude):
                    total += f.stat().st_size
    return total


def present(m: Model) -> bool:
    return all(file_path(m, n).is_file() for n in m.files) and all(
        (REPO / m.dest / n).is_file() for n in m.license_files) and (
        not m.notice or (REPO / m.dest / "NOTICE.txt").is_file())


def fetch_license_files(m: Model) -> None:
    for name, url in m.license_files.items():
        target = REPO / m.dest / name
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            print("download", url, flush=True)
            urllib.request.urlretrieve(url, target)
    if m.notice and not (REPO / m.dest / "NOTICE.txt").is_file():
        (REPO / m.dest / "NOTICE.txt").write_text(m.notice, encoding="utf-8")


def run(cmd: list[str], env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO, env=env)


def check_digests(m: Model, strict: bool = True) -> list[str]:
    bad = []
    for name, digest in m.files.items():
        p = file_path(m, name)
        if digest is None or not p.is_file():
            continue
        got = sha256(p)
        if got != digest:
            bad.append(f"{p.relative_to(REPO)}: sha256 {got[:16]}... expected {digest[:16]}...")
    if bad and strict:
        raise SystemExit("Checksum mismatch:\n  " + "\n  ".join(bad))
    return bad


# ---------------------------------------------------------------- fetchers
def fetch_hf_files(m: Model) -> None:
    from huggingface_hub import hf_hub_download

    out = REPO / m.dest
    for name in m.files:
        if not (out / name).is_file():
            hf_hub_download(m.source, name, revision=m.revision, local_dir=str(out))


def fetch_ct2(m: Model) -> None:
    from huggingface_hub import snapshot_download

    out = REPO / m.dest
    if not (out / "model.bin").is_file():
        local = snapshot_download(m.source, revision=m.revision)
        run([PY, "scripts/convert_ct2_models.py", "--model", local, "--out", m.dest])
    if "vinai-translate" in m.source and not (out / "tokenizer" / "tokenizer_config.json").is_file():
        local = snapshot_download(m.source, revision=m.revision)
        # mBART tokenizer next to the INT8 weights; the app loads it from there.
        run([PY, "-c",
             "import sys; from transformers import AutoTokenizer; "
             "AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])",
             local, f"{m.dest}/tokenizer"])


def fetch_url(m: Model) -> None:
    target = REPO / m.dest
    target.parent.mkdir(parents=True, exist_ok=True)
    print("download", m.source, flush=True)
    urllib.request.urlretrieve(m.source, target)


def fetch_piper(m: Model) -> None:
    out = REPO / m.dest
    out.mkdir(parents=True, exist_ok=True)
    for suffix in (".onnx", ".onnx.json"):
        target = out / (Path(m.source).name + suffix)
        if not target.is_file():
            url = f"https://huggingface.co/rhasspy/piper-voices/resolve/{m.revision}/{m.source}{suffix}"
            print("download", url, flush=True)
            urllib.request.urlretrieve(url, target)


def fetch_tarball(m: Model) -> None:
    out = REPO / m.dest
    with tempfile.TemporaryDirectory(dir=REPO / "models") as tmp:
        archive = Path(tmp) / "model.tar.bz2"
        print("download", m.source, flush=True)
        urllib.request.urlretrieve(m.source, archive)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(tmp, filter="data")
        extracted = Path(tmp) / out.name
        if not extracted.is_dir():
            raise SystemExit(f"{m.source}: expected folder {out.name} inside the archive")
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            shutil.rmtree(out)
        shutil.move(str(extracted), out)


def fetch_vieneu(m: Model) -> None:
    """Pinned VieNeu + codec snapshots into the HF cache layout the vieneu SDK reads offline."""
    from huggingface_hub import snapshot_download

    cache = REPO / m.dest / "hub"
    for repo_id, revision, patterns in ((m.source, m.revision, VIENEU_PATTERNS), VIENEU_CODEC):
        snapshot_download(repo_id, revision=revision, cache_dir=str(cache), allow_patterns=patterns)
        ref = cache / f"models--{repo_id.replace('/', '--')}" / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(revision, encoding="utf-8")   # the SDK asks for "main"; pin it to the tested commit
    if not TTS_PY.is_file():
        print("warn: .venv-tts missing; VieNeu smoke test skipped (run setup_windows.ps1 first)")
        return
    env = dict(os.environ, HF_HOME=str(REPO / m.dest), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    smoke = [str(TTS_PY), "-c", "from vieneu import Vieneu; Vieneu(precision='int8').infer('Xin chào.')"]
    try:
        run(smoke, env=env)
    except subprocess.CalledProcessError:
        # The SDK needed a file outside the pinned patterns: let it fetch online once.
        print("warn: offline VieNeu smoke test failed; retrying online (revision may drift)")
        env.pop("HF_HUB_OFFLINE")
        run(smoke, env=env)


FETCHERS = {"hf_files": fetch_hf_files, "ct2_convert": fetch_ct2, "url": fetch_url, "piper": fetch_piper,
            "github_tarball": fetch_tarball, "vieneu": fetch_vieneu}


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the manifest (no network)")
    ap.add_argument("--verify", action="store_true", help="check SHA-256 of pinned files (no network)")
    ap.add_argument("--package-paths", action="store_true", help="print paths to package, one per line")
    ap.add_argument("--excludes", action="store_true", help="print packaged-path excludes, one per line")
    ap.add_argument("--only", nargs="*", default=None, help="model keys to fetch")
    ap.add_argument("--no-fallback", action="store_true", help="skip fallback-only models")
    args = ap.parse_args()

    models = [m for m in MODELS if (args.only is None or m.key in args.only) and not (args.no_fallback and m.fallback)]
    if args.package_paths:
        seen = set()
        for m in models:
            for p in package_paths(m):
                if p not in seen:
                    seen.add(p)
                    print(p)
        return 0
    if args.excludes:
        for m in models:
            for x in m.exclude:
                print(f"{m.dest}/{x}")
        return 0
    if args.list or args.verify:
        total = 0
        bad_all: list[str] = []
        for m in models:
            size = disk_bytes(m)
            total += size
            state = "ok" if present(m) else "MISSING"
            if args.verify and state == "ok":
                bad = check_digests(m, strict=False)
                bad_all += bad
                state = "sha256-ok" if not bad else "SHA256-MISMATCH"
            tag = " (fallback)" if m.fallback else ""
            print(f"{m.key:18s} {state:15s} {size / 1e6:9.1f} MB  {m.dest}{tag}")
            print(f"{'':18s} {m.source} @ {m.revision[:12] or '-'}  [{m.license}]")
        print(f"{'TOTAL':18s} {'':15s} {total / 1e6:9.1f} MB")
        if bad_all:
            print("\n".join(bad_all))
            return 1
        return 0 if all(present(m) for m in models) else 2

    for m in models:
        if present(m):
            print("ok", m.dest)
            continue
        if not all(file_path(m, n).is_file() for n in m.files):
            FETCHERS[m.kind](m)
        fetch_license_files(m)
        check_digests(m)
        print("fetched", m.dest)
    print("All models ready under", REPO / "models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
