"""OneVoice AI Challenge, Phase 3 eval mode (CLI package for Windows).

    python -m src.eval.ovac_eval <input_dir> <output_dir>
    python -m src.eval.ovac_eval --mic <session_parent> [direction]

Reads ``<input>/manifest.csv`` (id,audio,direction), translates every WAV with the same
offline pipeline the app uses (the model worker of ``src/desktop/pipeline_client.py``:
ASR -> drug-name correction -> MT -> clinical safety gate; then the app's TTS voices) and
writes the spoken translation to ``<output>/audio/<id>.wav`` instead of the speaker.

Output contract (OVAC Phase 3 eval-mode guide):
  output/STARTED      created at the start of a new run (its presence means "resume")
  output/result.csv   id,status,output_text,message,duration_ms - one line per manifest row,
                      flushed + fsynced after every sentence
  output/log.txt      timestamped log, appended on a resumed run
  output/audio/*.wav  PCM 16-bit mono, native voice rate (>= 16 kHz), loudness-normalised
  output/input_audio/*.wav  original manifest WAV bytes used for the evaluation
  output/DONE         team=<team> total=<n> ok=<n> elapsed_s=<s>

Live mode opens the device microphone for each requested turn and exports its input and
spoken translation separately in a new session directory. Each sentence is independent.
"""

from __future__ import annotations

import csv
import io
import math
import os
import re
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Callable

if __name__ == "__main__" and sys.argv[1:2] == ["--export"]:
    from .export_audio import main as export_audio_logs

    raise SystemExit(export_audio_logs(sys.argv[2:]))

import numpy as np

from . import field_audio

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

TEAM = "MediVoiceEdge"
APP_VERSION = "2.0.0"
SAMPLE_RATE = 16000
SENTENCE_TIMEOUT_S = 60.0
# The app's recorder refuses one utterance longer than this (src/desktop/audio_capture.py);
# a longer file is cut at pauses into pieces of at most this length, like Hội thoại mode.
MAX_PIECE_S = 14.5
HEADER = ["id", "status", "output_text", "message", "duration_ms"]
DIRECTIONS = {
    "vi2en": ("vi", "en"), "en2vi": ("en", "vi"),
    "vi2zh": ("vi", "zh"), "zh2vi": ("zh", "vi"),
    "vi2ko": ("vi", "ko"), "ko2vi": ("ko", "vi"),
}
STATUSES = ("ok", "empty", "error", "timeout", "unsupported")
ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
# Translation mode per zh/ko pair. Eval uses the most accurate installed mode
# (VI-KO "accurate" = YanoljaNEXT-Rosetta-4B; VI-ZH has one mode, HY-MT1.5-1.8B).
EVAL_MODES = {"ko": os.environ.get("MEDIVOICE_EVAL_KO_MODE", "accurate"),
              "zh": os.environ.get("MEDIVOICE_EVAL_ZH_MODE", "accurate")}
TARGET_LUFS = -23.0
PEAK_LIMIT_DBFS = -1.0
MODEL_LOAD_TIMEOUT_S = 900.0


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def one_line(text: Any, limit: int | None = None) -> str:
    s = re.sub(r"[\r\n\t\x0b\x0c\x85  ]+", " ", str(text or ""))
    s = re.sub(r" {2,}", " ", s).strip()
    if limit is not None and len(s) > limit:
        s = s[: limit - 1].rstrip() + "…"
    return s


class Log:
    def __init__(self, path: Path) -> None:
        self._f = open(path, "a", encoding="utf-8", newline="\n")
        self._lock = threading.Lock()

    def __call__(self, rid: str, msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S") + f".{int((time.time() % 1) * 1000):03d}"
        line = f"{stamp} [{rid or '-'}] {one_line(msg)}\n"
        with self._lock:
            self._f.write(line)
            self._f.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def fsync_file(f: Any) -> None:
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError:
        pass


def progress(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def read_manifest(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    rows: list[dict[str, str]] = []
    reader = csv.DictReader(io.StringIO(text))
    cols = [c.strip().lower() for c in (reader.fieldnames or [])]
    reader.fieldnames = cols
    for k in ("id", "audio", "direction"):
        if k not in cols:
            raise ValueError(f"manifest.csv thiếu cột {k!r} (có: {cols})")
    seen: set[str] = set()
    for r in reader:
        rid = (r.get("id") or "").strip()
        if not rid:
            continue
        if (re.search(r'[<>:"/\\|?*\x00-\x1f]', rid) or PureWindowsPath(f"{rid}.wav").is_reserved()
                or rid.casefold() in seen):
            raise ValueError(f"id không hợp lệ hoặc trùng tên file: {rid!r}")
        seen.add(rid.casefold())
        audio_name = PureWindowsPath((r.get("audio") or "").strip())
        audio_path = Path(*audio_name.parts)
        if (audio_name.anchor or ".." in audio_name.parts
                or not (path.parent / audio_path).resolve().is_relative_to(path.parent.resolve())):
            raise ValueError(f"đường dẫn âm thanh phải nằm trong thư mục input: {rid}")
        rows.append({
            "id": rid,
            "audio": str(audio_path),
            "direction": (r.get("direction") or "").strip().lower(),
        })
    return rows


def read_done_ids(path: Path) -> list[str]:
    """Ids already written to result.csv (complete lines only)."""
    if not path.is_file():
        return []
    data = path.read_bytes().decode("utf-8", errors="replace")
    if data and not data.endswith("\n"):
        data = data[: data.rfind("\n") + 1]  # drop a half-written last line
    out = []
    for i, row in enumerate(csv.reader(io.StringIO(data))):
        if i == 0 or not row:
            continue
        if len(row) >= 2 and row[1] in STATUSES:
            out.append(row[0])
    return out


def repair_result_file(path: Path) -> None:
    """Keep only complete lines (a crash can leave a half-written last line)."""
    if not path.is_file():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        with open(path, "r+b") as f:
            f.truncate(cut)
            fsync_file(f)


# ----------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------
def read_wav(path: Path) -> tuple[np.ndarray, float]:
    import soundfile as sf  # noqa: PLC0415

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly  # noqa: PLC0415

        g = math.gcd(int(sr), SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    if mono.size == 0 or not np.all(np.isfinite(mono)):
        raise ValueError("file audio rỗng hoặc hỏng")
    return mono.astype(np.float32), mono.size / SAMPLE_RATE


def split_long(audio: np.ndarray, max_s: float = MAX_PIECE_S) -> list[np.ndarray]:
    """Cut audio longer than max_s at the quietest 20 ms frames (pauses), never inside a
    louder stretch when a pause exists; pieces are at most max_s long."""
    n_max = int(max_s * SAMPLE_RATE)
    if audio.size <= n_max:
        return [audio]
    frame = int(0.02 * SAMPLE_RATE)
    pieces: list[np.ndarray] = []
    start = 0
    while audio.size - start > n_max:
        seg = audio[start : start + n_max]
        nf = seg.size // frame
        rms = np.sqrt(np.mean(seg[: nf * frame].reshape(nf, frame) ** 2, axis=1) + 1e-12)
        lo = int(nf * 0.4)  # do not cut in the first 40 % of a piece
        # smooth over 200 ms so a cut lands in a real pause, not one quiet frame
        k = 10
        sm = np.convolve(rms, np.ones(k) / k, mode="same")
        cut_f = lo + int(np.argmin(sm[lo:]))
        cut = start + cut_f * frame + frame // 2
        pieces.append(audio[start:cut])
        start = cut
    pieces.append(audio[start:])
    return [p for p in pieces if p.size >= int(0.25 * SAMPLE_RATE)] or [audio[:n_max]]


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting (pre-filter + RLB high-pass), any sample rate."""
    from scipy.signal import lfilter  # noqa: PLC0415

    # Stage 1: high-shelf
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b = [(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]
    a = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0]
    y = lfilter(b, a, x)
    # Stage 2: high-pass
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + K / Q + K * K
    b = [1.0, -2.0, 1.0]
    a = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0]
    return lfilter(b, a, y)


def integrated_lufs(x: np.ndarray, sr: int) -> float | None:
    """BS.1770 integrated loudness of a mono signal (400 ms blocks, 75 % overlap, gated)."""
    y = _k_weight(x.astype(np.float64), sr)
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if y.size < block:
        ms = float(np.mean(y**2))
        return None if ms <= 0 else -0.691 + 10 * math.log10(ms)
    idx = np.arange(0, y.size - block + 1, hop)
    ms = np.array([np.mean(y[i : i + block] ** 2) for i in idx])
    loud = -0.691 + 10 * np.log10(ms + 1e-20)
    g = ms[loud > -70.0]
    if g.size == 0:
        return None
    rel = -0.691 + 10 * math.log10(float(np.mean(g))) - 10.0
    g2 = ms[(loud > -70.0) & (loud > rel)]
    if g2.size == 0:
        return None
    return -0.691 + 10 * math.log10(float(np.mean(g2)))


def normalise(audio: np.ndarray, sr: int) -> tuple[np.ndarray, float | None, float]:
    """Gain to -23 LUFS, then lower it if needed so the peak stays <= -1 dBFS (no clipping)."""
    x = np.asarray(audio, dtype=np.float64)
    x = x - float(np.mean(x)) if x.size else x
    lufs = integrated_lufs(x, sr)
    gain = 1.0 if lufs is None else 10 ** ((TARGET_LUFS - lufs) / 20.0)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    limit = 10 ** (PEAK_LIMIT_DBFS / 20.0)
    if peak > 0 and peak * gain > limit:
        gain = limit / peak
    y = np.clip(x * gain, -limit, limit)
    out_lufs = integrated_lufs(y, sr)
    out_peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y.astype(np.float32), out_lufs, (20 * math.log10(out_peak) if out_peak > 0 else -120.0)


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    import soundfile as sf  # noqa: PLC0415

    if sr < SAMPLE_RATE:
        from scipy.signal import resample_poly  # noqa: PLC0415

        g = math.gcd(int(sr), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
        sr = SAMPLE_RATE
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as f:
            tmp = Path(f.name)
            sf.write(f, audio, int(sr), subtype="PCM_16", format="WAV")
            fsync_file(f)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


# ----------------------------------------------------------------------------
# pipeline
# ----------------------------------------------------------------------------
class SentenceError(Exception):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Trace:
    asr_ms: float = 0.0
    mt_ms: float = 0.0
    tts_ms: float = 0.0
    audio_in_s: float = 0.0
    audio_out_s: float = 0.0
    pieces: int = 1
    asr_text: str = ""
    output_text: str = ""
    safety: str = ""
    lufs: float | None = None
    peak_db: float | None = None


class Pipeline:
    """The app's worker client (ASR + MT + safety gate) and its TTS engine."""

    def __init__(self, log: Log, client: Any = None) -> None:
        from src.desktop.pipeline_client import SubprocessPipelineClient  # noqa: PLC0415
        from src.desktop.state import PAIR_MT_TIER  # noqa: PLC0415

        self.log = log
        self.PAIR_MT_TIER = PAIR_MT_TIER
        self.client = client if client is not None else SubprocessPipelineClient(on_message=self._on_message)
        if client is None:
            self.client.set_tts_voice("female")  # the voice of the standalone demo
        self.pair: tuple[str, str] = ("vi", "en")
        self._warmed: set[tuple[str, str]] = set()
        self.tts_lock = threading.Lock()

    def _on_message(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type") or msg.get("event") or ""
        if kind in ("error", "fatal"):
            self.log("", f"worker: {msg}")

    # -- start-up -----------------------------------------------------------
    def start(self) -> None:
        self.client.start()
        for lang, mode in EVAL_MODES.items():
            try:
                if mode in self.client.pair_modes_available(lang):
                    self.client.set_pair_mode(lang, mode)
                    self.log("", f"chế độ dịch {lang}: {mode}")
            except Exception as exc:
                self.log("", f"không đặt được chế độ {lang}={mode}: {exc}")

    def supported(self, pair: tuple[str, str]) -> bool:
        from src.desktop.state import pair_id  # noqa: PLC0415

        return pair_id(pair) in {str(p) for p in self.client.supported_pairs()}

    def _wait_tier(self, tier: str, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st = self.client.model_states.get(tier)
            if st == "READY":
                return True
            if st == "ERROR":
                return False
            time.sleep(0.25)
        return False

    def use_pair(self, pair: tuple[str, str]) -> None:
        """Make ``pair`` active and wait (outside any sentence timing) until its models are
        loaded, then warm every stage once with fixed text so the first row is not a cold start."""
        if pair not in self._warmed:
            self._warmed.clear()  # switching pairs frees the other pair's models
            t0 = time.perf_counter()
            self.client.set_language_pair(pair)
            self.pair = pair
            mt_tier = "vinai_ct2" if pair == ("vi", "en") else self.PAIR_MT_TIER
            if pair == ("vi", "en"):
                self.client.preload_tier("vinai_ct2")
            ok_mt = self._wait_tier(mt_tier, MODEL_LOAD_TIMEOUT_S)
            self.log("", f"nạp cặp {pair[0]}-{pair[1]}: MT {'sẵn sàng' if ok_mt else 'LỖI/hết giờ'}")
            self._warm(pair)
            self._warmed.add(pair)
            self.log("", f"cặp {pair[0]}-{pair[1]} sẵn sàng sau {time.perf_counter() - t0:.1f} s (không tính vào duration_ms)")

    def _warm(self, pair: tuple[str, str]) -> None:
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(SAMPLE_RATE) * 0.003).astype(np.float32)
        warm_text = {"vi": "Xin chào, tôi là bác sĩ.", "en": "Hello, I am the doctor.",
                     "zh": "你好，我是医生。", "ko": "안녕하세요, 저는 의사입니다."}
        for lang in pair:
            try:
                self.client.transcribe_audio(noise, lang=lang, timeout=MODEL_LOAD_TIMEOUT_S, pair=pair)
            except Exception as exc:
                self.log("", f"làm nóng ASR {lang}: {exc}")
        for src, tgt in (pair, pair[::-1]):
            try:
                self.client.translate(warm_text[src], direction=f"{src}_to_{tgt}", tier=self._tier(src, tgt),
                                      wait_for_ready_seconds=MODEL_LOAD_TIMEOUT_S, timeout=MODEL_LOAD_TIMEOUT_S)
            except Exception as exc:
                self.log("", f"làm nóng MT {src}->{tgt}: {exc}")
        eng = self.client._ensure_tts_engine()  # noqa: SLF001
        for lang in pair:
            try:
                if eng is not None:
                    if hasattr(eng, "warm_language"):
                        eng.warm_language(lang)
                    res = eng.synthesize(warm_text[lang], language=lang)
                    normalise(np.asarray(res.audio, dtype=np.float32), int(res.sample_rate))
            except Exception as exc:
                self.log("", f"làm nóng TTS {lang}: {exc}")
        # File I/O helpers (scipy import takes seconds the first time).
        import tempfile  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "w.wav"
            write_wav(p, np.zeros(SAMPLE_RATE // 2, dtype=np.float32), 24000)
            read_wav(p)

    def _tier(self, src: str, tgt: str) -> str:
        return "vinai_ct2" if {src, tgt} == {"vi", "en"} else self.PAIR_MT_TIER

    # -- one sentence ------------------------------------------------------
    def asr(self, audio: np.ndarray, lang: str, deadline: float, tr: Trace) -> str:
        texts: list[str] = []
        pieces = split_long(audio)
        tr.pieces = len(pieces)
        for piece in pieces:
            left = deadline - time.monotonic()
            if left <= 0:
                raise SentenceError("timeout", "Quá 60 giây ở bước nhận dạng giọng nói (ASR)")
            res = self.client.transcribe_audio(piece, lang=lang, timeout=left, pair=self.pair)
            tr.asr_ms += float(res.get("asr_ms") or 0.0)
            if res.get("error_code") == "worker_timeout":
                self.client.cancel_active_request(restart_worker_if_busy=True)
                raise SentenceError("timeout", "Quá 60 giây ở bước nhận dạng giọng nói (ASR)")
            text = str(res.get("text") or "").strip()
            if res.get("ok") and text:
                texts.append(text)
            elif len(pieces) == 1:
                code = res.get("error_code") or "empty_asr_transcript"
                if code in ("empty_asr_transcript",):
                    raise SentenceError("empty", f"ASR không nhận được lời nói ({one_line(res.get('error_message'), 120)})")
                raise SentenceError("error", f"ASR lỗi {code}: {one_line(res.get('error_message'), 120)}")
        if not texts:
            raise SentenceError("empty", "ASR không nhận được lời nói")
        return " ".join(texts)

    def mt(self, text: str, src: str, tgt: str, deadline: float, tr: Trace) -> str:
        left = deadline - time.monotonic()
        if left <= 0:
            raise SentenceError("timeout", "Quá 60 giây trước bước dịch (MT)")
        out = self.client.translate(text, direction=f"{src}_to_{tgt}", tier=self._tier(src, tgt),
                                    wait_for_ready_seconds=left, timeout=left)
        tr.mt_ms = float(out.mt_ms) + float(out.norm_ms)
        tr.safety = " ".join(out.safety_issue_codes)
        if out.origin == "ERROR":
            code = str(out.error_code or "")
            if "timeout" in code:
                self.client.cancel_active_request(restart_worker_if_busy=True)
                raise SentenceError("timeout", "Quá 60 giây ở bước dịch (MT)")
            raise SentenceError("error", f"MT lỗi {code}: {one_line(out.error_message, 120)}")
        if not out.safety_passed or out.origin == "BLOCKED":
            raise SentenceError("empty", f"Cổng an toàn lâm sàng chặn bản dịch ({tr.safety})")
        result = (out.translated_text or "").strip()
        if not result:
            raise SentenceError("empty", "MT không sinh ra bản dịch")
        return result

    def tts(self, text: str, lang: str, deadline: float, tr: Trace) -> tuple[np.ndarray, int]:
        box: dict[str, Any] = {}

        def _run() -> None:
            try:
                with self.tts_lock:
                    eng = self.client._ensure_tts_engine()  # noqa: SLF001
                    if eng is None or getattr(eng, "is_ready", False) is not True:
                        raise RuntimeError("giọng đọc chưa nạp được")
                    t0 = time.perf_counter()
                    res = eng.synthesize(text, language=lang)
                    box["ms"] = (time.perf_counter() - t0) * 1000.0
                    box["res"] = res
            except BaseException as exc:  # noqa: BLE001
                box["exc"] = exc

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        th.join(max(0.0, deadline - time.monotonic()))
        if th.is_alive():
            # Give the voice a little longer to finish so the next sentence can use it,
            # then rebuild the engine if it is really stuck.
            th.join(30.0)
            if th.is_alive():
                self.log("", "TTS treo, nạp lại giọng đọc")
                self.client._tts_engine = None  # noqa: SLF001
                self.client._tts_checked = False  # noqa: SLF001
                self.tts_lock = threading.Lock()
            raise SentenceError("timeout", "Quá 60 giây ở bước tổng hợp giọng (TTS)")
        if "exc" in box:
            exc = box["exc"]
            raise SentenceError("error", f"TTS lỗi {type(exc).__name__}: {one_line(exc, 120)}")
        res = box["res"]
        tr.tts_ms = float(box["ms"])
        audio = np.asarray(res.audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise SentenceError("empty", "TTS không sinh ra âm thanh")
        return audio, int(res.sample_rate)

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------
class ResultWriter:
    def __init__(self, path: Path) -> None:
        self._f = open(path, "a", encoding="utf-8", newline="")
        self._w = csv.writer(self._f, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)

    def header(self) -> None:
        self._w.writerow(HEADER)
        fsync_file(self._f)

    def row(self, rid: str, status: str, text: str, message: str, duration_ms: int) -> None:
        self._w.writerow([rid, status, one_line(text), one_line(message, 200), int(duration_ms)])
        fsync_file(self._f)

    def close(self) -> None:
        self._f.close()


def clear_output(out: Path) -> None:
    """Delete everything INSIDE output (never output itself: it can be a mount point)."""
    import shutil  # noqa: PLC0415

    for child in out.iterdir():
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        except OSError:
            pass


def translate_to_wav(pipe: Pipeline, audio: np.ndarray, src: str, tgt: str, deadline: float,
                     tr: Trace, output: Path, rid: str, log: Log) -> None:
    tr.asr_text = pipe.asr(audio, src, deadline, tr)
    log(rid, f"ASR {src} {tr.asr_ms:.0f} ms ({tr.pieces} đoạn): {tr.asr_text}")
    text = pipe.mt(tr.asr_text, src, tgt, deadline, tr)
    tr.output_text = text
    log(rid, f"MT {src}->{tgt} {tr.mt_ms:.0f} ms{(' cảnh báo ' + tr.safety) if tr.safety else ''}: {text}")
    wav, sr = pipe.tts(text, tgt, deadline, tr)
    if sr <= 0 or not np.all(np.isfinite(wav)) or not np.any(wav):
        raise SentenceError("empty", "TTS không trả về âm thanh hợp lệ.")
    wav, tr.lufs, tr.peak_db = normalise(wav, sr)
    if time.monotonic() > deadline:
        raise SentenceError("timeout", "Quá 60 giây trước khi ghi file.")
    write_wav(output, wav, sr)
    tr.audio_out_s = wav.size / sr
    log(rid, f"TTS {tgt} {tr.tts_ms:.0f} ms, {tr.audio_out_s:.2f} s, {sr} Hz, "
             f"{(tr.lufs if tr.lufs is not None else float('nan')):.1f} LUFS, đỉnh {tr.peak_db:.1f} dBFS")


def create_microphone_session(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix=time.strftime("session_%Y%m%d_%H%M%S_"), dir=parent))
    (session / "input_audio").mkdir()
    (session / "output_audio").mkdir()
    writer = ResultWriter(session / "result.csv")
    try:
        writer.header()
    finally:
        writer.close()
    log = Log(session / "log.txt")
    try:
        log("", "Input Audio Log = microphone thiết bị; Output Audio Log = giọng dịch tổng hợp.")
    finally:
        log.close()
    return session


def process_microphone_turn(pipe: Pipeline, session: Path, rid: str, direction: str,
                            writer: ResultWriter, log: Log, *, stop: threading.Event | None = None,
                            phase: Callable[[str], None] = lambda _phase: None,
                            shared_client: bool = False) -> None:
    source = session / "input_audio" / f"{rid}.wav"
    target = session / "output_audio" / f"{rid}.wav"
    src, tgt = DIRECTIONS[direction]
    pair = ("vi", tgt if src == "vi" else src)
    tr = Trace()
    message, status = "", "error"
    t0 = time.monotonic()
    try:
        log(rid, f"microphone {direction}")
        phase("recording")
        samples = field_audio.capture_microphone(stop) if stop is not None else field_audio.capture_microphone()
        phase("processing")
        write_wav(source, samples, SAMPLE_RATE)
        log(rid, f"đã ghi input_audio/{source.name}")
        if not pipe.supported(pair):
            raise SentenceError("unsupported", f"Chưa cài cặp {pair[0]}-{pair[1]}")
        progress(f"{rid}: đang xử lý {direction}…")
        if shared_client:
            pipe.pair = pair
        else:
            pipe.use_pair(pair)
        audio, tr.audio_in_s = read_wav(source)
        translate_to_wav(pipe, audio, src, tgt, time.monotonic() + SENTENCE_TIMEOUT_S,
                         tr, target, rid, log)
        status = "ok"
    except KeyboardInterrupt:
        message = "Đã ngắt lượt bằng Ctrl+C."
        writer.row(rid, "error", tr.output_text, message, round((time.monotonic() - t0) * 1000))
        log(rid, message)
        raise
    except SentenceError as exc:
        status, message = exc.status, exc.message
    except Exception as exc:
        message = f"{type(exc).__name__}: {one_line(exc, 150)}"
        log(rid, one_line(traceback.format_exc(), 2000))
    writer.row(rid, status, tr.output_text, message, round((time.monotonic() - t0) * 1000))
    log(rid, f"{status}: {message or 'output_audio/' + target.name}")
    progress(f"{rid} {status} | {message or tr.output_text}")
    if status == "ok" and os.environ.get("MEDIVOICE_MUTE_AUDIO") != "1":
        try:
            phase("playing")
            field_audio.play_saved_output(target)
        except Exception as exc:
            message = f"Không phát được loa; đã lưu {target.name}: {one_line(exc, 150)}"
            log(rid, message)
            progress(message)


def run_microphone(parent: Path, direction: str) -> int:
    if direction not in DIRECTIONS:
        progress(f"Chiều dịch không hỗ trợ: {direction}. Các chiều: {', '.join(DIRECTIONS)}")
        return 2
    session = create_microphone_session(parent)
    progress(f"Thư mục log âm thanh: {session}")
    writer = ResultWriter(session / "result.csv")
    log = Log(session / "log.txt")
    pipe: Pipeline | None = None
    turn = 0
    try:
        pipe = Pipeline(log)
        pipe.start()
        while True:
            try:
                command = input(f"[{direction}] Enter để thu, nhập chiều khác để đổi, q để kết thúc: ").strip().lower()
            except EOFError:
                break
            if command in {"q", "quit"}:
                break
            if command:
                if command not in DIRECTIONS:
                    progress(f"Các chiều dịch: {', '.join(DIRECTIONS)}")
                else:
                    direction = command
                continue
            turn += 1
            rid = f"MIC_{turn:04d}"
            process_microphone_turn(pipe, session, rid, direction, writer, log)
        log("", f"Kết thúc {turn} lượt.")
        return 0
    except KeyboardInterrupt:
        log("", "Đã ngắt phiên bằng Ctrl+C.")
        return 130
    except Exception as exc:
        log("", one_line(traceback.format_exc(), 2000))
        progress(f"[LỖI] {exc}")
        return 1
    finally:
        if pipe is not None:
            pipe.close()
        writer.close()
        log.close()


def run(input_dir: Path, output_dir: Path, trace_path: Path | None = None) -> int:
    t_start = time.monotonic()
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    manifest_path = input_dir / "manifest.csv"
    if not manifest_path.is_file():
        progress(f"[LOI] Khong thay {manifest_path}")
        return 2
    if input_dir.is_relative_to(output_dir) or REPO.is_relative_to(output_dir) or output_dir == output_dir.parent:
        progress("[LOI] Thu muc output khong duoc chua input hoac trung voi input.")
        return 2
    try:
        rows = read_manifest(manifest_path)
    except Exception as exc:
        progress(f"[LOI] manifest.csv: {exc}")
        return 3
    if any((input_dir / row["audio"]).resolve().is_relative_to(output_dir) for row in rows):
        progress("[LOI] Thu muc output dang chua file am thanh nguon.")
        return 2
    for name in ("audio", "input_audio", "STARTED", "DONE", "result.csv", "log.txt"):
        path = output_dir / name
        if path.is_symlink() or path.resolve().parent != output_dir:
            progress(f"[LOI] Duong dan log khong an toan: {path}")
            return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    started = output_dir / "STARTED"
    result_path = output_dir / "result.csv"
    resume = started.is_file()
    if not resume:
        clear_output(output_dir)
    (output_dir / "audio").mkdir(exist_ok=True)
    (output_dir / "input_audio").mkdir(exist_ok=True)
    log = Log(output_dir / "log.txt")
    if not resume:
        w = ResultWriter(result_path)
        w.header()
        w.close()
        with open(started, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"team={TEAM} version={APP_VERSION} started={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
            fsync_file(f)
        log("", f"lượt chạy mới, MediVoice Edge v{APP_VERSION} eval mode, input={input_dir}")
    else:
        repair_result_file(result_path)
        if not result_path.is_file():
            w = ResultWriter(result_path)
            w.header()
            w.close()
        log("", "có STARTED: chạy tiếp lượt trước, giữ kết quả cũ")

    done_ids = set(read_done_ids(result_path))
    total = len(rows)
    todo = [r for r in rows if r["id"] not in done_ids]
    log("", f"manifest {total} dòng, đã xong {total - len(todo)}, còn {len(todo)}")
    progress(f"MediVoice Edge eval mode: {total} cau, con {len(todo)}")

    trace_f = open(trace_path, "a", encoding="utf-8", newline="\n") if trace_path else None
    writer = ResultWriter(result_path)
    pipe: Pipeline | None = None
    try:
        pipe = Pipeline(log)
        pipe.start()
        log("", "đã khởi động worker mô hình (ASR/MT) và giọng đọc")
        n_done = total - len(todo)
        for row in todo:
            rid, direction = row["id"], row["direction"]
            n_done += 1
            status, message = "error", ""
            tr = Trace()
            dur_ms = 0
            pair_dir = DIRECTIONS.get(direction)
            if not ID_RE.match(rid):
                log(rid, "id có ký tự ngoài chữ/số/_ (vẫn xử lý)")
            unsupported = ""
            if pair_dir:
                src, tgt = pair_dir
                pair = ("vi", src if src != "vi" else tgt)
                if not pipe.supported(pair):
                    unsupported = f"Chưa cài cặp {pair[0]}-{pair[1]}"
                else:
                    try:
                        pipe.use_pair(pair)  # model load/warm-up: outside duration_ms
                    except Exception as exc:
                        log(rid, f"nạp cặp lỗi: {exc}")
            else:
                unsupported = f"Chiều dịch không hỗ trợ: {direction}"
            input_wav = output_dir / "input_audio" / f"{rid}.wav"
            out_wav = output_dir / "audio" / f"{rid}.wav"
            t0 = time.monotonic()
            try:
                if input_wav.is_symlink() or input_wav.resolve().parent != input_wav.parent:
                    raise ValueError("Đường dẫn Input Audio Log không hợp lệ.")
                if resume and input_wav.is_file():
                    log(rid, f"chạy tiếp từ log đầu vào đã lưu ({direction})")
                    audio, tr.audio_in_s = read_wav(input_wav)
                else:
                    log(rid, f"file nguồn {row['audio']} ({direction})")
                    audio, tr.audio_in_s = field_audio.archive_manifest_wav(
                        input_dir / row["audio"], input_wav, read_wav)
                if unsupported:
                    raise SentenceError("unsupported", unsupported)
                translate_to_wav(pipe, audio, src, tgt, t0 + SENTENCE_TIMEOUT_S, tr, out_wav, rid, log)
                status = "ok"
            except SentenceError as exc:
                status, message = exc.status, exc.message
            except Exception as exc:
                status = "unsupported" if unsupported else "error"
                message = unsupported or f"{type(exc).__name__}: {one_line(exc, 150)}"
                log(rid, "chi tiết: " + one_line(traceback.format_exc(), 2000))
            dur_ms = int(round((time.monotonic() - t0) * 1000))
            text = tr.output_text
            if status != "ok":
                out_wav.unlink(missing_ok=True)
                log(rid, f"{status}: {message}")
            writer.row(rid, status, text, message if status != "ok" else "", dur_ms)
            if trace_f is not None:
                import json  # noqa: PLC0415

                trace_f.write(json.dumps({"id": rid, "direction": direction, "status": status, "output_text": text,
                                          "asr_text": tr.asr_text, "asr_ms": round(tr.asr_ms, 1), "mt_ms": round(tr.mt_ms, 1),
                                          "tts_ms": round(tr.tts_ms, 1), "duration_ms": dur_ms, "audio_in_s": round(tr.audio_in_s, 3),
                                          "audio_out_s": round(tr.audio_out_s, 3), "pieces": tr.pieces, "safety": tr.safety,
                                          "lufs": None if tr.lufs is None else round(tr.lufs, 2),
                                          "peak_db": None if tr.peak_db is None else round(tr.peak_db, 2),
                                          "message": message}, ensure_ascii=False) + "\n")
                trace_f.flush()
            progress(f"{n_done}/{total} {rid} {status} {dur_ms} ms")
    except KeyboardInterrupt:
        log("", "bị dừng bằng Ctrl+C")
        writer.close()
        if pipe is not None:
            pipe.close()
        log.close()
        return 130
    except Exception as exc:
        log("", "lỗi nặng: " + one_line(traceback.format_exc(), 3000))
        progress(f"[LOI] {type(exc).__name__}: {exc}")
        writer.close()
        if pipe is not None:
            pipe.close()
        log.close()
        return 1
    writer.close()
    if trace_f is not None:
        trace_f.close()

    # DONE
    statuses: dict[str, str] = {}
    data = result_path.read_text(encoding="utf-8")
    for i, r in enumerate(csv.reader(io.StringIO(data))):
        if i and len(r) >= 2:
            statuses[r[0]] = r[1]
    ok = sum(1 for r in rows if statuses.get(r["id"]) == "ok")
    elapsed = time.monotonic() - t_start
    with open(output_dir / "DONE", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"team={TEAM} total={total} ok={ok} elapsed_s={elapsed:.1f}\n")
        fsync_file(f)
    log("", f"xong: total={total} ok={ok} elapsed_s={elapsed:.1f}")
    progress(f"XONG: {ok}/{total} ok, {elapsed:.0f} s")
    if pipe is not None:
        pipe.close()
    log.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].lower() == "--export":
        from .export_audio import main as export_audio_logs

        return export_audio_logs(argv[1:])
    if len(argv) < 2:
        progress("Cach dung: run_eval.bat <thu_muc_input> <thu_muc_output>")
        return 2
    live = argv[0].lower() == "--mic"
    if not live:
        os.environ.setdefault("MEDIVOICE_MUTE_AUDIO", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    trace = os.environ.get("MEDIVOICE_EVAL_TRACE") or None
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except Exception:
        pass
    if sys.platform == "win32":  # keep the machine and the display awake during the run
        try:
            import ctypes  # noqa: PLC0415

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
        except Exception:
            pass
    if live:
        return run_microphone(Path(argv[1]).resolve(), (argv[2] if len(argv) > 2 else "").lower() or "vi2en")
    return run(Path(argv[0]).resolve(), Path(argv[1]).resolve(), Path(trace) if trace else None)


if __name__ == "__main__":
    raise SystemExit(main())
