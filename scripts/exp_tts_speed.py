"""TTS speed benchmark for every voice of the app. It never opens the sound card.

Three modes, all on a fixed text set (short / medium / long clinical sentences in the spoken
style the app serves; sources in ``TEXTS`` below):

  engines   each voice on its own: load time, first call after load (cold), then warm time to
            the first chunk, total synthesis time, real-time factor, leading / trailing
            silence of what the voice returns, process RSS.
  app       the app's own ``StreamingVoiceTTS.speak()`` with the output device replaced by a
            simulated one that consumes audio in real time (``SimDevice``): time to the first
            audio written, gaps (underruns) between chunks, time until the device is closed.
            ``--variants`` runs several environment settings back to back in one process,
            e.g. ``legacy=MEDIVOICE_TTS_PREFETCH:0,MEDIVOICE_TTS_CLAUSES:0 new=``.
  threads   Piper English: onnxruntime intra-op thread count.

    .venv\\Scripts\\python.exe scripts\\exp_tts_speed.py engines --voices en-f en-m vi-piper --out out.json
    .venv\\Scripts\\python.exe scripts\\exp_tts_speed.py engines --voices vieneu --out out.json
    .venv\\Scripts\\python.exe scripts\\exp_tts_speed.py app --langs en --variants legacy=MEDIVOICE_TTS_PREFETCH:0 new= --out out.json

Timings on a laptop that is doing other work are noisy: compare variants inside one run and
read the medians as relative numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Spoken-style sentences as the app serves them (numbers already in words for vi / en).
# DV-/DE- = data/challenge/drugs, VE- = data/phase3_sample VI<->EN, VM-/VK- = vi_zh / vi_ko
# organizer samples; "clin" = written for this benchmark with names from the drug lexicon.
TEXTS: dict[str, list[tuple[str, str, str]]] = {
    "en": [
        ("short", "DV-012", "Klamentin can cause mild diarrhea."),
        ("short", "VE-0037", "Could you explain that again more slowly?"),
        ("short", "DV-009", "Are you allergic to amoxicillin or penicillin?"),
        ("short", "VE", "This model is twenty percent off."),
        ("medium", "DV-079", "Take azithromycin once a day for three consecutive days."),
        ("medium", "DV-048", "The doctor switched to esomeprazole forty milligrams once a day."),
        ("medium", "DV-013", "Take metformin five hundred milligrams, twice a day, right after meals."),
        ("medium", "DV-043", "Today's warfarin dose is three milligrams, taken at eight in the evening."),
        ("long", "DV-001", "Take paracetamol five hundred milligrams, three times a day, one tablet each time after meals."),
        ("long", "DV-157", "The baby has a seizure with fever, give paracetamol immediately and take the baby to the hospital."),
        ("long", "DV-127+DV-148", "The baby has a fever of thirty-nine degrees, give Efferalgan one hundred fifty milligrams. "
                                  "Use Panadol for headaches, at most eight tablets a day."),
        ("long", "DV-117+DV-044", "The patient is allergic to aspirin, write it clearly in the medical record. "
                                  "Inject heparin five thousand units under the skin every twelve hours."),
    ],
    "vi": [
        ("short", "DV-135", "Không bẻ đôi viên Nexium."),
        ("short", "DV-027", "Enalapril có thể gây ho khan kéo dài."),
        ("short", "VE", "Dịch vụ giặt nhanh nhận đồ trước tám giờ tối."),
        ("short", "DV-111", "Hôm qua anh có quên liều metformin nào không?"),
        ("medium", "DV-148", "Dùng Panadol khi đau đầu, tối đa tám viên một ngày."),
        ("medium", "DV-044", "Tiêm heparin năm nghìn đơn vị dưới da mỗi mười hai giờ."),
        ("medium", "DV-043", "Liều warfarin hôm nay là ba miligam, uống lúc tám giờ tối."),
        ("medium", "DV-090", "Prednisolon năm miligam, uống bốn viên một lần vào buổi sáng."),
        ("long", "DV-001", "Anh uống paracetamol năm trăm miligam, ngày ba lần, mỗi lần một viên sau ăn."),
        ("long", "DV-127", "Bé sốt ba mươi chín độ, cho uống Efferalgan một trăm năm mươi miligam."),
        ("long", "DV-157+DV-139", "Bé bị co giật khi sốt, cho uống ngay paracetamol và đưa đi viện. "
                                  "Nếu đi ngoài nhiều lần, uống oresol thay nước."),
        ("long", "DV-039+DV-014", "Anh phải ngừng aspirin và clopidogrel năm ngày trước khi mổ. "
                                  "Hôm nay ông nhịn ăn để mổ nên không uống metformin."),
    ],
    "zh": [
        ("short", "VM-3899", "很好吃。"),
        ("short", "VM-5987", "我想买4斤苹果。"),
        ("short", "VM-0925", "昨晚12点我才睡觉。"),
        ("short", "clin", "您对青霉素过敏吗？"),
        ("medium", "VM-1043", "很简单，你坐出租车大概5分钟就到了。"),
        ("medium", "VM-8630", "8年的时间太短了，我想再延长2年。"),
        ("medium", "clin", "这种药每8小时吃2片，饭后服用。"),
        ("medium", "clin", "请每天早上服用阿司匹林100毫克。"),
        ("long", "VM-4870", "明天是星期天，坐车的人肯定很多。我们早点儿走吧，7点半怎么样？"),
        ("long", "VM-9007", "每天下午4点，我常去操场锻炼身体、跑步、打球。6点回宿舍、洗澡、洗衣服。"),
        ("long", "clin", "孩子发烧39度，请马上给他吃对乙酰氨基酚150毫克，然后送他去医院。"),
        ("long", "clin", "病人对阿司匹林过敏，请在病历上写清楚。每12小时皮下注射肝素5000单位。"),
    ],
    "ko": [
        ("short", "VK-9619", "숙박비가 얼마인가요?"),
        ("short", "VK-1348", "15,000원이에요."),
        ("short", "VK-6392", "5번 정류장에서 내리세요."),
        ("short", "clin", "페니실린 알레르기가 있으세요?"),
        ("medium", "VK-6787", "이 약 드셔보세요. 8시간마다 2알씩 드세요."),
        ("medium", "VK-9598", "서울에서 호치민까지 5시간 정도 걸립니다."),
        ("medium", "VK-1115", "심각한 건 아닌 것 같아요. 피로와 스트레스 때문이에요."),
        ("medium", "clin", "매일 아침 아스피린 100밀리그램을 드세요."),
        ("long", "VK-4618", "서류와 팔찌를 가지고 다니실 때는 사람 많은 곳에서 조심하세요."),
        ("long", "VK-9688", "택시로 이 곳에 도착하는 시간이 얼마나 걸렸는지 적어 주세요."),
        ("long", "clin", "아이가 열이 39도예요. 지금 바로 아세트아미노펜 150밀리그램을 먹이고 병원으로 데려가세요."),
        ("long", "clin", "환자는 아스피린 알레르기가 있으니 진료 기록에 분명히 적어 주세요. 12시간마다 헤파린 5000단위를 피하 주사하세요."),
    ],
}
WARM_TEXT = {"en": "Please wait a moment.", "vi": "Xin vui lòng chờ một chút.", "zh": "请稍等一下。", "ko": "잠시만 기다려 주세요."}
VOICES = {  # name -> (language, description)
    "en-f": ("en", "Piper en_GB-cori-high"),
    "en-m": ("en", "Piper en_US-john-medium"),
    "en-f-medium": ("en", "Piper en_GB-cori-medium"),
    "vi-piper": ("vi", "Piper vi_VN-vais1000-medium (fallback)"),
    "vieneu": ("vi", "VieNeu-TTS v3 Turbo (server)"),
    "zh": ("zh", "MeloTTS zh_en"),
    "ko": ("ko", "Supertonic 3 ko"),
    "vi-supertonic": ("vi", "Supertonic 3 vi (pairs fallback)"),
}
SILENCE = 0.01  # |sample| below this (-40 dBFS) counts as silence


def rss_mb(pid: int | None = None) -> float:
    import psutil

    try:
        proc = psutil.Process(pid or os.getpid())
        total = proc.memory_info().rss
    except Exception:
        return 0.0
    if pid:  # a venv's python.exe is a launcher: the real interpreter is its child
        try:
            children = proc.children(recursive=True)
        except Exception:
            children = []
        for child in children:
            try:
                total += child.memory_info().rss
            except Exception:
                pass
    return total / 2**20


def edge_silence_ms(audio: np.ndarray, rate: int) -> tuple[float, float]:
    loud = np.flatnonzero(np.abs(audio) > SILENCE)
    if loud.size == 0:
        return 1000.0 * audio.size / rate, 0.0
    return 1000.0 * loud[0] / rate, 1000.0 * (audio.size - 1 - loud[-1]) / rate


def med(values, digits: int = 0):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), digits) if values else None


def pct(values, q: float, digits: int = 0):
    values = sorted(v for v in values if v is not None)
    return round(values[int(q * (len(values) - 1))], digits) if values else None


# ----------------------------------------------------------------- voices on their own
class _Voice:
    """Uniform ``chunks(text) -> iterator of (rate, float32 array)`` over every backend."""

    def __init__(self, name: str):
        self.name = name
        self.language = VOICES[name][0]
        self.child_pid: int | None = None
        self._close = lambda: None
        t0 = time.perf_counter()
        if name in ("en-f", "en-m", "en-f-medium", "vi-piper"):
            from piper.voice import PiperVoice

            from src.pipeline.tts_engine import piper_load_kwargs

            path = REPO / "models" / "tts" / {
                "en-f": "en_GB-cori-high.onnx", "en-m": "en_US-john-medium.onnx",
                "en-f-medium": "en_GB-cori-medium.onnx", "vi-piper": "vi_VN-vais1000-medium.onnx"}[name]
            voice = PiperVoice.load(path, config_path=Path(f"{path}.json"), **piper_load_kwargs())
            self.piper = voice
            self.chunks = lambda text: ((c.sample_rate, c.audio_float_array) for c in voice.synthesize(text))
        elif name == "vieneu":
            from src.pipeline.vieneu_client import VieNeuClient

            client = VieNeuClient()
            client.start()
            self.child_pid = client.proc.pid
            self._close = client.close
            self.chunks = lambda text: ((client.sample_rate, c) for c in client.stream(text, voice="Ngọc Huyền"))
        else:
            from src.pipeline.pairs import PairEngines

            engines = PairEngines()
            if name == "vi-supertonic":
                engines._vieneu_failed = True  # noqa: SLF001 - the configured fallback voice
            lang = self.language
            engines._tts(lang).load()  # noqa: SLF001
            self.chunks = lambda text: ((rate, chunk) for chunk, rate in engines.synthesize_stream(text, lang))
        self.load_s = time.perf_counter() - t0

    def run(self, text: str) -> dict:
        t0 = time.perf_counter()
        first = None
        parts, rate = [], 22050
        for rate, chunk in self.chunks(text):
            if first is None:
                first = (time.perf_counter() - t0) * 1000
            parts.append(np.asarray(chunk, dtype=np.float32))
        total = (time.perf_counter() - t0) * 1000
        audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        lead, trail = edge_silence_ms(audio, rate)
        first_lead, _ = edge_silence_ms(parts[0], rate) if parts else (0.0, 0.0)
        seconds = audio.size / rate
        return {"first_ms": round(first or 0.0, 1), "total_ms": round(total, 1), "audio_s": round(seconds, 3),
                "rtf": round(total / 1000 / seconds, 3) if seconds else None, "chunks": len(parts),
                "first_chunk_s": round(parts[0].size / rate, 3) if parts else 0.0,
                "lead_silence_ms": round(lead, 1), "trail_silence_ms": round(trail, 1),
                "first_chunk_lead_ms": round(first_lead, 1), "rate": rate,
                "peak": round(float(np.max(np.abs(audio))) if audio.size else 0.0, 3)}

    def close(self) -> None:
        self._close()


def mode_engines(args) -> list[dict]:
    out = []
    for name in args.voices:
        before = rss_mb()
        voice = _Voice(name)
        lang = voice.language
        cold = voice.run(WARM_TEXT[lang])  # first synthesis after load
        row = {"mode": "engines", "voice": name, "what": VOICES[name][1], "language": lang,
               "load_s": round(voice.load_s, 2), "cold_first_ms": cold["first_ms"], "cold_total_ms": cold["total_ms"],
               "runs": []}
        second = voice.run(WARM_TEXT[lang])
        row["warm_same_text_first_ms"] = second["first_ms"]
        for size, ref, text in TEXTS[lang]:
            for rep in range(args.repeat):
                r = voice.run(text)
                r.update(size=size, ref=ref, rep=rep, chars=len(text))
                row["runs"].append(r)
        row["rss_mb"] = round(rss_mb(), 0)
        row["rss_added_mb"] = round(rss_mb() - before, 0)
        if voice.child_pid:
            row["server_rss_mb"] = round(rss_mb(voice.child_pid), 0)
        for size in ("short", "medium", "long", "all"):
            runs = [r for r in row["runs"] if size in ("all", r["size"])]
            row[f"{size}_first_ms_p50"] = med([r["first_ms"] for r in runs])
            row[f"{size}_total_ms_p50"] = med([r["total_ms"] for r in runs])
            row[f"{size}_audio_s_p50"] = med([r["audio_s"] for r in runs], 2)
        runs = row["runs"]
        row["first_ms_p90"] = pct([r["first_ms"] for r in runs], 0.9)
        row["rtf"] = round(sum(r["total_ms"] for r in runs) / 1000 / max(sum(r["audio_s"] for r in runs), 1e-6), 3)
        row["lead_silence_ms_p50"] = med([r["lead_silence_ms"] for r in runs])
        row["trail_silence_ms_p50"] = med([r["trail_silence_ms"] for r in runs])
        row["n"] = len(runs)
        voice.close()
        summary = {k: v for k, v in row.items() if k != "runs"}
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        out.append(row)
    return out


# ----------------------------------------------------------------- the app path, no sound
class SimDevice:
    """Stands in for ``sounddevice``: an output stream that consumes audio in real time.

    ``write`` blocks like PortAudio's blocking write, until all but ``buffer_s`` of the queued
    audio has been played. A write that arrives after the queue ran dry is an underrun: the
    listener heard a gap of that length. ``t_first_sound`` / ``t_last_sound``: when the first and
    the last sample above -46 dBFS are played, so silence a voice puts before and after its
    speech counts as waiting. Nothing reaches a sound card."""

    def __init__(self, buffer_s: float = 0.24, open_s: float = 0.0):
        self.buffer_s = buffer_s
        self.open_s = open_s
        self.streams: list[dict] = []
        self.module = types.SimpleNamespace(OutputStream=self._open, play=self._play, wait=lambda: None,
                                            stop=lambda: None, PortAudioError=RuntimeError)

    def _play(self, audio, rate, **_kw):  # sd.play(): whole utterance at once
        self.streams.append({"t_open": time.perf_counter(), "t_first_write": time.perf_counter(), "writes": 1,
                             "underrun_s": 0.0, "underruns": 0, "audio_s": len(audio) / rate, "t_close": time.perf_counter()})

    def _open(self, samplerate, channels=1, dtype="float32", **_kw):
        dev = self
        log = {"t_open": time.perf_counter(), "t_first_write": None, "writes": 0, "underrun_s": 0.0,
               "underruns": 0, "audio_s": 0.0, "t_close": None, "rate": samplerate,
               "t_first_sound": None, "t_last_sound": None}
        dev.streams.append(log)

        class _Stream:
            play_end: float | None = None

            def start(self):
                if dev.open_s:
                    time.sleep(dev.open_s)

            def write(self, data):
                now = time.perf_counter()
                seconds = len(data) / samplerate
                if self.play_end is None:
                    log["t_first_write"] = now
                    begin = now
                elif now > self.play_end:
                    log["underrun_s"] += now - self.play_end
                    log["underruns"] += 1
                    begin = now
                else:
                    begin = self.play_end
                self.play_end = begin + seconds
                log["writes"] += 1
                log["audio_s"] += seconds
                loud = np.flatnonzero(np.abs(np.asarray(data).reshape(-1)) > 0.005)
                if loud.size:  # when the listener hears the first / last sound of the sentence
                    if log["t_first_sound"] is None:
                        log["t_first_sound"] = begin + loud[0] / samplerate
                    log["t_last_sound"] = begin + (loud[-1] + 1) / samplerate
                wait = self.play_end - dev.buffer_s - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)

            def stop(self):  # drain
                if self.play_end is not None:
                    wait = self.play_end - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)

            def abort(self):
                self.play_end = None

            def close(self):
                log["t_close"] = time.perf_counter()

            active = True

        return _Stream()


def _parse_variants(specs: list[str]) -> list[tuple[str, dict[str, str]]]:
    out = []
    for spec in specs or ["current="]:
        name, _, rest = spec.partition("=")
        env = {}
        for item in filter(None, rest.split(",")):
            key, _, value = item.partition(":")
            env[key] = value
        out.append((name, env))
    return out


def mode_app(args) -> list[dict]:
    os.environ["MEDIVOICE_MUTE_AUDIO"] = "0"  # speak() must take its playback path (into SimDevice)
    # Every variant speaks the same sentences: without this the second one would replay the
    # first one's audio. A variant can turn the cache on again (replay=MEDIVOICE_TTS_CACHE_MB:16).
    os.environ.setdefault("MEDIVOICE_TTS_CACHE_MB", "0")
    dev = SimDevice(buffer_s=args.buffer_s, open_s=args.open_s)
    sys.modules["sounddevice"] = dev.module
    from src.desktop.pipeline_client import _build_desktop_tts_engine, _load_desktop_tts_config

    cfg = _load_desktop_tts_config()
    if args.no_vieneu:
        cfg["vi"] = dict(cfg.get("vi") or {}, engine="piper")
    t0 = time.perf_counter()
    eng = _build_desktop_tts_engine(cfg)
    eng.load()
    load_s = time.perf_counter() - t0
    eng.set_gender(args.gender)
    out = []
    variants = _parse_variants(args.variants)
    try:
        for lang in args.langs:
            if hasattr(eng, "warm_language"):
                eng.warm_language(lang)
            eng.speak(WARM_TEXT[lang], language=lang)
            rows = {name: [] for name, _ in variants}
            for rep in range(args.repeat):
                for size, ref, text in TEXTS[lang]:
                    if args.sizes and size not in args.sizes:
                        continue
                    for name, env in variants:  # back to back on the same sentence
                        saved = {k: os.environ.get(k) for k in env}
                        os.environ.update(env)
                        try:
                            n_before = len(dev.streams)
                            t = time.perf_counter()
                            stats = eng.speak(text, language=lang)
                            wall = (time.perf_counter() - t) * 1000
                        finally:
                            for k, v in saved.items():
                                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                        logs = dev.streams[n_before:]
                        first_write = min((s["t_first_write"] for s in logs if s["t_first_write"]), default=None)
                        rows[name].append({
                            "size": size, "ref": ref, "rep": rep,
                            "first_audio_ms": round(stats.first_audio_ms, 1),
                            "first_write_ms": round((first_write - t) * 1000, 1) if first_write else None,
                            "first_sound_ms": round((min(s["t_first_sound"] for s in logs if s["t_first_sound"]) - t) * 1000, 1)
                            if any(s["t_first_sound"] for s in logs) else None,
                            "speech_end_ms": round((max(s["t_last_sound"] for s in logs if s["t_last_sound"]) - t) * 1000, 1)
                            if any(s["t_last_sound"] for s in logs) else None,
                            "wall_ms": round(wall, 1), "audio_s": round(sum(s["audio_s"] for s in logs), 3),
                            "underrun_ms": round(1000 * sum(s["underrun_s"] for s in logs), 1),
                            "underruns": sum(s["underruns"] for s in logs),
                            "writes": sum(s["writes"] for s in logs), "streams": len(logs),
                            "extra": {k: getattr(stats, k) for k in ("synth_first_ms", "gap_ms", "device_open_ms", "cached")
                                      if hasattr(stats, k)},
                        })
            for name, env in variants:
                runs = rows[name]
                row = {"mode": "app", "language": lang, "voice": eng.voice_label(lang), "variant": name, "env": env,
                       "n": len(runs), "load_s": round(load_s, 2), "buffer_s": args.buffer_s, "open_s": args.open_s}
                for size in ("short", "medium", "long", "all"):
                    sel = [r for r in runs if size in ("all", r["size"])]
                    row[f"{size}_first_ms_p50"] = med([r["first_write_ms"] for r in sel])
                    row[f"{size}_first_sound_ms_p50"] = med([r["first_sound_ms"] for r in sel])
                    row[f"{size}_underrun_ms_p50"] = med([r["underrun_ms"] for r in sel])
                row["first_ms_p90"] = pct([r["first_write_ms"] for r in runs], 0.9)
                row["underrun_ms_mean"] = round(statistics.mean(r["underrun_ms"] for r in runs), 1) if runs else None
                row["underrun_ms_max"] = max((r["underrun_ms"] for r in runs), default=None)
                row["turns_with_underrun"] = sum(1 for r in runs if r["underrun_ms"] > 20)
                row["audio_s_p50"] = med([r["audio_s"] for r in runs], 2)
                row["audio_s_sum"] = round(sum(r["audio_s"] for r in runs), 2)
                row["after_audio_ms_p50"] = med([r["wall_ms"] - 1000 * r["audio_s"] for r in runs])
                row["speech_end_ms_p50"] = med([r["speech_end_ms"] for r in runs])
                row["rss_mb"] = round(rss_mb(), 0)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                row["runs"] = runs
                out.append(row)
    finally:
        eng.close()
    return out


# ----------------------------------------------------------------- onnxruntime threads
def _sherpa_threads(name: str, args) -> list[dict]:
    """MeloTTS zh / Supertonic ko: one loaded copy of the voice per thread count, sentences
    synthesized back to back (each copy costs the voice's RAM again while this runs)."""
    from src.pipeline.pairs import load_config
    from src.pipeline.pairs.tts import build_tts

    spec = dict(load_config()["tts"][name])
    counts = [t for t in args.threads if t > 0]
    voices = {}
    for threads in counts:
        voices[threads] = build_tts({**spec, "n_threads": threads}, REPO)
        voices[threads].load()
        list(voices[threads].stream(WARM_TEXT[name]))
    rows = {t: [] for t in counts}
    for rep in range(args.repeat):
        for size, _ref, text in TEXTS[name]:
            for threads in counts:
                t0 = time.perf_counter()
                first, samples = None, 0
                for chunk in voices[threads].stream(text):
                    if first is None:
                        first = (time.perf_counter() - t0) * 1000
                    samples += len(chunk)
                rows[threads].append({"first_ms": first, "total_ms": (time.perf_counter() - t0) * 1000,
                                      "audio_s": samples / voices[threads].sample_rate, "size": size})
    out = []
    for threads in counts:
        runs = rows[threads]
        row = {"mode": "threads", "voice": name, "threads": threads, "n": len(runs),
               "first_ms_p50": med([r["first_ms"] for r in runs]), "total_ms_p50": med([r["total_ms"] for r in runs]),
               "rtf": round(sum(r["total_ms"] for r in runs) / 1000 / sum(r["audio_s"] for r in runs), 3),
               "rss_mb": round(rss_mb(), 0)}
        print(json.dumps(row), flush=True)
        out.append(row)
    return out


def mode_threads(args) -> list[dict]:
    import onnxruntime

    out = []
    for name in args.voices:
        if name in ("zh", "ko"):
            out.extend(_sherpa_threads(name, args))
            continue
        voice = _Voice(name)
        if not hasattr(voice, "piper"):
            print(f"skip {name}: not a Piper or sherpa-onnx voice", flush=True)
            continue
        path = voice.piper.session._model_path  # noqa: SLF001
        sessions = {}
        for threads in args.threads:
            opts = onnxruntime.SessionOptions()
            if threads > 0:
                opts.intra_op_num_threads = threads
                opts.inter_op_num_threads = 1
            sessions[threads] = onnxruntime.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
            voice.piper.session = sessions[threads]
            voice.run(WARM_TEXT[voice.language])
        rows = {t: [] for t in args.threads}
        for rep in range(args.repeat):
            for size, ref, text in TEXTS[voice.language]:
                for threads in args.threads:  # back to back on the same sentence
                    voice.piper.session = sessions[threads]
                    r = voice.run(text)
                    r.update(size=size)
                    rows[threads].append(r)
        for threads in args.threads:
            runs = rows[threads]
            row = {"mode": "threads", "voice": name, "threads": threads or "default", "n": len(runs),
                   "first_ms_p50": med([r["first_ms"] for r in runs]), "total_ms_p50": med([r["total_ms"] for r in runs]),
                   "rtf": round(sum(r["total_ms"] for r in runs) / 1000 / sum(r["audio_s"] for r in runs), 3)}
            print(json.dumps(row), flush=True)
            out.append(row)
    return out


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["engines", "app", "threads"])
    ap.add_argument("--voices", nargs="+", default=["en-f", "en-m"], choices=sorted(VOICES))
    ap.add_argument("--langs", nargs="+", default=["en"], choices=sorted(TEXTS))
    ap.add_argument("--sizes", nargs="+", default=None, choices=["short", "medium", "long"])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--threads", type=int, nargs="+", default=[0, 2, 4, 6], help="0 = onnxruntime default")
    ap.add_argument("--variants", nargs="+", default=None, help="name=ENV:value,ENV:value ...")
    ap.add_argument("--gender", default="female", choices=["female", "male"])
    ap.add_argument("--buffer-s", type=float, default=0.24,
                    help="simulated device buffer (app mode); 0.24 s is what this laptop's real sessions show")
    ap.add_argument("--open-s", type=float, default=0.0,
                    help="app mode: pretend the output device takes this long to open (the real time is not known here)")
    ap.add_argument("--no-vieneu", action="store_true", help="app mode: Vietnamese through the Piper fallback")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rows = {"engines": mode_engines, "app": mode_app, "threads": mode_threads}[args.mode](args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
