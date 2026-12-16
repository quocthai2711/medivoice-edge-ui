"""Offline self-check of an installed MediVoice Edge package (MediVoice_KiemTra.bat).

    .venv\\Scripts\\python.exe -X utf8 scripts\\self_check.py [--quick] [--beep] [--no-smoke]

Checks, without any network access (outbound sockets are blocked inside this process):
  1. Python + the native libraries of .venv (CTranslate2, sherpa-onnx, llama.cpp, ONNX Runtime,
     OpenCV, PortAudio, Piper, FastAPI) and of .venv-tts (VieNeu-TTS).
  2. Every runtime model under models\\ (scripts/fetch_models.py --verify: file list + SHA-256;
     --quick only checks that the files exist).
  3. Microphones / speakers seen by Windows (PortAudio), optionally a 1 s test tone (--beep).
  4. RAM, free disk, port 8765, Microsoft Edge.
  5. A short VI->EN translation with the VinAI CTranslate2 model, fully offline.
Exit code 0 when everything the app needs is in place, 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

PASS, WARN, FAIL = "OK  ", "CHU Y", "LOI "
results: list[tuple[str, str, str]] = []
network_attempts: list[str] = []


def report(status: str, what: str, detail: str = "") -> None:
    results.append((status, what, detail))
    print(f"  [{status}] {what}" + (f": {detail}" if detail else ""), flush=True)


def block_network() -> None:
    """Refuse every outbound connection that is not to this machine (proves the check is offline)."""
    real_connect = socket.socket.connect

    def guarded(self, address):  # type: ignore[no-untyped-def]
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "::1", "localhost"):
            network_attempts.append(str(address))
            raise OSError(f"MediVoice self-check: network blocked ({address})")
        return real_connect(self, address)

    socket.socket.connect = guarded  # type: ignore[method-assign]


def check_imports() -> None:
    print("\n1. Thu vien Python (.venv / .venv-tts)")
    report(PASS if sys.version_info[:2] == (3, 12) else FAIL, "Python", sys.version.split()[0] + f" ({sys.executable})")
    mods = ["numpy", "ctranslate2", "transformers", "sentencepiece", "faster_whisper", "sherpa_onnx",
            "onnxruntime", "llama_cpp", "cv2", "sounddevice", "soundfile", "piper", "fastapi", "uvicorn",
            "psutil", "yaml", "torch"]
    bad = []
    for m in mods:
        try:
            __import__(m)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{m} ({type(exc).__name__}: {str(exc)[:120]})")
    report(PASS if not bad else FAIL, f".venv: {len(mods) - len(bad)}/{len(mods)} thu vien", "; ".join(bad))

    tts_py = ROOT / ".venv-tts" / "Scripts" / "python.exe"
    if not tts_py.is_file():
        report(WARN, ".venv-tts chua cai", "giong Viet se dung Piper / Supertonic thay cho VieNeu")
        return
    r = subprocess.run([str(tts_py), "-c", "import vieneu, onnxruntime, soundfile; print('ok')"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                       env=dict(os.environ, HF_HUB_OFFLINE="1"))
    report(PASS if r.returncode == 0 else FAIL, ".venv-tts: VieNeu-TTS",
           "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["?"])[-1][:200])


def check_models(quick: bool) -> None:
    print("\n2. Mo hinh offline (models\\)" + (" - kiem tra nhanh" if quick else " - kiem tra SHA-256, toi da vai phut"))
    t0 = time.time()
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "fetch_models.py"),
                        "--list" if quick else "--verify"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [ln for ln in r.stdout.splitlines() if ln and not ln.startswith(" ")]
    n_ok = sum(1 for ln in lines if " ok " in f" {ln} " or "sha256-ok" in ln)
    bad = [ln.split()[0] + " " + ln.split()[1] for ln in lines
           if not ln.startswith("TOTAL") and ("MISSING" in ln or "MISMATCH" in ln)]
    total = next((ln.split()[-2] + " MB" for ln in lines if ln.startswith("TOTAL")), "")
    if r.returncode == 0:
        report(PASS, f"{n_ok} mo hinh day du", f"{total}, {time.time() - t0:.0f} s")
    else:
        report(FAIL, "Thieu / hong mo hinh", "; ".join(bad) or (r.stderr.strip()[-300:] or r.stdout[-300:]))


def check_audio(beep: bool) -> None:
    print("\n3. Micro va loa (Windows)")
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        hostapis = sd.query_hostapis()
        try:
            din, dout = sd.default.device
        except Exception:
            din, dout = -1, -1
        ins = [d for d in devs if d["max_input_channels"] > 0]
        outs = [d for d in devs if d["max_output_channels"] > 0]

        def name(i: int) -> str:
            try:
                d = devs[i]
                return f"{d['name']} ({hostapis[d['hostapi']]['name']})"
            except Exception:
                return "khong co"

        report(PASS if ins else FAIL, f"Micro: {len(ins)} thiet bi", f"mac dinh = {name(din)}")
        report(PASS if outs else FAIL, f"Loa / tai nghe: {len(outs)} thiet bi", f"mac dinh = {name(dout)}")
        if beep and outs:
            import numpy as np

            t = np.linspace(0, 1.0, 16000, endpoint=False)
            sd.play((0.2 * np.sin(2 * np.pi * 660 * t)).astype("float32"), 16000, blocking=True)
            report(PASS, "Da phat tieng bip 1 giay", "neu khong nghe thay: kiem tra loa mac dinh / am luong")
        if ins:
            rec = sd.rec(int(0.5 * 16000), samplerate=16000, channels=1, dtype="float32", blocking=True)
            level = float(abs(rec).max()) if rec is not None and rec.size else 0.0
            report(PASS, "Mo micro mac dinh duoc", f"muc tin hieu dinh {level:.3f} (0 = im lang / micro tat)")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, "Khong mo duoc thiet bi am thanh",
               f"{type(exc).__name__}: {str(exc)[:200]} - kiem tra Settings > Privacy & security > Microphone")


def check_system() -> None:
    print("\n4. May tinh")
    try:
        import psutil

        vm = psutil.virtual_memory()
        tot, avail = vm.total / 2**30, vm.available / 2**30
        st = PASS if tot >= 11.5 and avail >= 4 else (WARN if tot >= 7.5 else FAIL)
        report(st, f"RAM {tot:.1f} GB, con trong {avail:.1f} GB",
               "" if st == PASS else "nen dong bot Chrome/Zalo/Teams; che do Chinh xac tieng Han can them ~2,5 GB")
    except Exception as exc:  # noqa: BLE001
        report(WARN, "Khong doc duoc RAM", str(exc)[:100])
    free = shutil.disk_usage(ROOT).free / 2**30
    report(PASS if free >= 2 else WARN, f"O dia con trong {free:.1f} GB", "")
    port = int(os.environ.get("MEDIVOICE_WEB_PORT", "8765"))
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        report(PASS, f"Cong {port} con trong", "")
    except OSError:
        report(WARN, f"Cong {port} dang ban",
               "app dang chay san, hoac phan mem khac chiem cong: dat MEDIVOICE_WEB_PORT=8770 truoc khi chay")
    finally:
        s.close()
    from src.web.__main__ import _edge_path

    edge = _edge_path()
    report(PASS if edge else WARN, "Microsoft Edge", edge or "khong thay - app se mo trinh duyet mac dinh")


def check_smoke() -> None:
    print("\n5. Dich thu VI -> EN (offline, VinAI CTranslate2)")
    try:
        from src.desktop.model_manifest import VINAI_CT2_DIRS
        from src.pipeline.ct2_translator import CT2Translator

        t0 = time.time()
        tr = CT2Translator("mbart_directional",
                           {"vi_to_en": str(ROOT / "models" / "mt" / "ct2" / VINAI_CT2_DIRS["vi_to_en"])},
                           cpu_threads=4)
        tr.load()
        load_s = time.time() - t0
        src = "Bệnh nhân bị đau đầu và sốt từ hôm qua."
        t1 = time.time()
        out = tr.translate(src, "vi_to_en", beam_size=2)[0].text
        ok = bool(out.strip()) and any(w in out.lower() for w in ("headache", "fever", "patient"))
        report(PASS if ok else FAIL, f"\"{src}\" -> \"{out}\"",
               f"nap {load_s:.1f} s, dich {time.time() - t1:.2f} s")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, "Dich thu that bai", f"{type(exc).__name__}: {str(exc)[:300]}")


_TTS_PROBE = """
import sys, time
sys.path.insert(0, '.')
from pathlib import Path
from piper.voice import PiperVoice
from src.pipeline.tts_engine import piper_load_kwargs
t = time.time()
p = Path('models/tts/en_US-john-medium.onnx').resolve()
v = PiperVoice.load(p, config_path=Path(str(p) + '.json'), **piper_load_kwargs())
n = sum(len(c.audio_int16_bytes) for c in v.synthesize('The patient has a fever.'))
print(f'{n / 2 / v.config.sample_rate:.1f} s audio, {time.time() - t:.1f} s')
"""


def check_tts() -> None:
    print("\n6. Doc thu (Piper EN, espeak-ng)")
    # Own process: espeak-ng calls exit() when it cannot open its data folder.
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", _TTS_PROBE], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300, cwd=str(ROOT))
    if r.returncode == 0:
        report(PASS, "Giong doc tieng Anh", r.stdout.strip().splitlines()[-1])
    else:
        report(FAIL, "Giong doc that bai", (r.stderr.strip().splitlines() or ["?"])[-1][:300])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="models: existence only (no SHA-256)")
    ap.add_argument("--beep", action="store_true", help="play a 1 s test tone on the default speaker")
    ap.add_argument("--no-smoke", action="store_true", help="skip the VI->EN test translation")
    ap.add_argument("--no-audio", action="store_true", help="skip microphone / speaker checks")
    args = ap.parse_args()

    block_network()
    print("=" * 70)
    print(f"  MEDIVOICE EDGE - TU KIEM TRA (offline)   {ROOT}")
    print("=" * 70)
    check_imports()
    check_models(args.quick)
    if not args.no_audio:
        check_audio(args.beep)
    check_system()
    if not args.no_smoke:
        check_smoke()
        check_tts()

    report(PASS if not network_attempts else FAIL, "Khong dung mang Internet",
           "" if not network_attempts else f"co {len(network_attempts)} lan thu ket noi: {network_attempts[:3]}")
    fails = [r for r in results if r[0] == FAIL]
    warns = [r for r in results if r[0] == WARN]
    print("\n" + "=" * 70)
    if fails:
        print(f"  KET QUA: {len(fails)} LOI, {len(warns)} chu y. Xem dong [LOI] o tren va HUONG_DAN_CAI_DAT.txt.")
    else:
        print(f"  KET QUA: SAN SANG ({len(warns)} chu y). Bam dup Run_MediVoice.bat de mo app.")
    print("=" * 70)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
