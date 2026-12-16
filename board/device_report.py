#!/usr/bin/env python3
"""Board identity + readiness report (stdlib only; runs before anything is installed).

    python3 board/device_report.py                 # print + save logs/board/device_<host>_<time>.json
    python3 board/device_report.py --watch 2       # live line every 2 s: temps, CPU MHz, RAM (Ctrl+C)

It records what the submission needs as on-device evidence: SoC, CPU clusters,
RAM, OS, glibc, Python, audio devices, QNN runtime presence, and whether the
board is offline (no default route, DNS fails).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sh(cmd: str, timeout: float = 10.0) -> str:
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (out.stdout or out.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return f"<{type(exc).__name__}>"


def read(path: str) -> str:
    try:
        return Path(path).read_text(errors="replace").strip().strip("\x00")
    except OSError:
        return ""


def cpu_clusters() -> list[dict]:
    clusters: dict[int, list[int]] = {}
    for cpu in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        khz = read(f"{cpu}/cpufreq/cpuinfo_max_freq")
        if khz.isdigit():
            clusters.setdefault(int(khz), []).append(int(cpu.name[3:]))
    return [{"max_mhz": khz // 1000, "cpus": cpus} for khz, cpus in sorted(clusters.items())]


def big_cores() -> list[int]:
    """CPUs above the slowest cluster (the A78/X3/A7xx cores on Qualcomm SoCs)."""
    clusters = cpu_clusters()
    if len(clusters) < 2:
        return [c for cl in clusters for c in cl["cpus"]]
    return [c for cl in clusters[1:] for c in cl["cpus"]]


def thermals() -> dict[str, float]:
    temps = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        raw = read(f"{zone}/temp")
        if raw.lstrip("-").isdigit():
            temps[read(f"{zone}/type") or zone.name] = int(raw) / 1000.0
    return temps


def meminfo() -> dict[str, float]:
    info = {}
    for line in read("/proc/meminfo").splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemTotal", "MemAvailable", "SwapTotal"):
            info[key] = round(int(rest.split()[0]) / 1024 / 1024, 2)  # GiB
    return info


def offline_state() -> dict:
    route = sh("ip route show default 2>/dev/null")
    try:
        socket.setdefaulttimeout(2)
        socket.gethostbyname("huggingface.co")
        dns = True
    except OSError:
        dns = False
    return {"default_route": route or None, "dns_resolves_internet": dns,
            "offline": not route and not dns}


def report() -> dict:
    os_release = dict(
        line.split("=", 1) for line in read("/etc/os-release").splitlines() if "=" in line
    )
    model = read("/proc/device-tree/model") or read("/sys/firmware/devicetree/base/model")
    disk = shutil.disk_usage(str(REPO))
    qnn = [p for p in ("/usr/lib/libQnnHtp.so", "/usr/lib/libQnnCpu.so", "/usr/bin/qnn-net-run")
           if Path(p).exists()]
    return {
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "board_model": model,
        "soc_id": read("/sys/devices/soc0/soc_id"),
        "soc_machine": read("/sys/devices/soc0/machine"),
        "arch": platform.machine(),
        "kernel": platform.release(),
        "os": os_release.get("PRETTY_NAME", "").strip('"'),
        "glibc": platform.libc_ver()[1],
        "python_system": sys.version.split()[0],
        "cpu_clusters": cpu_clusters(),
        "big_cores": big_cores(),
        "cpu_model_lines": sorted(set(
            line.split(":", 1)[1].strip() for line in sh("lscpu").splitlines()
            if line.startswith("Model name")
        )),
        "memory_gib": meminfo(),
        "disk_free_gib": round(disk.free / 1024**3, 1),
        "thermal_c": thermals(),
        "audio_capture": sh("arecord -l 2>&1") if shutil.which("arecord") else "arecord missing",
        "audio_playback": sh("aplay -l 2>&1") if shutil.which("aplay") else "aplay missing",
        "pulse_or_pipewire": [t for t in ("wpctl", "pw-record", "pw-play", "pactl", "parecord")
                              if shutil.which(t)],
        "pipewire_status": sh("wpctl status 2>&1 | sed -n '/Audio/,/Video/p'")
        if shutil.which("wpctl") else None,
        "qnn_runtime_files": qnn,
        "network": offline_state(),
    }


def watch(interval: float) -> None:
    print("time      RAM_free_GiB  CPU_MHz(per core)                      hottest_zone")
    while True:
        mhz = [read(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq")
               for i in range(os.cpu_count() or 8)]
        mhz_s = " ".join(str(int(m) // 1000) if m.isdigit() else "-" for m in mhz)
        temps = thermals()
        hot = max(temps.items(), key=lambda kv: kv[1]) if temps else ("-", 0)
        mem = meminfo().get("MemAvailable", 0)
        print(f"{datetime.now():%H:%M:%S}  {mem:>10.2f}  {mhz_s:<40} {hot[0]} {hot[1]:.1f}°C",
              flush=True)
        time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", type=float, default=0, help="live monitor interval (s)")
    parser.add_argument("--big-cores", action="store_true", help="print big-core list for taskset")
    args = parser.parse_args()
    if args.big_cores:
        print(",".join(str(c) for c in big_cores()))
        return 0
    if args.watch:
        try:
            watch(args.watch)
        except KeyboardInterrupt:
            pass
        return 0
    data = report()
    out_dir = REPO / "logs" / "board"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"device_{data['hostname']}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=1))
    print(f"\nĐã lưu: {out}")
    problems = []
    if data["arch"] != "aarch64":
        problems.append(f"kiến trúc {data['arch']} (gói board dành cho aarch64)")
    glibc = tuple(int(x) for x in (data["glibc"] or "0.0").split(".")[:2])
    if glibc < (2, 28):
        problems.append(f"glibc {data['glibc']} < 2.28 (wheel manylinux_2_28 không chạy)")
    if data["memory_gib"].get("MemAvailable", 0) < 3.5:
        problems.append("RAM trống < 3.5 GiB (cần ~3.5 GiB cho ASR+MT+VieNeu)")
    if data["disk_free_gib"] < 6:
        problems.append("ổ đĩa trống < 6 GiB")
    print("\nSẴN SÀNG" if not problems else "\nCẦN XỬ LÝ:\n  - " + "\n  - ".join(problems))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
