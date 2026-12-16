"""Build the offline Linux aarch64 bundle of the web app for the RB3 Gen 2 board, on the laptop.

    .venv\\Scripts\\python.exe board\\build_board_bundle.py --dry-run            # what goes in, sizes
    .venv\\Scripts\\python.exe board\\build_board_bundle.py --download           # fetch wheels + Python once (internet)
    .venv\\Scripts\\python.exe board\\build_board_bundle.py --out E:\\            # write the parts to the USB

Output in --out (FAT32 is fine: every part stays under --part-gb, default 3.8 GB < 4 GB limit):
  MediVoiceEdge_<v>_linux_aarch64_part1.tar ... partN.tar   independent tars, extract all into one folder
  SHA256SUMS                                               ``sha256sum -c SHA256SUMS`` on the board
  usb_net.sh                                               USB-C network for the laptop (run with sudo)
  DOC_TRUOC.txt                                            the commands, in order

Nothing is staged on the laptop disk: files are streamed from the repo, the wheel cache and
models/ straight into the tars on --out (the laptop has little free space).

Contents: git-tracked repo files (+ the VI<->ZH/KO sample WAVs for the smoke test), models in
board/models_board.txt, wheelhouse-aarch64/ (requirements-board.lock.txt, llama-cpp-python from
the abetlen CPU index), wheelhouse-aarch64-tts/ (requirements-tts.lock.txt), runtime/ (portable
CPython 3.12 aarch64 from python-build-standalone). Shell scripts get LF line endings and +x.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT.parent / "_tmp" / "board_wheels"
PLATFORMS = [
    "manylinux2014_aarch64", "manylinux_2_17_aarch64", "manylinux_2_27_aarch64", "manylinux_2_28_aarch64",
    "manylinux_2_31_aarch64", "manylinux_2_34_aarch64", "manylinux_2_35_aarch64", "manylinux_2_38_aarch64",
    "manylinux_2_39_aarch64", "linux_aarch64",
]
LLAMA_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"
PBS_API = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"
EXTRA_GLOBS = ["data/phase3_sample/vi_zh/**/*.wav", "data/phase3_sample/vi_ko/**/*.wav"]
SKIP_PREFIXES = ("models/", "runtime/", "wheelhouse", "dist/", "logs/", ".venv")


def _version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        sha = ""
    return time.strftime("%Y%m%d") + (f"_{sha}" if sha else "")


# ---------------------------------------------------------------- download (needs internet once)
def download(cache: Path) -> None:
    py = sys.executable
    common = ["--python-version", "3.12", "--implementation", "cp", "--abi", "cp312", "--abi", "abi3",
              "--abi", "none", "--only-binary=:all:", "--disable-pip-version-check", "--no-deps", "-q"]
    plat = [a for p in PLATFORMS for a in ("--platform", p)]
    for sub, req, extra in (("main", "requirements-board.lock.txt", ["--extra-index-url", LLAMA_INDEX]),
                            ("tts", "requirements-tts.lock.txt", [])):
        dest = cache / sub
        dest.mkdir(parents=True, exist_ok=True)
        print(f"wheels {sub}: {req} -> {dest}")
        subprocess.run([py, "-m", "pip", "download", "-r", str(ROOT / req), "-d", str(dest), *plat, *common, *extra],
                       check=True, cwd=ROOT)
        rc = subprocess.run([py, str(ROOT / "board" / "check_wheelhouse.py"), str(dest)], cwd=ROOT).returncode
        if rc:
            raise SystemExit(f"wheelhouse {sub} is incomplete (see THIẾU lines above)")
    rt = cache / "runtime"
    rt.mkdir(parents=True, exist_ok=True)
    if not list(rt.glob("cpython-3.12*-aarch64-unknown-linux-gnu-install_only*.tar.gz")):
        req = urllib.request.Request(PBS_API, headers={"User-Agent": "medivoice-bundle"})
        rel = json.load(urllib.request.urlopen(req, timeout=60))
        assets = [a for a in rel["assets"]
                  if a["name"].startswith("cpython-3.12.") and a["name"].endswith("-aarch64-unknown-linux-gnu-install_only.tar.gz")]
        if not assets:
            raise SystemExit(f"no CPython 3.12 aarch64 install_only asset in {rel.get('tag_name')}")
        a = assets[0]
        print(f"python: {a['name']} ({a['size'] / 1e6:.0f} MB)")
        with urllib.request.urlopen(a["browser_download_url"], timeout=300) as r, open(rt / a["name"], "wb") as f:
            shutil.copyfileobj(r, f)


# ---------------------------------------------------------------- what goes in
def _repo_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    files = [f for f in out.split("\0") if f and not f.startswith(SKIP_PREFIXES)]
    for pattern in EXTRA_GLOBS:
        files += [p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern)]
    return sorted({f for f in files if (ROOT / f).is_file() and "__pycache__" not in f})


def _model_files() -> list[str]:
    files: list[str] = []
    for line in (ROOT / "board" / "models_board.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = ROOT / line
        if p.is_file():
            files.append(line)
        elif p.is_dir():
            files += sorted(q.relative_to(ROOT).as_posix() for q in p.rglob("*") if q.is_file())
        else:
            raise SystemExit(f"model missing on the laptop: {line} (scripts/fetch_models.py)")
    return files


def collect(cache: Path) -> list[tuple[str, Path]]:
    """(path inside the bundle, source path) in packing order: code + wheels + runtime, then models."""
    items = [(f, ROOT / f) for f in _repo_files()]
    for sub, dest in (("main", "wheelhouse-aarch64"), ("tts", "wheelhouse-aarch64-tts")):
        wheels = sorted((cache / sub).glob("*.whl"))
        if not wheels:
            raise SystemExit(f"no wheels in {cache / sub}: run with --download first")
        items += [(f"{dest}/{w.name}", w) for w in wheels]
    rts = sorted((cache / "runtime").glob("cpython-3.12*-aarch64-unknown-linux-gnu-install_only*.tar.gz"))
    if not rts:
        raise SystemExit(f"no portable Python in {cache / 'runtime'}: run with --download first")
    items.append((f"runtime/{rts[-1].name}", rts[-1]))
    items += [(f, ROOT / f) for f in _model_files()]
    return items


def plan_parts(items: list[tuple[str, Path]], limit: int) -> list[list[tuple[str, Path]]]:
    parts: list[list[tuple[str, Path]]] = [[]]
    size = 0
    for arc, src in items:
        n = src.stat().st_size + 1024  # + tar header/padding
        if n > limit:
            raise SystemExit(f"{arc} alone is larger than one part ({n / 1e9:.2f} GB)")
        if size + n > limit and parts[-1]:
            parts.append([])
            size = 0
        parts[-1].append((arc, src))
        size += n
    return parts


# ---------------------------------------------------------------- write
class _HashingFile(io.RawIOBase):
    def __init__(self, f) -> None:
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def writable(self) -> bool:
        return True

    def tell(self) -> int:  # tarfile asks for the start offset; the stream is write-only
        return self.n

    def write(self, b) -> int:
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)


def _add(tar: tarfile.TarFile, arc: str, src: Path) -> None:
    info = tarfile.TarInfo(arc)
    st = src.stat()
    info.mtime = int(st.st_mtime)
    info.uid = info.gid = 1000
    info.uname = info.gname = "ubuntu"
    if arc.endswith(".sh"):
        data = src.read_bytes().replace(b"\r\n", b"\n")
        info.size = len(data)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(data))
    else:
        info.size = st.st_size
        info.mode = 0o644
        with open(src, "rb") as f:
            tar.addfile(info, f)


def write_parts(parts, out: Path, name: str) -> list[tuple[str, str, int]]:
    results = []
    for i, part in enumerate(parts, 1):
        fname = f"{name}_part{i}.tar"
        tmp = out / (fname + ".partial")
        t0 = time.time()
        with open(tmp, "wb") as raw:
            hf = _HashingFile(raw)
            with tarfile.open(fileobj=hf, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for arc, src in part:
                    _add(tar, f"{name}/{arc}", src)
            digest, size = hf.h.hexdigest(), hf.n
        os.replace(tmp, out / fname)
        print(f"  {fname}: {size / 1e9:.2f} GB, {len(part)} file, {time.time() - t0:.0f} s")
        results.append((fname, digest, size))
    return results


GUIDE = """MediVoice Edge {name} — chép xong, làm theo thứ tự (trên bo, tài khoản ubuntu)

1. Gắn USB (lsblk: chọn ổ có LABEL MEDIVOICE, lần trước là sdi1, KHÔNG phải sda):
     lsblk -o NAME,SIZE,LABEL,FSTYPE
     sudo mkdir -p /mnt/usb && sudo mount -o ro /dev/sdi1 /mnt/usb
2. Kiểm tra mã băm và giải nén thẳng từ USB (mọi phần vào cùng thư mục ~), khoảng 15 phút:
     cd /mnt/usb && sha256sum -c SHA256SUMS
     for f in /mnt/usb/{name}_part*.tar; do tar -xf "$f" -C ~; done
     cp /mnt/usb/usb_net.sh ~/ && cd ~ && sync && sudo umount /mnt/usb
     ln -sfn ~/{name} ~/medivoice
3. Cài:      cd ~/medivoice && bash board/setup_board.sh
4. Âm thanh: .venv/bin/python board/shims/sounddevice.py --selftest
5. Mạng USB-C cho laptop:  sudo bash ~/usb_net.sh       (laptop: ssh rb3 true)
6. Laptop:   bấm đúp Run_MediVoice_Board.bat  (chạy app trên bo + mở giao diện)

Gói gồm {n_files} file, {total_gb:.2f} GB, {n_parts} phần. Dựng ngày {date}.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="output folder, e.g. E:\\ (the USB drive)")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help=f"wheel/Python cache (default {DEFAULT_CACHE})")
    ap.add_argument("--version", default=None)
    ap.add_argument("--part-gb", type=float, default=3.8)
    ap.add_argument("--download", action="store_true", help="download wheels + portable Python into --cache")
    ap.add_argument("--dry-run", action="store_true", help="list parts and sizes, write nothing")
    args = ap.parse_args()

    if args.download:
        download(args.cache)
    if not args.out and not args.dry_run:
        return 0 if args.download else ap.error("--out or --dry-run is required")

    name = f"MediVoiceEdge_{args.version or _version()}_linux_aarch64"
    items = collect(args.cache)
    parts = plan_parts(items, int(args.part_gb * 1e9))
    total = sum(src.stat().st_size for _, src in items)
    print(f"{name}: {len(items)} file, {total / 1e9:.2f} GB, {len(parts)} phần")
    for i, part in enumerate(parts, 1):
        s = sum(src.stat().st_size for _, src in part)
        top = sorted({arc.split("/")[0] if not arc.startswith("models/") else "/".join(arc.split("/")[:3]) for arc, _ in part})
        print(f"  part{i}: {s / 1e9:.2f} GB · {', '.join(top[:8])}{' …' if len(top) > 8 else ''}")
    if args.dry_run:
        return 0

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    if free < total + 50e6:
        raise SystemExit(f"not enough space on {out}: need {total / 1e9:.2f} GB, free {free / 1e9:.2f} GB")
    results = write_parts(parts, out, name)
    with open(out / "SHA256SUMS", "w", encoding="ascii", newline="\n") as f:
        for fname, digest, _ in results:
            f.write(f"{digest}  {fname}\n")
    (out / "usb_net.sh").write_bytes((ROOT / "board" / "usb_net.sh").read_bytes().replace(b"\r\n", b"\n"))
    guide = GUIDE.format(name=name, n_files=len(items), total_gb=total / 1e9, n_parts=len(parts), date=time.strftime("%d/%m/%Y"))
    (out / "DOC_TRUOC.txt").write_text(guide, encoding="utf-8", newline="\n")
    print(f"XONG: {out} · {len(results)} phần + SHA256SUMS + usb_net.sh + DOC_TRUOC.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
