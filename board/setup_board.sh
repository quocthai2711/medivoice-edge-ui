#!/usr/bin/env bash
# MediVoice Edge (web app) — install on a Linux aarch64 board (RB3 Gen 2, Ubuntu 24.04).
#
#   bash board/setup_board.sh              # offline: runtime/ + wheelhouse-aarch64*/ from the bundle
#   bash board/setup_board.sh --skip-tts   # no VieNeu (.venv-tts): Vietnamese speech uses Piper, saves ~1.5 GB RAM
#   bash board/setup_board.sh --online     # the board has internet: pip may fetch from PyPI
#
# Needs: aarch64, glibc >= 2.28, ~12 GB free disk. No apt, no compiler, no root.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

ONLINE=0; SKIP_TTS=0
for arg in "$@"; do
  case "$arg" in
    --online) ONLINE=1 ;;
    --skip-tts) SKIP_TTS=1 ;;
    *) echo "Tùy chọn lạ: $arg"; exit 2 ;;
  esac
done

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mLỖI: %s\033[0m\n' "$*"; exit 1; }

say "1/6 Kiểm tra thiết bị"
ARCH="$(uname -m)"
[ "$ARCH" = "aarch64" ] || fail "Kiến trúc $ARCH — gói này dành cho aarch64."
GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)"
[ -n "$GLIBC" ] || GLIBC="$( (ldd --version 2>&1 || true) | awk 'NR==1 {print $NF}')"
GLIBC="${GLIBC:-0.0}"
if [ "$(printf '%s\n2.28\n' "$GLIBC" | sort -V | head -n1)" != "2.28" ]; then
  fail "glibc $GLIBC < 2.28 — thư viện manylinux_2_28 sẽ không chạy."
fi
FREE_GB="$(df -Pk "$ROOT" | awk 'NR==2 {printf "%d", $4/1024/1024}')"
echo "aarch64 · glibc $GLIBC · trống ${FREE_GB} GB · $(grep -c ^processor /proc/cpuinfo) CPU · $(awk '/MemTotal/ {printf "%.1f GiB RAM", $2/1048576}' /proc/meminfo)"
[ "$FREE_GB" -ge 3 ] || fail "Cần ≥3 GB trống ở $ROOT để dựng môi trường (df -h)."

say "2/6 Chọn Python 3.12"
PY=""
if [ ! -x runtime/python/bin/python3 ]; then
  TARBALL="$(ls runtime/cpython-3.12*-aarch64-unknown-linux-gnu-install_only*.tar.gz 2>/dev/null | head -n1 || true)"
  [ -n "$TARBALL" ] && { echo "Giải nén Python portable: $TARBALL"; tar -xzf "$TARBALL" -C runtime; }
fi
[ -x runtime/python/bin/python3 ] && PY="$ROOT/runtime/python/bin/python3"
if [ -z "$PY" ]; then
  for cand in python3.12 python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys, venv; assert sys.version_info[:2] == (3, 12)' 2>/dev/null; then
      PY="$(command -v "$cand")"; break
    fi
  done
fi
[ -n "$PY" ] || fail "Không có Python 3.12 (thiếu runtime/ trong gói)."
echo "Python: $PY ($("$PY" --version))"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

src_for() {  # pip source options for one wheelhouse
  if [ "$ONLINE" = 1 ]; then echo "--find-links $ROOT/$1"; else echo "--no-index --find-links $ROOT/$1"; fi
}
[ "$ONLINE" = 1 ] || [ -d wheelhouse-aarch64 ] || fail "Thiếu wheelhouse-aarch64/ (gói chưa giải nén đủ các phần?)."

say "3/6 Môi trường .venv (nghe, dịch, Piper, web)"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
# shellcheck disable=SC2046
.venv/bin/python -m pip install -q $(src_for wheelhouse-aarch64) -r requirements-board.lock.txt
.venv/bin/python - <<'PYCHECK'
import ctranslate2, onnxruntime, sherpa_onnx, llama_cpp, piper, cv2, fastapi, uvicorn
print("ctranslate2", ctranslate2.__version__, "· int8", "int8" in ctranslate2.get_supported_compute_types("cpu"))
print("onnxruntime", onnxruntime.__version__, "· sherpa-onnx", sherpa_onnx.__version__, "· llama.cpp", llama_cpp.__version__)
PYCHECK

if [ "$SKIP_TTS" = 0 ]; then
  say "4/6 Môi trường .venv-tts (giọng Việt VieNeu)"
  [ -d wheelhouse-aarch64-tts ] || [ "$ONLINE" = 1 ] || fail "Thiếu wheelhouse-aarch64-tts/ (hoặc chạy với --skip-tts)."
  [ -x .venv-tts/bin/python ] || "$PY" -m venv .venv-tts
  # shellcheck disable=SC2046
  .venv-tts/bin/python -m pip install -q $(src_for wheelhouse-aarch64-tts) -r requirements-tts.lock.txt
  .venv-tts/bin/python -c "import vieneu; print('vieneu OK')"
else
  say "4/6 Bỏ qua VieNeu (--skip-tts): tiếng Việt đọc bằng Piper"
  rm -rf .venv-tts
fi

say "5/6 Kiểm tra mô hình"
missing=0
while IFS= read -r p; do
  case "$p" in ''|\#*) continue ;; esac
  if [ -e "$p" ]; then echo "  ok    $p"; else echo "  THIẾU $p"; missing=1; fi
done < board/models_board.txt
[ "$missing" = 0 ] || fail "Thiếu mô hình: giải nén đủ các phần MediVoiceEdge_*_partN.tar vào cùng thư mục."
echo "  (Không có Rosetta-4B: chế độ tiếng Hàn \"Chính xác\" không dùng được trên bo — cần 4,9 GB RAM.)"

say "6/6 Âm thanh"
for t in pw-record pw-play wpctl parecord pacat arecord aplay; do
  if command -v "$t" >/dev/null 2>&1; then echo "  có   $t"; else echo "  thiếu $t"; fi
done
.venv/bin/python -c "import sounddevice" >/dev/null 2>&1 && echo "  PortAudio có sẵn (MEDIVOICE_AUDIO=portaudio dùng được)" \
  || echo "  Không có PortAudio: app dùng board/shims/sounddevice.py (pw-record / pw-play) — bình thường"

cat <<'EOF'

XONG. Bước tiếp theo:
  .venv/bin/python board/shims/sounddevice.py --selftest   # nói 4 giây, nghe lại + tiếng bíp
  bash board/run_web.sh                                     # chạy app (laptop: Run_MediVoice_Board.bat)
  bash board/smoke_board.sh                                 # dịch thử bằng chữ và file WAV, không cần mic
EOF
