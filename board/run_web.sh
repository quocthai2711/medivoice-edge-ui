#!/usr/bin/env bash
# MediVoice Edge web app on the board. The UI is opened from the laptop through an SSH tunnel
# (Run_MediVoice_Board.bat does both), because the server only listens on 127.0.0.1.
#
#   bash board/run_web.sh                      # real models, mic + speaker plugged into the board
#   bash board/run_web.sh --mic-replay DIR     # real models, the "microphone" replays the WAVs in DIR
#   bash board/run_web.sh --fake               # UI only, no models (checks the tunnel and browser)
#
# Environment: MEDIVOICE_MIC / MEDIVOICE_SPEAKER (device, see board/shims/sounddevice.py),
# MEDIVOICE_AUDIO=portaudio, MEDIVOICE_WEB_PORT (default 8765), MEDIVOICE_ALL_CORES=1.
set -euo pipefail
cd "$(dirname "$0")/.."
D="$(pwd)"
source board/_env.sh

# A previous app that was closed hard leaves its model worker and VieNeu server running, and two
# model stacks do not fit in 5.2 GiB (kernel OOM kill on 12/11). Stop this bundle's leftovers.
pkill -f "$D/[.]venv/bin/python -m src.web" 2>/dev/null || true
pkill -f "[m]edivoice_desktop_app.py --worker" 2>/dev/null || true
pkill -f "[v]ieneu_tts_server.py" 2>/dev/null || true
sleep 0.5

mkdir -p logs/board
FREE_MB="$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)"
echo "[MediVoice] RAM trống ${FREE_MB} MB · mở http://127.0.0.1:${MEDIVOICE_WEB_PORT:-8765} qua đường hầm SSH"
[ "$FREE_MB" -ge 3000 ] || echo "[MediVoice] CẢNH BÁO: RAM trống dưới 3 GB, còn tiến trình nào khác đang chạy? (free -h, top)"
exec $PIN "$D/.venv/bin/python" -m src.web "$@"
