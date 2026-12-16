# Shared environment for board/run_*.sh (sourced, not executed). Linux aarch64 (RB3 Gen 2).
[ -x .venv/bin/python ] || { echo "Chưa cài: bash board/setup_board.sh"; exit 1; }

# Never reach the network at runtime.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Keep texts in logs/benchmark/turns_*.jsonl for demo evidence (0 = timings only).
export MEDIVOICE_LOG_TEXT="${MEDIVOICE_LOG_TEXT:-1}"

# QCS6490: cores 0-3 = A55 (little), 4-6 = A78, 7 = A78 prime. CTranslate2, ONNX Runtime and
# llama.cpp run faster on the big cores alone, so pin there and size the thread pools to match.
# Children (model worker, VieNeu server) inherit the affinity.
BIG_CORES="$(.venv/bin/python board/device_report.py --big-cores)"
PIN=""
if [ -z "${MEDIVOICE_ALL_CORES:-}" ] && [ -n "$BIG_CORES" ]; then
  if command -v taskset >/dev/null 2>&1; then
    PIN="taskset -c $BIG_CORES"
  else
    PIN="bash board/pin_cores.sh $BIG_CORES"
  fi
  N_BIG="$(echo "$BIG_CORES" | tr ',' '\n' | wc -l)"
  export MEDIVOICE_CPU_THREADS="${MEDIVOICE_CPU_THREADS:-$N_BIG}"
  export MEDIVOICE_ASR_THREADS="${MEDIVOICE_ASR_THREADS:-$N_BIG}"
fi
# Measured on this board 12/11/2026: VinAI beam search 1.25 s on 2 threads vs 3.1 s on 4.
export MEDIVOICE_MT_THREADS="${MEDIVOICE_MT_THREADS:-2}"
# The board loads models several times slower than the laptop: let the first turns wait for them.
export MEDIVOICE_READY_WAIT_S="${MEDIVOICE_READY_WAIT_S:-240}"
export MEDIVOICE_REQUEST_TIMEOUT_S="${MEDIVOICE_REQUEST_TIMEOUT_S:-120}"
export MEDIVOICE_VIENEU_FIRST_CHUNK_TIMEOUT_S="${MEDIVOICE_VIENEU_FIRST_CHUNK_TIMEOUT_S:-60}"
# 5.2 GiB RAM: one language pair resident at a time (the app's default; never 1 on the board).
export MEDIVOICE_KEEP_ALL_PAIRS=0

# Audio: PipeWire/ALSA command-line tools through board/shims/sounddevice.py (what worked on
# 12/11), unless MEDIVOICE_AUDIO=portaudio and the board has libportaudio2.
AUDIO_MODE="${MEDIVOICE_AUDIO:-cli}"
if [ "$AUDIO_MODE" = "portaudio" ] && ! .venv/bin/python -c "import sounddevice" >/dev/null 2>&1; then
  echo "[MediVoice] bo không có PortAudio → dùng công cụ dòng lệnh (pw-record / pw-play)"
  AUDIO_MODE=cli
fi
if [ "$AUDIO_MODE" = "cli" ]; then
  export PYTHONPATH="$(pwd)/board/shims${PYTHONPATH:+:$PYTHONPATH}"
fi

echo "[MediVoice] lõi CPU: ${BIG_CORES:-tất cả} · luồng ASR ${MEDIVOICE_ASR_THREADS:-mặc định}, dịch ${MEDIVOICE_MT_THREADS} · âm thanh: ${AUDIO_MODE} · mic ${MEDIVOICE_MIC:-mặc định}, loa ${MEDIVOICE_SPEAKER:-mặc định}"
