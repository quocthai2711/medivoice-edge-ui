#!/usr/bin/env bash
# MediVoice Edge — end-to-end check on the board without a microphone: the organizers' sample WAVs
# go through the real worker (ASR -> MT -> safety gate -> TTS synthesis, not played).
#
#   bash board/smoke_board.sh            # Việt <-> Anh, 2 samples per direction (~2-4 min)
#   bash board/smoke_board.sh --pairs    # + Việt <-> Trung and Việt <-> Hàn, 2 samples each (one pair at a time)
#
# Do not run this while the web app is open: two model stacks do not fit in RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
source board/_env.sh
export MEDIVOICE_MUTE_AUDIO=1

if pgrep -f "[.]venv/bin/python -m src.web" >/dev/null 2>&1; then
  echo "App web đang chạy trên bo. Tắt app trước (đóng cửa sổ Run_MediVoice_Board.bat) rồi chạy lại."
  exit 1
fi

echo "== Việt <-> Anh (2 mẫu mỗi chiều, tự nhận ngôn ngữ)"
$PIN .venv/bin/python scripts/benchmark_btc_samples.py --limit 2 --auto-lang --out data/reports/board_smoke

if [ "${1:-}" = "--pairs" ]; then
  for d in "vi-zh zh-vi" "vi-ko ko-vi"; do
    echo "== $d (2 mẫu mỗi chiều)"
    # shellcheck disable=SC2086
    $PIN .venv/bin/python scripts/eval_pairs.py --directions $d --limit 2 --tts-n 1 --out data/reports/board_smoke_pairs
  done
fi
echo
echo "XONG. Kết quả: data/reports/board_smoke*/<giờ>/summary.md"
