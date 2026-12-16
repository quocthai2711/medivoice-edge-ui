#!/usr/bin/env bash
# Return the RB3 to the state it was in before MediVoice (the 12/11/2026 test and the web bundle).
# Run on the board as user `ubuntu`:   bash ~/medivoice/board/cleanup_board.sh   (or a copy of it)
# Asks for the sudo password once (for the system settings at the end).
# Keeps what was on the board before us: ~/demo, ~/qairt243, ~/.vscode-server,
# ~/.cache/pip, ~/.cache/qai_hub_models, ~/.ssh (only our key line is removed).
set -u
cp "$0" /tmp/cleanup_board.sh 2>/dev/null   # the script deletes its own folder

echo "== 1/4 Dừng tiến trình MediVoice còn chạy"
pkill -f "MediVoiceEdge_" 2>/dev/null
pkill -f "medivoice_exp/" 2>/dev/null
sleep 1

echo "== 2/4 Xóa file và thư mục do MediVoice tạo"
rm -rf ~/MediVoiceEdge_*_linux_aarch64 ~/MediVoiceEdge_*_linux_aarch64.tar* ~/medivoice ~/mv_parts \
       ~/MediVoice_TO_LENH_NGAY_TEST.txt ~/cp.log ~/usb_net.sh \
       ~/medivoice_exp ~/medivoice_models ~/medivoice_tts \
       ~/.cache/huggingface ~/.cache/Microsoft/DeveloperTools/.onnxruntime \
       ~/.config/procps
rmdir ~/.cache/Microsoft/DeveloperTools ~/.cache/Microsoft 2>/dev/null
rm -rf /tmp/medivoice_* /tmp/btc_bench_* /tmp/vmap_vi_to_en /tmp/vmap_en_to_vi \
       /tmp/push.b64 /tmp/mic*.wav /tmp/t.wav /tmp/demo.log /tmp/bench_base.log /tmp/exp_mt.log \
       /tmp/exp_win.log /tmp/mt_threads.sh /tmp/piper_api.py /tmp/s1 /tmp/s2 2>/dev/null

echo "== 3/4 Âm lượng loa về 0.40 như ban đầu"
wpctl set-volume @DEFAULT_AUDIO_SINK@ 0.4 2>/dev/null

echo "== 4/4 Cấu hình hệ thống (cần mật khẩu sudo)"
sudo bash -c '
  amixer -c0 -q sset VA_DEC0 100; amixer -c0 -q sset VA_DEC1 100; alsactl store 0
  umount /mnt/usb 2>/dev/null; rmdir /mnt/usb 2>/dev/null
  nmcli con delete medivoice-usb 2>/dev/null
  G=/sys/kernel/config/usb_gadget/medivoice
  if [ -d "$G" ]; then
    echo "" > "$G/UDC" 2>/dev/null
    rm -f "$G/configs/c.1/ncm.usb0"
    rmdir "$G/configs/c.1/strings/0x409" "$G/configs/c.1" "$G/functions/ncm.usb0" "$G/strings/0x409" "$G" 2>/dev/null
  fi
  systemctl enable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service 2>/dev/null
'
# Last: the laptop's SSH key (after this, `ssh rb3` from the laptop no longer works).
sed -i '/medivoice-laptop/d' ~/.ssh/authorized_keys 2>/dev/null

echo
echo "Xong. Kiểm tra:"
ls -la ~ | grep -iE 'medivoice' || echo "  không còn file MediVoice trong ~"
nmcli -t -f NAME con show | grep -c medivoice-usb | sed 's/^/  kết nối medivoice-usb còn lại: /'
amixer -c0 sget VA_DEC0 | grep Mono: | sed 's/^/  mic VA_DEC0:/'
echo "Nên khởi động lại bo (sudo reboot) để xóa nốt trạng thái tạm và đăng xuất cổng UART."
