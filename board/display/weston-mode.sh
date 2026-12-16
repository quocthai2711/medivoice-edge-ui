#!/bin/bash
# ExecStartPre of the board's Weston (user unit weston-autostart.service, drop-in mode.conf).
# The HDMI bridge (LT9611UXC) cannot send a small panel's native mode (the 7" MPI7002 is
# 1024x600), so the first mode it offers is 1920x1080, which the panel shrinks to ~0.53x.
# A screen whose native width (EDID first detailed timing) is under 1280 gets 1280x720:
# about the panel's own shape, sharper, half the pixels to render. Others keep "preferred".
# (The panel's EDID claims 41 cm, so the physical size cannot tell the screens apart.)
EDID=/sys/class/drm/card0-HDMI-A-1/edid
# Right after power-on the HDMI bridge reports an empty EDID for a few seconds, and a Weston
# started then exits with no output (seen 14/12). Wait up to 30 s for a readable EDID.
NATIVE=0
for _ in $(seq 1 30); do
  read -r B56 B58 <<<"$(od -An -tu1 -j56 -N3 "$EDID" 2>/dev/null | awk '{print $1, $3}')"
  if [ -n "$B56" ]; then NATIVE=$(( B56 + ((B58 & 240) << 4) )); fi
  if [ "$NATIVE" -gt 0 ] && [ "$(cat /sys/class/drm/card0-HDMI-A-1/status 2>/dev/null)" = connected ]; then break; fi
  sleep 1
done
MODE=preferred
if [ "$NATIVE" -gt 0 ] && [ "$NATIVE" -lt 1280 ]; then MODE=1280x720; fi
mkdir -p "$HOME/.config"
cat > "$HOME/.config/weston.ini" <<INI
# Written by ~/mv_display/weston-mode.sh before each Weston start (HDMI native width $NATIVE px).
[core]
idle-time=0

[output]
name=HDMI-A-1
mode=$MODE
INI
echo "weston-mode: HDMI native $NATIVE px -> $MODE"
