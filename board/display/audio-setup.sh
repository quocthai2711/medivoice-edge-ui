#!/bin/bash
# ExecStart of the user unit mv-audio.service (at boot, after PipeWire).
# The board's speaker amplifiers (WSA883x) get digital volume 68/81 (-16 dB) from the ALSA UCM
# file ucm2/codecs/qcom-lpass/wsa-macro/SpeakerEnableSeq.conf, which runs when WirePlumber
# brings up the speaker sink. That happens a moment after PipeWire starts, so this script
# waits for the sink first; setting the gain earlier gets overwritten back to 68 (seen 15/12).
# 81 = -3 dB is the maximum the driver allows. Gain lives in ~/mv_display/audio.env.
# The app plays to the default sink: the board speaker. The 7" panel takes HDMI audio but
# has no speaker of its own; to use HDMI instead set MV_SINK=hdmi in ~/mv_display/audio.env.
GAIN=${MV_SPK_GAIN:-81}
SPK=alsa_output.platform-sound.HiFi__hw_QCS6490RB3Gen2_0__sink
case "${MV_SINK:-speaker}" in
  hdmi) SINK=alsa_output.platform-sound.HiFi__hw_QCS6490RB3Gen2_2__sink ;;
  *)    SINK=$SPK ;;
esac
for _ in $(seq 1 30); do pactl list short sinks 2>/dev/null | grep -q "$SPK" && break; sleep 1; done
sleep 1
for attempt in 1 2 3; do
  for c in "WSA_RX0 Digital Volume" "WSA_RX1 Digital Volume"; do
    amixer -c 0 -q cset name="$c" "$GAIN" || echo "audio-setup: cannot set $c"
  done
  sleep 1
  now=$(amixer -c 0 cget name="WSA_RX0 Digital Volume" | sed -n 's/.*: values=//p')
  [ "$now" = "$GAIN" ] && break
  echo "audio-setup: gain reads $now after attempt $attempt, retrying"
done
pactl set-default-sink "$SINK" && pactl set-sink-volume "$SINK" 100%
echo "audio-setup: speaker gain $now (wanted $GAIN), default sink $SINK"
