# RB3 display kiosk (14/12/2026)

The board image already runs Weston as user `ubuntu` on tty2 (system unit
`weston-autostart.service` → user unit of the same name, desktop-shell, pixman, socket
`/run/user/1000/wayland-0`). The app window is the user unit
`~/.config/systemd/user/medivoice-hdmi.service` (from the 05/12 Field Testing setup); the
drop-ins below change only what it runs. No sudo needed except to restart Weston.

| File | Goes to |
|---|---|
| `mv_kiosk.py` | `~/mv_display/mv_kiosk.py` |
| `weston-mode.sh` | `~/mv_display/weston-mode.sh` (chmod +x) |
| `medivoice-hdmi.kiosk.conf` | `~/.config/systemd/user/medivoice-hdmi.service.d/kiosk.conf` |
| `weston-autostart.cpu.conf` | `~/.config/systemd/user/weston-autostart.service.d/cpu.conf` |
| `weston-autostart.mode.conf` | `~/.config/systemd/user/weston-autostart.service.d/mode.conf` |

Then `systemctl --user daemon-reload` and `sudo systemctl restart weston-autostart.service`
(the system unit; restarting the user unit ends the tty2 session).

## Which screen gets which layout

Only the board's HDMI port gives a picture. Over USB-C, a Genesys hub reads the EDID but
fails DisplayPort link training, and a Dell DA300 shows up as a USB Billboard device (it
never enters DisplayPort mode).

- `weston-mode.sh` (before each Weston start) reads the HDMI screen's native width from its
  EDID. Under 1280 px (the 7" MPI7002 is 1024x600, a mode the LT9611UXC bridge cannot send)
  it writes `~/.config/weston.ini` with `mode=1280x720`; otherwise `preferred`. The panel's
  EDID claims 41 cm, so the physical size cannot tell the screens apart.
- `mv_kiosk.py --auto` uses the same native width: a small panel opens
  `/?display=panel#/dich` at zoom width/853 (1.5 at 1280x720); a big screen opens
  `/?display=board#/dich` at zoom width/1280 (1.5 at 1920x1080). The two layouts live in
  `web/src/styles/board.css` (laptop and tablet never carry `data-display`).
- The kiosk shows "Đang khởi động ứng dụng…" until `http://127.0.0.1:8765/` answers and
  reloads if the web process dies. `pkill -USR1 -f "[m]v_kiosk.py"` saves what it shows to
  `/tmp/mv_kiosk_mv-main.png`.
- Display work runs on cores 0-3 (`CPUAffinity=0-3`); the app pins ASR/MT to 4-7. Measured
  idle: cores 4-7 at 0-3 %.

## Web UI on the board

`cd web && pnpm exec vite build --outDir dist-board`, then replace
`~/medivoice-extra-d1728646de9d/overlay/web/dist` (the run dir links to it). The app itself
is not a boot service: `rb3_app.py --base ~/medivoice --mode web --piper --run-dir <new dir>`
(the run dir must not exist).

## Boot and audio (added 14/12 evening)

| File | Goes to |
|---|---|
| `start-app.sh` | `~/mv_display/start-app.sh` (chmod +x) |
| `medivoice-web.service` | `~/.config/systemd/user/medivoice-web.service`, then `systemctl --user enable --now medivoice-web.service` |
| `weston-autostart.timeout.conf` | `~/.config/systemd/user/weston-autostart.service.d/timeout.conf` |
| `weston-autostart.system-restart.conf` | `/etc/systemd/system/weston-autostart.service.d/restart.conf` (sudo) |

- The app starts at boot as the user unit `medivoice-web.service` (Linger=yes for `ubuntu`, so
  it does not wait for a login). Each start gets a fresh `~/mv_npu/web_boot_<time>` run dir;
  only the two newest older ones are kept.
- Right after power-on the HDMI bridge reports an empty EDID for a few seconds and Weston
  exits. `weston-mode.sh` now waits up to 30 s for a readable EDID, and the system unit
  `weston-autostart.service` restarts on failure (the image ships it without `Restart=`).
- Audio: PipeWire sinks are `..._0__sink` Speaker (the board's small amplifier, quiet even at
  100 %), `..._2__sink` HDMI OUT and `..._3__sink` DP OUT. The default sink is set to HDMI at
  100 % (`pactl set-default-sink`, kept by WirePlumber); the app plays to the default sink.
  Both screens' EDIDs accept 2-channel LPCM, but sound only comes out if the screen has a
  speaker or an audio-out jack with something plugged in. The only microphone seen so far is
  the board's internal one (`..._1__source`); the app records from the default source.
- Speaker volume: the board's WSA883x amplifiers boot at digital volume 68/81 (-16 dB), which
  is why the speaker sounded very quiet. The user unit `mv-audio.service`
  (`audio-setup.sh`, settings in `~/mv_display/audio.env`) sets `WSA_RX0/RX1 Digital Volume`
  to 81 (-3 dB, the driver maximum; was 78 until 15/12) at boot and makes the board speaker
  the default output. The 68 comes from the ALSA UCM file
  `ucm2/codecs/qcom-lpass/wsa-macro/SpeakerEnableSeq.conf`, which runs when WirePlumber
  brings up the speaker sink a moment after PipeWire starts. On 15/12 the gain read 68 after
  boot because the script had run before that, so it now waits for the sink, sets the gain,
  and reads it back. `SpkrLeft/Right PA Volume` (UCM sets 12) is left alone: a board-mic
  test on 15/12 was too noisy to show what it does.
  A loose speaker plug on the interposer also made the speaker sound very quiet on 15/12.
  `MV_SINK=hdmi` sends sound to the screen instead. The 7" MPI7002 accepts HDMI audio, but
  nothing played on 14/12: it has no speaker of its own.
