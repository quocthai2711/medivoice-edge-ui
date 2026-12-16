#!/bin/bash
# ExecStart of the user unit medivoice-web.service: the MediVoice app at boot (port 8765).
# rb3_app.py wants a run dir that does not exist yet, so every start gets its own
# ~/mv_npu/web_boot_<time>; only the two newest older ones are kept.
set -e
ls -1dt "$HOME"/mv_npu/web_boot_* 2>/dev/null | tail -n +3 | xargs -r rm -rf
RUN="$HOME/mv_npu/web_boot_$(date +%Y%m%d_%H%M%S)"
exec /usr/bin/python3 "$HOME/medivoice-extra-d1728646de9d/rb3_app.py" \
  --base "$HOME/medivoice" --mode web --piper --run-dir "$RUN"
