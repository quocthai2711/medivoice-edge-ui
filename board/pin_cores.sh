#!/usr/bin/env bash
# taskset replacement: board/pin_cores.sh 4,5,6,7 <command> [args...]
# Sets the CPU affinity with Python's os.sched_setaffinity, then execs the command;
# children (model worker, VieNeu server) inherit it.
CORES="$1"; shift
exec "$(dirname "$0")/../.venv/bin/python" -c '
import os, sys
os.sched_setaffinity(0, {int(c) for c in sys.argv[1].split(",")})
os.execvp(sys.argv[2], sys.argv[2:])
' "$CORES" "$@"
