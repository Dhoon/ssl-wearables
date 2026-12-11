#!/bin/bash
# Run a queue of commands in order on the Brev server, then stop the instance (docs/BREV_GUIDE.md §3.3).
# Usage (repo root on the server):
#   rm -f runs/QUEUE_DONE; nohup bash research/brev/queue_then_stop.sh research/brev/<queue>.txt > /dev/null 2>&1 &
# Queue file: one "LOG_PATH COMMAND..." per line; lines starting with # are ignored.
# Never replace `brev stop` with an OS shutdown.
H=upset-gray-vulture-hoon
cd "$(dirname "$0")/../.."
. .venv/bin/activate
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
ts() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
mkdir -p runs

while read -r LOG CMD; do
    [ -z "$LOG" ] && continue
    case "$LOG" in \#*) continue ;; esac
    mkdir -p "$(dirname "$LOG")"
    echo "$(ts) [QUEUE] start: $CMD" >> runs/QUEUE_LOG
    $CMD < /dev/null 2>&1 | while IFS= read -r l; do echo "$(ts) $l"; done >> "$LOG"
    echo "$(ts) [QUEUE] exit=${PIPESTATUS[0]}: $CMD" >> runs/QUEUE_LOG
done < "$1"

echo "$(ts) queue finished" >> runs/QUEUE_DONE
if [ ! -f runs/NO_STOP ]; then
    brev stop $H >> runs/QUEUE_DONE 2>&1 || echo "$(ts) WARNING: brev stop failed" >> runs/QUEUE_DONE
fi
