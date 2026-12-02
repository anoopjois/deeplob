#!/bin/bash
# Pre-declared compute cap (CLAUDE.md Decision 14): stop Binance DeepLOB training once epoch CAP
# has completed, unless it early-stops first. Polls the partial results json every 60 s.
# Usage: scripts/cap_watch.sh <pid> <results json> <cap>
PID=$1; JSON=$2; CAP=$3
while kill -0 "$PID" 2>/dev/null; do
  N=$(.venv/bin/python -c "import json;print(len(json.load(open('$JSON'))['history']))" 2>/dev/null || echo 0)
  if [ "$N" -ge "$CAP" ]; then
    sleep 20   # let the epoch-CAP checkpoint save (on_improve runs right after the json dump) finish
    kill "$PID" && echo "$(date -u +%FT%TZ) cap: killed pid $PID after epoch $N"
    exit 0
  fi
  sleep 60
done
echo "$(date -u +%FT%TZ) training process exited on its own before the cap"
