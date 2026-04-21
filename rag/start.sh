#!/usr/bin/env bash
# Boot the Sefaria Search server. Idempotent: kills any running instance first.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$ROOT")"
VENV="$REPO/.venv/bin/python"
LOG="$ROOT/server.log"

# Kill any prior instance. Grep on the full command so we don't kill unrelated python.
PIDS=$(pgrep -f "python.* server\.py" || true)
if [ -n "$PIDS" ]; then
  echo "[start.sh] killing existing server pids: $PIDS" >&2
  kill $PIDS
  # wait up to 5s for clean exit
  for _ in 1 2 3 4 5; do
    sleep 1
    pgrep -f "python.* server\.py" >/dev/null || break
  done
  pgrep -f "python.* server\.py" | xargs -r kill -9 2>/dev/null || true
fi

cd "$ROOT"
echo "[start.sh] starting server (logs: $LOG)" >&2
nohup "$VENV" server.py >"$LOG" 2>&1 &
PID=$!
echo "[start.sh] server pid=$PID" >&2

# Wait for "listening on" so caller knows when it's ready (max 60s).
for i in $(seq 1 60); do
  if grep -q "listening on" "$LOG" 2>/dev/null; then
    echo "[start.sh] ready after ${i}s" >&2
    exit 0
  fi
  if ! kill -0 $PID 2>/dev/null; then
    echo "[start.sh] server died; tail of log:" >&2
    tail -30 "$LOG" >&2
    exit 1
  fi
  sleep 1
done
echo "[start.sh] timed out waiting for 'listening on'; tail of log:" >&2
tail -30 "$LOG" >&2
exit 1
