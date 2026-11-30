#!/usr/bin/env bash
# Mythmaker training dashboard launcher.
#
#   ./Mythmaker.sh            start the dashboard (training itself is started from
#                         the browser: configure settings -> "Start training")
#   ./Mythmaker.sh stop       stop the dashboard
#   ./Mythmaker.sh status     check whether the dashboard is up
#   ./Mythmaker.sh restart    stop + start
#
# Dashboard URL: http://localhost:${PORT:-8000}

set -u
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
URL="http://localhost:${PORT}"
PY=".venv/bin/python"
LOG="runs/dashboard.log"

alive() { curl -s --max-time 2 "${URL}/hub" >/dev/null 2>&1; }

case "${1:-start}" in
  start)
    if alive; then
      echo "dashboard already running at ${URL}"
    else
      mkdir -p runs
      setsid nohup "$PY" -u scripts/dashboard.py --port "$PORT" >> "$LOG" 2>&1 < /dev/null &
      echo "dashboard starting at ${URL}  (log: ${LOG})"
    fi
    ;;
  stop)
    pkill -f "scripts/dashboard.py" && echo "dashboard stopped" || echo "not running"
    ;;
  status)
    if alive; then
      echo "running at ${URL}"
      curl -s --max-time 2 "${URL}/hub" | .venv/bin/python -c "
import json, sys
d = json.load(sys.stdin)
print('active run :', d.get('active_run') or 'none')
print('busy       :', d.get('busy'))
st = d.get('status') or {}
print('status     :', st.get('status', 'unknown'), '| step', st.get('step', '-'))"
    else
      echo "not responding at ${URL}"
    fi
    ;;
  restart)
    "$0" stop; sleep 1; "$0" start
    ;;
  *)
    echo "usage: $0 [start|stop|status|restart]"
    exit 1
    ;;
esac
