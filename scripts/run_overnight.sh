#!/usr/bin/env bash
# Detached, crash-tolerant overnight launcher. Resumes from runs/overnight/ckpt.pkl.
# Start:  bash scripts/run_overnight.sh        Watch:  tail -f runs/overnight/stdout.log
# Stop:   touch runs/overnight/STOP   (finishes the current iteration)   or   pkill -f run_multi.py
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/overnight2}; mkdir -p "$OUT"; rm -f "$OUT/STOP"
export PYTHONPATH="${SOCIALJAX_PATH:-$HOME/third_party/SocialJax}:$PWD"
PY="${PY:-$HOME/.venv/bin/python}"
INHIBIT=""; command -v systemd-inhibit >/dev/null && INHIBIT="systemd-inhibit --what=sleep:idle --who=rewardopt --why=overnight-training --mode=block"
setsid nohup $INHIBIT bash -c '
  for attempt in 1 2 3 4 5; do
    [ -f '"$OUT"'/STOP ] && break
    '"$PY"' scripts/run_multi.py --config ${CONFIG:-configs/overnight2.yaml} "$@" >> '"$OUT"'/stdout.log 2>&1 && break
    echo "[launcher] crashed (attempt $attempt), resuming in 30s" >> '"$OUT"'/stdout.log; sleep 30
  done
' _ "$@" > /dev/null 2>&1 &
echo "launched; log: $OUT/stdout.log"
