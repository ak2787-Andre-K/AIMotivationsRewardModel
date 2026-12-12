#!/usr/bin/env bash
# Wait until >= 9500 MiB of GPU memory is free, then launch the team-input run.
cd "$(dirname "$0")/.."
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ $((12282 - used)) -ge 9500 ] && break
  sleep 60
done
echo "[waiter] GPU free at $(date), launching" >> runs/full_team/waiter.log
CONFIG=configs/full_team.yaml OUT=runs/full_team bash scripts/run_full.sh
