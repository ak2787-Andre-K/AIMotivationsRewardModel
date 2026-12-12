#!/usr/bin/env bash
# Wait until >= 9500 MiB GPU memory is free, then run ONLY the pretraining stage for configs/full_all.yaml.
cd "$(dirname "$0")/.."
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ $((12282 - used)) -ge 9500 ] && break
  sleep 60
done
echo "[waiter] GPU free at $(date), pretraining" >> runs/full_all/waiter.log
CONFIG=configs/full_all.yaml OUT=runs/full_all bash scripts/run_full.sh --stage pretrain
