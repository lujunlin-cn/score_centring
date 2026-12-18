#!/bin/bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/work/hajimi2026
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export GSC_V15_FREEZE="${GSC_V15_FREEZE:?missing v1.5 freeze digest}"
export ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:?platform physical mapping missing}"
export PYTHONUNBUFFERED=1
base=/root/work/hajimi2026
script=$base/releases/gsc-v15-formal/train_a32.py
export PYTHONPATH="$base/releases/gsc11-six-6486504be6/code:$PYTHONPATH"
mkdir -p /root/work/filestorage/ckpt/exp002-v15-formal
pids=()
for slot in 0 1 2; do
  case "$slot" in
    0) pair=0,1;;
    1) pair=2,3;;
    2) pair=4,5;;
  esac
  (
    export ASCEND_RT_VISIBLE_DEVICES="$pair"
    export EXP002_PAIR="$pair"
    exec python3 -Bu "$script" "$((2026121401 + slot))"
  ) >"/root/work/filestorage/ckpt/exp002-v15-formal/seed_${slot}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"

