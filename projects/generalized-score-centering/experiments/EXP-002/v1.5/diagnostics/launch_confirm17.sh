#!/usr/bin/env bash
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/work/hajimi2026
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export GSC_LAYOUT=six
export ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:?physical mapping missing}"
export GSC_V15_FREEZE="${GSC_V15_FREEZE:?v1.5 execution freeze missing}"

manifest=/root/work/hajimi2026/projects/generalized-score-centering/experiments/EXP-002/v1.5/diagnostics/confirmation_inputs.json
controller=/root/work/hajimi2026/projects/generalized-score-centering/experiments/EXP-002/v1.5/diagnostics/controller17.py
release=/root/work/hajimi2026/releases/gsc11-six-6486504be6/code
checkpoint_root=/root/work/filestorage/ckpt/exp002-v15-formal/Qwen3-1.7B
output=/root/work/filestorage/ckpt/exp002-v15-confirm

mkdir -p "$output"
for slot in 0 1 2; do
  case "$slot" in
    0) pair=0,1; seed=2026121401;;
    1) pair=2,3; seed=2026121402;;
    2) pair=4,5; seed=2026121403;;
  esac
  (
    export ASCEND_RT_VISIBLE_DEVICES="$pair"
    export EXP002_PAIR="$pair"
    exec python3 -Bu "$controller" --seed "$seed" --manifest "$manifest" \
      --output "$output" --release "$release" --checkpoint "$checkpoint_root/$seed"
  ) >"$output/seed_${seed}.log" 2>&1 &
done
wait
