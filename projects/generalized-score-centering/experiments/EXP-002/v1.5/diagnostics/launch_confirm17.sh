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
release=/root/work/hajimi2026/releases/gsc-v16-r16-formal2
upstream=/root/work/hajimi2026/releases/gsc11-six-6486504be6/code
measure_code=/root/work/hajimi2026/releases/gsc14-7f8a90178d68/code
v12_code=/root/work/hajimi2026/exp002-v12-1216/r1/code
checkpoint_root=/root/work/filestorage/ckpt/exp002-v16-r16b/Qwen3-1.7B
output=/root/work/filestorage/ckpt/exp002-v16-r16b-confirm

# R16b contains the audited learner/checkpoint adapter.  The pinned upstream
# release supplies policy, runtime11, measure12/14 and interface modules used
# by the confirmation controller.  Keep both roots explicit so imports cannot
# silently resolve to a stale working-tree module.
export GSC_R16_RELEASE_CODE="$upstream"
export GSC_R16_UPSTREAM_CODE="$upstream"
export PYTHONPATH="$release:$measure_code:$v12_code:$upstream${PYTHONPATH:+:$PYTHONPATH}"
export EXP002_JAX_ROOT=/root/work/filestorage/hajimi2026/runtime-v14-jax072/jax_cpu
export EXP002_LOSSES=/root/work/hajimi2026/exp002-v12-1216/tail-check-1217-a/losses.py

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
