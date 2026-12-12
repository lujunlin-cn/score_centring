#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1
base=../exp003-dense-20261212-01
export PYTHONPATH="$PWD:$PWD/$base:${PYTHONPATH:-}"
mkdir "$1"
sha256sum *.py launch.sh > "$1/code.sha256"
for size in 0.6B 1.7B; do
    python3 "${2:-path_probe.py}" "$size" "$base/results" "$1/$size"
done
