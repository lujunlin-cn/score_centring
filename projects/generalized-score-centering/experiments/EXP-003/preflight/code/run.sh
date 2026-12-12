#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1
mkdir results
sha256sum *.py run.sh > results/code.sha256
npu-smi info > results/devices.txt
for size in 0.6B 1.7B; do
    python3 probe.py "$size"
done
tar czf results.tar.gz results
