#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd /root/work/filestorage/datasets/exp002-countdown-v0.6
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python3 -Bu "$release/code/job14.py" "$@"
