#!/usr/bin/env bash
set -eo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
unset EXP002_PAIR
exec "${PYTHON:-python3}" -Bu "$source_dir/code/parallel_entry.py" "$@"
