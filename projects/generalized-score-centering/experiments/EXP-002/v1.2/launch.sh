#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
base="$(cd -- "$(dirname -- "$0")" && pwd)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
export GSC_LAYOUT=six ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5
unset EXP002_PAIR GSC_LOCK GSC_ENGINEERING GSC_TIMINGS GSC_ATTEMPT
cd /root/work/filestorage/datasets/exp002-countdown-v0.6
exec python3 -Bu "$base/code/job12.py" "$@"
