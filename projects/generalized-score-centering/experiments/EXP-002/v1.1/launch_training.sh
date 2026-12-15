#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
base="$(cd -- "$(dirname -- "$0")" && pwd)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
unset EXP002_PAIR GSC_LOCK GSC_ENGINEERING GSC_TIMINGS GSC_DEADLINE GSC_ATTEMPT
export GSC_LAYOUT=six ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5
if [[ "${1:-}" == --check-test ]]; then
    export GSC_LAYOUT=four ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
fi
cd /root/work/filestorage/datasets/exp002-countdown-v0.6
if [[ "${1:-}" == --expanded ]]; then
    shift
    exec python3 -Bu "$base/code/expanded11.py" "$@"
fi
exec python3 -Bu "$base/code/six11.py" "$@"
