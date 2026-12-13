#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
if [[ $# != 2 || ! "$1" =~ ^[01]$ || ! "$2" =~ ^[a-f0-9]{64}$ ]]; then
    exit 2
fi
python3 -Bu "$root/code/switch_gates.py" "$1" --freeze "$root/gate_freeze_g03.json" --pin "$2"
exec python3 -Bu "$root/code/resume_gates.py" "$1" "$2"
