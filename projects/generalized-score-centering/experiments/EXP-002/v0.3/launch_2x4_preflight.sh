#!/usr/bin/env bash
set -eo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
case " $* " in
    *' --plan '*|*' --help '*|*' -h '*) ;;
    *) source /usr/local/Ascend/ascend-toolkit/set_env.sh ;;
esac
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
exec "${PYTHON:-python3}" -Bu "$source_dir/code/preflight_2x4.py" "$@"
