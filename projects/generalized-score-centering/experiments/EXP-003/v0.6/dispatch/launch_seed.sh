#!/usr/bin/env bash
set -eo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^202612140[123]$ || ! $2 =~ ^[0-9a-f]{64}$ ]]; then
    echo 'usage: launch_seed.sh SEED RELEASE_SHA256 [--smoke]' >&2
    exit 2
fi
seed=$1
pin=$2
shift 2
parent=/root/work/filestorage/ckpt/exp003-v06-nested
run=run-001
if [[ $# == 1 ]]; then
    [[ $1 == --smoke && $seed == 2026121401 ]] || exit 2
    parent=$parent/smoke
    run=run-003
fi
mountpoint -q /root/work/filestorage || exit 3
logs=$parent/$run/logs
mkdir -p "$logs"
attempt=$(mktemp -d "$logs/$seed-XXXXXXXX")
finish() {
    code=$?
    trap - EXIT
    printf '{"seed":%s,"exit_code":%s,"ended_utc":"%s","release":"%s"}\n' \
        "$seed" "$code" "$(date -u +%FT%TZ)" "$pin" > "$attempt/exit.tmp"
    mv "$attempt/exit.tmp" "$attempt/exit.json"
    echo "PROCESS_EXIT seed=$seed code=$code receipt=$attempt/exit.json"
    exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cd -- "$(dirname -- "$0")"
printf '%s  manifest.json\n' "$pin" | sha256sum -c -
python3 -IBu run.py --release "$pin" --run "$run" --seed "$seed" "$@" 2>&1 | tee "$attempt/output.log"
