#!/usr/bin/env bash
set -eo pipefail

root=/root/work/filestorage/hajimi2026
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$code"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

commit=$1
dataset="$root/assets/datasets/exp002-countdown-v0.2"
name=${code##*/}
trap 'printf "%s BLOCKED prelaunch\n" "$(date -Is)" >> "$code/prelaunch.status"' ERR
sha256sum -c source.sha256
python3 verify_countdown.py "$dataset" "$code/dataset_check"
for model in 0.8B 2B; do
    printf '%s START smoke-%s\n' "$(date -Is)" "$model" >> "$code/prelaunch.status"
    python3 -u run_exp002.py --model "$model" --seed 2026121102 --dataset "$dataset" \
        --output "$code/smoke-$model" --checkpoints "$root/ckpt/$name-smoke-$model" \
        --source-commit "$commit" --smoke
    printf '%s COMPLETE smoke-%s\n' "$(date -Is)" "$model" >> "$code/prelaunch.status"
done
trap - ERR
exec bash "$code/execute_chain.sh" "$code/results" "$root/ckpt/$name" "$commit" "$code"
