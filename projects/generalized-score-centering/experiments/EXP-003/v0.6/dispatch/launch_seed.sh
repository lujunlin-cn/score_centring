#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 2 ]]; then
  printf 'usage: launch_seed.sh SEED RELEASE_MANIFEST_SHA256\n' >&2
  exit 2
fi

seed="$1"
release_sha="$2"
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
log_dir="/root/work/filestorage/ckpt/exp003-v06-nested/logs"
mkdir -p "$log_dir"
log_path="$log_dir/seed-${seed}.log"

python3 -I -u "$script_dir/run.py" \
  --release "$release_sha" \
  --run run-001 \
  --seed "$seed" 2>&1 | tee -a "$log_path"
