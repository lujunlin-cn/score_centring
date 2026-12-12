#!/usr/bin/env bash
set -Eeuo pipefail

root=${HX_EXP_ROOT:-/root/work/filestorage/hajimi2026}
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$code"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out=${1:-"$root/workspaces/exp002-v03-8card-$stamp"}
test ! -e "$out" || { echo "output exists: $out" >&2; exit 2; }
mkdir -p "$out/parity" "$out/gradient" "$out/logs"

python3 -Bu code/validate_8card_plan.py device_plan_8card.json >"$out/device_plan.json"
card_count=$(npu-smi info | awk '/910B2/{count++} END{print count+0}')
test "$card_count" -ge 8 || { echo "expected eight 910B2 devices, found $card_count" >&2; exit 3; }

if [[ ! -f data/data_manifest.json ]]; then
  python3 -Bu code/build_data.py >"$out/logs/build_data.log" 2>&1
fi
python3 -Bu code/make_run_manifest.py "$out" "$code"

pids=()
start_pair() {
  local key=$1 visible=$2 model=$3
  ASCEND_RT_VISIBLE_DEVICES="$visible" python3 -Bu code/parity.py "$out/parity/$key" \
    --model "$model" >"$out/logs/parity-$key.log" 2>&1 &
  pids+=("$!")
}

start_pair qwen3_0_6b 0,1 Qwen3-0.6B-Base
start_pair qwen3_1_7b 2,3 Qwen3-1.7B-Base

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
test "$failed" -eq 0 || { echo 'parity lane failed; gradients not started' >&2; exit 10; }

python3 -Bu code/merge_parity.py "$out/parity/merged" \
  "$out/parity/qwen3_0_6b" "$out/parity/qwen3_1_7b" >"$out/logs/merge_parity.log" 2>&1

pids=()
start_gradient() {
  local key=$1 visible=$2 model=$3
  ASCEND_RT_VISIBLE_DEVICES="$visible" python3 -Bu code/gradient_gate.py \
    "$out/parity/merged" "$out/gradient/$key" --model "$model" >"$out/logs/gradient-$key.log" 2>&1 &
  pids+=("$!")
}

start_gradient qwen3_0_6b 4,5 Qwen3-0.6B-Base
start_gradient qwen3_1_7b 6,7 Qwen3-1.7B-Base

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
test "$failed" -eq 0 || { echo 'gradient lane failed' >&2; exit 11; }

python3 - "$out" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
manifest = json.loads((out / 'run_manifest.json').read_text())
manifest['status'] = 'PREFLIGHT_COMPLETE'
manifest['outputs'] = {'parity': str(out / 'parity/merged'), 'gradient': str(out / 'gradient')}
(out / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
(out / 'preflight.status').write_text('PREFLIGHT_COMPLETE\n')
PY
echo "PREFLIGHT_COMPLETE $out"
