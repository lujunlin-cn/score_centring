#!/bin/bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd /root/work/hajimi2026
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export GSC_LAYOUT=six ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5
export GSC_V15_FREEZE=23868f2edbe4675797268543623f33e228a90840
python3 -B - <<'PY'
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import os
import platform
import subprocess
import sys
release = Path('/root/work/hajimi2026/releases/gsc11-six-6486504be6')
bundle = Path('/root/work/hajimi2026/arm17_bundle_20261218.py')
if sha256(bundle.read_bytes()).hexdigest() != '8341753f773d05823404a887bce71093b990823d5e61965e0b5e420d643a5b87': raise RuntimeError('Repaired bundle mismatch')
if sha256((release / 'release.json').read_bytes()).hexdigest() != '76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e': raise RuntimeError('Upstream release mismatch')
sys.path.insert(0, str(release / 'code'))
from job11 import physical_devices, verify_release
verify_release(release)
cards = physical_devices(subprocess.check_output(['npu-smi', 'info'], text=True), 6)
visible = os.environ.get('ASCEND_VISIBLE_DEVICES')
if not visible: raise RuntimeError('Platform physical mapping is missing')
expected = {'torch':'2.10.0+cpu','torch-npu':'2.10.0','transformers':'5.5.4','verl':'0.9.1','numpy':'1.26.4'}
actual = {name:version(name) for name in expected}
print(platform.node(), cards, visible, actual, platform.python_version(), flush=True)
if sorted(cards) != sorted(visible.split(',')) or platform.python_version() != '3.12.13' or actual != expected: raise RuntimeError('Device or environment mismatch')
PY
exec python3 -Bu arm17_bundle_20261218.py gsc17-gate-dec19b --phase all --deadline 2026-12-19T19:59:32+08:00
