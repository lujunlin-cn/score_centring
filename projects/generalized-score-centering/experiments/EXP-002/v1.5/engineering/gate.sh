#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd /root/work/hajimi2026
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export GSC_LAYOUT=six ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5
unset EXP002_PAIR GSC_ACCEPT17_SLOT
python3 -B - <<'PY'
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import os
import platform
import subprocess
import sys

release = Path("releases/gsc11-six-6486504be6").resolve()
if sha256((release / "release.json").read_bytes()).hexdigest() != "76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e":
    raise RuntimeError("Base mismatch")
if sha256(Path("arm17_bundle_20261218.py").read_bytes()).hexdigest() != "2432d74ce918cf6959ef05c9b23b5b0fb3f1fa8867f0867940e0c64660615750":
    raise RuntimeError("Gate mismatch")
sys.path.insert(0, str(release / "code"))
from job11 import physical_devices, verify_release
verify_release(release)
cards = physical_devices(subprocess.check_output(["npu-smi", "info"], text=True), 6)
visible = os.environ["ASCEND_VISIBLE_DEVICES"].split(",")
expected = {"torch":"2.10.0+cpu", "torch-npu":"2.10.0", "transformers":"5.5.4", "verl":"0.9.1", "numpy":"1.26.4"}
actual = {name:version(name) for name in expected}
print(platform.node(), cards, visible, actual, platform.python_version())
if sorted(cards) != sorted(visible) or platform.python_version() != "3.12.13" or actual != expected:
    raise RuntimeError("Device or environment mismatch")
PY
exec python3 -Bu arm17_bundle_20261218.py gsc17-gate-dec19a --phase all --deadline 2026-12-19T10:33:00+08:00
