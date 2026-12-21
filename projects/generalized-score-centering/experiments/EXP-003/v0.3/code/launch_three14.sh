#!/usr/bin/env bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "$0")"

python3 -Bu - "$@" <<'PY'
import os
from pathlib import Path
import signal
import subprocess
import sys

seeds = (2026121401, 2026121402, 2026121403)
pairs = ("0,1", "2,3", "4,5")
root = Path("/root/work/filestorage/ckpt/exp003-v03-14b")
procs = []
try:
    for seed, pair in zip(seeds, pairs, strict=True):
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=pair,
                   GSC_FORMAL_PAIR=pair, GSC_FORMAL_SEED=str(seed))
        command = [sys.executable, "-Bu", "long14.py", "--seed", str(seed),
                   "--root", str(root)]
        procs.append(subprocess.Popen(command, env=env, start_new_session=True))
        print("START", seed, pair, procs[-1].pid, flush=True)
    codes = [p.wait() for p in procs]
    if any(code != 0 for code in codes):
        raise SystemExit(max(codes))
finally:
    for process in procs:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
PY
