import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("/root/work/filestorage/ckpt/exp002-v14/RUN-001")
CODE = Path("/root/work/filestorage/hajimi2026/exp002-v14-1218/code")
OLD = Path("/root/work/hajimi2026/exp002-v12-1216/r1/code")
ROOT.mkdir(parents=True, exist_ok=True)
freeze = {
    "protocol": "EXP-002/v1.4",
    "run": "RUN-001",
    "mode": "smoke",
    "code_root": str(CODE),
    "old_release": str(OLD.parent),
    "seed_slots": [2026121401, 2026121402, 2026121403],
    "pairs": ["0,1", "2,3", "4,5"],
}
import hashlib, json
raw = json.dumps(freeze, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
freeze["freeze_sha256"] = hashlib.sha256(raw).hexdigest()
(ROOT / "execution_freeze.json").write_text(json.dumps(freeze, sort_keys=True, indent=2) + "\n")
env_base = dict(os.environ, GSC_LAYOUT="six", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
                OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
                EXP002_JAX_ROOT="/tmp/gsc14-jax-072-a",
                EXP002_LOSSES="/root/work/hajimi2026/exp002-v12-1216/tail-check-1217-a/losses.py")
procs = []
logs = []
try:
    for slot, pair in enumerate(("0,1", "2,3", "4,5")):
        log = ROOT / f"slot_{slot}.log"
        logs.append(log)
        env = dict(env_base, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair)
        command = [sys.executable, "-Bu", str(Path(__file__).with_name("run_slot14.py")), str(slot)]
        handle = log.open("w", encoding="utf-8")
        procs.append((subprocess.Popen(command, cwd=str(CODE.parent), env=env,
                                       stdout=handle, stderr=subprocess.STDOUT), handle))
    codes = [proc.wait() for proc, _ in procs]
finally:
    for _, handle in procs:
        handle.close()
if codes != [0, 0, 0]:
    raise SystemExit(f"smoke workers failed: {codes}")
print("SMOKE_COMPLETE", ROOT)
