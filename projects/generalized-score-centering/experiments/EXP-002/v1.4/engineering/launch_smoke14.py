import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/root/work/filestorage/ckpt/exp002-v14/RUN-005")
CODE = Path("/root/work/filestorage/hajimi2026/exp002-v14-1218/code")
OLD = Path("/root/work/hajimi2026/exp002-v12-1216/r1/code")
CORPUS = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6")
ROOT.mkdir(parents=True, exist_ok=True)
deadline = time.time() + float(os.environ.get("GSC_SMOKE_SECONDS", "3600"))
freeze = {
    "protocol": "EXP-002/v1.4",
    "run": "RUN-001",
    "mode": "smoke",
    "code_root": str(CODE),
    "old_release": str(OLD.parent),
    "seed_slots": [2026121401, 2026121402, 2026121403],
    "pairs": ["0,1", "2,3", "4,5"],
    "deadline_epoch": deadline,
    "jax_root": "/tmp/gsc14-jax-072-a",
    "losses_sha256": "c9094e9663d1770badcfc0327c41aa201e408dd0b868d6656444c4f497b04820",
    "inputs_sha256": "408473434e92b9cc3a337e637e51c0d24c2c066e2c7504b130c7d026efb339a1",
}
import hashlib, json
raw = json.dumps(freeze, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
freeze["freeze_sha256"] = hashlib.sha256(raw).hexdigest()
freeze_path = ROOT / "execution_freeze.json"
if freeze_path.exists():
    existing = json.loads(freeze_path.read_text())
    if existing != freeze:
        raise RuntimeError("Smoke execution freeze already exists with different identity")
else:
    freeze_path.write_text(json.dumps(freeze, sort_keys=True, indent=2) + "\n")
env_base = dict(os.environ, GSC_LAYOUT="six", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
                OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
                EXP002_JAX_ROOT="/tmp/gsc14-jax-072-a",
                EXP002_LOSSES="/root/work/hajimi2026/exp002-v12-1216/tail-check-1217-a/losses.py")
def launch(stop_after, suffix):
    procs = []
    try:
        for slot, pair in enumerate(("0,1", "2,3", "4,5")):
            log = ROOT / f"slot_{slot}_{suffix}.log"
            env = dict(env_base, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair,
                       GSC_DEADLINE=str(deadline))
            if stop_after:
                env["GSC_STOP_AFTER_SMOKE"] = "1"
            command = [sys.executable, "-Bu", str(Path(__file__).with_name("run_slot14.py")), str(slot)]
            handle = log.open("w", encoding="utf-8")
            procs.append((subprocess.Popen(command, cwd=str(CORPUS), env=env,
                                           stdout=handle, stderr=subprocess.STDOUT), handle))
        codes = [proc.wait() for proc, _ in procs]
    finally:
        for _, handle in procs:
            handle.close()
    if codes != [0, 0, 0]:
        raise SystemExit(f"smoke workers failed: {codes}")


launch(True, "initial")
launch(False, "replay")
print("SMOKE_COMPLETE", ROOT)
