"""Replay the sealed R16 first update in a fresh process without step two."""
from pathlib import Path
import os
import shutil
import subprocess
import sys


RELEASE = Path("/root/work/hajimi2026/releases/gsc-v16-r16-split")
RECOVER_RELEASE = Path("/root/work/hajimi2026/releases/gsc-v16-r16-recover")
ROOT = Path("/root/work/filestorage/ckpt/exp002-v16-smoke")
SEED = "2026121401"

if RECOVER_RELEASE.exists():
    raise SystemExit(f"recovery release exists: {RECOVER_RELEASE}")
if not (ROOT / "Qwen3-1.7B" / SEED / "recovery_step_01.json").exists():
    raise SystemExit("sealed smoke checkpoint is missing")

shutil.copytree(RELEASE, RECOVER_RELEASE)
r5 = RECOVER_RELEASE / "r5.py"
text = r5.read_text(encoding="utf-8")
if "UPDATES = 32" not in text:
    raise SystemExit("R16 update constant missing")
r5.write_text(text.replace("UPDATES = 32", "UPDATES = 1", 1),
              encoding="utf-8")

os.chdir("/root/work/filestorage/datasets/exp002-countdown-v0.6")
cmd = [sys.executable, "-B", str(r5), SEED, "--root", str(ROOT)]
print("RECOVERY_COMMAND", cmd, flush=True)
subprocess.run(cmd, check=True)
print("RECOVERY_COMPLETE", ROOT, flush=True)
