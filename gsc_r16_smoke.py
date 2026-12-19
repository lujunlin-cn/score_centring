"""Run exactly one R16 update in an isolated checkpoint root on a real NPU."""
from pathlib import Path
import os
import shutil
import subprocess
import sys


RELEASE = Path("/root/work/hajimi2026/releases/gsc-v16-r16-split")
SMOKE_RELEASE = Path("/root/work/hajimi2026/releases/gsc-v16-r16-smoke")
ROOT = Path("/root/work/filestorage/ckpt/exp002-v16-smoke")
SEED = "2026121401"

if SMOKE_RELEASE.exists():
    raise SystemExit(f"smoke release exists: {SMOKE_RELEASE}")
if ROOT.exists():
    raise SystemExit(f"smoke checkpoint root exists: {ROOT}")

shutil.copytree(RELEASE, SMOKE_RELEASE)
r5 = SMOKE_RELEASE / "r5.py"
text = r5.read_text(encoding="utf-8")
old = "UPDATES = 32"
if old not in text:
    raise SystemExit("R16 update constant missing")
r5.write_text(text.replace(old, "UPDATES = 1", 1), encoding="utf-8")

cmd = [sys.executable, "-B", str(r5), SEED, "--root", str(ROOT)]
print("SMOKE_COMMAND", cmd, flush=True)
os.chdir("/root/work/filestorage/datasets/exp002-countdown-v0.6")
subprocess.run(cmd, check=True)
print("SMOKE_COMPLETE", ROOT, flush=True)
