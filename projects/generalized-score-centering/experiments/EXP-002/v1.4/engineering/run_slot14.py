import os
import sys
from pathlib import Path

ROOT = Path("/root/work/filestorage/ckpt/exp002-v14/RUN-005")
CODE = Path("/root/work/filestorage/hajimi2026/exp002-v14-1218/code")
OLD = Path("/root/work/hajimi2026/exp002-v12-1216/r1/code")
CORPUS = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6")
sys.path[:0] = [str(CODE), str(OLD)]
import worker14

slot = int(sys.argv[1])
worker14.run(ROOT, slot, "smoke", stop_after_smoke=os.environ.get("GSC_STOP_AFTER_SMOKE") == "1")
