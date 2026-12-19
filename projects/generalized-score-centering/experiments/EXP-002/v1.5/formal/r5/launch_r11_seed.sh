#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset ASCEND_RT_VISIBLE_DEVICES EXP002_PAIR

exec python3 -Bu - "$@" <<'PY'
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

if len(sys.argv) < 3:
    raise SystemExit("Usage: bash launch_r11_seed.sh RELEASE_SHA256 SEED [r5.py options]")
expected, seed = sys.argv[1], sys.argv[2]
if not re.fullmatch(r"[0-9a-f]{64}", expected) or not re.fullmatch(r"20[0-9]{8}", seed):
    raise SystemExit("Invalid release digest or seed")
release_root = Path.cwd()
index = release_root / "release.json"
raw = index.read_bytes()
if index.is_symlink() or sha256(raw).hexdigest() != expected:
    raise RuntimeError("R7 release digest mismatch")
manifest = json.loads(raw)
if (manifest["protocol"] != "EXP-002/v1.5" or manifest["revision"] != "r11"
        or manifest["model"] != "Qwen3-1.7B" or not re.fullmatch("[0-9a-f]{40}", manifest["git_sha"])):
    raise RuntimeError("Unexpected R7 identity")
files = manifest["files"]
required = {"launch_r11_seed.sh", "r5.py", "data17.py", "question_table.json", "previous.json"}
if not required.issubset(files) or {p.name for p in release_root.iterdir()} != set(files) | {"release.json"}:
    raise RuntimeError("Incomplete or unexpected R7 files")
bundle = {}
for name, checksum in files.items():
    path = release_root / name
    if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest() != checksum:
        raise RuntimeError(f"Changed release member {name}")
    if name.endswith(".py") or name == "previous.json":
        bundle[name] = path.read_text(encoding="utf-8")

base = Path("/root/work/hajimi2026/releases/gsc11-six-6486504be6")
base_hash = sha256((base / "release.json").read_bytes()).hexdigest()
if base_hash != manifest["upstream_release_sha256"]:
    raise RuntimeError("Upstream release digest mismatch")
sys.path.insert(0, str(base / "code"))
from job11 import physical_devices, verify_release
verify_release(base)

info = subprocess.check_output(["npu-smi", "info"], timeout=25, text=True)
physical = physical_devices(info, 2)
injected = os.environ.get("ASCEND_VISIBLE_DEVICES", "").strip()
visible = [x.strip() for x in injected.split(",")] if injected else physical
if sorted(visible) != sorted(physical):
    raise RuntimeError(f"Physical device disagreement: allocator={visible}, npu-smi={physical}")
logical_pair = os.environ.get("GSC_R5_LOGICAL_PAIR", "0,1")
if logical_pair != "0,1":
    raise RuntimeError("Each split seed task must expose local logical pair 0,1")
os.environ.update(
    ASCEND_VISIBLE_DEVICES=",".join(visible),
    GSC_R5_LOGICAL_PAIR=logical_pair,
    GSC_R5_RELEASE=expected,
    GSC_R5_COMMIT=manifest["git_sha"],
    GSC_ARM17_BUNDLE=sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
)
runtime = manifest["runtime"]
packages = {name: version(name) for name in runtime["packages"]}
print("R7_SEED_PREFLIGHT", json.dumps(dict(
    host=platform.node(), seed=seed, image_required=runtime["image"],
    python=platform.python_version(), packages=packages,
    git_sha=manifest["git_sha"], release_sha256=expected,
    upstream_sha256=base_hash, physical_ids=physical, visible=visible,
    logical_pair=logical_pair, mapping_source="platform" if injected else "npu-smi",
), sort_keys=True), flush=True)
if platform.python_version() != runtime["python"] or packages != runtime["packages"]:
    raise RuntimeError("rlinfra V4 runtime version mismatch")
if not os.path.ismount("/root/work/filestorage"):
    raise RuntimeError("Missing persistent checkpoint mount")
os.chdir("/root/work/filestorage/datasets/exp002-countdown-v0.6")
os.execv(sys.executable, [sys.executable, "-Bu", str(release_root / "r5.py"), seed, *sys.argv[3:]])
PY
