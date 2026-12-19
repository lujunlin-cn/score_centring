#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export GSC_OPT_SMALL_PAGES=1 GSC_LAYOUT=six
unset ASCEND_RT_VISIBLE_DEVICES EXP002_PAIR GSC_ACCEPT17_SLOT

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

if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--smoke"]):
    raise SystemExit("Usage: bash launch_r5.sh RELEASE_SHA256 [--smoke]")
root = Path.cwd()
expected = sys.argv[1]
index = root / "release.json"
raw = index.read_bytes()
if index.is_symlink() or sha256(raw).hexdigest() != expected:
    raise RuntimeError("R5 release digest mismatch")
manifest = json.loads(raw)
if (manifest["protocol"] != "EXP-002/v1.5" or manifest["revision"] != "r5"
        or manifest["model"] != "Qwen3-1.7B" or not re.fullmatch("[0-9a-f]{40}", manifest["git_sha"])):
    raise RuntimeError("Unexpected R5 identity")
files = manifest["files"]
required = {"launch_r5.sh", "r5.py", "data17.py", "question_table.json", "previous.json"}
if not required.issubset(files) or {p.name for p in root.iterdir()} != set(files) | {"release.json"}:
    raise RuntimeError("Incomplete or unexpected R5 files")
bundle = {}
for name, checksum in files.items():
    path = root / name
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

# npu-smi reports physical IDs. The three workers each select local ordinals.
info = subprocess.check_output(["npu-smi", "info"], timeout=25, text=True)
physical = physical_devices(info, 6)
injected = os.environ.get("ASCEND_VISIBLE_DEVICES", "").strip()
visible = [x.strip() for x in injected.split(",")] if injected else physical
if sorted(visible) != sorted(physical):
    raise RuntimeError(f"Physical device disagreement: allocator={visible}, npu-smi={physical}")
os.environ.update(
    ASCEND_VISIBLE_DEVICES=",".join(visible),
    GSC_R5_RELEASE=expected,
    GSC_R5_COMMIT=manifest["git_sha"],
    GSC_ARM17_BUNDLE=sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
)

runtime = manifest["runtime"]
packages = {name: version(name) for name in runtime["packages"]}
python = platform.python_version()
print("R5_PREFLIGHT", json.dumps(dict(
    host=platform.node(), image_required=runtime["image"], python=python, packages=packages,
    git_sha=manifest["git_sha"], release_sha256=expected, upstream_sha256=base_hash,
    physical_ids=physical, visible=visible, mapping_source="platform" if injected else "npu-smi",
    smoke="--smoke" in sys.argv,
), sort_keys=True), flush=True)
if python != runtime["python"] or packages != runtime["packages"]:
    raise RuntimeError("rlinfra V4 runtime version mismatch")
if not os.path.ismount("/root/work/filestorage"):
    raise RuntimeError("Missing persistent checkpoint mount")
os.execv(sys.executable, [sys.executable, "-Bu", str(root / "r5.py"), *sys.argv[2:]])
PY
