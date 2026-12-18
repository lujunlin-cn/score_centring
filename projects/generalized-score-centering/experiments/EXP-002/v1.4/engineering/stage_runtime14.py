"""Preserve the isolated JAX runtime and pinned author code on the project share."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

PROJECT = Path("/root/work/filestorage/hajimi2026")
RUNTIME = PROJECT / "runtime-v14-jax072"
BASE = Path("/root/work/hajimi2026/exp002-v12-1216")
LOSSES = BASE / "tail-check-1217-a/losses.py"
JAX = Path("/tmp/gsc14-jax-072-a")


def inventory(folder):
    files = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Runtime symlink {p}")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            with p.open("rb") as f:
                files[p.relative_to(folder).as_posix()] = file_digest(f, "sha256").hexdigest()
    return files


def stage():
    if sha256(LOSSES.read_bytes()).hexdigest() != "c9094e9663d1770badcfc0327c41aa201e408dd0b868d6656444c4f497b04820":
        raise ValueError("Author file differs")
    if not RUNTIME.exists():
        temp = PROJECT / f"runtime-v14-{uuid.uuid4().hex}"
        shutil.copytree(JAX, temp / "jax_cpu", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(LOSSES, temp / "losses.py")
        files = inventory(temp)
        if not all("jax_cpu/" + s + "/__init__.py" in files for s in ("jax", "jaxlib")):
            raise ValueError("Incomplete JAX installation")
        if inventory(JAX) != {k[8:]: v for k, v in files.items() if k.startswith("jax_cpu/")}:
            raise ValueError("JAX staging mismatch")
        (temp / "runtime.json").write_text(json.dumps(files, sort_keys=True) + "\n")
        temp.rename(RUNTIME)
    index = RUNTIME / "runtime.json"
    expected = json.loads(index.read_bytes())
    actual = inventory(RUNTIME)
    pin = actual.pop("runtime.json")
    if actual != expected:
        raise ValueError("Runtime changed")
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(RUNTIME / "jax_cpu"))
    import jax
    import jaxlib
    if jax.__version__ != "0.7.2" or jax.default_backend() != "cpu":
        raise ValueError("Wrong runtime")
    print(json.dumps(dict(runtime=pin, files=len(actual), jax=jax.__version__, jaxlib=jaxlib.__version__,
                          backend=jax.default_backend(), workspace_mount=os.path.ismount("/root/work"),
                          storage_mount=os.path.ismount("/root/work/filestorage"),
                          releases=[(str(p), sha256(p.read_bytes()).hexdigest()) for p in (
                              BASE / "r1/release.json",
                              Path("/root/work/hajimi2026/releases/gsc11-six-6486504be6/release.json")
                          ) if p.is_file()])))


if __name__ == "__main__":
    stage()
