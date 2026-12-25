"""Export training receipts, verified checkpoints stay on the persistent volume."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile


BASE = Path("/root/work/filestorage/ckpt/exp002-v17-d22")
DEST = Path("/root/work/hajimi2026/r1r4_test")
SEEDS = (2026121401, 2026121402, 2026121403)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def collect(root, stage):
    identity = read(root / "identity.json")
    engineering = stage == "smoke"
    if engineering != root.name.startswith("smoke-"):
        raise ValueError("Unexpected run type")
    seeds = SEEDS[:1] if engineering else SEEDS
    steps = 4 if stage == "full" else 1
    gate = "smoke.json" if engineering else "r2.json"
    if read(root / gate) != dict(passed=True, seeds=list(seeds), steps=1):
        raise ValueError("Missing first-step reload gate")
    files = [root / "identity.json", root / gate]
    for seed in seeds:
        parent = None
        folder = root / str(seed)
        for step in range(1, steps + 1):
            here = folder / f"step-{step:02}"
            seal = read(here / "seal.json")
            if (seal["seed"], seal["step"], seal["experiment"], seal["parent"]) != (
                    seed, step, digest(identity), parent):
                raise ValueError("Broken parent chain")
            parent = digest(seal)
            marker = folder / f"reload-{step:02}.json"
            if read(marker) != dict(seed=seed, step=step, seal=parent, arms=identity["arms"], verified=True):
                raise ValueError("Invalid restore")
            step_data = read(here / "step.json")
            if len(list(here.glob("group-*/receipt.json"))) != 8:
                raise ValueError("Incomplete batch")
            for arm in identity["arms"]:
                entry = step_data["arms"][arm]
                checkpoint = here / (arm + ".pt")
                if (entry["checkpoint"] != seal["files"][checkpoint.name] or
                        checkpoint.stat().st_size < 4 * identity["parameters"]):
                    raise ValueError("Checkpoint inventory mismatch")
            for name, expected in seal["files"].items():
                path = here / name
                if path.is_symlink() or not path.resolve().is_relative_to(here.resolve()):
                    raise ValueError("Unexpected seal path")
                if path.suffix == ".pt":
                    continue
                if sha(path) != expected:
                    raise ValueError(f"Changed evidence {name}")
                files.append(path)
            files.extend([here / "seal.json", marker])
            if not engineering:
                proof = root / "proofs" / f"{seed}_{step:02}.json"
                if read(proof)["reload_sha256"] != sha(marker):
                    raise ValueError("Displacement check has a different restore receipt")
                files.append(proof)
    if stage == "full":
        end = read(root / "complete.json")
        if (end["status"], end["steps"], end["arms"], end["metrics_sha256"]) != (
                "COMPLETE", 12, 36, sha(root / "metrics.csv")):
            raise ValueError("Missing or invalid terminal seal")
        files.extend([root / "complete.json", root / "metrics.csv"])
    files.extend(sorted((root / "logs").glob("*.log")) if stage != "r2"
                 else sorted((root / "logs").glob("*-1-*.log")))
    return files


def export(root, stage):
    paths = collect(root, stage)
    target = DEST / f"d22-{root.name}-{stage}.tar.gz"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=DEST) as folder:
            archive = Path(folder) / target.name
            with tarfile.open(archive, "w:gz", compresslevel=4) as stream:
                for path in paths:
                    stream.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
            os.link(archive, target)
    print(json.dumps(dict(path=str(target), bytes=target.stat().st_size, sha256=sha(target),
                          files=len(paths), scope=stage)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("stage", choices=("smoke", "r2", "full"))
    args = parser.parse_args()
    if not re.fullmatch("(smoke|run)-[0-9]{3}", args.run):
        raise ValueError("Invalid run")
    export(BASE / args.run, args.stage)
