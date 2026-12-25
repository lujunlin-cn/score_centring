"""Rebuild the applied updates from the actual FP32 checkpoints, CPU only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import perf_counter, sleep
import uuid

import torch
from safetensors import safe_open


STORAGE = Path("/root/work/filestorage")
MODEL = STORAGE / "models/Qwen3-1.7B"
DATA = STORAGE / "datasets/exp002-countdown-v0.6/data"
ARMS = ("L0", "MC6", "C23")
SEEDS = (2026121401, 2026121402, 2026121403)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_model():
    if sha(DATA / "weights.json") != "5c16d9d026dde271187fb560aabe06d061ed55140e8c59fa4b86d418c291326c":
        raise ValueError("Changed model pin")
    for name, expected in read(DATA / "weights.json")["Qwen3-1.7B"]["sha256"].items():
        if sha(MODEL / name) != expected:
            raise ValueError("Model mismatch")


def checkpoint(folder, arm):
    entry = read(folder / "step.json")["arms"][arm]
    path = folder / (arm + ".pt")
    if sha(path) != entry["checkpoint"]:
        raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    if state["metadata"]["arm"] != arm or state["optimizer"]["state"]:
        raise ValueError("Checkpoint state mismatch")
    return state["master"]


def check_close(actual, expected, name):
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-16):
        raise ArithmeticError(f"{name}: {actual} vs {expected}")


def measure(root, seed, step):
    started = perf_counter()
    folder = root / str(seed) / f"step-{step:02}"
    recorded = read(folder / "step.json")
    parents = root / str(seed) / f"step-{step-1:02}"
    current = {arm: checkpoint(folder, arm) for arm in ARMS}
    if step > 1:
        previous = {arm: checkpoint(parents, arm) for arm in ARMS}
    mapping = read(MODEL / "model.safetensors.index.json")["weight_map"]
    names = list(current["L0"])
    if any(list(weights) != names for weights in current.values()):
        raise ValueError("Changed layout")
    if sum(t.numel() for t in current["L0"].values()) != 1720574976:
        raise ValueError("Incomplete state")
    fp32 = dict.fromkeys(ARMS, 0.)
    fp64 = dict.fromkeys(ARMS, 0.)
    squared = dict.fromkeys(ARMS[1:], 0.)
    trajectory = dict.fromkeys(ARMS[1:], 0.)
    for name in names:
        if step == 1:
            with safe_open(MODEL / mapping[name], framework="pt", device="cpu") as f:
                start = f.get_tensor(name).bfloat16().float()
        for arm in ARMS:
            weight = current[arm][name]
            origin = start if step == 1 else previous[arm][name]
            diff = weight - origin
            fp32[arm] += diff.norm().item() ** 2
            fp64[arm] += torch.linalg.vector_norm(diff, dtype=torch.float64).item() ** 2
            if arm == "L0":
                ref = diff
            else:
                for a, b in zip(diff.flatten().split(2**22), ref.flatten().split(2**22), strict=True):
                    squared[arm] += (a.double()-b.double()).square().sum().item()
                for a, b in zip(weight.flatten().split(2**22),
                                current["L0"][name].flatten().split(2**22), strict=True):
                    trajectory[arm] += (a.double()-b.double()).square().sum().item()
    for arm in ARMS:
        fp32[arm] = math.sqrt(fp32[arm])
        fp64[arm] = math.sqrt(fp64[arm])
        entry = recorded["arms"][arm]
        check_close(fp32[arm], entry["sgd"]["delta_l2"], arm + " FP32 delta")
        if arm != "L0":
            check_close(fp64[arm], entry["update"]["norm"], arm + " FP64 delta")
            check_close(fp64["L0"], entry["update"]["reference_norm"], "L0 FP64 delta")
            check_close(squared[arm], entry["update"]["error2"], arm + " difference")
            check_close(trajectory[arm], entry["trajectory_error2"], arm + " trajectory")
    return dict(seed=seed, step=step, fp32=fp32, fp64=fp64, update_error2=squared,
                trajectory_error2=trajectory, elapsed_s=perf_counter()-started)


def follow(root, pid, start_ticks):
    """Stop at the last verified step, or when the bound controller exits."""
    proofs = root / "proofs"
    proofs.mkdir(exist_ok=True)
    for step in range(1, 5):
        for seed in SEEDS:
            target = proofs / f"{seed}_{step:02}.json"
            if target.exists():
                existing = read(target)
                if (existing["seed"], existing["step"]) != (seed, step):
                    raise ValueError("Unexpected stored verification")
                continue
            marker = root / str(seed) / f"reload-{step:02}.json"
            while not marker.exists():
                proc = Path(f"/proc/{pid}/stat")
                if not proc.exists() or proc.read_text().split()[21] != start_ticks:
                    if marker.exists():
                        break
                    raise RuntimeError("Controller exited before fresh-process verification")
                sleep(45)
            result = measure(root, seed, step)
            result["reload_sha256"] = sha(marker)
            tmp = proofs / f".pending-{uuid.uuid4().hex}"
            tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
            os.link(tmp, target)
            tmp.unlink()
            print(json.dumps(result), flush=True)
    print("Verified 12/12 steps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    parser.add_argument("step", type=int, choices=range(1, 5), nargs="?")
    parser.add_argument("--follow", type=int, metavar="PID")
    parser.add_argument("--start-ticks")
    args = parser.parse_args()
    if not re.fullmatch("(run|smoke)-[0-9]{3}", args.run):
        raise ValueError("Invalid run ID")
    torch.set_num_threads(8)
    verify_model()
    root = STORAGE / "ckpt/exp002-v17-d22" / args.run
    if args.follow and args.start_ticks:
        follow(root, args.follow, args.start_ticks)
    elif args.seed and args.step:
        print(json.dumps(measure(root, args.seed, args.step), allow_nan=False))
    else:
        parser.error("Supply a seed and step, or a controller PID and start ticks")
