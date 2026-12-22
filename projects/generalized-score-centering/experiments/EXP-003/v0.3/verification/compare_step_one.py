"""Compare named CPU masters of the first 14B update across recorded executions."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(root, stage):
    checkpoint = root / "checkpoints/step_01"
    receipt = read(checkpoint / "checkpoint.json")
    record = receipt["files"][stage]
    path = checkpoint / f"A_{stage:03d}.pt"
    if record["stage"] != stage or record["path"] != path.name or sha(path) != record["sha256"]:
        raise ValueError(f"Checkpoint member mismatch at {path}")
    payload = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    if payload["binding"] != receipt["binding"] or payload["arm"] != "A" or payload["rank"] != stage:
        raise ValueError(f"Invalid checkpoint identity at {path}")
    master = payload["master"]
    if sum(t.numel() for t in master.values()) != record["numel"]:
        raise ValueError(f"Incorrect size for stage {stage}")
    return master


def digest(master):
    result = hashlib.sha256()
    for name, tensor in master.items():
        result.update(name.encode())
        result.update(memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B"))
    return result.hexdigest()


def differences(reference, other):
    if list(reference) != list(other):
        raise ValueError("Parameter order mismatch")
    changes = []
    for name, left in reference.items():
        right = other[name]
        if left.shape != right.shape or left.dtype != torch.float32 or right.dtype != torch.float32:
            raise ValueError(f"Changed shape or dtype for {name}")
        if torch.equal(left.view(torch.int32), right.view(torch.int32)):
            continue
        bits = numerical = projected = 0
        l2_squared = maximum = 0.0
        touched_rows = set()
        width = left.shape[-1]
        for start in range(0, left.numel(), 1 << 20):
            a = left.view(-1)[start:start + (1 << 20)]
            b = right.view(-1)[start:start + (1 << 20)]
            different = a.view(torch.int32) != b.view(torch.int32)
            indices = torch.nonzero(different).flatten()
            if not indices.numel():
                continue
            touched_rows.update(((indices + start) // width).unique().tolist())
            a, b = a[indices], b[indices]
            bits += indices.numel()
            numerical += (a != b).sum().item()
            projected += (a.bfloat16().view(torch.int16) != b.bfloat16().view(torch.int16)).sum().item()
            delta = a.double() - b.double()
            maximum = max(maximum, delta.abs().max().item())
            l2_squared += delta.square().sum().item()
        changes.append(dict(name=name, different_bits_at_elements=bits, numerical_elements=numerical,
                            bf16_elements=projected, max_abs=maximum, l2=l2_squared ** 0.5,
                            changed_rows=len(touched_rows), first_rows=sorted(touched_rows)[:10]))
    return changes


def step_info(root):
    step = root / "steps/step_01"
    update = read(step / "update.json")
    traces = [read(step / f"group_{index:02d}.json") for index in range(8)]
    raw = json.dumps(traces, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != read(step / "draw.json")["trace_sha256"]:
        raise ValueError("Unbound trace")
    return dict(trace=checksum, norm=update["norm"], delta_l2=update["delta_l2"],
                bf16_changes=update["bf16_changes"],
                gradient_hashes=[read(step / f"back_{stage}.json")["grad_sha256"] for stage in range(4)],
                master_hashes=[row["master_sha256"] for row in update["state"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--formal", required=True, type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    roots = dict(gate=args.gate, formal=args.formal)
    if args.legacy:
        roots["legacy"] = args.legacy
    info = {name: step_info(root) for name, root in roots.items()}
    if len({row["trace"] for row in info.values()}) != 1:
        raise ValueError("Distinct rollout histories")
    rows = []
    for stage in range(4):
        reference = load(args.gate, stage)
        ref_sha = digest(reference)
        if ref_sha != info["gate"]["master_hashes"][stage]:
            raise ValueError(f"Gate master mismatch for stage {stage}")
        for label, root in roots.items():
            if label == "gate":
                continue
            other = load(root, stage)
            actual = digest(other)
            # Legacy recorded a JSON-hex digest. Compare its actual tensors by name.
            if label == "formal" and actual != info[label]["master_hashes"][stage]:
                raise ValueError(f"Formal master mismatch for stage {stage}")
            changes = [] if actual == ref_sha else differences(reference, other)
            result = dict(run=label, stage=stage, master_sha256=actual, tensors=len(other),
                          parameters=sum(t.numel() for t in other.values()),
                          equal=actual == ref_sha, changes=changes)
            print(json.dumps(result, allow_nan=False), flush=True)
            rows.append(result)
            del other
        del reference
    report = dict(checked_at=datetime.now(timezone.utc).isoformat(), info=info, rows=rows,
                  roots={label: str(root) for label, root in roots.items()})
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
