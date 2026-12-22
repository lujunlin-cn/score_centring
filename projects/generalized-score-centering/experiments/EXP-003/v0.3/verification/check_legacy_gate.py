"""CPU-only audit of the legacy 14B one-step checkpoint.

This is an evidence checker for the old test-step1l receipt.  It never imports
torch_npu and never touches an NPU.  The old checkpoint's ``rng_state`` is
reported as a placeholder, so this audit cannot upgrade the old run to a fresh
process recovery PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

import torch
from safetensors import safe_open


ROOT = Path("/root/work/filestorage/ckpt/exp003-v03-test-step1l/2026121401")
MODEL = Path("/root/work/filestorage/models/Qwen3-14B")
OUTPUT = Path("/root/work/hajimi2026/legacy_gate14/legacy_reload.json")
PARAMETERS = 14_768_307_200
TENSORS = 443


def read(path: Path):
    return json.loads(path.read_bytes())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_digest_hex_json(master: dict[str, torch.Tensor]) -> str:
    """Reproduce the old update receipt's JSON-hex digest without one huge string."""
    h = hashlib.sha256()
    h.update(b"{")
    names = sorted(master)
    for index, name in enumerate(names):
        if index:
            h.update(b",")
        h.update(json.dumps(name, ensure_ascii=False, separators=(",", ":")).encode())
        h.update(b":\"")
        value = master[name].detach().cpu().contiguous().view(torch.uint8).numpy()
        view = memoryview(value).cast("B")
        for start in range(0, len(view), 1 << 20):
            h.update(view[start:start + (1 << 20)].tobytes().hex().encode())
        h.update(b"\"")
    h.update(b"}")
    return h.hexdigest()


def count_bf16_delta_and_norm(master: dict[str, torch.Tensor], original: dict[str, torch.Tensor]):
    changed = 0
    squared = 0.0
    fp32_squared = 0.0
    for name, value in master.items():
        ref = original[name]
        if value.dtype != torch.float32 or ref.dtype != torch.bfloat16:
            raise ValueError(f"dtype mismatch {name}")
        flat = value.detach().cpu().float().reshape(-1)
        target = ref.detach().cpu().float().reshape(-1)
        if flat.numel() != target.numel():
            raise ValueError(f"shape mismatch {name}")
        fp32_squared += (flat - target).norm().item() ** 2
        for begin in range(0, flat.numel(), 1 << 20):
            end = min(begin + (1 << 20), flat.numel())
            a = flat[begin:end]
            b = target[begin:end]
            squared += float((a - b).double().square().sum().item())
            changed += int((a.bfloat16() != b.bfloat16()).sum().item())
    return math.sqrt(squared), changed, fp32_squared


def load_stage_originals(names: list[str]) -> dict[str, torch.Tensor]:
    index = read(MODEL / "model.safetensors.index.json")["weight_map"]
    result = {}
    groups: dict[str, list[str]] = {}
    for key in names:
        groups.setdefault(index[key], []).append(key)
    for part, rows in groups.items():
        with safe_open(MODEL / part, framework="pt", device="cpu") as source:
            for key in rows:
                result[key] = source.get_tensor(key)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--compare", type=Path, help="R4 seed folder for independent byte comparison")
    args = parser.parse_args()
    started = time.time()
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    step = ROOT / "steps" / "step_01"
    checkpoint = ROOT / "checkpoints" / "step_01"
    receipt = read(checkpoint / "checkpoint.json")
    update = read(step / "update.json")
    complete = read(step / "complete.json")
    identity = read(ROOT / "identity.json")
    rows = []
    total_parameters = 0
    total_tensors = 0
    all_master_digest = {}
    total_delta_sq = 0.0
    reference_delta_sq = 0.0
    total_bf16_changes = 0
    optimizer_checks = []
    rng_placeholders = []
    if len(receipt["files"]) != 4 or complete["checkpoint"] != receipt:
        raise ValueError("Incomplete or mismatched checkpoint")
    seen = set()
    for stage, record in enumerate(receipt["files"]):
        if record["stage"] != stage or record["path"] != f"A_{stage:03d}.pt":
            raise ValueError("Invalid checkpoint order")
        path = checkpoint / record["path"]
        actual = sha256(path)
        if actual != record["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        master = payload["master"]
        names = list(master)
        if payload.get("arm") != "A" or payload.get("rank") != stage:
            raise ValueError(f"Checkpoint rank mismatch: {path}")
        if payload.get("binding") != receipt["binding"]:
            raise ValueError(f"Checkpoint binding mismatch: {path}")
        if payload.get("optimizer", {}).get("state") != {}:
            raise ValueError(f"Non-stateless SGD state: {path}")
        group = payload["optimizer"]["param_groups"][0]
        optimizer_ok = (group.get("lr") == 0.01 and group.get("momentum") == 0
                        and group.get("weight_decay") == 0 and group.get("nesterov") is False)
        optimizer_checks.append(optimizer_ok)
        rng_placeholders.append(payload.get("rng_state"))
        if any(value.dtype != torch.float32 or value.device.type != "cpu"
               for value in master.values()):
            raise ValueError(f"Non-CPU-FP32 master: {path}")
        params = sum(value.numel() for value in master.values())
        total_parameters += params
        total_tensors += len(master)
        all_master_digest[stage] = tensor_digest_hex_json(master)
        if seen.intersection(names) or params != record["numel"]:
            raise ValueError("Duplicate keys or changed stage size")
        seen.update(names)
        original = load_stage_originals(names)
        delta, changed, reference_sq = count_bf16_delta_and_norm(master, original)
        reference_delta_sq += reference_sq
        stored = hashlib.sha256()
        for name, value in master.items():
            stored.update(name.encode())
            stored.update(memoryview(value.detach().view(torch.uint8).numpy()).cast("B"))
        if args.compare:
            ref = read(args.compare / "steps/step_01/update.json")["state"][stage]["master_sha256"]
            if stored.hexdigest() != ref:
                raise ValueError(f"Stage {stage} FP32 master differs across runs")
        del original
        total_delta_sq += delta * delta
        total_bf16_changes += changed
        rows.append({"stage": stage, "path": str(path), "sha256": actual,
                     "parameters": params, "tensors": len(master),
                     "master_sha256_legacy": all_master_digest[stage],
                     "master_sha256_receipt": update["state"][stage]["master_sha256"],
                     "master_digest_match": all_master_digest[stage] == update["state"][stage]["master_sha256"],
                     "delta_l2_stage": delta, "bf16_changes_stage": changed,
                     "master_sha256": stored.hexdigest(), "optimizer_ok": optimizer_ok})

        print("LEGACY_STAGE", stage, json.dumps(rows[-1]), flush=True)
    print(json.dumps(dict(numel=total_parameters, tensors=total_tensors, changed=total_bf16_changes,
                          reported=update["delta_l2"], fp32=math.sqrt(reference_delta_sq),
                          fp64=math.sqrt(total_delta_sq), optimizer=all(optimizer_checks),
                          name_count=len(seen), missing=sorted(set(read(MODEL / "model.safetensors.index.json")["weight_map"])-seen))),
          flush=True)
    if (total_parameters != PARAMETERS or total_tensors != TENSORS or
            set(read(MODEL / "model.safetensors.index.json")["weight_map"]) != seen or
            not all(optimizer_checks) or not all(row["master_digest_match"] for row in rows) or
            total_bf16_changes != update["bf16_changes"] or
            not math.isclose(math.sqrt(total_delta_sq), update["delta_l2"], rel_tol=1e-3)):
        raise ValueError("Legacy checkpoint failed independent validation")
    groups = [read(path) for path in sorted(step.glob("group_*.json"))]
    reward_sum = sum(sum(group["rewards"]) for group in groups)
    mixed = sum(len(set(group["rewards"])) > 1 for group in groups)
    valid_tokens = sum(group["valid_tokens"] for group in groups)
    parity = max(row["parity"]["max_error"] for row in read(step / "forward_3.json"))
    result = {
        "protocol": "EXP-003/v0.3",
        "status": "PARTIAL_ENGINEERING_GATE",
        "model": "Qwen3-14B",
        "seed": 2026121401,
        "identity": identity,
        "receipt": {"checkpoint_binding": receipt["binding"], "checkpoint": receipt,
                     "step_complete": complete},
        "checks": {
            "checkpoint_files_hash": all(row["sha256"] == receipt["files"][i]["sha256"]
                                         for i, row in enumerate(rows)),
            "optimizer_all_stateless_sgd": all(optimizer_checks),
            "parameter_total": total_parameters,
            "tensor_total": total_tensors,
            "parameter_total_expected": 14_768_307_200,
            "tensor_total_expected": 443,
            "gradient_receipts_all_four": all((step / f"back_{i}.json").is_file() for i in range(4)),
            "probability_parity_max_error": parity,
            "probability_parity_passed": parity <= 2e-6,
            "groups": len(groups),
            "responses": sum(len(group["rewards"]) for group in groups),
            "reward_correct": reward_sum,
            "mixed_groups": mixed,
            "valid_tokens": valid_tokens,
            "update_gradient_norm": update["norm"],
            "update_delta_l2": update["delta_l2"],
            "update_bf16_changes": update["bf16_changes"],
            "recomputed_delta_l2": math.sqrt(total_delta_sq),
            "fp32_reduction_delta_l2": math.sqrt(reference_delta_sq),
            "matched_r4_path": str(args.compare) if args.compare else None,
            "recomputed_bf16_changes": total_bf16_changes,
            "delta_close_to_update": abs(math.sqrt(total_delta_sq) - update["delta_l2"]) < 1e-4,
            "legacy_master_digests": rows,
        },
        "rng": {"checkpoint_rng_state": rng_placeholders,
                "is_placeholder": all(item == {"python": "1"} for item in rng_placeholders),
                "raw_trace_streams_present": all(len(group["rng"]["streams"]) == 4 for group in groups),
                "raw_trace_rng_is_native_receipt": True},
        "limitations": [
            "Legacy checkpoint rng_state is the placeholder {'python':'1'}, so this audit does not prove fresh-process recovery.",
            "Raw rollout traces contain native NPU stream start/end receipts and were not regenerated by this CPU-only audit.",
            "The legacy checkpoint was produced before state14 strict recovery integration and is retained as partial engineering evidence.",
        ],
        "host": {"hostname": platform.node(), "python": platform.python_version(),
                 "torch": torch.__version__, "elapsed_s": time.time() - started},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.out), "status": result["status"],
                      "parameters": total_parameters, "tensors": total_tensors,
                      "delta_l2": result["checks"]["recomputed_delta_l2"],
                      "bf16_changes": total_bf16_changes}, sort_keys=True))


if __name__ == "__main__":
    main()
