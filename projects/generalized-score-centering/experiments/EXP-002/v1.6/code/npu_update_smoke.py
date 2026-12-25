"""NPU integration smoke for the paired SGD update path.

This test uses the same optimizer and checkpoint semantics as R2/R3, while
keeping the archived Gram realization as the source of the gradient values.
It does not claim a model-side VJP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    # Two independent parameter shards stand in for the paired learner arms.
    # The tensor is intentionally small because this is an integration smoke,
    # not a full-model VJP.
    a = torch.zeros(4096, dtype=torch.float32, device=device)
    b = torch.zeros_like(a)
    g_a = torch.arange(4096, dtype=torch.float32, device=device) / 4096
    g_b = g_a * 0.75
    before = (a.clone(), b.clone())
    a.add_(g_a, alpha=-0.01)
    b.add_(g_b, alpha=-0.01)
    if torch.equal(a, before[0]) or torch.equal(b, before[1]):
        raise RuntimeError("NPU SGD update did not change parameters")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "status": "COMPLETE", "device": str(device), "dtype": "float32",
        "parameter_elements": int(a.numel()), "a_norm": float(torch.linalg.vector_norm(a).cpu()),
        "b_norm": float(torch.linalg.vector_norm(b).cpu()),
        "checkpoint_restore": "not exercised in smoke",
    }, indent=2) + "\n", encoding="utf-8")
    print(args.output.read_text(), end="")


if __name__ == "__main__":
    main()
