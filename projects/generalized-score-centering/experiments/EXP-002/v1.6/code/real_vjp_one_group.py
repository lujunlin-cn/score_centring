"""One real Qwen3-1.7B paired VJP smoke on the two-card test instance.

This is an engineering receipt. It uses the current local Qwen3-1.7B weights,
not the sealed R16b checkpoint, and therefore cannot be merged into the frozen
R2/R3 statistics without a new execution freeze.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path("/root/work/filestorage/hajimi2026/r16b_code")
JAX_RUNTIME = BASE.parent / "runtime-v14-jax072"
os.environ["EXP002_JAX_ROOT"] = str(JAX_RUNTIME / "jax_cpu")
os.environ["EXP002_LOSSES"] = str(JAX_RUNTIME / "losses.py")
os.environ["OMP_NUM_THREADS"] = "6"
sys.path.insert(0, str(BASE))
sys.path.insert(0, "/root/work/filestorage/hajimi2026")
sys.path.insert(0, "/root/work/r16b-analysis")
sys.path.insert(0, "/root/work/hajimi2026/releases/gsc11-six-6486504be6/code")
sys.path.insert(0, "/root/work/filestorage/hajimi2026/exp002-v14-1218/code")

MODEL = "Qwen3-1.7B"
SEED = 2026121401
DATA = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6")
OUT = Path("/root/work/hajimi2026/r1r4_test/real_vjp_jax_isolated.json")
LABELS = ("L0", "MC6.0", "MC6.1", "C23.0", "C23.1")


def mean_packet_error(gram, method):
    errors = []
    for replica in (0, 1):
        i = LABELS.index(f"{method}.{replica}")
        errors.append(gram[0, 0] + gram[i, i] - 2 * gram[0, i])
    if not np.isfinite(errors).all() or min(errors) < 0:
        raise ArithmeticError("Invalid packet error")
    return float(np.mean(errors))


def main():
    import torch
    import torch_npu  # noqa: F401
    import measure12
    import measure14
    import diag17
    from policy import load
    from runtime11 import draw
    from controller17 import load_confirmation_manifest, render_prompt, seed_questions, auxiliary_key
    from transformers import AutoTokenizer

    if OUT.exists():
        raise FileExistsError(OUT)
    torch.npu.set_device(0)
    torch.set_num_threads(6)
    os.chdir(DATA)
    weights = json.loads((DATA / "data" / "weights.json").read_text())[MODEL]
    tokenizer = AutoTokenizer.from_pretrained(weights["path"], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    manifest = load_confirmation_manifest(Path("/root/work/filestorage/hajimi2026/confirmation_inputs.json"))
    sampler = load(MODEL, 0, learner=False)
    question = None
    trace = None
    parts = None
    prompt = None
    for candidate in seed_questions(manifest, SEED)[:8]:
        prompt = render_prompt(tokenizer, candidate)
        trace, parts = draw(sampler, tokenizer, valid, candidate, prompt, SEED, "probe")
        if len(set(trace["rewards"])) > 1:
            question = candidate
            break
    if question is None:
        raise RuntimeError("no mixed group in first eight real rollouts")
    key = auxiliary_key(SEED, question, trace)
    pairs, lengths = diag17.encode_parts(parts, trace, key)
    learner = load(MODEL, 1, learner=True)
    factors, _ = measure14._coefficients(trace["rewards"], False)
    started = time.perf_counter()
    totals, timing = diag17._measure(learner, prompt, parts, pairs, lengths, factors, LABELS, key)
    elapsed = time.perf_counter() - started
    gram = measure12._gram(totals, LABELS)
    if gram[0, 0] <= 0:
        raise ArithmeticError("Zero L0 reference")
    result = {
        "status": "PARTIAL",
        "smoke_passed": True,
        "author_sha256": hashlib.sha256((JAX_RUNTIME / "losses.py").read_bytes()).hexdigest(),
        "parameters": diag17.PARAMETERS,
        "scope": "real_model_vjp_engineering_smoke",
        "protocol": "EXP-002/v1.6-engineering",
        "model": MODEL,
        "seed": SEED,
        "semantic_id": question["semantic_id"],
        "rewards": trace["rewards"],
        "valid_tokens": trace["valid_tokens"],
        "labels": list(LABELS),
        "gram": gram.tolist(),
        "elapsed_s": elapsed,
        "timing": timing,
        "mc6_l0_mse": mean_packet_error(gram, "MC6"),
        "c23_l0_mse": mean_packet_error(gram, "C23"),
        "checkpoint": "current Qwen3-1.7B weights, no R16b checkpoint",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({"status": result["status"], "elapsed_s": elapsed,
                      "semantic_id": question["semantic_id"],
                      "mc6_l0_mse": result["mc6_l0_mse"], "c23_l0_mse": result["c23_l0_mse"]}, sort_keys=True))


if __name__ == "__main__":
    main()
