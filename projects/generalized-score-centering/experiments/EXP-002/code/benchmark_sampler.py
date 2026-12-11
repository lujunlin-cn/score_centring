"""Compare baseline and reduced-sync sampling on one frozen training group."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import time

import torch
import torch_npu
from transformers import AutoTokenizer

import policy as optimized
from countdown_data import hash_file, read_rows, stable_seed, write_json


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("baseline_policy", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def baseline_trace(group, baseline):
    hashes = [baseline.tensor_hash(group.behavior[:len(tokens), lane])
              for lane, tokens in enumerate(group.tokens)]
    return {**group.trace, "q_sha256": hashes}


def optimized_trace(group):
    return {**group.trace, "q_sha256": optimized.probability_hashes(group)}


def measure(sample, trace, model, tokenizer, row, seed):
    torch.npu.synchronize(0)
    started = time.perf_counter()
    group = sample(model, tokenizer, row, seed)
    torch.npu.synchronize(0)
    sampled = time.perf_counter()
    result = trace(group)
    torch.npu.synchronize(0)
    finished = time.perf_counter()
    timings = {"sampling_seconds": sampled - started,
               "hash_seconds": finished - sampled,
               "total_seconds": finished - started,
               "max_row_sum_error": group.trace["sampler_max_row_sum_error"]}
    del group
    return result, timings


def run(args):
    if hash_file(args.baseline_policy) != args.baseline_policy_sha256:
        raise RuntimeError("Baseline policy file does not match the pinned source hash")
    baseline = load_baseline(args.baseline_policy)
    path = args.model_path
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer._exp002_valid_ids = set(tokenizer.get_vocab().values())
    rows = read_rows(args.dataset / "train_0.8B.jsonl")
    seed = args.seed
    order = random.Random(stable_seed(seed, "schedule")).sample(rows, 512)
    row = order[0]
    rollout_seed = stable_seed(seed, "training-rollout", 1, row["semantic_id"])
    model = baseline.open_model(path, baseline.SAMPLER).requires_grad_(False)
    smoke = json.loads(args.smoke_result.read_text(encoding="utf-8"))
    expected = smoke["formal_sampler_regression"]

    records = {"baseline": [], "optimized": []}
    for repeat in range(args.repeats):
        old, old_timing = measure(baseline.sample_group,
                                  lambda group: baseline_trace(group, baseline),
                                  model, tokenizer, row, rollout_seed)
        new, new_timing = measure(optimized.sample_group, optimized_trace,
                                  model, tokenizer, row, rollout_seed)
        if old != expected or new != expected:
            raise RuntimeError(f"Frozen first-group replay mismatch at repeat {repeat + 1}")
        records["baseline"].append(old_timing)
        records["optimized"].append(new_timing)
        print(json.dumps({"repeat": repeat + 1, "baseline": old_timing,
                          "optimized": new_timing}, sort_keys=True), flush=True)

    means = {name: statistics.mean(item["total_seconds"] for item in values)
             for name, values in records.items()}
    result = {"status": "PASS", "baseline_commit": args.baseline_commit,
              "baseline_policy_sha256": args.baseline_policy_sha256,
              "candidate_commit": args.candidate_commit,
              "semantic_id": row["semantic_id"], "seed": rollout_seed,
              "response_lengths": [len(item["tokens"]) for item in expected["outcomes"]],
              "repeats": records, "mean_total_seconds": means,
              "speedup": means["baseline"] / means["optimized"],
              "trace_equal_to_baseline_smoke": True}
    write_json(args.output, result)
    print(json.dumps({"result": str(args.output), "speedup": result["speedup"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-policy", type=Path, required=True)
    parser.add_argument("--baseline-commit", required=True)
    parser.add_argument("--baseline-policy-sha256", required=True)
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--smoke-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026121102)
    parser.add_argument("--repeats", type=int, default=2)
    run(parser.parse_args())
