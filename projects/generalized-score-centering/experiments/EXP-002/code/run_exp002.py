"""Execute one frozen EXP-002 model/seed case or its integrated engineering smoke."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
from importlib import metadata
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
import torch_npu
import transformers
from transformers import AutoTokenizer

from countdown_data import digest, encode, hash_file, read_rows, stable_seed, write_json
from diagnostics import group_trace, run_diagnostics
from policy import (
    GROUP_SIZE,
    LEARNER,
    PROMPTS_PER_STEP,
    RESPONSE_LIMIT,
    SAMPLER,
    SEEDS,
    UPDATES,
    Learner,
    RolloutGroup,
    open_model,
    restore_weights,
    sample_group,
    save_tensor_state,
    save_weights,
    selected_objective,
    sequence_logits,
    tensor_hash,
)

CODE_DIR = Path(__file__).resolve().parent
OPTIMIZATION_CODE = CODE_DIR / "optimization" / "code"
if not OPTIMIZATION_CODE.is_dir():
    OPTIMIZATION_CODE = CODE_DIR.parent / "optimization" / "code"
sys.path.insert(0, str(OPTIMIZATION_CODE))
from vllm_probability_capture import VllmRolloutSampler


STORAGE = Path("/root/work/filestorage")
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
EXPECTED_CHECKPOINT = {
    "0.8B": "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c",
    "2B": "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d",
}


def log_row(handle, data):
    handle.write(encode(data) + b"\n")


def iso_now():
    return datetime.now(timezone.utc).isoformat()


def load_data(dataset, size):
    manifest_path = dataset / f"prompt_manifest_{size}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = []
    for split in ("train", "test"):
        path = dataset / f"{split}_{size}.jsonl"
        if hash_file(path) != manifest["prompt_hashes"][split]:
            raise RuntimeError(f"Prompt file hash mismatch: {path}")
        rows = read_rows(path)
        if len(rows) != {"train": 20000, "test": 1000}[split]:
            raise RuntimeError(f"Unexpected data count for {split}")
        result.append(rows)
    return result


def save_resume(path, learners, completed, schedule_sha, model_sha):
    required_bytes = sum(p.numel() * 12 for learner in learners for p in learner.masters) + 2 ** 26
    return save_tensor_state(path, {"step": completed, "schedule_sha": schedule_sha,
                                   "model_sha": model_sha, "arms": {l.arm: l.state_dict() for l in learners}},
                             required_bytes)


def restore_resume(path, learners, schedule_sha, model_sha):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["schedule_sha"] != schedule_sha or saved["model_sha"] != model_sha:
        raise RuntimeError("Recovery state does not match the frozen model and prompt schedule")
    for learner in learners:
        learner.restore(saved["arms"][learner.arm])
    return saved["step"]


def smoke_full_length(sampler, learner, row):
    rng = random.Random(4242)
    tokens = [rng.choice(row["input_ids"]) for _ in range(1536)]
    fixture = {**row, "input_ids": tokens[:512]}
    response = tokens[512:]
    with torch.no_grad():
        probability = sequence_logits(sampler, fixture["input_ids"], response, SAMPLER).softmax(dim=-1)
        peer = sequence_logits(learner.model, fixture["input_ids"], response, LEARNER).softmax(dim=-1)
        drift = (probability.to(LEARNER) - peer).abs().max().item()
    if drift > 2e-6:
        raise RuntimeError(f"Max-length same-path probability check failed: {drift}")
    group = RolloutGroup(fixture, [response], probability.unsqueeze(1), [0], {})
    learner.accumulate(group, smoke_advantages=[0.5])
    return drift


def run_smoke(args, path, tokenizer, train, row):
    sampler = VllmRolloutSampler(str(path), tokenizer, max_num_seqs=16, max_model_len=1536)
    try:
        run_smoke_with_sampler(args, path, tokenizer, train, row, sampler)
    finally:
        sampler.close()


def run_smoke_with_sampler(args, path, tokenizer, train, row, sampler):
    learners = [Learner(path, arm) for arm in ("AB" if args.model == "0.8B" else "A")]
    first_row = training_schedule(train, args.seed)[0]
    first_seed = stable_seed(args.seed, "training-rollout", 1, first_row["semantic_id"])
    full_group = sampler.sample_groups([first_row], [first_seed], limit=RESPONSE_LIMIT,
                                       count=GROUP_SIZE)[0]
    regression_trace = group_trace(full_group)
    del full_group
    print(json.dumps({"formal_sampler_regression": regression_trace["semantic_id"],
                      "response_lengths": [len(item["tokens"]) for item in regression_trace["outcomes"]],
                      "sampler_max_row_sum_error": regression_trace["sampler_max_row_sum_error"]}), flush=True)
    seed = stable_seed(args.seed, "smoke-group", row["semantic_id"])
    batch = sampler.sample_groups([first_row, row], [first_seed, seed], limit=12,
                                  count=GROUP_SIZE)
    if len(batch) != 2:
        raise RuntimeError("vLLM did not return both concurrently sampled prompt groups")
    group = batch[1]
    replay = sampler.sample_groups([first_row, row], [first_seed, seed], limit=12,
                                   count=GROUP_SIZE)
    if [group_trace(item) for item in batch] != [group_trace(item) for item in replay]:
        raise RuntimeError("vLLM batched prompt-group probability or token replay changed")
    replay.clear()
    batch[0] = None
    trace = group_trace(group)
    with torch.no_grad():
        probability = sequence_logits(learners[-1].model, row["input_ids"], group.tokens[0], LEARNER).softmax(dim=-1)
        behavior = torch.from_numpy(np.stack(group.behavior[0])).to(LEARNER)
        cross_backend_max_probability_error = (probability - behavior).abs().max().item()
    if cross_backend_max_probability_error > 2e-6:
        raise RuntimeError(
            "vLLM and learner full-vocabulary probabilities disagree at shared initial weights: "
            f"{cross_backend_max_probability_error}"
        )
    reference_sampler = open_model(path, SAMPLER).requires_grad_(False)
    drift = smoke_full_length(reference_sampler, learners[-1], row)
    for learner in learners:
        learner.accumulate(group, smoke_advantages=[-.5, .5, -.5, .5, -.5, .5, -.5, .5])
    steps = {learner.arm: learner.step() for learner in learners}
    if any(not state["bf16_changes"] for state in steps.values()):
        raise RuntimeError("Synthetic mixed-advantage group failed to update both learners")
    check = args.checkpoints / "smoke_resume.pt"
    identity = digest(encode(row["semantic_id"]))
    artifact = save_resume(check, learners, 1, identity, EXPECTED_CHECKPOINT[args.model])
    restored = torch.load(check, map_location="cpu", weights_only=True, mmap=True)
    for learner in learners:
        name = learner.arm
        for index, source in enumerate(restored["arms"][name]["master"]):
            if not torch.equal(source, learner.masters[index].detach().cpu()):
                raise RuntimeError("Full checkpoint roundtrip changed AdamW master weights")
        # Compare optimizer state and the next step against an uninterrupted learner.
        next_step = learner.step()
        next_hashes = [tensor_hash(master) for master in learner.masters]
        learner.restore(restored["arms"][name])
        saved_optimizer = restored["arms"][name]["optimizer"]["state"]
        for index, master in enumerate(learner.masters):
            for key in ("step", "exp_avg", "exp_avg_sq"):
                if not torch.equal(saved_optimizer[index][key], learner.optimizer.state[master][key].cpu()):
                    raise RuntimeError("Recovery changed AdamW optimizer state")
        if learner.step() != next_step or next_hashes != [tensor_hash(master) for master in learner.masters]:
            raise RuntimeError("Resumed update differs from uninterrupted update")
    write_json(args.output / "smoke_result.json", {"status": "PASS", "updates": steps,
                                                  "checkpoint": artifact, "behavior": trace,
                                                  "formal_sampler_regression": regression_trace,
                                                  "full_length_same_path_difference": drift,
                                                  "cross_backend_max_probability_error": cross_backend_max_probability_error,
                                                  "rollout_backend": "vllm-ascend",
                                                  "concurrent_responses": 16})
    del restored
    check.unlink()


def training_schedule(train, seed):
    return random.Random(stable_seed(seed, "schedule")).sample(train, UPDATES * PROMPTS_PER_STEP)


def training(args, path, tokenizer, train, sampler):
    arms = "AB" if args.model == "0.8B" else "A"
    learners = [Learner(path, arm) for arm in arms]
    order = training_schedule(train, args.seed)
    schedule_sha = digest(encode([row["semantic_id"] for row in order]))
    model_sha = EXPECTED_CHECKPOINT[args.model]
    checkpoints = {"base": {"path": str(path), "weight_sha256": model_sha}, "weights": {}}
    resume_file = args.checkpoints / "resume.pt"
    save_at = (16, 64) if arms == "AB" else (64,)
    completed = restore_resume(resume_file, learners, schedule_sha, model_sha) if args.resume else 0
    previous = {}
    if args.resume:
        for old in read_rows(args.resume / "logs" / "training_rollouts.jsonl"):
            previous[(old["step"], old["semantic_id"])] = old
        # A separate attempt preserves the original run's raw logs.
        for arm in arms:
            for step in save_at:
                existing = args.checkpoints / f"{arm}_{step:02}.pt"
                if existing.exists():
                    if step > completed:
                        # Recover replayed weights after this attempt computes and verifies them.
                        continue
                    checkpoints["weights"][f"{arm}{step}"] = {"path": str(existing), "sha256": hash_file(existing)}
    write_json(args.output / "schedule.json", {"sha256": schedule_sha, "start_from": completed,
                                               "prompt_ids": [row["semantic_id"] for row in order]})
    with (args.output / "logs" / "training_rollouts.jsonl").open("xb", buffering=0) as raw, (
        args.output / "logs" / "updates.jsonl").open("xb", buffering=0) as updates:
        for step in range(completed + 1, UPDATES + 1):
            started = time.monotonic()
            groups_with_signal = 0
            num_correct = 0
            step_rows = order[(step - 1) * PROMPTS_PER_STEP: step * PROMPTS_PER_STEP]
            for offset in range(0, len(step_rows), 2):
                rows = step_rows[offset:offset + 2]
                rollout_seeds = [stable_seed(args.seed, "training-rollout", step, row["semantic_id"])
                                 for row in rows]
                groups = sampler.sample_groups(rows, rollout_seeds, limit=RESPONSE_LIMIT,
                                               count=GROUP_SIZE)
                for index, (row, group) in enumerate(zip(rows, groups, strict=True)):
                    observation = {"step": step, "model_sha256": model_sha, **group_trace(group)}
                    old = previous.get((step, row["semantic_id"]))
                    if old is not None:
                        for field in ("model_sha256", "seed", "prompt_sha256", "responses_sha256", "q_sha256"):
                            if old[field] != observation[field]:
                                raise RuntimeError(f"Recovery replay changed {field} at step {step}")
                    log_row(raw, observation)
                    groups_with_signal += len(set(group.rewards)) > 1
                    num_correct += sum(group.rewards)
                    for learner in learners:
                        learner.accumulate(group)
                    groups[index] = None
            steps = {learner.arm: learner.step() for learner in learners}
            record = {"step": step, "informative_groups": groups_with_signal, "correct": num_correct,
                      "arms": steps, "elapsed_seconds": time.monotonic() - started}
            log_row(updates, record)
            print(json.dumps(record), flush=True)
            if step in save_at:
                for learner in learners:
                    destination = args.checkpoints / f"{learner.arm}_{step:02}.pt"
                    if destination.exists():
                        destination = args.checkpoints / f"{learner.arm}_{step:02}_{args.output.name}.pt"
                    result = save_weights(learner, destination)
                    checkpoints["weights"][f"{learner.arm}{step}"] = result
            if step == (16 if arms == "AB" else 32):
                artifact = save_resume(resume_file, learners, step, schedule_sha, model_sha)
                checkpoints["recovery"] = artifact
    write_json(args.output / "checkpoints_manifest.json", checkpoints)
    # Published inference snapshots and their manifest have been flushed.
    if resume_file.exists():
        resume_file.unlink()
    return checkpoints


def checkpoint_evaluations(args, path, tokenizer, checkpoints, testing, sampler):
    diagnostic_count, local_count = (32, 8) if args.model == "0.8B" else (16, 4)
    evaluation_rows = testing[:64]
    diagnostic_rows = testing[64:64 + diagnostic_count]
    learner = open_model(path, LEARNER)
    initial = open_model(path, LEARNER).requires_grad_(False)
    replay = {}
    results = []
    root = args.output / "verification"
    for label, artifact in [("shared0", checkpoints["base"]), *checkpoints["weights"].items()]:
        if label != "shared0":
            restore_weights(learner, Path(artifact["path"]), artifact["sha256"])
        diagnostic = run_diagnostics(learner, initial, sampler, tokenizer, diagnostic_rows, root / label,
                                     local_count, args.seed, replay)
        reward_sum = count = 0
        with (root / label / "learner_accuracy.jsonl").open("xb", buffering=0) as raw:
            for row in evaluation_rows:
                seed = stable_seed(args.seed, "learner-evaluation", row["semantic_id"])
                group = sample_group(learner, tokenizer, row, seed, device=LEARNER, store_behavior=False)
                reward_sum += sum(group.rewards)
                count += len(group.rewards)
                log_row(raw, group.trace)
        diagnostic["tim_status"] = ("lag_zero_reference" if label == "shared0" else
                                    "observed" if diagnostic["policy_signal"] else "uninformative_no_detected_drift")
        results.append({"checkpoint": label, "learner_accuracy": reward_sum / count, **diagnostic})
    return results


def export_results(path, results):
    with (path / "metrics.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["checkpoint", "metric", "value", "sample_sd", "ci95_low", "ci95_high", "valid_resamples"])
        for condition in results:
            for field in ("learner_accuracy", "reward_rate", "mean_full_energy", "signed_cross_mean",
                          "mean_centered_score_norm", "prompt_groups", "trajectories", "mean_kl_qp",
                          "mean_kl_p0p", "mean_abs_log_ratio", "numerical_logit_norm", "policy_logit_norm",
                          "numerical_parameter_energy", "policy_parameter_energy", "parameter_inner", "policy_signal", "tim_status"):
                writer.writerow([condition["checkpoint"], field, condition[field], "", "", "", ""])
            for metric, error in condition["metrics"].items():
                ci = error["ci95"] or [None, None]
                writer.writerow([condition["checkpoint"], metric, error["value"], error["sample_sd"],
                                 *ci, error["valid_resamples"]])
    (path / "report.md").write_text(
        "# EXP-002 execution record\n\nAll configured training and diagnostic stages completed. "
        "The current estimates use small prompt cohorts and await the independent result audit. "
        "See `metrics.csv` and the condition-level summaries in `verification/`.\n", encoding="utf-8",
    )


def run(args):
    path = args.storage / f"Qwen3.5-{args.model}-Base"
    if torch.npu.device_count() != 2 or hash_file(path / WEIGHTS) != EXPECTED_CHECKPOINT[args.model]:
        raise RuntimeError("The dual-NPU or pinned model identity check failed")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer._exp002_valid_ids = set(tokenizer.get_vocab().values())
    args.output.mkdir(parents=True, exist_ok=False)
    args.checkpoints.mkdir(parents=True, exist_ok=bool(args.resume))
    for subdir in ("logs", "verification"):
        (args.output / subdir).mkdir()
    hashes = {file.name: hash_file(file) for file in CODE_DIR.glob("*.py")}
    hashes.update({f"optimization/code/{file.name}": hash_file(file)
                   for file in OPTIMIZATION_CODE.glob("*.py")})
    vllm_version = metadata.version("vllm")
    vllm_ascend_version = metadata.version("vllm-ascend")
    write_json(args.output / "run_manifest.json", {
        "status": "STARTED", "command": sys.argv, "start": iso_now(), "seed": args.seed, "model": str(path),
        "model_sha256": EXPECTED_CHECKPOINT[args.model], "source_commit": args.source_commit, "code_sha256": hashes,
        "dataset_manifest_sha256": hash_file(args.dataset / "dataset_manifest.json"),
        "prompt_manifest_sha256": hash_file(args.dataset / f"prompt_manifest_{args.model}.json"),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "transformers": transformers.__version__,
        "vllm": vllm_version, "vllm_ascend": vllm_ascend_version,
        "rollout_backend": "vllm-ascend",
        "rollout_engine": {"max_num_seqs": 16, "prompts_per_call": 2, "responses_per_call": 16,
                           "max_model_len": 1536, "gpu_memory_utilization": 0.35,
                           "worker_multiproc_method": "spawn", "usage_stats": False,
                           "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                           "logprobs": -1, "max_logprobs": 248320},
        "python": platform.python_version(), "host": platform.node(), "os": platform.platform(),
        "eos": sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}),
        "sampler": SAMPLER, "learner": LEARNER, "smoke": args.smoke,
    })
    train, testing = load_data(args.dataset, args.model)
    if args.smoke:
        message = [{"role": "user", "content": "Use 3, 5 and 7 once each to make 15. Return <answer>expression</answer>."}]
        tokens = tokenizer.apply_chat_template(message, tokenize=True, add_generation_prompt=True,
                                               enable_thinking=False, return_dict=False)
        fixture = {"semantic_id": "checkpoint-fixture", "input_ids": tokens, "numbers": [3, 5, 7], "target": 15}
        run_smoke(args, path, tokenizer, train, fixture)
    else:
        sampler = VllmRolloutSampler(str(path), tokenizer, max_num_seqs=16, max_model_len=1536)
        try:
            ckpt = training(args, path, tokenizer, train, sampler)
            evaluations = checkpoint_evaluations(args, path, tokenizer, ckpt, testing, sampler)
        finally:
            sampler.close()
        export_results(args.output, evaluations)
    write_json(args.output / "outcome.json", {"status": "COMPLETE", "end": iso_now()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=EXPECTED_CHECKPOINT, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--storage", type=Path, default=STORAGE)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path, metavar="PREVIOUS_ATTEMPT")
    args = parser.parse_args()
    with (args.checkpoints.parent / ".exp002-npu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as error:
            if (args.output / "run_manifest.json").exists() and not (args.output / "outcome.json").exists():
                progress = args.output / "logs" / "updates.jsonl"
                status = "PARTIAL" if progress.exists() and progress.stat().st_size else "FAILED"
                write_json(args.output / "outcome.json", {"status": status, "end": iso_now(), "reason": repr(error)})
            raise
