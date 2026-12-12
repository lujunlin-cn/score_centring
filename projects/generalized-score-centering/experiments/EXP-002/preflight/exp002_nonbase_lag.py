"""One paired, reward-driven AdamW step with a frozen non-Base 0.8B sampler."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as parquet
import torch
from transformers import AutoTokenizer

from exp002_nonbase_pilot import STORAGE, diagnostics, load_model, prompt_ids, reward, sample, scores


def easy_rows(path, count):
    selected = []
    seen = set()
    index = 0
    for batch in parquet.ParquetFile(path).iter_batches(columns=["nums", "target"]):
        for row in batch.to_pylist():
            nums, target = row["nums"], row["target"]
            key = tuple(sorted(nums))
            if len(nums) == 3 and max(nums) <= 20 and sum(nums) == target and key not in seen:
                selected.append((index, nums, target))
                seen.add(key)
                if len(selected) == count:
                    return selected
            index += 1
    raise RuntimeError("Countdown archive contains too few eligible exploratory rows")


def collect_group(sampler, tokenizer, generator, row):
    index, nums, target = row
    prompt = prompt_ids(tokenizer, nums, target)
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    completions = []
    for _ in range(4):
        tokens, q = sample(sampler, prompt, generator, eos, 128)
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        completions.append((tokens, q, text, reward(text, nums, target)))
    print(f"Countdown row={index}, rewards={[item[-1] for item in completions]}", flush=True)
    return prompt, completions


def update(learner, parameters, prompt, group, centered):
    masters = [torch.nn.Parameter(parameter.detach().float()) for parameter in parameters]
    optimizer = torch.optim.AdamW(masters, lr=1e-6, weight_decay=0, foreach=False, fused=False)
    mean_reward = sum(item[-1] for item in group) / len(group)
    for tokens, q, _, score in group:
        advantage = score - mean_reward
        if not advantage:
            continue
        raw, sc, response = scores(learner, prompt, tokens, q)
        objective = sc if centered else raw.gather(1, response[:, None]).squeeze(1)
        gradients = torch.autograd.grad(objective.sum() * (-advantage / len(group)), parameters)
        for master, gradient in zip(masters, gradients, strict=True):
            if master.grad is None:
                master.grad = gradient.float()
            else:
                master.grad.add_(gradient)
        del gradients, raw, sc, objective
    norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        changes = torch.zeros((), device="npu:1", dtype=torch.int64)
        for parameter, master in zip(parameters, masters, strict=True):
            rounded = master.to(parameter.dtype)
            changes += (rounded != parameter).sum()
            parameter.copy_(rounded)
    if not changes.item():
        raise RuntimeError("AdamW did not modify any BF16 execution weight")
    return {"gradient_norm": norm.item(), "changed_bf16_parameters": changes.item()}


def run(dataset, output):
    output.mkdir(parents=True, exist_ok=False)
    model_path = STORAGE / "Qwen3.5-0.8B"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    sampler = load_model(model_path, "npu:0").requires_grad_(False)
    rng = torch.Generator(device="npu:0").manual_seed(20261210)
    rows = easy_rows(dataset, 9)
    with (output / "config.json").open("x") as handle:
        json.dump({"rows": rows, "seed": 20261210, "candidates": 8, "lag": 1,
                   "completions": 4, "max_response_tokens": 128, "model": str(model_path),
                   "optimizer": "AdamW FP32 master", "learning_rate": 1e-6,
                   "selection": "first mixed-reward group among prelisted easy training rows"}, handle)
    with (output / "training_candidates.jsonl").open("x", buffering=1) as candidates:
        for row in rows[:8]:
            train_prompt, train_group = collect_group(sampler, tokenizer, rng, row)
            candidates.write(json.dumps({"row": row[0], "responses": [
                {"tokens": tokens, "text": text, "reward": score}
                for tokens, _, text, score in train_group
            ]}) + "\n")
            if len({item[-1] for item in train_group}) > 1:
                break
        else:
            print("All eight candidate groups have constant reward. Training step skipped.")
            (output / "outcome.txt").write_text("INCONCLUSIVE_NO_MIXED_REWARDS\n")
            return
    eval_prompt, eval_group = collect_group(sampler, tokenizer, rng, rows[-1])
    with (output / "metrics.jsonl").open("x", buffering=1) as results:
        for centered in (False, True):
            learner = load_model(model_path, "npu:1")
            parameters = tuple(p for p in learner.parameters() if p.requires_grad)
            if not centered:
                for completion, (tokens, q, text, score) in enumerate(eval_group):
                    record = diagnostics(learner, eval_prompt, tokens, q, parameters, completion, local=True)
                    record.update(lag=0, method="shared_start", completion=completion, reward=score,
                                  generated=text, token_ids=tokens, row=rows[-1][0])
                    results.write(json.dumps(record) + "\n")
            step = update(learner, parameters, train_prompt, train_group, centered)
            method = "centered" if centered else "uncentered"
            print(f"AdamW {method} {step}", flush=True)
            for completion, (tokens, q, text, score) in enumerate(eval_group):
                record = diagnostics(learner, eval_prompt, tokens, q, parameters, completion, local=True)
                record.update(lag=1, method=method, completion=completion, reward=score,
                              generated=text, token_ids=tokens, row=rows[-1][0], **step)
                results.write(json.dumps(record) + "\n")
            del parameters, learner
            torch.npu.empty_cache()
    (output / "outcome.txt").write_text("COMPLETE_SINGLE_STEP_EXPLORATORY\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.dataset, arguments.output)
