"""Exploratory Countdown diagnostics using the available non-Base checkpoints."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import json
import operator
from pathlib import Path
import random
import re
import time

import pyarrow.parquet as parquet
import torch
import torch_npu  # Registers the NPU backend.
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


STORAGE = Path("/root/work/filestorage")
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul, ast.Div: operator.truediv}


def reward(text, numbers, target):
    answers = re.findall(r"<answer>([^<>]+)</answer>", text)
    if len(answers) != 1 or not re.fullmatch(r"[0-9+*/().\s-]{1,128}", answers[0]):
        return 0
    used = Counter()

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used[node.value] += 1
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("Unsupported expression")

    try:
        value = evaluate(ast.parse(answers[0].strip(), mode="eval").body)
        return int(value == target and used == Counter(numbers))
    except (SyntaxError, ValueError, ZeroDivisionError):
        return 0


def select_rows(path, count):
    rows = parquet.read_table(path, columns=["target", "nums"])
    generator = random.Random(20261210)
    chosen = []
    seen = set()
    while len(chosen) < count:
        index = generator.randrange(len(rows))
        numbers = rows["nums"][index].as_py()
        target = rows["target"][index].as_py()
        key = (tuple(sorted(numbers)), target)
        if key not in seen:
            chosen.append((index, numbers, target))
            seen.add(key)
    return chosen


def load_model(path, device):
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device).eval()
    model.model.visual.requires_grad_(False)
    return model


def prompt_ids(tokenizer, numbers, target):
    message = (
        f"Use each of these numbers exactly once: {numbers}. Obtain {target} "
        "using only +, -, *, / and parentheses. Put your arithmetic expression "
        "inside <answer> and </answer>, without an equals sign."
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], enable_thinking=False,
        tokenize=True, add_generation_prompt=True, return_tensors="pt",
        return_dict=False,
    ).to("npu:0")


@torch.no_grad()
def sample(model, prompt, generator, eos_ids, max_tokens):
    tokens = []
    behavior = []
    past = None
    prefix = prompt
    for _ in range(max_tokens):
        result = model(input_ids=prefix, past_key_values=past, use_cache=True, logits_to_keep=1)
        probability = result.logits[0, -1].float().softmax(dim=-1)
        sampled = torch.multinomial(probability, 1, generator=generator)
        token = sampled.item()
        tokens.append(token)
        behavior.append(probability.to("npu:1"))
        past = result.past_key_values
        prefix = sampled.view(1, 1)
        if token in eos_ids:
            break
    q = torch.stack(behavior)
    if not torch.allclose(q.sum(dim=-1), torch.ones_like(q[:, 0]), rtol=0, atol=2e-6):
        raise RuntimeError("Behavior-policy probabilities failed normalization")
    return tokens, q


def scores(model, prompt, tokens, q):
    response = torch.tensor(tokens, device="npu:1")
    sequence = torch.cat((prompt.to("npu:1")[0], response[:-1]))
    logits = model(input_ids=sequence[None], use_cache=False,
                   logits_to_keep=len(tokens)).logits[0].float()
    raw = logits.log_softmax(dim=-1)
    selected = logits.gather(1, response[:, None]).squeeze(-1)
    return raw, selected - (q * logits).sum(dim=-1), response


def gradient_energy(value, parameters, retain_graph=False):
    gradients = torch.autograd.grad(value, parameters, retain_graph=retain_graph)
    energy = torch.stack([gradient.float().norm().square() for gradient in gradients]).sum().item()
    if not 0 <= energy < float("inf"):
        raise RuntimeError("Non-finite gradient norm")
    return energy


def diagnostics(model, prompt, tokens, q, parameters, seed, local):
    raw, centered, response = scores(model, prompt, tokens, q)
    with torch.no_grad():
        logit_energy = 1 + q.square().sum(dim=-1) - 2 * q.gather(1, response[:, None]).squeeze(-1)
        kl = (q * (q.clamp_min(torch.finfo(q.dtype).tiny).log() - raw)).sum(dim=-1).mean()
    full = gradient_energy(centered.sum(), parameters, retain_graph=local)
    record = {"tokens": len(tokens), "full_energy": full,
              "logit_local_energy": logit_energy.sum().item(), "mean_kl_q_p": kl.item()}
    if local:
        generator = random.Random(seed)
        bins = min(4, len(tokens))
        positions = []
        weighted = 0.0
        for i in range(bins):
            start = len(tokens) * i // bins
            end = len(tokens) * (i + 1) // bins
            position = generator.randrange(start, end)
            energy = gradient_energy(centered[position], parameters, retain_graph=i + 1 < bins)
            positions.append({"position": position, "energy": energy, "inclusion_weight": end - start})
            weighted += (end - start) * energy
        record.update(local_energy_ht=weighted, cross_energy_ht=full - weighted, positions=positions)
    return record


def run(args):
    run_dir = args.output
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = select_rows(args.dataset, args.groups)
    model_path = STORAGE / f"Qwen3.5-{args.model}"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    eos_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    assert torch.npu.device_count() == 2
    manifest = {"mode": "exploratory_nonbase", "model_path": str(model_path),
                "dataset_path": str(args.dataset), "groups": args.groups, "completions": args.completions,
                "max_tokens": args.max_tokens, "seed": 20261210, "lag": 0,
                "rows": rows, "torch": torch.__version__, "torch_npu": torch_npu.__version__,
                "started_at": datetime.now(timezone.utc).isoformat()}
    with (run_dir / "manifest.json").open("x") as output:
        json.dump(manifest, output, indent=2)
    print(f"Loading sampler and learner for {args.model}")
    sampler = load_model(model_path, "npu:0").requires_grad_(False)
    learner = load_model(model_path, "npu:1")
    parameters = tuple(parameter for parameter in learner.parameters() if parameter.requires_grad)
    print(f"Text parameters: {sum(parameter.numel() for parameter in parameters):,}")
    generator = torch.Generator(device="npu:0").manual_seed(20261210)
    result_file = run_dir / "trajectories.jsonl"
    with result_file.open("x", buffering=1) as output:
        for index, numbers, target in rows:
            prompt = prompt_ids(tokenizer, numbers, target)
            for completion in range(args.completions):
                started = time.monotonic()
                tokens, q = sample(sampler, prompt, generator, eos_ids, args.max_tokens)
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                record = diagnostics(learner, prompt, tokens, q, parameters,
                                     index * args.completions + completion, local=completion == 0)
                record.update(row=index, completion=completion, generated=text, token_ids=tokens,
                              reward=reward(text, numbers, target), seconds=time.monotonic() - started)
                output.write(json.dumps(record) + "\n")
                print(f"row={index} completion={completion} tokens={len(tokens)} "
                      f"reward={record['reward']} full={record['full_energy']:.6g} "
                      f"KL={record['mean_kl_q_p']:.6g} seconds={record['seconds']:.1f}")
    print(f"DONE {args.model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["0.8B", "2B"])
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--completions", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=96)
    run(parser.parse_args())
