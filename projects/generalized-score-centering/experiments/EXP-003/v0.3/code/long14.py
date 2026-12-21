"""Formal Qwen3-14B A-only long runner.

The runner reuses the verified four-stage VJP implementation from the two-card
rehearsal, but binds it to the frozen author_train schedule and persists an
FP32 master checkpoint after every update.  A checkpoint is loaded before the
next update, so the 32 updates are a real stateful SGD trajectory.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
import sys

BASE = Path("/root/work/hajimi2026/releases/gsc11-six-6486504be6/code")
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import torch

from probe import ROOT, initialize
from sampler14 import PATH, check_files, model
from stage14 import stage_model, backward_batch, carry_hash
from chain14 import pipeline_forward, parity, tensor_hash


MODEL = "Qwen3-14B"
SEEDS = (2026121401, 2026121402, 2026121403)
UPDATES = 32
GROUPS_PER_UPDATE = 8
RESPONSES_PER_GROUP = 8
PARAMETERS = 14_768_307_200
TENSORS = 443
CHECKPOINTS = (8, 16, 24, 32)


def digest(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def publish(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Conflicting receipt {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def read(path: Path):
    return json.loads(path.read_bytes())


def load_schedule(seed: int) -> list[dict]:
    if seed not in SEEDS:
        raise ValueError(f"Unknown seed {seed}")
    table = read(Path(__file__).with_name("question_table.json"))
    ids = table["seeds"][str(seed)]["ids"]
    rows = {}
    data_path = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6/data/train.jsonl")
    with data_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            rows[row["semantic_id"]] = row
    missing = [sid for sid in ids if sid not in rows]
    if missing:
        raise ValueError(f"Missing schedule rows {missing[:3]}")
    return [rows[sid] for sid in ids]


def prompt_for(tokenizer, question: dict) -> list[int]:
    from interfaces import messages
    return tokenizer.apply_chat_template(
        messages("D", question), tokenize=True, enable_thinking=False,
        add_generation_prompt=True, return_dict=False,
    )


def draw_update(sampler, tokenizer, valid, questions, seed, step, folder):
    import torch
    from runtime11 import draw, digest as runtime_digest, publish as runtime_publish, release_sampler
    from train11 import _verify_trace
    from gram11 import _sampler_rows

    traces = []
    batches = []
    prefixes = []
    records = []
    for local, question in enumerate(questions):
        prompt = prompt_for(tokenizer, question)
        trace, parts = draw(sampler, tokenizer, valid, question, prompt, seed, "train")
        _verify_trace(trace, question, prompt, seed, tokenizer, valid)
        trace = dict(trace, position=(step - 1) * GROUPS_PER_UPDATE + local,
                     step=step, question=question)
        runtime_publish(folder / f"group_{local:02d}.json", trace)
        traces.append(trace)
        prefixes.append(prompt)
        records.append(dict(local=local, semantic_id=question["semantic_id"],
                            valid_tokens=trace["valid_tokens"], rewards=trace["rewards"],
                            q_sha256=trace["q_sha256"]))
        for index, (ids, center, lengths) in enumerate(parts):
            source = _sampler_rows(center, lengths, trace["normalization"][index],
                                   trace["outcomes"][2 * index:2 * index + 2])
            batches.append((ids.detach().share_memory_(), source.detach().share_memory_(), lengths))
            del source
        del parts
    if len(traces) != GROUPS_PER_UPDATE or len(batches) != GROUPS_PER_UPDATE * 4:
        raise ValueError("Incomplete formal update rollout")
    if not any(len(set(t["rewards"])) > 1 for t in traces):
        raise RuntimeError(f"All groups collapsed at seed={seed}, step={step}")
    runtime_publish(folder / "draw.json", dict(step=step, rows=records,
                                                valid_tokens=sum(x["valid_tokens"] for x in traces),
                                                trace_sha256=runtime_digest(traces)))
    release_sampler(sampler)
    return traces, batches, prefixes


def forward_stage_long(activate, stage, device, batches, inputs, prefixes):
    import torch
    boundaries, records = [], []
    with torch.no_grad():
        for index, (ids, _, _) in enumerate(batches):
            prefix = torch.tensor([prefixes[index // 4]] * 2, device=device)
            x = [tensor.to(device) for tensor in inputs[index]]
            targets = ids.to(device)
            with activate(len(ids)) as net:
                torch.npu.synchronize()
                started = time.perf_counter()
                values = pipeline_forward(net, stage, x, tile=8, prefix=prefix, ids=targets)
                torch.npu.synchronize()
                elapsed = time.perf_counter() - started
            if stage < 3:
                saved = [value.cpu() for value in values]
                boundaries.append(saved)
                records.append(dict(index=index, seconds=elapsed,
                                    hashes=[tensor_hash(v) for v in saved]))
            else:
                proof = parity(values, batches[index][1], batches[index][2])
                if not proof["passed"]:
                    raise ValueError(f"Probability parity failed at group {index // 4}: {proof}")
                records.append(dict(index=index, seconds=elapsed, parity=proof,
                                    hashes=[tensor_hash(v) for v in values]))
            del values, x, prefix, targets
    return boundaries, records


def update_parameters(shards, valid_tokens):
    import torch
    ordered = [param for stage in range(4) for param in shards[stage][0].values()]
    if len(ordered) != TENSORS or sum(p.numel() for p in ordered) != PARAMETERS:
        raise ValueError("Incomplete 14B parameter set")
    for param in ordered:
        if param.grad is None:
            raise ValueError("Missing accumulated gradient")
        param.grad.div_(valid_tokens)
    norm = torch.nn.utils.clip_grad_norm_(ordered, 1.0, error_if_nonfinite=True).item()
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid global gradient norm")
    delta_sq = 0.0
    bf16_changes = 0
    receipts = []
    for stage in range(4):
        master, optimizer = shards[stage]
        before = {name: value.detach().clone() for name, value in master.items()}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for name, value in master.items():
            old = before[name]
            delta_sq += float((value.detach() - old).norm().item() ** 2)
            bf16_changes += int((value.detach().bfloat16() != old.bfloat16()).sum().item())
        receipts.append(dict(stage=stage, master_sha256=digest({k: v.detach().numpy().tobytes().hex()
                                                                for k, v in master.items()})))
    delta = math.sqrt(delta_sq)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("Zero or non-finite SGD displacement")
    return dict(norm=norm, delta_l2=delta, bf16_changes=bf16_changes,
                valid_tokens=valid_tokens, parameters=PARAMETERS, tensors=TENSORS,
                state=receipts)


def save_checkpoint(folder: Path, shards, identity: str, step: int) -> dict:
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    binding = digest([identity, step])
    publish(folder / "binding.json", binding)
    rows = []
    for stage in range(4):
        master, optimizer = shards[stage]
        path = folder / f"A_{stage:03d}.pt"
        if path.exists():
            raise FileExistsError(path)
        payload = {"version": 1, "arm": "A", "rank": stage,
                   "master": {k: v.detach().cpu().contiguous() for k, v in master.items()},
                   "optimizer": optimizer.state_dict(), "binding": binding,
                   "rng_state": {"python": str(step)},
                   "numel": sum(v.numel() for v in master.values())}
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save(payload, temporary)
        with temporary.open("ab") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(path)
        rows.append({"stage": stage, "path": path.name,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "numel": payload["numel"]})
    receipt = {"protocol": "EXP-003/v0.3", "step": step, "binding": binding,
               "files": rows, "parameters": PARAMETERS, "tensors": TENSORS}
    publish(folder / "checkpoint.json", receipt)
    return receipt


def validate_checkpoint(folder: Path, identity: str, expected_step: int) -> dict:
    """Validate every stage file before using a prior learner state."""
    receipt_path = folder / "checkpoint.json"
    binding_path = folder / "binding.json"
    if not receipt_path.is_file() or not binding_path.is_file():
        raise ValueError(f"Missing checkpoint receipt in {folder}")
    receipt = read(receipt_path)
    if (receipt.get("protocol") != "EXP-003/v0.3" or
            receipt.get("step") != expected_step or
            receipt.get("parameters") != PARAMETERS or
            receipt.get("tensors") != TENSORS):
        raise ValueError("Checkpoint identity changed")
    expected_binding = digest([identity, expected_step])
    if json.loads(binding_path.read_bytes()) != expected_binding or receipt.get("binding") != expected_binding:
        raise ValueError("Checkpoint binding changed")
    files = receipt.get("files")
    if not isinstance(files, list) or len(files) != 4:
        raise ValueError("Incomplete stage checkpoint receipt")
    for row in files:
        path = folder / row["path"]
        if (not path.is_file() or path.is_symlink() or
                hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError(f"Checkpoint file hash mismatch: {path}")
    return receipt


def load_master_checkpoint(folder: Path, stage: int, names: list[str]):
    """Load the CPU FP32 master, preserving residual precision across updates."""
    payload = torch.load(folder / f"A_{stage:03d}.pt", map_location="cpu",
                         mmap=True, weights_only=True)
    master = payload.get("master") if isinstance(payload, dict) else None
    if not isinstance(master, dict) or list(master) != list(names):
        raise ValueError("Checkpoint master layout differs from active stage")
    values = {name: torch.nn.Parameter(value.detach().cpu().float().contiguous())
              for name, value in master.items()}
    if any(not torch.isfinite(value).all().item() for value in values.values()):
        raise ValueError("Non-finite FP32 checkpoint master")
    return values


def replay_rollout_step(seed: int, root: Path, step: int, tokenizer, valid) -> None:
    """Replay the sealed rollout of a completed step in a fresh process."""
    from runtime11 import draw
    from train11 import _verify_trace
    sampler = model().requires_grad_(False).to("npu:0")
    schedule = load_schedule(seed)
    begin = (step - 1) * GROUPS_PER_UPDATE
    for local, question in enumerate(schedule[begin:begin + GROUPS_PER_UPDATE]):
        expected = read(root / "steps" / f"step_{step:02d}" / f"group_{local:02d}.json")
        prompt = prompt_for(tokenizer, question)
        actual, parts = draw(sampler, tokenizer, valid, question, prompt, seed, "train")
        actual = dict(actual, position=expected["position"], step=step, question=question)
        if digest(actual) != digest(expected):
            raise ValueError(f"Fresh-process rollout replay differs at group {local}")
        del parts
    publish(root / f"replay_step_{step:02d}.json",
            {"step": step, "groups": GROUPS_PER_UPDATE, "replayed": True})
    from runtime11 import release_sampler
    release_sampler(sampler)


def run_update(seed, step, root: Path, state_root: Path | None):
    import torch
    from runtime11 import digest as runtime_digest, release_sampler
    from train11 import _batch
    from recovery_gate import tensor_digest
    from stage14 import stage_model

    folder = root / "steps" / f"step_{step:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    check_files()
    identity = root.joinpath("identity.json").read_text()
    if state_root is not None:
        validate_checkpoint(state_root, identity, step - 1)
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    sampler = model().requires_grad_(False).to("npu:0")
    schedule = load_schedule(seed)
    begin = (step - 1) * GROUPS_PER_UPDATE
    questions = schedule[begin:begin + GROUPS_PER_UPDATE]
    if len(questions) != GROUPS_PER_UPDATE:
        raise ValueError("Schedule exhausted")
    traces, batches, prefixes = draw_update(sampler, tokenizer, valid, questions, seed, step, folder)
    stats = _batch(traces, 0)
    sampler = None
    gc.collect()
    torch.npu.empty_cache()
    # Frozen two-card mapping: sampler on NPU 0, learner stages on NPU 1.
    device = torch.device("npu:1")
    # Stage 0 consumes token IDs directly. Later stages consume the saved
    # boundary tensors for each of the 32 response lanes.
    histories = [[[] for _ in batches]]
    forwards = []
    started = time.perf_counter()
    for stage in range(4):
        with stage_model(stage, 1, state_root=state_root) as (activate, names):
            values, records = forward_stage_long(activate, stage, device, batches,
                                                 histories[-1], prefixes)
        if stage < 3:
            histories.append(values)
        forwards.append(records)
        publish(folder / f"forward_{stage}.json", records)
    if sum(r["parity"]["checked"] for r in forwards[3]) != stats["valid_tokens"]:
        raise ValueError("Missing probability positions")
    gradients = {}
    carries = {}
    reports = {}
    for stage in reversed(range(4)):
        stage_grads = {}
        stage_carry = {}
        stage_inputs = histories[stage]
        with stage_model(stage, 1, state_root=state_root) as (activate, names):
            active = [index for index in range(len(batches))
                      if any(traces[index // 4]["advantages"])]
            for index in active:
                ids, raw, lengths = batches[index]
                prefix = torch.tensor([prefixes[index // 4]] * 2, device=device)
                args = (activate, names, stage, device, stage_inputs[index],
                        carries.get(index), prefix, (ids, raw, lengths),
                        traces[index // 4], index, "A", forwards[stage][index])
                values, row = backward_batch(*args, stage_grads, optimized=True)
                if stage > 0:
                    stage_carry[index] = values
            cpu_grads = {k: v.detach().cpu() for k, v in stage_grads.items()}
            if state_root is not None:
                master = load_master_checkpoint(state_root, stage, names)
            else:
                with activate(len(batches[0][0])) as net:
                    master = {k: torch.nn.Parameter(v.detach().cpu().float())
                              for k, v in zip(names, net.parameters(), strict=True)}
            for name in master:
                master[name].grad = cpu_grads[name]
        optimizer = torch.optim.SGD(master.values(), lr=0.01, momentum=0,
                                    weight_decay=0, foreach=False)
        gradients[stage] = (master, optimizer)
        carries = stage_carry
        reports[stage] = {"stage": stage, "tensors": len(master),
                          "parameters": sum(v.numel() for v in master.values()),
                          "grad_sha256": tensor_digest(cpu_grads)}
        publish(folder / f"back_{stage}.json", reports[stage])
    update = update_parameters(gradients, stats["valid_tokens"])
    update["seed"] = seed
    update["step"] = step
    update["elapsed_s"] = time.perf_counter() - started
    publish(folder / "update.json", update)
    checkpoint = None
    if step == 1 or step in CHECKPOINTS:
        checkpoint = save_checkpoint(root / "checkpoints" / f"step_{step:02d}", gradients,
                                     root.joinpath("identity.json").read_text(), step)
    publish(folder / "complete.json", {"step": step, "checkpoint": checkpoint,
                                       "trace_sha256": runtime_digest(traces)})
    return update, checkpoint


def run_seed(seed: int, root: Path, max_updates: int = UPDATES):
    root.mkdir(parents=True, exist_ok=True)
    identity = {"protocol": "EXP-003/v0.3", "model": MODEL, "seed": seed,
                "updates": UPDATES, "groups_per_update": GROUPS_PER_UPDATE,
                "responses_per_group": RESPONSES_PER_GROUP,
                "optimizer": {"name": "SGD", "lr": 0.01, "momentum": 0,
                              "weight_decay": 0},
                "model_path": str(PATH)}
    publish(root / "identity.json", identity)
    completed = []
    for path in sorted((root / "steps").glob("step_*/complete.json")) if (root / "steps").exists() else []:
        completed.append(read(path)["step"])
    start = max(completed, default=0) + 1
    if start > 1 and os.environ.get("GSC_REPLAY_LAST") == "1":
        tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(PATH, local_files_only=True)
        valid = set(tokenizer.get_vocab().values())
        replay_rollout_step(seed, root, start - 1, tokenizer, valid)
        print("REPLAYED", seed, start - 1, flush=True)
        return
    if not 1 <= max_updates <= UPDATES:
        raise ValueError("Invalid max_updates")
    for step in range(start, max_updates + 1):
        state_root = root / "checkpoints" / f"step_{step - 1:02d}" if step > 1 else None
        if state_root is not None and not (state_root / "checkpoint.json").is_file():
            raise ValueError(f"Missing previous checkpoint {state_root}")
        update, checkpoint = run_update(seed, step, root, state_root)
        publish(root / f"metric_{step:02d}.json", update)
        with (root / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(update, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print("UPDATE", json.dumps(update, sort_keys=True), flush=True)
    publish(root / "complete.json", {"protocol": "EXP-003/v0.3", "seed": seed,
                                    "updates": max_updates,
                                    "target_updates": UPDATES,
                                    "checkpoints": [x for x in CHECKPOINTS if x <= max_updates]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--root", type=Path,
                        default=Path("/root/work/filestorage/ckpt/exp003-v03-14b"))
    parser.add_argument("--max-updates", type=int, default=UPDATES)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    run_seed(args.seed, args.root / str(args.seed), args.max_updates)


if __name__ == "__main__":
    main()
