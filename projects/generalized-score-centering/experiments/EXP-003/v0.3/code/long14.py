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
from chain14 import pipeline_forward, tensor_hash
from parity14 import compare_rows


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
    runtime_publish(folder / "draw.json", dict(step=step, rows=records,
                                                valid_tokens=sum(x["valid_tokens"] for x in traces),
                                                trace_sha256=runtime_digest(traces)))
    release_sampler(sampler)
    return traces, batches, prefixes


def forward_stage_long(activate, stage, device, batches, inputs, prefixes,
                       traces, same_weights):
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
                proof = compare_rows(
                    values, batches[index], traces[index // 4], index % 4,
                    same_weights=same_weights,
                )
                if not proof["passed"]:
                    raise ValueError(f"Probability parity failed at group {index // 4}: {proof}")
                records.append(dict(index=index, seconds=elapsed, parity=proof,
                                    hashes=[tensor_hash(v) for v in values]))
            del values, x, prefix, targets
    return boundaries, records


def update_parameters(shards, valid_tokens, *, require_signal=True):
    import torch
    from recovery_gate import tensor_digest
    ordered = [param for stage in range(4) for param in shards[stage][0].values()]
    if len(ordered) != TENSORS or sum(p.numel() for p in ordered) != PARAMETERS:
        raise ValueError("Incomplete 14B parameter set")
    for param in ordered:
        if param.grad is None:
            raise ValueError("Missing accumulated gradient")
        param.grad.div_(valid_tokens)
    norm = torch.nn.utils.clip_grad_norm_(ordered, 1.0, error_if_nonfinite=True).item()
    if not math.isfinite(norm) or (require_signal and norm <= 0):
        raise ValueError("Invalid global gradient norm")
    delta_sq = 0.0
    bf16_changes = 0
    receipts = []
    for stage in range(4):
        master, optimizer = shards[stage]
        if not require_signal:
            optimizer.zero_grad(set_to_none=True)
            receipts.append(dict(stage=stage, master_sha256=tensor_digest(master)))
            continue
        before = {name: value.detach().clone() for name, value in master.items()}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for name, value in master.items():
            old = before[name]
            delta_sq += float((value.detach() - old).norm().item() ** 2)
            bf16_changes += int((value.detach().bfloat16() != old.bfloat16()).sum().item())
        receipts.append(dict(stage=stage, master_sha256=tensor_digest(master)))
    delta = math.sqrt(delta_sq)
    if not math.isfinite(delta) or (require_signal and delta <= 0):
        raise ValueError("Zero or non-finite SGD displacement")
    return dict(norm=norm, delta_l2=delta, bf16_changes=bf16_changes,
                valid_tokens=valid_tokens, parameters=PARAMETERS, tensors=TENSORS,
                state=receipts)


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


def _step_traces(root: Path, step: int) -> list[dict]:
    folder = root / "steps" / f"step_{step:02d}"
    paths = sorted(folder.glob("group_*.json"))
    if len(paths) != GROUPS_PER_UPDATE:
        raise ValueError(f"Expected {GROUPS_PER_UPDATE} rollout receipts for step {step}")
    return [read(path) for path in paths]


def run_update(seed, step, root: Path, prior_state, identity_sha: str,
               history: list[str], streak: int):
    import torch
    from runtime11 import digest as runtime_digest, release_sampler
    from train11 import _batch
    from recovery_gate import tensor_digest
    import state14

    folder = root / "steps" / f"step_{step:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    check_files()
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    sampler = model().requires_grad_(False).to("npu:0")
    schedule = load_schedule(seed)
    begin = (step - 1) * GROUPS_PER_UPDATE
    questions = schedule[begin:begin + GROUPS_PER_UPDATE]
    if len(questions) != GROUPS_PER_UPDATE:
        raise ValueError("Schedule exhausted")
    traces, batches, prefixes = draw_update(sampler, tokenizer, valid, questions, seed, step, folder)
    stats = _batch(traces, streak)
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
        stage_state = None if prior_state is None else prior_state[stage][0]
        with stage_model(stage, 1, master_state=stage_state) as (activate, names):
            values, records = forward_stage_long(
                activate, stage, device, batches, histories[-1], prefixes,
                traces, same_weights=(step == 1),
            )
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
        stage_state = None if prior_state is None else prior_state[stage][0]
        with stage_model(stage, 1, master_state=stage_state) as (activate, names):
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
            if stage_grads:
                cpu_grads = {k: v.detach().cpu() for k, v in stage_grads.items()}
            else:
                with activate(len(batches[0][0])) as net:
                    cpu_grads = {k: torch.zeros_like(v.detach().cpu(), dtype=torch.float32)
                                 for k, v in zip(names, net.parameters(), strict=True)}
            if prior_state is not None:
                master, optimizer = prior_state[stage]
            else:
                with activate(len(batches[0][0])) as net:
                    master = {k: torch.nn.Parameter(v.detach().cpu().float())
                              for k, v in zip(names, net.parameters(), strict=True)}
                optimizer = torch.optim.SGD(master.values(), lr=0.01, momentum=0,
                                            weight_decay=0, foreach=False)
            for name in master:
                master[name].grad = cpu_grads[name]
        gradients[stage] = (master, optimizer)
        carries = stage_carry
        reports[stage] = {"stage": stage, "tensors": len(master),
                          "parameters": sum(v.numel() for v in master.values()),
                          "grad_sha256": tensor_digest(cpu_grads)}
        publish(folder / f"back_{stage}.json", reports[stage])
    update = update_parameters(
        gradients, stats["valid_tokens"], require_signal=bool(stats["mixed_groups"]),
    )
    update.update({key: stats[key] for key in
                   ("correct", "mixed_groups", "empty_streak", "positive_rate", "collapse_rate")})
    update["seed"] = seed
    update["step"] = step
    update["elapsed_s"] = time.perf_counter() - started
    publish(folder / "update.json", update)
    trace_sha = runtime_digest(traces)
    checkpoint = None
    if step == 1 or step in CHECKPOINTS:
        checkpoint = state14.save_checkpoint(
            root / "checkpoints" / f"step_{step:02d}", gradients,
            identity_sha, step, [*history, trace_sha], traces)
    publish(folder / "complete.json", {"step": step, "checkpoint": checkpoint,
                                       "trace_sha256": trace_sha})
    return update, checkpoint, gradients, trace_sha


def _checkpoint_steps(root: Path) -> list[int]:
    result = []
    for path in (root / "checkpoints").glob("step_*/checkpoint.json") if (root / "checkpoints").exists() else []:
        receipt = read(path)
        if type(receipt.get("step")) is int:
            result.append(receipt["step"])
    return sorted(set(result))


def _quarantine_unsealed(root: Path, latest: int) -> None:
    """Move every post-seal or incomplete step out of the retry path."""
    steps = root / "steps"
    recovery = root / "recovery"
    recovery.mkdir(parents=True, exist_ok=True)
    if steps.exists():
        for folder in sorted(steps.glob("step_*")):
            try:
                number = int(folder.name.split("_", 1)[1])
            except (IndexError, ValueError):
                number = latest + 1
            if number > latest or not (folder / "complete.json").is_file():
                target = recovery / f"orphan_step_{number:02d}"
                suffix = 0
                while target.exists():
                    suffix += 1
                    target = recovery / f"orphan_step_{number:02d}_{suffix:02d}"
                folder.rename(target)
    metrics = sorted(root.glob("metric_*.json"))
    for path in metrics:
        try:
            number = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            number = latest + 1
        if number > latest:
            target = recovery / path.name
            suffix = 0
            while target.exists():
                suffix += 1
                target = recovery / f"{path.stem}_{suffix:02d}.json"
            path.rename(target)
    ledger = root / "metrics.jsonl"
    if ledger.exists():
        target = recovery / f"metrics_{int(time.time())}.jsonl"
        ledger.rename(target)
        with ledger.open("w", encoding="utf-8") as stream:
            for number in range(1, latest + 1):
                metric = root / f"metric_{number:02d}.json"
                if metric.is_file():
                    stream.write(metric.read_text(encoding="utf-8").strip() + "\n")


def _restore_checkpoint(root: Path, step: int, identity_sha: str):
    import state14
    folder = root / "checkpoints" / f"step_{step:02d}"
    receipt = read(folder / "checkpoint.json")
    traces = _step_traces(root, step)
    restored = state14.load_checkpoint(folder, identity_sha, step,
                                       receipt["history"], traces)
    return restored, list(receipt["history"])


def run_seed(seed: int, root: Path, max_updates: int = UPDATES):
    root.mkdir(parents=True, exist_ok=True)
    release_sha = os.environ["GSC_RELEASE_SHA"]
    release_binding = read(Path(__file__).resolve().parents[1] / "input_bindings.json")[str(seed)]
    from inputs14 import prepare
    _, _, live_binding = prepare(seed)
    if live_binding != release_binding:
        raise ValueError("Live model, tokenizer, data or schedule binding differs from release")
    identity = {"protocol": "EXP-003/v0.3", "model": MODEL, "seed": seed,
                "updates": UPDATES, "groups_per_update": GROUPS_PER_UPDATE,
                "responses_per_group": RESPONSES_PER_GROUP,
                "optimizer": {"name": "SGD", "lr": 0.01, "momentum": 0,
                              "weight_decay": 0},
                "model_path": str(PATH), "release_sha256": release_sha,
                "run_id": os.environ.get("GSC_RUN_ID", "run-001"),
                "model_revision": release_binding["model_revision"],
                "input_binding": release_binding}
    publish(root / "identity.json", identity)
    identity_sha = digest(identity)
    publish(root / "identity_sha256.json", identity_sha)
    if not 1 <= max_updates <= UPDATES:
        raise ValueError("Invalid max_updates")

    checkpoints = _checkpoint_steps(root)
    latest = max(checkpoints, default=0)
    _quarantine_unsealed(root, latest)
    prior_state = None
    history = []
    streak = 0
    start = 1
    if latest:
        prior_state, history = _restore_checkpoint(root, latest, identity_sha)
        start = latest + 1
        metric = root / f"metric_{latest:02d}.json"
        if metric.is_file():
            streak = read(metric).get("empty_streak", 0)

    # A completed uncheckpointed update cannot be trusted as learner state.
    # Preserve it for audit and restart from the last sealed milestone.
    for path in sorted((root / "steps").glob("step_*/complete.json")) if (root / "steps").exists() else []:
        step = read(path).get("step")
        if type(step) is int and step >= start:
            archive = root / "recovery" / f"orphan_step_{step:02d}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            source = path.parent
            if source.exists() and not archive.exists():
                source.rename(archive)

    if start > 1 and os.environ.get("GSC_REPLAY_LAST") == "1":
        tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(PATH, local_files_only=True)
        valid = set(tokenizer.get_vocab().values())
        replay_rollout_step(seed, root, start - 1, tokenizer, valid)
        print("REPLAYED", seed, start - 1, flush=True)
        os.environ.pop("GSC_REPLAY_LAST", None)

    for step in range(start, max_updates + 1):
        update, checkpoint, prior_state, trace_sha = run_update(
            seed, step, root, prior_state, identity_sha, history, streak)
        history.append(trace_sha)
        streak = update["empty_streak"]
        publish(root / f"metric_{step:02d}.json", update)
        with (root / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(update, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print("UPDATE", json.dumps(update, sort_keys=True), flush=True)
        if step == 1 and os.environ.get("GSC_STEP1_RESTARTED") != "1":
            os.environ["GSC_STEP1_RESTARTED"] = "1"
            os.environ["GSC_REPLAY_LAST"] = "1"
            os.execv(sys.executable, [sys.executable, *sys.argv])
    publish(root / "complete.json", {"protocol": "EXP-003/v0.3", "seed": seed,
                                    "updates": max_updates,
                                    "target_updates": UPDATES,
                                    "checkpoints": [x for x in CHECKPOINTS if x <= max_updates]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--release-sha", required=False)
    parser.add_argument("--run-id", required=False, default="run-001")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--root", type=Path,
                        default=Path("/root/work/filestorage/ckpt/exp003-v03-14b"))
    parser.add_argument("--max-updates", type=int, default=UPDATES)
    args = parser.parse_args()
    if not args.release_sha:
        raise SystemExit("--release-sha is required for EXP-003/v0.3 execution")
    from release14 import validate_release
    validate_release(Path(__file__).resolve().parents[1], expected_sha256=args.release_sha)
    os.environ["GSC_RUN_ID"] = args.run_id
    os.environ["GSC_RELEASE_SHA"] = args.release_sha
    if args.gate:
        args.max_updates = 1
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    run_seed(args.seed, args.root / str(args.seed), args.max_updates)


if __name__ == "__main__":
    main()
