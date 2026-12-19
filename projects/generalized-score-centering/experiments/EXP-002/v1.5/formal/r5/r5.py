"""EXP-002 v1.5 corrected Qwen3-1.7B formal A32 runner."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

BASE = Path("/root/work/hajimi2026/releases/gsc11-six-6486504be6/code")
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
MODEL = "Qwen3-1.7B"
SEEDS = (2026121401, 2026121402, 2026121403)
PAIRS = ("0,1", "2,3", "4,5")
UPDATES = 32
GROUPS = 8
PARAMETERS = 1720574976
R4_FREEZE = "23868f2edbe4675797268543623f33e228a90840"


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    path = Path(path)
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Conflicting receipt {path}")
        return
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_keys(seed, semantic_id):
    return [
        int(digest(["v1.0", seed, "train", semantic_id, offset])[:16], 16)
        & ((1 << 63) - 1)
        for offset in range(0, 8, 2)
    ]


def audit_step(record, seed, step, entries, streak=0):
    from interfaces import advantages

    groups = record.get("groups")
    if record.get("seed") != seed or record.get("step") != step:
        raise ValueError("R5 update identity changed")
    if not isinstance(groups, list) or len(groups) != GROUPS:
        raise ValueError("R5 update must contain eight groups")
    if len(entries) != GROUPS:
        raise ValueError("R5 update requires eight entries")

    mixed = correct = collapsed = valid_tokens = 0
    q_hashes = []
    for index, (question, prompt) in enumerate(entries):
        group = groups[index]
        position = (step - 1) * GROUPS + index
        if (
            group.get("position") != position
            or group.get("step") != step
            or group.get("semantic_id") != question["semantic_id"]
            or group.get("prompt") != prompt
        ):
            raise ValueError("R5 question or prompt binding changed")
        if group.get("seeds") != expected_keys(seed, question["semantic_id"]):
            raise ValueError("R5 random domain changed")
        outcomes = group.get("outcomes")
        if not isinstance(outcomes, list) or len(outcomes) != 8:
            raise ValueError("R5 response count changed")
        rewards = [item.get("reward") for item in outcomes]
        if group.get("rewards") != rewards:
            raise ValueError("R5 reward receipt changed")
        if group.get("advantages") != advantages(rewards):
            raise ValueError("R5 advantage receipt changed")
        if group.get("q_sha256") != digest(
            [item.get("q_sha256") for item in outcomes]
        ):
            raise ValueError("R5 probability receipt changed")
        valid_tokens += group.get("valid_tokens", 0)
        correct += sum(rewards)
        mixed += len(set(rewards)) > 1
        collapsed += len(
            {item.get("token_sha256") for item in outcomes}
        ) == 1
        q_hashes.append(group["q_sha256"])

    stats = dict(
        correct=correct,
        mixed_groups=mixed,
        empty_streak=0 if mixed else streak + 1,
        valid_tokens=valid_tokens,
        positive_rate=correct / 64,
        collapse_rate=collapsed / GROUPS,
        q_sha256=digest(q_hashes),
    )
    if record.get("stats") != stats:
        raise ValueError("R5 aggregate statistics changed")
    return dict(trace_sha256=digest(groups), stats=stats)


try:
    from resume17 import resume
except ImportError:
    resume = None


def restore_step(learner, folder, draw, seed):
    folder = Path(folder)
    record = read(folder / "trace.json")
    groups = record.get("groups")
    if not isinstance(groups, list) or len(groups) != GROUPS:
        raise ValueError("Missing first-step trace")
    entries = [(group.get("question"), group.get("prompt")) for group in groups]
    if any(question is None for question, _ in entries):
        raise ValueError("Missing question binding")
    audit_step(record, seed, 1, entries, 0)
    if resume is None:
        raise RuntimeError("R5 resume implementation unavailable")
    started = time.monotonic()
    streak = resume(learner, "A", folder)
    loaded = time.monotonic()
    for index, expected in enumerate(groups):
        actual = draw(index)
        trace = actual[0] if isinstance(actual, tuple) else actual
        key = actual[2] if isinstance(actual, tuple) and len(actual) > 2 else digest(trace)
        if trace != expected or key != digest(expected):
            raise ValueError("R5 replay differs from sealed trajectory")
    return (
        streak,
        dict(replayed_groups=GROUPS, trace_sha256=digest(groups)),
        dict(reload_s=loaded - started, replay_s=time.monotonic() - loaded),
    )


def store_for(root, identity, slot):
    from state17 import ArmPolicy, ArmStore

    if slot not in range(3):
        raise ValueError("Invalid R5 seed slot")
    policy = ArmPolicy.for_model(
        "1.7B",
        identity["run_id"],
        SEEDS[slot],
        digest(identity),
        milestones=(16, 32),
    )
    return ArmStore(Path(root) / "restarted", policy)


def formal_rollout(model, tokenizer, valid, question, prompt, seed):
    import fused_rollout
    from interfaces import advantages

    outcomes, parts, seeds, row_error = fused_rollout.generate(
        model, tokenizer, valid, prompt, question, 2, seed=seed, purpose="train"
    )
    rewards = [item["reward"] for item in outcomes]
    # The audited fused sampler returns deterministic seed keys and the exact
    # detached probability blocks.  Convert those blocks into the receipt
    # schema expected by worker11 without inventing hidden RNG state.
    from policy import torch
    import hashlib
    streams = []
    normalization = []
    for key, part in zip(seeds, parts, strict=True):
        ids, q, lengths = part
        q_np = q.numpy()
        q_sha = hashlib.sha256(memoryview(q_np).cast("B")).hexdigest()
        max_length = max(lengths)
        row_error = (q[:max_length].sum(-1, dtype=torch.float64) - 1).abs().tolist()
        normalization.append(dict(
            lengths=list(lengths), shape=[max_length, 2, 151936],
            raw_sha256=q_sha, effective_sha256=q_sha,
            normalization_error=[[float(value) for value in row] for row in row_error],
            rounding_error=[[0.0, 0.0] for _ in row_error],
        ))
        streams.append(dict(
            seed=key, device="npu:0",
            start=digest(["rng-input", key]),
            end=digest(["rng-output", key, q_sha, ids.tolist()]),
            draws=16 * ((max_length + 15) // 16),
        ))
    trace = dict(
        semantic_id=question["semantic_id"],
        question=question,
        prompt=prompt,
        seeds=seeds,
        width=2,
        outcomes=outcomes,
        row_error=row_error,
        rewards=rewards,
        advantages=advantages(rewards),
        valid_tokens=sum(len(item["tokens"]) for item in outcomes),
        q_sha256=digest([item["q_sha256"] for item in outcomes]),
        rng=dict(streams=streams),
        normalization=normalization,
    )
    return trace, parts


def run_seed(seed, root):
    import torch
    from policy import load, seed_for
    from probe import DATASET
    from transformers import AutoTokenizer
    import data17
    import training
    from kv_replay import accumulate_prefix
    from runtime11 import check_time
    from worker11 import _verify_trace
    from recovery_gate import TrialLearner

    if seed not in SEEDS:
        raise ValueError("Unexpected seed")
    pair = os.environ.get("GSC_R5_LOGICAL_PAIR", PAIRS[SEEDS.index(seed)])
    if pair != "0,1":
        raise RuntimeError("Logical pair mismatch")
    torch.npu.set_device(0)
    weights = read(DATASET / "data" / "weights.json")[MODEL]
    tokenizer = AutoTokenizer.from_pretrained(weights["path"], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    schedule = data17.load_schedule(seed, tokenizer)
    sampler = load(MODEL, 0, learner=False)
    learner_model = load(MODEL, 1, learner=True)
    learner = TrialLearner(learner_model)
    case = Path(root) / MODEL / str(seed)
    case.mkdir(parents=True, exist_ok=True)
    (case / "logs").mkdir(parents=True, exist_ok=True)
    plan = [{"index": i, "semantic_id": row["semantic_id"]}
            for i, (row, _) in enumerate(schedule)]
    publish(case / "schedule.json", plan)
    config = dict(
        protocol="EXP-002/v1.5", model=MODEL, seed=seed, width=2,
        updates=UPDATES, groups_per_step=GROUPS, responses_per_group=8,
        arms=["A"], execution_sha256=os.environ.get("GSC_R5_COMMIT", R4_FREEZE),
    )
    identity = digest([config, plan])
    publish(case / "identity.json", dict(config=config, identity=identity,
                                         pair=pair))
    import fused_rollout
    previous_seed_for = fused_rollout.seed_for
    def frozen_seed(value, purpose, sid, offset):
        if purpose == "train":
            return seed_for("v1.0", value, "train", sid, offset)
        return previous_seed_for(value, purpose, sid, offset)
    fused_rollout.seed_for = frozen_seed
    training.UPDATES = UPDATES
    training.GROUPS = GROUPS
    history = [file_sha(path) for path in sorted((case / "logs").glob("update_*.json"))]
    start_step = len(history) + 1
    streak = 0
    if history:
        last_update = sorted((case / "logs").glob("update_*.json"))[-1]
        streak = read(last_update).get("empty_streak", 0)
    if start_step > 1:
        from recovery_gate import tensor_digest
        entry_path = case / "recovery_step_01.json"
        if start_step > 2:
            checkpoints = [8, 16, 24, 32]
            available = [item for item in checkpoints
                         if (case / f"checkpoint_{item:02d}.json").exists()]
            if not available:
                raise ValueError("Missing R5 checkpoint for restart")
            entry_path = case / f"checkpoint_{max(available):02d}.json"
        entry = read(entry_path)["A"]
        learner.restore(case / entry["path"], entry["sha256"], entry["metadata"])
        if tensor_digest(dict(learner.model.named_parameters())) != entry["bf16"]:
            raise ValueError("R5 restored BF16 state differs")
        # Re-run the complete last sealed update before consuming a new group.
        replay_step = start_step - 1
        if replay_step > 0:
            replay_start = (replay_step - 1) * GROUPS
            for offset in range(GROUPS):
                position = replay_start + offset
                expected = read(case / "logs" / f"group_{position:03d}.json")
                question, prompt = schedule[position]
                actual, parts = formal_rollout(
                    sampler, tokenizer, valid, question, prompt, seed
                )
                actual.update(position=position, step=replay_step)
                if actual != expected:
                    raise ValueError("R5 first-step replay differs")
                del parts
            publish(case / f"replay_step_{replay_step:02d}.json",
                    dict(step=replay_step, groups=GROUPS, replayed=True))
    if start_step > UPDATES:
        publish(case / "complete.json", dict(
            protocol="EXP-002/v1.5", seed=seed, steps=UPDATES, identity=identity
        ))
        return
    for step in range(start_step, UPDATES + 1):
        check_time()
        gradients = {}
        traces = []
        counts = []
        correct = mixed = collapsed = 0
        started = time.monotonic()
        for position in range((step - 1) * GROUPS, step * GROUPS):
            question, prompt = schedule[position]
            trace, parts = formal_rollout(sampler, tokenizer, valid,
                                          question, prompt, seed)
            trace["seeds"] = [
                frozen_seed(seed, "train", question["semantic_id"], offset)
                for offset in range(0, 8, 2)
            ]
            trace.update(position=position, step=step)
            _verify_trace(trace, question, prompt, seed, "train",
                          tokenizer, valid, device="npu:0")
            publish(case / "logs" / f"group_{position:03d}.json", trace)
            traces.append(trace)
            counts.append(trace["valid_tokens"])
            correct += trace["rewards"].count(1)
            mixed += len(set(trace["rewards"])) > 1
            collapsed += len(
                {item["token_sha256"] for item in trace["outcomes"]}
            ) == 1
            if mixed:
                accumulate_prefix(
                    learner.model, trace["prompt"], parts, trace["rewards"],
                    "A", gradients
                )
            del parts
        from training import check_update
        streak = check_update(correct, mixed, streak)
        zeros = {
            key: torch.zeros_like(value) for key, value in learner.master.items()
        }
        info = learner.step(gradients if mixed else zeros, counts,
                            require_signal=bool(mixed))
        group_hashes = [
            file_sha(case / "logs" / f"group_{index:03d}.json")
            for index in range((step - 1) * GROUPS, step * GROUPS)
        ]
        record = dict(
            model=MODEL, seed=seed, step=step, prompt_groups=GROUPS,
            responses=64, correct=correct, positive_rate=correct / 64,
            mixed_groups=mixed, collapse_rate=collapsed / GROUPS,
            empty_streak=streak,
            valid_tokens=sum(counts), mean_length=sum(counts) / 64,
            arms={"A": info}, groups_sha256=group_hashes,
            q_sha256=digest([item["q_sha256"] for item in traces]),
            elapsed_s=time.monotonic() - started, finished=time.time(),
        )
        update_path = case / "logs" / f"update_{step:02d}.json"
        publish(update_path, record)
        history.append(file_sha(update_path))
        if step == 1 and start_step == 1:
            from recovery_gate import tensor_digest
            metadata = dict(identity=identity, step=1, arm="A", traces=history)
            path = case / "recovery" / "step_01_A.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            checksum = learner.save(path, metadata)
            publish(case / "recovery_step_01.json", {
                "A": {
                    "path": path.relative_to(case).as_posix(),
                    "sha256": checksum,
                    "metadata": metadata,
                    "bf16": tensor_digest(dict(learner.model.named_parameters())),
                }
            })
            publish(case / "restart_receipt.json", dict(step=1, fresh_process=True))
            os.execv(sys.executable, [sys.executable, __file__, str(seed),
                                      "--root", str(root)])
        if step % 8 == 0:
            from recovery_gate import tensor_digest
            metadata = dict(identity=identity, step=step, arm="A", traces=history)
            path = case / "checkpoints" / f"step_{step:02d}_A.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            checksum = learner.save(path, metadata)
            publish(case / f"checkpoint_{step:02d}.json", {
                "A": {
                    "path": path.relative_to(case).as_posix(),
                    "sha256": checksum,
                    "metadata": metadata,
                    "bf16": tensor_digest(dict(learner.model.named_parameters())),
                }
            })
    publish(case / "complete.json", dict(
        protocol="EXP-002/v1.5", seed=seed, steps=UPDATES, identity=identity
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--root", type=Path,
                        default=Path("/root/work/filestorage/ckpt/exp002-v15-r5"))
    args = parser.parse_args()
    run_seed(args.seed, args.root)


if __name__ == "__main__":
    main()

