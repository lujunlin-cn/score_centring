"""One read-only A32 learner pair and one fixed sampler for EXP-002 v1.2.

The coordinator owns process isolation, the run lock and the deadline. Each
row_NNN.json is a commit point, published after the trace and payload hashes.
Incomplete attempts and replay attempts always have their own directories.
"""
from pathlib import Path
import os
import re
import time
import uuid

import input12
from build_data import rows, sha
from interfaces import advantages, grade, messages
import runtime11
from runtime11 import MODEL, SEEDS, check_time, digest, read
import worker11
from worker11 import record, retrieve


RELEASE = Path(__file__).resolve().parents[1]


def _inputs(seed, smoke):
    import policy
    from transformers import AutoTokenizer

    info = read(RELEASE / "input_check.json")
    dataset = info["dataset_check"]
    data = Path(dataset["root"])
    split = "smoke" if smoke else "test"
    names = ("weights.json", f"{split}.jsonl", f"{MODEL}_{split}.jsonl")
    for name in names:
        if sha(data / name) != dataset["hashes"][name]:
            raise ValueError(f"Changed dataset file {name}")
    pin = info["model_check"]
    weights = read(data / "weights.json")[MODEL]
    if weights["path"] != pin["model"] or weights["sha256"] != pin["hashes"]:
        raise ValueError("Mismatch between sampler and release model identities")
    if policy.DATA.resolve() != data.resolve():
        raise ValueError("Sampler data directory differs from the frozen release")
    tokenizer = AutoTokenizer.from_pretrained(pin["model"], local_files_only=True)
    if tokenizer.eos_token_id != 151645:
        raise ValueError("Unexpected EOS")
    valid = set(tokenizer.get_vocab().values())
    source = rows(data / f"{split}.jsonl")
    encoded = rows(data / f"{MODEL}_{split}.jsonl")
    plan = {}
    for phase in (("smoke",) if smoke else ("cal", "confirm")):
        questions = input12.cases(seed, phase)
        prompts = tokenizer.apply_chat_template(
            [messages("D", question) for question in questions],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
        entries = []
        for question, prompt in zip(questions, prompts, strict=True):
            i = question["split_index"]
            if (question != dict(source[i], split=phase, split_index=i)
                    or encoded[i] != prompt or not 1 <= len(prompt) <= 512):
                raise ValueError(f"Question or prompt changed for {phase} {i}")
            entries.append((question, prompt))
        plan[phase] = entries
    return plan, tokenizer, valid


def _auxiliary_key(seed, phase, trace):
    return digest(["EXP-002/v1.2", "independent_aux", phase, seed,
                   trace["semantic_id"], digest([trace["prompt"],
                   [item["tokens"] for item in trace["outcomes"]]])])


def _offline_trace(trace, question, seed):
    """Recheck saved text and frozen RNG identities without loading a tokenizer."""
    outcomes = trace["outcomes"]
    keys = [int(digest(["v1.0", seed, "probe", question["semantic_id"], offset])[:16], 16)
            & ((1 << 63) - 1) for offset in range(0, 8, 2)]
    if (len(outcomes) != 8 or trace["width"] != 2 or trace["seeds"] != keys
            or not 0 <= trace["row_error"] <= 2e-6
            or trace["q_sha256"] != digest([item["q_sha256"] for item in outcomes])
            or trace["rewards"] != [item["reward"] for item in outcomes]
            or trace["advantages"] != advantages(trace["rewards"])):
        raise ValueError("Invalid primary stream or reward summary")
    for item in outcomes:
        ids = item["tokens"]
        if (not 1 <= len(ids) <= 1024 or any(type(t) is not int or not 0 <= t < 151936 for t in ids)
                or 151645 in ids[:-1] or item["truncated"] != (ids[-1] != 151645)
                or (item["truncated"] and len(ids) != 1024)
                or digest(ids) != item["token_sha256"]
                or not re.fullmatch("[0-9a-f]{64}", item["q_sha256"])
                or grade(item["text"], question, item["invalid_token"]) != (
                    item["reward"], item["reason"], item["detail"])):
            raise ValueError("Invalid primary token or reward evidence")


def _inventory(folder, key, measurement):
    from estimators12 import METHODS

    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Missing or linked payload directory")
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("Payload links are not valid receipts")
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = sha(path)
    if set(files) != {"auxiliary.json", "cost.json"} | {
            f"{method}_{replica}.bin" for method in METHODS for replica in range(2)}:
        raise ValueError("Unexpected payload file set")
    proof = read(folder / "auxiliary.json")
    receipts = {name: value for name, value in files.items() if name.endswith(".bin")}
    if (digest(proof) != measurement["aux_sha256"] or proof["key"] != key
            or proof["payload_sha256"] != receipts):
        raise ValueError("Auxiliary digest or payload changed")
    for method in METHODS:
        for replica in range(2):
            if (folder / f"{method}_{replica}.bin").stat().st_size != measurement["payload_bytes"][method]:
                raise ValueError(f"Incorrect byte count for {method}")
    return files


def _summary(row, trace):
    if (row["lengths"] != [len(item["tokens"]) for item in trace["outcomes"]]
            or row["valid_tokens"] != trace["valid_tokens"] or row["rewards"] != trace["rewards"]
            or not re.fullmatch("[0-9a-f]{64}", row["aux_sha256"])):
        raise ValueError("Measurement disagrees with the primary trace")
    import stats12
    synthetic = row["phase"] == "smoke" and len(set(row["rewards"])) == 1
    scoring = [1] + [0]*7 if synthetic else row["rewards"]
    if (row["smoke_coefficients"] is not synthetic
            or row["coefficients"] != [(x - sum(scoring)/8)/7 for x in scoring]):
        raise ValueError("Wrong reconstruction coefficients")
    stats12._measure(dict(row, rewards=scoring))


def _read_phase(root, seed, phase, entries, identity, resources=None):
    folder = root / "seeds" / str(seed) / phase
    files = sorted(folder.glob("row_*.json"))
    if len(files) > len(entries) or any(p.name != f"row_{i:03d}.json" for i, p in enumerate(files)):
        raise ValueError(f"Noncontiguous {phase} checkpoint journal")
    history = []
    for index, path in enumerate(files):
        row = retrieve(path)
        question, prompt = entries[index]
        if (row["seed"] != seed or row["phase"] != phase or row["index"] != index
                or row["semantic_id"] != question["semantic_id"] or row["execution"] != identity):
            raise ValueError(f"Stale {phase} receipt")
        attempt = root / row["trace_path"]
        if (attempt.parent.parent != folder / "attempts" or attempt.name != "trace.json"
                or not re.fullmatch(f"{index:03d}_[a-f0-9]{{32}}", attempt.parent.name)
                or attempt.parent.is_symlink() or attempt.is_symlink()
                or root / row["payload_path"] != attempt.parent / "payload"):
            raise ValueError("Invalid attempt references")
        trace = retrieve(attempt)
        if (digest(trace) != row["trace_sha256"] or trace["semantic_id"] != row["semantic_id"]
                or trace["prompt"] != prompt or row["aux_key"] != _auxiliary_key(seed, phase, trace)
                or _inventory(root / row["payload_path"], row["aux_key"], row) != row["payload_files"]):
            raise ValueError(f"Changed evidence for {phase} {index}")
        if resources is None:
            _offline_trace(trace, question, seed)
        else:
            sampler, _, tokenizer, valid = resources
            worker11._verify_trace(trace, question, prompt, seed, "probe", tokenizer, valid,
                                   device=worker11._activate(sampler))
        _summary(row, trace)
        history.append(row)
    return history


def _one(root, seed, phase, index, entry, identity, resources, previous=None):
    import measure12

    check_time()
    sampler, models, tokenizer, valid = resources
    question, prompt = entry
    folder = root / "seeds" / str(seed) / phase
    replay = previous is not None
    attempts = folder / ("replays" if replay else "attempts")
    attempt = attempts / f"{index:03d}_{uuid.uuid4().hex}"
    payload = attempt / "payload"
    payload.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    device = worker11._activate(sampler)
    trace, parts = runtime11.draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
    worker11._verify_trace(trace, question, prompt, seed, "probe", tokenizer, valid, device=device)
    sample_s = time.perf_counter() - start
    trace_path = attempt / "trace.json"
    record(trace_path, trace)
    trace_hash = digest(trace)
    key = _auxiliary_key(seed, phase, trace)
    if replay and (trace_hash != previous["trace_sha256"] or key != previous["aux_key"]):
        raise ValueError("Recovery failed to reproduce primary trace")
    check_time()
    measurement = measure12.measure(models, trace, parts, key, payload,
                                    smoke=phase == "smoke", replay=replay)
    del parts
    if digest(trace) != trace_hash:
        raise ValueError("Measurement modified the primary trace")
    files = _inventory(payload, key, measurement)
    if replay:
        for field in ("aux_sha256", "payload_bytes", "valid_tokens", "lengths", "rewards",
                      "smoke_coefficients", "coefficients"):
            if measurement[field] != previous[field]:
                raise ValueError(f"Recovery mismatch for {field}")
        record(attempt / "verified.json", dict(row_sha256=digest(previous), execution=identity,
                                               trace_sha256=trace_hash, aux_sha256=previous["aux_sha256"]))
        print("REPLAY_VERIFIED", seed, phase, index, flush=True)
        return previous

    row = dict(measurement, seed=seed, phase=phase, index=index, semantic_id=question["semantic_id"],
               execution=identity, trace_sha256=trace_hash, trace_path=trace_path.relative_to(root).as_posix(),
               aux_key=key, payload_path=payload.relative_to(root).as_posix(), payload_files=files,
               sample_s=sample_s, elapsed_s=time.perf_counter() - start)
    _summary(row, trace)
    record(folder / f"row_{index:03d}.json", row)
    print("GROUP_COMMITTED", seed, phase, index, trace["valid_tokens"], row["elapsed_s"], flush=True)
    return row


def _history(root, seed, plan, identity, resources=None):
    case = root / "seeds" / str(seed)
    histories = {phase: _read_phase(root, seed, phase, entries, identity, resources)
                 for phase, entries in plan.items()}
    if "confirm" in plan:
        barrier = root / "barriers" / "calibration" / "complete.json"
        if histories["confirm"] and not barrier.exists():
            raise ValueError("Confirmation exists without calibration seal")
        if (case / "calibration.json").exists() or barrier.exists():
            expected = dict(seed=seed, execution=identity, rows=[digest(row) for row in histories["cal"]])
            if len(histories["cal"]) != 8 or retrieve(case / "calibration.json") != expected:
                raise ValueError("Sealed calibration is incomplete or changed")
            if barrier.exists():
                worker11._check_barrier(root, "calibration", identity, seed, expected)
    if (case / "finished.json").exists():
        expected = dict(seed=seed, execution=identity, smoke="smoke" in plan,
                        rows=[digest(row) for history in histories.values() for row in history])
        if (any(len(histories[k]) != len(v) for k, v in plan.items())
                or retrieve(case / "finished.json") != expected):
            raise ValueError("Sealed run is incomplete or changed")
    return histories


def collect(root, seed, *, smoke=False):
    """Return committed rows up to the cutoff. Full token decoding runs on the NPU host."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Unknown seed")
    root = Path(root)
    identity = digest(read(root / "execution_freeze.json"))
    case = root / "seeds" / str(seed)
    if not (case / "policies.json").exists() and not list(case.glob("*/row_*.json")):
        if ((case / "finished.json").exists() or (case / "calibration.json").exists()
                or (root / "barriers" / "calibration" / "complete.json").exists()):
            raise ValueError("Missing sealed seed")
        return []
    policies = retrieve(case / "policies.json")
    frozen = input12.input_manifest()["snapshots"][str(seed)]
    if (policies["execution"] != identity or policies["seed"] != seed
            or policies["model"] != MODEL or policies["smoke"] is not smoke
            or policies["snapshot_sha256"] != frozen["sha256"]
            or policies["learner"] != frozen["state"]["bf16_sha256"]
            or policies["inputs_sha256"] != input12.MANIFEST_FILE_SHA256
            or policies["primary_stream"] != ["v1.0", "probe"]):
        raise ValueError("Seed provenance mismatch")
    plan = {}
    for phase in (("smoke",) if smoke else ("cal", "confirm")):
        plan[phase] = list(zip(input12.cases(seed, phase), policies["prompts"][phase], strict=True))
    histories = _history(root, seed, plan, identity)
    return [row for history in histories.values() for row in history]


def _journal(root, seed, plan, identity, resources):
    case = root / "seeds" / str(seed)
    histories = _history(root, seed, plan, identity, resources)

    latest = next((phase for phase in reversed(plan) if histories[phase]), None)
    rows_done = []
    for phase, entries in plan.items():
        history = histories[phase]
        if phase == latest:
            i = len(history)-1
            _one(root, seed, phase, i, entries[i], identity, resources, history[i])
        for index in range(len(history), len(entries)):
            row = _one(root, seed, phase, index, entries[index], identity, resources)
            history.append(row)
            if phase == "smoke":
                _one(root, seed, phase, index, entries[index], identity, resources, row)
        rows_done.extend(history)
        if phase == "cal":
            check_time()
            seal = dict(seed=seed, execution=identity, rows=[digest(item) for item in history])
            record(case / "calibration.json", seal)
            worker11.barrier(root, "calibration", seed, seal)
            worker11._check_barrier(root, "calibration", identity, seed, seal)
    return rows_done


def run(root, slot, snapshot, *, smoke=False):
    """Execute or resume one process-local pair; return verified rows in protocol order."""
    import torch
    import torch_npu
    import verl.utils.activation_offload
    from policy import load

    root, snapshot = Path(root), Path(snapshot)
    if (type(slot) is not int or slot not in range(3) or not root.is_absolute()
            or torch.npu.device_count() != 2 or not runtime11.dual()
            or os.environ["EXP002_PAIR"] != runtime11.pair_for(slot)):
        raise RuntimeError("Expected a six-card allocation with two devices visible to each slot")
    torch.use_deterministic_algorithms(True, warn_only=False)
    check_time()
    identity = digest(read(root / "execution_freeze.json"))
    seed = SEEDS[slot]
    case = root / "seeds" / str(seed)
    plan, tokenizer, valid = _inputs(seed, smoke)
    frozen = input12.input_manifest()["snapshots"][str(seed)]
    sampler = load(MODEL, 0, learner=False)
    try:
        models = [input12.load_snapshot(seed, snapshot, device) for device in (0, 1)]
        sampler_hash = worker11._policy_hash(sampler)
        learner_hash = frozen["state"]["bf16_sha256"]
        record(case / "policies.json", dict(execution=identity, seed=seed, model=MODEL, smoke=smoke,
               sampler=sampler_hash, snapshot_sha256=frozen["sha256"], learner=learner_hash,
               inputs_sha256=input12.MANIFEST_FILE_SHA256, primary_stream=["v1.0", "probe"],
               prompts={phase: [prompt for _, prompt in entries] for phase, entries in plan.items()},
               tokenizer=digest([tokenizer.get_vocab(), tokenizer.eos_token_id, tokenizer.chat_template])))
        results = _journal(root, seed, plan, identity, (sampler, models, tokenizer, valid))
        if (worker11._policy_hash(sampler) != sampler_hash
                or any(worker11._policy_hash(model) != learner_hash for model in models)):
            raise ValueError("Sampler or learner parameters changed")
        record(case / "finished.json", dict(seed=seed, execution=identity, smoke=smoke,
                                             rows=[digest(row) for row in results]))
        return results
    finally:
        runtime11.release_sampler(sampler)
