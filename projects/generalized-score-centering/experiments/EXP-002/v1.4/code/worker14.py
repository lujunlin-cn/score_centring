"""One fixed sampler and two copies of one frozen learner. Commit by complete group."""
from pathlib import Path
import os
import re
import time
import uuid

import c23
import input12
import input14
import runtime11
import stats14
import worker11
import worker12
from build_data import rows, sha
from interfaces import messages
from runtime11 import MODEL, SEEDS, check_time, digest, read
from worker11 import record, retrieve

PAYLOADS = {f"{name}_{i}.bin": name for name in ("Ptail", "MC6", "C23", "TOP32")
            for i in range(1 if name == "TOP32" else 2)}


def inputs(seed, phase):
    import policy
    from transformers import AutoTokenizer

    data = read(input14.UPSTREAM / "input_check.json")["dataset_check"]
    split = "smoke" if phase == "smoke" else "test"
    folder = Path(data["root"])
    for name, expected in data["hashes"].items():
        candidate = folder / name
        if not candidate.is_file() or sha(candidate) != expected:
            raise ValueError(f"Dataset receipt changed: {name}")
    if policy.DATA.resolve() != folder.resolve():
        raise ValueError("Data directory changed")
    weights = read(folder / "weights.json")[MODEL]
    pin = read(input14.UPSTREAM / "input_check.json")["model_check"]
    if weights["path"] != pin["model"] or weights["sha256"] != pin["hashes"]:
        raise ValueError("Behavior model mismatch")
    tokenizer = AutoTokenizer.from_pretrained(pin["model"], local_files_only=True)
    if tokenizer.eos_token_id != 151645:
        raise ValueError("Tokenizer EOS changed")
    source = rows(folder / f"{split}.jsonl")
    encoded = rows(folder / f"{MODEL}_{split}.jsonl")
    entries = []
    for item in input14.cases(seed, phase):
        i = item["split_index"]
        prompt = tokenizer.apply_chat_template(messages("D", item), tokenize=True,
                                               enable_thinking=False, add_generation_prompt=True,
                                               return_dict=False)
        if (item != dict(source[i], split=phase, split_index=i)
                or not 1 <= len(prompt) <= 512 or encoded[i] != prompt):
            raise ValueError(f"Changed question or prompt at {phase} {i}")
        entries.append((item, prompt))
    return entries, tokenizer, set(tokenizer.get_vocab().values())


def auxiliary_key(seed, question, trace):
    group_key = c23.derive_key(semantic_id=question["semantic_id"], seed=seed,
                               phase=question["split"], group=question["split_index"])
    return digest([group_key, digest(trace)])


def inventory(folder, key, row):
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Missing or linked wire folder")
    files = {}
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Unexpected subdirectory or link")
        files[path.name] = sha(path)
    if set(files) != set(PAYLOADS) | {"auxiliary.json", "cost.json"}:
        raise ValueError("Unexpected payload file set")
    proof = read(folder / "auxiliary.json")
    if (digest(proof) != row["aux_sha256"] or proof["key"] != key
            or proof["payload_sha256"] != {name: files[name] for name in PAYLOADS}
            or proof["lengths"] != row["lengths"] or proof["valid_tokens"] != row["valid_tokens"]
            or proof["payload_bytes"] != row["payload_bytes"]):
        raise ValueError("Invalid message receipt")
    for name, method in PAYLOADS.items():
        if (folder / name).stat().st_size != row["payload_bytes"][method]:
            raise ValueError(f"Byte count differs for {name}")
    return files


def verify_row(root, row, seed, phase, index, entry, identity, resources=None):
    question, prompt = entry
    if (row["seed"], row["phase"], row["index"], row["split_index"], row["semantic_id"],
            row["execution"]) != (seed, phase, index, question["split_index"],
                                  question["semantic_id"], identity):
        raise ValueError("Stale group or wrong test case")
    base = root / "seeds" / str(seed) / phase / "attempts"
    path = root / row["trace_path"]
    if (path.parent.parent != base or path.name != "trace.json" or path.is_symlink()
            or path.parent.is_symlink() or not re.fullmatch(f"{index:03d}_[a-f0-9]{{32}}", path.parent.name)
            or path.parent / "payload" != root / row["payload_path"]):
        raise ValueError("Invalid group evidence path")
    trace = retrieve(path)
    key = auxiliary_key(seed, question, trace)
    if (digest(trace) != row["trace_sha256"] or trace["prompt"] != prompt
            or trace["semantic_id"] != row["semantic_id"] or row["aux_key"] != key
            or row["lengths"] != [len(o["tokens"]) for o in trace["outcomes"]]
            or row["valid_tokens"] != trace["valid_tokens"] or row["rewards"] != trace["rewards"]
            or inventory(path.parent / "payload", key, row) != row["payload_files"]):
        raise ValueError("Trace, auxiliary key or payload changed")
    worker12._offline_trace(trace, question, seed)
    if resources is not None:
        sampler, _, tokenizer, valid = resources
        worker11._verify_trace(trace, question, prompt, seed, "probe", tokenizer, valid,
                               device=worker11._activate(sampler))
    stats14.validate_row(row)


def provenance(seed, phase, identity, entries):
    frozen = input12.input_manifest()["snapshots"][str(seed)]
    return dict(execution=identity, seed=seed, model=MODEL, phase=phase,
                snapshot_sha256=frozen["sha256"], learner=frozen["state"]["bf16_sha256"],
                inputs_sha256=sha(input14.ROOT / "inputs.json"), primary_stream=["v1.0", "probe"],
                prompts=[prompt for _, prompt in entries])


def collect(root, seed, phase, *, resources=None, require_finished=False):
    case = root / "seeds" / str(seed)
    identity = digest(read(root / "execution_freeze.json"))
    policies = retrieve(case / "policies.json")
    entries = list(zip(input14.cases(seed, phase), policies["prompts"], strict=True))
    for key, expected in provenance(seed, phase, identity, entries).items():
        if policies[key] != expected:
            raise ValueError(f"Seed binding mismatch: {key}")
    files = sorted((case / phase).glob("row_*.json"))
    if len(files) > len(entries):
        raise ValueError("Unexpected extra rows")
    history = []
    for i, path in enumerate(files):
        if path.name != f"row_{i:03d}.json" or path.is_symlink():
            raise ValueError("Noncontiguous journal")
        row = retrieve(path)
        if row["previous"] != (digest(history[-1]) if history else digest(policies)):
            raise ValueError("Broken receipt chain")
        verify_row(root, row, seed, phase, i, entries[i], identity, resources)
        history.append(row)
    if require_finished or (case / "finished.json").exists():
        if (len(history) != len(entries)
                or retrieve(case / "finished.json") != end_marker(history, identity, seed)):
            raise ValueError("Missing or changed seed seal")
    return history


def verify_boundary(root, row, verified):
    """Validate bytes from a fresh process. Timing files can differ on replay."""
    evidence = retrieve(verified)
    attempt = verified.parent
    trace = retrieve(attempt / "trace.json")
    files = inventory(attempt / "payload", row["aux_key"], row)
    expected = dict(row_sha256=digest(row), execution=row["execution"],
                    trace_sha256=row["trace_sha256"], aux_sha256=row["aux_sha256"])
    if (any(evidence[k] != v for k, v in expected.items())
            or digest(trace) != row["trace_sha256"] or evidence["replay_files"] != files
            or evidence["pid"] == row["pid"] or evidence["replay_s"] <= 0
            or any(files[k] != row["payload_files"][k] for k in files if k != "cost.json")
            or verified.is_symlink() or attempt.is_symlink()
            or attempt.parent != (root / row["trace_path"]).parents[2] / "replays"
            or not re.fullmatch(f"{row['index']:03d}_[a-f0-9]{{32}}", attempt.name)):
        raise ValueError("Replay evidence changed or process was reused")
    return digest(evidence)


def end_marker(history, identity, seed):
    if history[0]["phase"] == "development" and not any(sum(r["rewards"]) for r in history):
        raise ValueError(f"All zero rewards for seed {seed}")
    return dict(seed=seed, execution=identity, rows=[digest(r) for r in history])


def one(root, seed, phase, index, entry, identity, resources, chain, previous=None):
    import measure14

    check_time()
    sampler, models, tokenizer, valid = resources
    question, prompt = entry
    folder = root / "seeds" / str(seed) / phase
    replay = previous is not None
    attempt = folder / ("replays" if replay else "attempts") / f"{index:03d}_{uuid.uuid4().hex}"
    attempt.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    device = worker11._activate(sampler)
    trace, parts = runtime11.draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
    sample_s = time.perf_counter() - start
    record(attempt / "trace.json", trace)
    worker11._verify_trace(trace, question, prompt, seed, "probe", tokenizer, valid, device=device)
    key, trace_hash = auxiliary_key(seed, question, trace), digest(trace)
    if replay and (trace_hash != previous["trace_sha256"] or key != previous["aux_key"]):
        raise ValueError("Previous trajectory cannot be reproduced")
    print("DRAW", seed, phase, index, trace["valid_tokens"], trace["rewards"], round(sample_s, 2), flush=True)
    payload = attempt / "payload"
    data = measure14.measure(models, trace, parts, key, payload, smoke=phase == "smoke", replay=replay)
    del parts
    if digest(trace) != trace_hash:
        raise ValueError("Trace was modified during measurement")
    files = inventory(payload, key, data)
    if replay:
        for field in ("aux_sha256", "payload_bytes", "valid_tokens", "lengths", "rewards",
                      "smoke_coefficients", "coefficients"):
            if data[field] != previous[field]:
                raise ValueError(f"Recovery mismatch for {field}")
        record(attempt / "verified.json", dict(row_sha256=digest(previous), execution=identity,
               trace_sha256=trace_hash, aux_sha256=previous["aux_sha256"], pid=os.getpid(),
               replay_s=time.perf_counter()-start, replay_files=files))
        print("REPLAY_VERIFIED", seed, phase, index, flush=True)
        return previous
    row = dict(data, seed=seed, phase=phase, index=index, split_index=question["split_index"],
               semantic_id=question["semantic_id"], execution=identity, previous=chain, pid=os.getpid(),
               trace_sha256=trace_hash, trace_path=(attempt/"trace.json").relative_to(root).as_posix(),
               aux_key=key, payload_path=payload.relative_to(root).as_posix(), payload_files=files,
               sample_s=sample_s, elapsed_s=time.perf_counter()-start)
    verify_row(root, row, seed, phase, index, entry, identity)
    check_time()
    record(folder / f"row_{index:03d}.json", row)
    print("GROUP_COMMITTED", seed, phase, index, trace["valid_tokens"], row["elapsed_s"], flush=True)
    return row


def run(root, slot, phase, stop_after_smoke=False):
    import torch
    import torch_npu
    import verl.utils.activation_offload
    from policy import load

    input14.verify_upstream()
    if (torch.npu.device_count() != 2 or not runtime11.dual()
            or os.environ["EXP002_PAIR"] != runtime11.pair_for(slot)):
        raise RuntimeError("Two logical devices required per seed")
    torch.use_deterministic_algorithms(True, warn_only=False)
    check_time()
    identity = digest(read(root / "execution_freeze.json"))
    seed = SEEDS[slot]
    case = root / "seeds" / str(seed)
    entries, tokenizer, valid = inputs(seed, phase)
    policy = provenance(seed, phase, identity, entries)
    sampler = load(MODEL, 0, learner=False)
    try:
        models = [input12.load_snapshot(seed, input14.snapshot(seed), device) for device in (0, 1)]
        policy.update(sampler=worker11._policy_hash(sampler),
                      tokenizer=digest([tokenizer.get_vocab(), tokenizer.eos_token_id, tokenizer.chat_template]))
        record(case / "policies.json", policy)
        resources = (sampler, models, tokenizer, valid)
        history = collect(root, seed, phase, resources=resources)
        if history:
            i = len(history) - 1
            one(root, seed, phase, i, entries[i], identity, resources, None, history[-1])
        for i in range(len(history), len(entries)):
            chain = digest(history[-1]) if history else digest(policy)
            history.append(one(root, seed, phase, i, entries[i], identity, resources, chain))
        if (worker11._policy_hash(sampler) != policy["sampler"]
                or any(worker11._policy_hash(m) != policy["learner"] for m in models)):
            raise ValueError("Frozen model has changed")
        seal = end_marker(history, identity, seed)
        if stop_after_smoke:
            print("SMOKE_EXIT_AT_BOUNDARY", seed, flush=True)
            return
        record(case / "finished.json", seal)
    finally:
        runtime11.release_sampler(sampler)
