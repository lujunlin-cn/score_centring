"""One immutable D22-C execution bundle. Run with python3 -I -B paired.pyz."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback
import uuid
import zipfile


BUNDLE = Path(sys.argv[0]).resolve()
BASE = Path("/root/work/hajimi2026/releases/gsc11-six-6486504be6/code")
CORPUS = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6")
OUTPUT = Path("/root/work/filestorage/ckpt/exp002-v17-d22")
ARMS = ("L0", "MC6", "C23")
SEEDS = (2026121401, 2026121402, 2026121403)
MODEL = "Qwen3-1.7B"
PARAMETERS = 1720574976
BASE_HASH = "c41b25a55b2da7b11882da5951db5508681556d188e6bbe874d3ed560fe8a00e"
PINS = {
    "weights.json": "5c16d9d026dde271187fb560aabe06d061ed55140e8c59fa4b86d418c291326c",
    "data_manifest.json": "54d900ae021eace76db1b5c39e7f0103fb6236958c137edf939f0f9d701ab090",
    MODEL + ".json": "f939067bb718fa119f25b46a73625151a27eba51cc049141da087354b0074981",
    "train.jsonl": "0c4991a0f3ec3ca889eaa05588b947567726355ec9b932982111dcd8b5f5a718",
    MODEL + "_train.jsonl": "d88d4debfddbe16d9a15013d978c1643567e625c5195553514751b983caeb53a",
    "validation.jsonl": "77aee7e79a2bd6dca04ce300a2f78ffca3a18a63a6b14386d9b46a6fe7f55fa9",
    MODEL + "_validation.jsonl": "fec86414f248ade5310c4bca41d8dde3799fd103c20c2d462700de152308e47a",
}
sys.path.insert(1, str(BASE))
os.environ.update(OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_OFFLINE="1", EXP002_PAIR="0,1")


def file_hash(path):
    import hashlib
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def event(kind, **values):
    print(json.dumps(dict(time=now(), event=kind, **values), allow_nan=False), flush=True)


def read(path):
    return json.loads(path.read_bytes())


def identity():
    from importlib.metadata import version
    source = sha256()
    for path in sorted(BASE.glob("*.py")):
        source.update(path.name.encode())
        source.update(sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    if source.hexdigest() != BASE_HASH:
        raise ValueError("Changed source release")
    for name, pin in PINS.items():
        if file_hash(CORPUS / "data" / name) != pin:
            raise ValueError("Input changed: " + name)
    with zipfile.ZipFile(BUNDLE) as bundle:
        commit = bundle.read("commit").decode()
    packages = {k: version(k) for k in ("torch", "torch-npu", "numpy", "transformers", "verl")}
    return dict(protocol="EXP-002/v1.7", commit=commit, bundle=file_hash(BUNDLE), base=BASE_HASH,
                packages=packages, inputs=PINS, model=MODEL, parameters=PARAMETERS, seeds=list(SEEDS),
                arms=list(ARMS), updates=4, groups=8, responses=8, lr=0.01, clip=1.0, width=2,
                losses="selected_minus_detached_center", learner="tail_vector_b", sampler="linked_verl")


def inputs(seed):
    import data17
    from build_data import rows
    from interfaces import messages, templates
    from transformers import AutoTokenizer
    data = CORPUS / "data"
    info = read(data / "weights.json")[MODEL]
    manifest = read(data / "data_manifest.json")
    tokenizer = AutoTokenizer.from_pretrained(info["path"], local_files_only=True)
    if (tokenizer.eos_token_id != 151645 or manifest["templates"] != templates("D")
            or Path(info["path"]) != Path("/root/work/filestorage/models") / MODEL):
        raise ValueError("Model or prompt differs")
    with zipfile.ZipFile(BUNDLE) as bundle:
        table = json.loads(bundle.read("question_table.json"))
    schedule = data17._schedules(table, rows(data / "train.jsonl"), rows(data / (MODEL + "_train.jsonl")),
                                 manifest["splits"]["train"])[seed][:32]
    validation = list(zip(rows(data / "validation.jsonl"), rows(data / (MODEL + "_validation.jsonl")),
                          strict=True))
    selected = schedule + validation
    if len(validation) != 32 or len({r["semantic_id"] for r, _ in selected}) != len(selected):
        raise ValueError("Overlapping or missing inputs")
    for row, prompt in selected:
        rendered = tokenizer.apply_chat_template(messages("D", row), tokenize=True,
            enable_thinking=False, add_generation_prompt=True, return_dict=False)
        if prompt != rendered or row["interface"] != "tags":
            raise ValueError("Prompt replay mismatch")
    return tokenizer, set(tokenizer.get_vocab().values()), schedule, validation


def sample(model, tokenizer, valid, item, seed, purpose):
    import torch
    from runtime11 import draw
    from worker11 import _verify_trace
    from measure12 import _validate
    question, prompt = item
    torch.npu.set_device(0)
    start = perf_counter()
    trace, parts = draw(model, tokenizer, valid, question, prompt, seed, purpose)
    torch.npu.synchronize()
    elapsed = perf_counter() - start
    _verify_trace(trace, question, prompt, seed, purpose, tokenizer, valid, device="npu:0")
    if purpose == "train":
        _validate(parts, trace)
    return trace, parts, elapsed


def encode_group(parts, trace, seed, position, folder, costs):
    from measure12 import _positions
    from packets import encode, packet_digest
    from runtime11 import digest, publish

    key = digest(["D22-C/v1.7", seed, position, trace["semantic_id"], trace["q_sha256"]])
    lengths = [len(outcome["tokens"]) for outcome in trace["outcomes"]]
    packets = []
    for index, (_, center, _) in enumerate(parts):
        active, positions = _positions(lengths, index)
        raw = center.raw_rows.numpy().reshape(-1, 151936)
        wire = encode(raw[active], positions, key, costs)
        packets.append(wire)
        for name, data in wire.items():
            with (folder / f"{name}_{index}.bin").open("xb") as stream:
                stream.write(data)
    publish(folder / "trace.json", trace)
    receipt = dict(position=position, key=key, lengths=lengths, q=trace["q_sha256"],
                   trace=digest(trace), packets=packet_digest(packets), rewards=trace["rewards"],
                   valid_tokens=trace["valid_tokens"], semantic_id=trace["semantic_id"])
    publish(folder / "receipt.json", receipt)
    return packets, receipt


def gradient(model, groups, arm, costs):
    import torch
    import fast_learner
    from gram11 import _hash
    from measure12 import _positions
    from objective import backward_fp32
    from packets import decode, packet_digest
    from runtime11 import digest

    torch.npu.set_device(1)
    torch.npu.reset_peak_memory_stats()
    accumulated = {}
    for parts, trace, wires, receipt in groups:
        if (digest(trace) != receipt["trace"] or packet_digest(wires) != receipt["packets"]
                or trace["q_sha256"] != receipt["q"]):
            raise ValueError("Paired data changed")
        if len(set(trace["rewards"])) == 1:
            continue
        for index, (tokens, center, lengths) in enumerate(parts):
            if arm == "L0":
                if _hash(center) != trace["normalization"][index]["effective_sha256"]:
                    raise ValueError("Detached center changed")
                estimate = center
            else:
                start = perf_counter()
                active, _ = _positions(receipt["lengths"], index)
                estimate = torch.from_numpy(decode(wires[index][arm], active, center.shape,
                                                   23 if arm == "C23" else 0))
                costs["decode_s"] += perf_counter() - start
            if estimate.requires_grad or estimate.dtype != torch.float32:
                raise ValueError("Invalid frozen center")
            mask = torch.arange(len(tokens))[:, None] < torch.tensor(lengths)
            factors = mask * torch.tensor(trace["advantages"][2*index:2*index+2], dtype=torch.float32)
            prompt = torch.tensor([trace["prompt"]] * 2, dtype=torch.long)
            start = perf_counter()
            moved = tuple(t.to("npu:1") for t in (prompt, tokens, estimate, factors))
            torch.npu.synchronize()
            costs["h2d_s"] += perf_counter() - start
            costs["h2d_bytes"] += sum(t.numel() * t.element_size() for t in moved)
            start = perf_counter()
            terms = fast_learner.replay(model, *moved, "B", tail=True, vector_b=True)
            torch.npu.synchronize()
            costs["forward_s"] += perf_counter() - start
            start = perf_counter()
            backward_fp32(model, terms, accumulated)
            torch.npu.synchronize()
            costs["backward_s"] += perf_counter() - start
            del terms, moved, estimate
        event("backward", arm=arm, position=receipt["position"], seconds=costs["backward_s"])
    costs["peak_allocated_bytes"] = torch.npu.max_memory_allocated()
    if not accumulated:
        return {k: torch.zeros_like(v, device="cpu", dtype=torch.float32) for k, v in model.named_parameters()}
    if sum(g.numel() for g in accumulated.values()) != PARAMETERS:
        raise RuntimeError("Gradient coverage mismatch")
    start = perf_counter()
    host = {k: g.cpu() for k, g in accumulated.items()}
    torch.npu.synchronize()
    costs["d2h_s"] += perf_counter() - start
    costs["d2h_bytes"] = 4 * PARAMETERS
    return host

def geometry(reference, candidate, scale=1.0):
    """Compare actual full-parameter tensors, including cross-group inner products."""
    import torch
    if list(reference) != list(candidate):
        raise ValueError("Inconsistent parameter layout")
    aa = ab = bb = diff = 0.
    with torch.no_grad():
        for name in reference:
            left, right = reference[name], candidate[name]
            if left.shape != right.shape or left.dtype != right.dtype:
                raise ValueError("Tensor mismatch")
            for x, y in zip(left.reshape(-1).split(2**22), right.reshape(-1).split(2**22), strict=True):
                x, y = x.double(), y.double()
                aa += x.dot(x).item()
                bb += y.dot(y).item()
                ab += x.dot(y).item()
                delta = x - y
                diff += delta.dot(delta).item()
    if not all(map(math.isfinite, [aa, bb, ab, diff])):
        raise ArithmeticError("Nonfinite geometry")
    return dict(reference_norm=math.sqrt(aa) * scale, norm=math.sqrt(bb) * scale,
                cosine=ab / math.sqrt(aa * bb) if aa * bb else None,
                norm_error=abs(math.sqrt(aa) - math.sqrt(bb)) * scale, error2=diff * scale**2)


def evidence(folder):
    return {str(path.relative_to(folder)): file_hash(path)
            for path in sorted(folder.rglob("*")) if path.is_file() and path.name != "seal.json"}


def check_seal(folder, experiment, seed, step, parent):
    from runtime11 import digest
    seal = read(folder / "seal.json")
    if (seal["seed"], seal["step"], seal["experiment"], seal["parent"]) != (
            seed, step, digest(experiment), parent):
        raise ValueError("Broken step lineage")
    if evidence(folder) != seal["files"]:
        raise ValueError("Invalid checkpoint or evidence digest")
    metric = read(folder / "step.json")
    if metric["seed"] != seed or metric["step"] != step or set(metric["arms"]) != set(ARMS):
        raise ValueError("Wrong step")
    for arm in ARMS:
        entry = metric["arms"][arm]
        if (entry["checkpoint"] != seal["files"][arm + ".pt"]
                or entry["sgd"]["valid_tokens"] != metric["tokens"]
                or entry["batch"] != metric["batch"]):
            raise ValueError("Broken paired checkpoint identity")
    return digest(seal)


def verify_state(trial, expected_bf16):
    from recovery_gate import tensor_digest
    if tensor_digest(dict(trial.model.named_parameters())) != expected_bf16:
        raise RuntimeError("Learner projection differs after restoration")
    config = trial.optimizer.param_groups[0]
    if (trial.optimizer.state or config["lr"] != 0.01 or config["momentum"] or config["weight_decay"]
            or config["maximize"] or config["nesterov"]):
        raise RuntimeError("Wrong SGD state")


def checkpoint_metadata(experiment, seed, step, arm, batch):
    from runtime11 import digest
    return dict(experiment=digest(experiment), seed=seed, step=step, arm=arm, batch=batch)


def restore(trial, folder, experiment, seed, step, arm):
    entry = read(folder / "step.json")["arms"][arm]
    trial.restore(folder / (arm + ".pt"), entry["checkpoint"],
                  checkpoint_metadata(experiment, seed, step, arm, entry["batch"]))
    verify_state(trial, entry["bf16"])


def start_worker():
    import torch
    import torch_npu
    torch.set_num_threads(8)
    if torch.npu.device_count() != 2:
        raise ValueError("Expected test pair")
    os.chdir(CORPUS)
    return torch


def reload_test(root, seed, step):
    started = perf_counter()
    from recovery_gate import TrialLearner
    from runtime11 import digest, publish
    from policy import load
    experiment = identity()
    parent = None
    for index in range(1, step + 1):
        folder = root / str(seed) / f"step-{index:02}"
        parent = check_seal(folder, experiment, seed, index, parent)
    model = load(MODEL, 1, learner=True)
    trial = TrialLearner(model)
    for arm in ARMS:
        restore(trial, folder, experiment, seed, step, arm)
    publish(folder.parent / f"reload-{step:02}.json",
            dict(seed=seed, step=step, seal=parent, arms=list(ARMS), verified=True))
    event("reload_passed", seed=seed, step=step, seal=parent, elapsed_s=perf_counter()-started)


def evaluate(sampler, states, tokenizer, valid, validation, seed, stage):
    import torch
    from runtime11 import release_sampler, publish
    result = {}
    torch.npu.set_device(0)
    for arm in ARMS:
        release_sampler(sampler)
        with torch.no_grad():
            for key, value in sampler.named_parameters():
                value.copy_(states[arm].master[key])
        torch.npu.synchronize()
        traces = []
        for row in validation[:4]:
            trace, parts, seconds = sample(sampler, tokenizer, valid, row, seed, "eval")
            traces.append(trace)
            del parts
        publish(stage / f"eval_{arm}.json", traces)
        correct = sum(sum(t["rewards"]) for t in traces)
        result[arm] = dict(correct=correct, responses=32, accuracy=correct / 32)
        event("evaluation", arm=arm, correct=correct)
    return result


def update(root, seed, step, smoke):
    initializing = perf_counter()
    import torch
    from policy import load
    import fast_learner
    from recovery_gate import TrialLearner, tensor_digest
    from runtime11 import digest, release_sampler, publish
    experiment = identity()
    if read(root / "identity.json") != experiment:
        raise ValueError("Execution identity changed")
    directory = root / str(seed)
    directory.mkdir(exist_ok=True)
    stage = directory / f".pending-{step:02}-{uuid.uuid4().hex}"
    stage.mkdir()
    parent = None
    if step > 1:
        previous = directory / f"step-{step-1:02}"
        before_previous = None
        if step > 2:
            before_previous = read(directory / f"reload-{step-2:02}.json")["seal"]
        parent = check_seal(previous, experiment, seed, step-1, before_previous)
        if read(directory / f"reload-{step-1:02}.json")["seal"] != parent:
            raise ValueError("Unverified resume boundary")
    tokenizer, valid, schedule, validation = inputs(seed)
    if smoke:
        schedule = validation[4:12]
    event("start", seed=seed, step=step, engineering=smoke, source=experiment["commit"])
    sampler = load(MODEL, 0, learner=False)
    model = load(MODEL, 1, learner=True)
    if (sum(p.numel() for p in model.parameters()) != PARAMETERS or model.training
            or any(not p.requires_grad or p.dtype != torch.bfloat16 for p in model.parameters())):
        raise RuntimeError("Full BF16 learner required")
    initial = tensor_digest(dict(model.named_parameters()))
    states = {arm: TrialLearner(model) for arm in ARMS}
    if len({p.data_ptr() for trial in states.values() for p in trial.master.values()}) != 3 * len(states["L0"].master):
        raise RuntimeError("Aliased FP32 masters")
    fast_learner.prepare_buckets(model)
    try:
        groups = []
        common = defaultdict(float)
        start_step = perf_counter()
        common["init_s"] = start_step - initializing
        torch.npu.set_device(0)
        torch.npu.reset_peak_memory_stats()
        for position in range(8 * (step - 1), 8 * step):
            dest = stage / f"group-{position:03}"
            dest.mkdir()
            trace, parts, seconds = sample(sampler, tokenizer, valid, schedule[position], seed, "train")
            common["rollout_s"] += seconds
            wires, receipt = encode_group(parts, trace, seed, position, dest, common)
            groups.append((parts, trace, wires, receipt))
            event("rollout", seed=seed, position=position, tokens=trace["valid_tokens"],
                  correct=sum(trace["rewards"]), seconds=seconds)
        common["sampler_peak_allocated_bytes"] = torch.npu.max_memory_allocated()
        counts = [g[1]["valid_tokens"] for g in groups]
        batch = digest([g[3] for g in groups])
        mixed = sum(len(set(g[1]["rewards"])) == 2 for g in groups)
        correct = sum(sum(g[1]["rewards"]) for g in groups)
        if step == 1 and not mixed:
            raise ValueError("Missing R2 signal")
        record = dict(seed=seed, step=step, batch=batch, tokens=sum(counts), correct=correct,
                      accuracy=correct / 64, mixed=mixed, common=dict(common), arms={},
                      initial_bf16=initial, engineering=smoke)
        torch.npu.set_device(1)
        for arm in ARMS:
            trial = states[arm]
            costs = defaultdict(float)
            if step > 1:
                restore(trial, previous, experiment, seed, step - 1, arm)
            else:
                trial.project()
                verify_state(trial, initial)
            event("arm", arm=arm, seed=seed, step=step)
            grads = gradient(model, groups, arm, costs)
            before = {k: p.detach().clone() for k, p in trial.master.items()}
            start = perf_counter()
            info = trial.step(grads, counts, require_signal=bool(mixed))
            torch.npu.synchronize()
            costs["optimizer_s"] = perf_counter() - start
            if mixed and (not info["bf16_changes"] or info["norm"] <= 0 or info["delta_l2"] <= 0):
                raise RuntimeError("No real update")
            if not mixed and any(info[k] for k in ("norm", "delta_l2", "bf16_changes")):
                raise RuntimeError("Nonzero update on constant groups")
            for key, master in trial.master.items():
                before[key].neg_().add_(master.detach())
            if arm == "L0":
                reference_grad, reference_update = grads, before
            entry = dict(batch=batch, sgd=info, bf16=tensor_digest(dict(model.named_parameters())),
                         wire_bytes=sum(counts) * (151936 * 4 if arm == "L0" else 12))
            if arm != "L0":
                entry["gradient"] = geometry(reference_grad, grads, 1 / sum(counts))
                entry["update"] = geometry(reference_update, before)
                entry["trajectory_error2"] = geometry(states["L0"].master, trial.master)["error2"]
            del grads, before
            start = perf_counter()
            entry["checkpoint"] = trial.save(stage / (arm + ".pt"),
                checkpoint_metadata(experiment, seed, step, arm, batch))
            costs["checkpoint_s"] = perf_counter() - start
            entry["costs"] = dict(costs)
            record["arms"][arm] = entry
            event("updated", arm=arm, **info)
        record["wall_s"] = perf_counter() - start_step
        if step in (1, 4) and not smoke:
            start = perf_counter()
            record["evaluation"] = evaluate(sampler, states, tokenizer, valid, validation, seed, stage)
            record["eval_s"] = perf_counter() - start
        publish(stage / "step.json", record)
        seal = dict(seed=seed, step=step, parent=parent, experiment=digest(experiment), files=evidence(stage))
        publish(stage / "seal.json", seal)
        stage.rename(directory / f"step-{step:02}")
        event("sealed", seed=seed, step=step, wall=record["wall_s"], seal=digest(seal))
    finally:
        release_sampler(sampler)
        fast_learner.release_buckets(model)

def run_child(root, seed, step, mode):
    child = [sys.executable, "-IBu", str(BUNDLE), mode, root.name, str(seed), str(step)]
    output = root / "logs" / f"{seed}-{step}-{mode}-{uuid.uuid4().hex}.log"
    with output.open("xb") as log:
        with subprocess.Popen(child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if line.startswith(b"{") or b"Error" in line:
                    print(line.decode(errors="replace").rstrip(), flush=True)
            if process.wait():
                raise RuntimeError(f"Worker exit {process.returncode}, see {output}")


def final_metrics(root, records):
    from runtime11 import publish
    rows = []
    for rec in records:
        common = rec["common"]
        for arm, entry in rec["arms"].items():
            costs = entry["costs"]
            seconds = sum(costs.get(k, 0.) for k in (
                "decode_s", "h2d_s", "forward_s", "backward_s", "d2h_s", "optimizer_s"))
            seconds += common["rollout_s"]
            if arm != "L0":
                seconds += common["draw6_s"] + common[arm + "_encode_s"]
            if arm == "C23":
                seconds += common["conditional_s"]
            rows.append(dict(seed=rec["seed"], step=rec["step"], arm=arm,
                tokens=rec["tokens"], correct=rec["correct"], shared_accuracy=rec["accuracy"],
                eval_accuracy=rec.get("evaluation", {}).get(arm, {}).get("accuracy"),
                mixed=rec["mixed"], gradient_norm=entry["sgd"]["norm"], delta=entry["sgd"]["delta_l2"],
                gradient_error2=entry.get("gradient", {}).get("error2"),
                update_error2=entry.get("update", {}).get("error2"),
                update_cosine=entry.get("update", {}).get("cosine"),
                norm_error=entry.get("update", {}).get("norm_error"),
                trajectory_error2=entry.get("trajectory_error2"), attributed_s=seconds,
                with_checkpoint_s=seconds+costs["checkpoint_s"], eval_s=rec.get("eval_s", 0.),
                step_wall_s=rec["wall_s"], wire_bytes=entry["wire_bytes"], **common, **costs))
    columns = list(dict.fromkeys(k for row in rows for k in row))
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    target = root / "metrics.csv"
    if target.exists() and target.read_bytes() != buffer.getvalue().encode():
        raise ValueError("Summary changed")
    if not target.exists():
        temporary = root / f".metrics-{uuid.uuid4().hex}"
        with temporary.open("xb") as stream:
            stream.write(buffer.getvalue().encode())
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(target)
    import statistics
    comparisons = []
    for step in range(1, 5):
        pairs = [tuple(next(r for r in rows if r["seed"] == seed and r["step"] == step and r["arm"] == arm)
                       for arm in ("MC6", "C23")) for seed in SEEDS]
        mc, joint = zip(*pairs)
        extra = sum(c["attributed_s"] - m["attributed_s"] for m, c in pairs)
        decrease = sum(m["update_error2"] - c["update_error2"] for m, c in pairs)
        distances = [[x["trajectory_error2"] for x in arm] for arm in (mc, joint)]
        a, b = map(sum, distances)
        gain = 1 - b/a if a else None
        positive = sum(x > y for x, y in zip(*distances))
        seed_gains = [1 - y/x if x else None for x, y in zip(*distances)]
        comparisons.append(dict(step=step, trajectory_gain=gain, positive_seeds=positive,
            seed_gains=seed_gains, gain_sd=statistics.stdev(seed_gains) if None not in seed_gains else None,
            distances=distances, sd=list(map(statistics.stdev, distances)),
            extra_seconds=extra, reduction_per_extra_second=decrease/extra if extra > 0 else None))
    final = comparisons[-1]
    support = final["positive_seeds"] >= 2 and (final["trajectory_gain"] or 0) > 0
    publish(root / "complete.json", dict(status="COMPLETE", steps=len(records), arms=len(rows),
        comparisons=comparisons, directional_support=support, metrics_sha256=file_hash(target)))
    event("complete", support=support, steps=len(records))


def verify_history(root, experiment, smoke):
    for seed in SEEDS:
        directory = root / str(seed)
        steps = sorted(p.name for p in directory.glob("step-*"))
        reloads = sorted(p.name for p in directory.glob("reload-*.json"))
        limit = (1 if seed == SEEDS[0] else 0) if smoke else 4
        if (len(steps) > limit or steps != [f"step-{i+1:02}" for i in range(len(steps))]
                or reloads != [f"reload-{i+1:02}.json" for i in range(len(reloads))]
                or len(steps) - len(reloads) not in (0, 1)):
            raise ValueError("Orphaned reload marker or discontinuous step prefix")
        parent = None
        for index, name in enumerate(steps, 1):
            parent = check_seal(directory / name, experiment, seed, index, parent)
            if index <= len(reloads):
                expected = dict(seed=seed, step=index, seal=parent, arms=list(ARMS), verified=True)
                if read(directory / reloads[index-1]) != expected:
                    raise ValueError("Reload lineage mismatch")
        if len(steps) > 1 and read(root / "r2.json") != dict(seeds=list(SEEDS), passed=True, steps=1):
            raise ValueError("Missing three-seed R2 gate")


def chain(mode, root, expected):
    from runtime11 import publish, digest
    if file_hash(BUNDLE) != expected:
        raise ValueError("Bundle digest mismatch")
    experiment = identity()
    root.mkdir(exist_ok=True, parents=True)
    (root / "logs").mkdir(exist_ok=True)
    with (OUTPUT / "test.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(root / "identity.json", experiment)
        event("identity", **experiment)
        records = []
        smoke = mode == "smoke"
        verify_history(root, experiment, smoke)
        for step in range(1, 2 if smoke else 5):
            for seed in SEEDS[:1] if smoke else SEEDS:
                path = root / str(seed) / f"step-{step:02}"
                if not path.exists():
                    run_child(root, seed, step, "probe" if smoke else "update")
                if not (path.parent / f"reload-{step:02}.json").exists():
                    run_child(root, seed, step, "reload")
                marker = read(path.parent / f"reload-{step:02}.json")
                if marker != dict(seed=seed, step=step, seal=digest(read(path / "seal.json")),
                                  arms=list(ARMS), verified=True):
                    raise ValueError("Missing fresh process reload")
                rec = read(path / "step.json")
                if rec["engineering"] != smoke:
                    raise ValueError("Wrong run type")
                records.append(rec)
            if step == 1:
                if len({r["initial_bf16"] for r in records}) != 1:
                    raise ValueError("Initial weights differ")
                publish(root / ("smoke.json" if smoke else "r2.json"),
                        dict(seeds=[r["seed"] for r in records], passed=True, steps=1))
        if not smoke:
            final_metrics(root, records)


if __name__ == "__main__":
    mode, run, *args = sys.argv[1:]
    import re
    if not re.fullmatch(r"(smoke|run)-[0-9]{3}", run) or mode not in ("smoke", "formal", "probe", "update", "reload"):
        raise ValueError("Invalid entry")
    root = OUTPUT / run
    try:
        if mode in ("smoke", "formal"):
            if (mode == "smoke") != run.startswith("smoke"):
                raise ValueError("Wrong run path")
            chain(mode, root, *args)
        else:
            start_worker()
            seed, step = map(int, args)
            if seed not in SEEDS or not 1 <= step <= 4 or (mode != "reload" and (mode == "probe") != run.startswith("smoke")):
                raise ValueError("Unexpected mode or seed")
            if step > 1 and read(root / "r2.json") != dict(seeds=list(SEEDS), passed=True, steps=1):
                raise ValueError("R2 incomplete")
            if mode == "reload":
                reload_test(root, seed, step)
            else:
                update(root, seed, step, mode == "probe")
    except Exception:
        event("failure", mode=mode, error=traceback.format_exc())
        raise
