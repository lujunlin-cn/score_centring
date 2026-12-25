"""Read-only NPU replay of the sealed D22-C training and endpoint samples.

Run in the same two-device test instance after the training controller exits.
The child processes split the 96 fixed training groups and the 72 evaluation
groups. No optimizer updates or changes to the experiment tree are made.
"""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import runpy
import subprocess
import sys
import time


BUNDLE = Path("/root/work/hajimi2026/r1r4_test/gsc-d22-466c30b.pyz")
BUNDLE_SHA = "e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7"
RUN = Path("/root/work/filestorage/ckpt/exp002-v17-d22/run-001")
SEEDS = (2026121401, 2026121402, 2026121403)
ARMS = ("L0", "MC6", "C23")


def read(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Unexpected file {path}")
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def emit(**record):
    print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


def check_inputs():
    done = read(RUN / "complete.json")
    if (done["status"], done["steps"], done["arms"], done["metrics_sha256"]) != (
            "COMPLETE", 12, 36, sha(RUN / "metrics.csv")):
        raise ValueError("Missing terminal metrics")
    if BUNDLE.resolve() != BUNDLE or sha(BUNDLE) != BUNDLE_SHA:
        raise ValueError("Unexpected D22-C bundle")
    experiment = digest(read(RUN / "identity.json"))
    for seed in SEEDS:
        parent = None
        for step in range(1, 5):
            folder = RUN / str(seed) / f"step-{step:02}"
            seal = read(folder / "seal.json")
            if (seal["seed"], seal["step"], seal["experiment"], seal["parent"]) != (
                    seed, step, experiment, parent):
                raise ValueError("Step lineage mismatch")
            files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
            if files != set(seal["files"]) | {"seal.json"}:
                raise ValueError("Unsealed files in a published step")
            for name, pin in seal["files"].items():
                path = folder / name
                if path.resolve() != path or not path.is_relative_to(folder):
                    raise ValueError("Unexpected receipt path")
                if path.suffix != ".pt" and sha(path) != pin:
                    raise ValueError(f"Changed sealed receipt: {name}")
            arms = read(folder / "step.json")["arms"]
            if any(arms[arm]["checkpoint"] != seal["files"][arm + ".pt"] for arm in ARMS):
                raise ValueError("Unbound checkpoint")
            parent = digest(seal)
            marker = RUN / str(seed) / f"reload-{step:02}.json"
            if read(marker) != dict(seed=seed, step=step, arms=list(ARMS), seal=parent, verified=True):
                raise ValueError("Unverified reload")
            proof = read(RUN / "proofs" / f"{seed}_{step:02}.json")
            if (proof["seed"], proof["step"], proof["reload_sha256"]) != (seed, step, sha(marker)):
                raise ValueError("Unverified CPU checkpoint proof")


def check_trace(trace, expected, rank):
    """Validate device labels separately from the random state bytes."""
    if len(trace["rng"]["streams"]) != 4:
        raise ValueError("Expected four width-two streams")
    for current, frozen in zip(trace["rng"]["streams"], expected["rng"]["streams"], strict=True):
        if current["device"] != f"npu:{rank}" or frozen["device"] != "npu:0":
            raise ValueError("Unexpected generator location")
        current["device"] = frozen["device"]
    if trace != expected:
        fields = sorted(k for k in set(trace) | set(expected) if trace.get(k) != expected.get(k))
        raise ValueError(f"Different replay fields {fields}")


def replay_one(model, rank, tokenizer, valid, item, seed, purpose, expected):
    from runtime11 import draw
    from worker11 import _verify_trace

    question, prompt = item
    trace, parts = draw(model, tokenizer, valid, question, prompt, seed, purpose)
    _verify_trace(trace, question, prompt, seed, purpose, tokenizer, valid, device=f"npu:{rank}")
    check_trace(trace, expected, rank)
    return trace, parts


def replay_training(code, model, rank, inputs, seed, position):
    from measure12 import _validate

    tokenizer, valid, schedule, _ = inputs
    step = position // 8 + 1
    directory = RUN / str(seed) / f"step-{step:02}" / f"group-{position:03}"
    trace, parts = replay_one(model, rank, tokenizer, valid, schedule[position], seed,
                              "train", read(directory / "trace.json"))
    _validate(parts, trace)
    with TemporaryDirectory(prefix="d22-wire-") as temp:
        _, receipt = code["encode_group"](parts, trace, seed, position, Path(temp), defaultdict(float))
        if receipt != read(directory / "receipt.json"):
            raise ValueError("New packet receipt differs from sealed receipt")
        for arm in ARMS[1:]:
            for pair in range(4):
                name = f"{arm}_{pair}.bin"
                if (Path(temp) / name).read_bytes() != (directory / name).read_bytes():
                    raise ValueError(f"Packet mismatch for {seed}/{position}/{name}")
    emit(kind="train", seed=seed, rank=rank, position=position, q=trace["q_sha256"],
         tokens=trace["valid_tokens"], packets=receipt["packets"], trace=receipt["trace"])


def replay_eval(code, model, trial, rank, inputs, seed, step, arm, identity):
    from runtime11 import digest, release_sampler

    folder = RUN / str(seed) / f"step-{step:02}"
    release_sampler(model)
    code["restore"](trial, folder, identity, seed, step, arm)
    tokenizer, valid, _, validation = inputs
    expected = read(folder / f"eval_{arm}.json")
    for j, (item, record) in enumerate(zip(validation[:4], expected, strict=True)):
        trace, parts = replay_one(model, rank, tokenizer, valid, item, seed, "eval", record)
        del parts
        emit(kind="eval", rank=rank, seed=seed, step=step, arm=arm, prompt=j,
             tokens=trace["valid_tokens"], correct=sum(trace["rewards"]),
             q=trace["q_sha256"], trace=digest(trace))


def worker(rank):
    code = runpy.run_path(str(BUNDLE), run_name="d22_replay")
    sys.path.insert(0, str(BUNDLE))
    if code["BUNDLE"] != BUNDLE:
        raise ValueError("Invalid bundle search path")
    torch = code["start_worker"]()
    torch.npu.set_device(rank)
    from policy import load
    from recovery_gate import TrialLearner, tensor_digest
    from runtime11 import release_sampler

    identity = code["identity"]()
    if identity != read(RUN / "identity.json"):
        raise ValueError("D22-C environment or inputs changed")
    model = load(identity["model"], rank, learner=False)
    initial = tensor_digest(dict(model.named_parameters()))
    inputs = {seed: code["inputs"](seed) for seed in SEEDS}
    emit(kind="worker", rank=rank, device=torch.npu.get_device_name(rank), bundle=BUNDLE_SHA)
    for seed in SEEDS:
        for step in range(1, 5):
            if read(RUN / str(seed) / f"step-{step:02}" / "step.json")["initial_bf16"] != initial:
                raise ValueError("Initial behavior policy changed")
        for position in range(rank, 32, 2):
            replay_training(code, model, rank, inputs[seed], seed, position)
    release_sampler(model)
    trial = TrialLearner(model)
    for seed in SEEDS:
        for arm in ARMS:
            replay_eval(code, model, trial, rank, inputs[seed], seed, (1, 4)[rank], arm, identity)
    release_sampler(model)
    emit(kind="worker_complete", rank=rank, training_groups=48, evaluation_groups=36)


def replay():
    started = time.monotonic()
    script = Path(__file__).resolve()
    emit(kind="source", script_sha256=sha(script), experiment_sha256=sha(RUN / "complete.json"))
    children = []
    try:
        for rank in range(2):
            children.append(subprocess.Popen([sys.executable, "-IBu", str(script), "--rank", str(rank)]))
        while any(child.poll() is None for child in children):
            if any(child.returncode not in (None, 0) for child in children):
                raise RuntimeError("One replay worker exited early")
            time.sleep(5)
        if any(child.returncode for child in children):
            raise RuntimeError("Replay worker failed")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait()
    emit(kind="replay_complete", training_groups=96, evaluation_groups=72,
         seconds=time.monotonic()-started, updates=0)


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.rank is not None:
        check_inputs()
        worker(args.rank)
        return
    with (RUN.parent / "test.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_inputs()
        replay()


if __name__ == "__main__":
    main()
