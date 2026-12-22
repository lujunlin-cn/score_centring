"""Verify the R4 gate from a different interpreter and project all four stages."""
import argparse
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--release-sha", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--original-pid", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.release / "code"))
    from release14 import validate_release, BASE_RELEASE
    frozen = validate_release(args.release, expected_sha256=args.release_sha)["manifest"]
    sys.path.insert(0, str(BASE_RELEASE / "code"))
    import torch
    import torch_npu
    import state14
    import inputs14
    from recovery_gate import tensor_digest
    from runtime11 import digest, publish, read
    from train11 import _verify_trace, _batch
    from layer14 import build

    root = args.root
    pid = os.getpid()
    if pid == args.original_pid or torch.npu.device_count() != 2:
        raise ValueError("Require separate gate verification on the test pair")
    torch.npu.set_device(1)
    identity = read(root / "identity.json")
    seed = identity["seed"]
    if (seed != inputs14.SEEDS[0] or root.name != str(seed)
            or identity["release_sha256"] != args.release_sha
            or digest(identity) != read(root / "identity_sha256.json")):
        raise ValueError("Gate identity mismatch")
    tokenizer, schedule, binding = inputs14.prepare(seed)
    if binding != identity["input_binding"] or binding != frozen["input_bindings"][str(seed)]:
        raise ValueError("Input bindings differ")
    valid = set(tokenizer.get_vocab().values())
    traces = []
    step = root / "steps/step_01"
    for pos, (question, prompt) in enumerate(schedule[:8]):
        trace = read(step / f"group_{pos:02d}.json")
        _verify_trace(trace, question, prompt, seed, tokenizer, valid)
        if trace["question"] != question or trace["step"] != 1 or trace["position"] != pos:
            raise ValueError("Gate question mismatch")
        traces.append(trace)
    update = read(step / "update.json")
    stats = _batch(traces, 0)
    if any(update[name] != value for name, value in stats.items() if name != "q_sha256"):
        raise ValueError("Update summaries differ from raw trajectories")
    folder = root / "checkpoints/step_01"
    cp = read(folder / "checkpoint.json")
    replay = read(root / "replay_step_01.json")
    if (replay != dict(groups=8, step=1, replayed=True)
            or read(step / "complete.json") != dict(step=1, checkpoint=cp, trace_sha256=digest(traces))
            or read(root / "complete.json") != dict(protocol="EXP-003/v0.3", seed=seed,
                                                      updates=1, target_updates=32, checkpoints=[])
            or read(root / "metric_01.json") != update):
        raise ValueError("Gate completion or replay mismatch")
    print("Verified input schedule, trajectory receipts and replay", flush=True)
    shards = state14.load_checkpoint(folder, digest(identity), 1, [digest(traces)], traces)
    master_hashes = []
    runtime_hashes = []
    for rank in range(4):
        master = shards[rank][0]
        master_sha = tensor_digest(master)
        if update["state"][rank] != {"stage": rank, "master_sha256": master_sha}:
            raise ValueError("Saved FP32 master differs from update")
        net, names = build(rank, 1, master_state=master)
        if names != list(master):
            raise ValueError("Wrong global parameter order")
        projected = dict(zip(names, net.parameters(), strict=True))
        for name, runtime in projected.items():
            reference = master[name].detach().bfloat16()
            if runtime.dtype != reference.dtype or not torch.equal(runtime.detach().cpu(), reference):
                raise ValueError(f"Incorrect BF16 projection: {name}")
        runtime_hashes.append(tensor_digest(projected))
        master_hashes.append(master_sha)
        print("Verified FP32 and live BF16", rank, len(names), flush=True)
        del net, projected, runtime, reference
        gc.collect()
        torch.npu.empty_cache()
    proof = dict(step=1, seed=seed, binding=cp["binding"], seal=read(folder / "seal.json"),
                 master_sha256=master_hashes, bf16_sha256=runtime_hashes,
                 rng_streams=cp["rng_streams"], original_pid=args.original_pid, restore_pid=pid,
                 release_sha256=args.release_sha, restore_release_sha256=args.release_sha,
                 trace_sha256=digest(traces), replay_sha256=digest(replay), parameters=cp["parameters"],
                 tensors=cp["tensors"], torch_npu=torch_npu.__version__,
                 verified_at=datetime.now(timezone.utc).isoformat())
    publish(args.out, proof)
    print("RELOAD_VERIFIED", args.out, digest(proof), flush=True)


if __name__ == "__main__":
    main()
