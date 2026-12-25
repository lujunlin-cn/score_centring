"""Audit v0.6 auxiliary draws from regenerated raw sampler rows on the two test NPUs.

The NPU pass only draws from the v0.5 frozen policy. The exact integer
multinomial calculation below uses no production conditional-law code.
Compare the emitted lane hashes to nested.npz on the archive host.
"""
import argparse
from bisect import bisect_right
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from itertools import accumulate, combinations
import json
from math import factorial, prod
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import numpy as np


RELEASE = "b45fbc1811050a79aa84672167c2ea20baa1f7b2bec781b2a29bdcc5a8eaf15f"
PREFIXES = (0, 1, 2, 5, 11, 23)
SEEDS = (2026121401, 2026121402, 2026121403)
ORACLE = np.dtype([("ids", "<i4", 6), ("weights", "<f8", 6)])


def emit(**fields):
    print(json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)


@lru_cache(maxsize=6)
def options(size):
    rows, coefficients = [], []
    for cuts in combinations(range(1, 6), size - 1):
        bounds = (0, *cuts, 6)
        counts = tuple(b - a for a, b in zip(bounds, bounds[1:]))
        rows.append(counts)
        coefficients.append(factorial(6) // prod(factorial(x) for x in counts))
    return tuple(rows), tuple(coefficients)


def counts_at_prefixes(raw, rng):
    """Use exact dyadic masses and integer cumulative thresholds for the 23 draws."""
    size = len(raw)
    if size < 1 or size > 6 or any(x <= 0 for x in raw):
        raise ValueError("Invalid observed support")
    rows, coefficients = options(size)
    if len(rows) == 1:
        return (np.outer(PREFIXES, rows[0]).astype("u1"), np.array(rows[0]) / 6)
    ratios = [float(x).as_integer_ratio() for x in raw]
    scale = max(denominator for _, denominator in ratios)
    masses = [n * (scale // d) for n, d in ratios]
    weights = [
        coefficient * prod(m ** (k - 1) for m, k in zip(masses, counts, strict=True))
        for counts, coefficient in zip(rows, coefficients, strict=True)
    ]
    endpoints = list(accumulate(weights))
    total = endpoints[-1]
    oracle = [sum(w * counts[i] for w, counts in zip(weights, rows, strict=True)) / (6 * total)
              for i in range(size)]
    cumulative = np.zeros((24, size), dtype=np.uint8)
    for j, u in enumerate(rng.random(23), start=1):
        num, den = float(u).as_integer_ratio()
        selected = bisect_right(endpoints, total * num // den)
        cumulative[j] = cumulative[j - 1] + rows[selected]
    return cumulative[list(PREFIXES)], np.asarray(oracle)


def stream(key, replica, position, purpose):
    raw = f"EXP-002/v1.3/{key}/{replica}/{position}/{purpose}".encode("ascii")
    seed = int.from_bytes(sha256(raw).digest(), "little")
    return np.random.Generator(np.random.PCG64(seed))


def lane_audit(raw, lengths, receipt, directory, key):
    n = sum(lengths)
    oracle = [np.fromfile(directory / f"U.{r}.bin", dtype=ORACLE) for r in range(2)]
    supports = np.full((n, 2, 6), -1, dtype="<i4")
    counts = np.zeros((n, 2, 6), dtype="u1")
    prefixes = np.zeros((n, 2, 6, 6), dtype="u1")
    active = [2*t + j for t in range(max(lengths)) for j in range(2) if t < lengths[j]]
    rows = raw.reshape(-1, raw.shape[-1])
    q_hash = sha256()
    maximum = 0.
    if n != receipt["rows"] or any(len(packet) != n for packet in oracle):
        raise ValueError("Wrong number of positions")
    for row, (i, pos) in enumerate(zip(active, receipt["positions"], strict=True)):
        values = rows[i]
        q_hash.update(values)
        prob = values.astype(np.float64)
        prob /= prob.sum()
        for r in range(2):
            winners = stream(key, r, pos, "winners").choice(len(prob), 6, replace=True, p=prob)
            ids, k = np.unique(winners, return_counts=True)
            supports[row, r, :len(ids)] = ids
            counts[row, r, :len(ids)] = k
            if not np.array_equal(supports[row, r], oracle[r]["ids"][row]):
                raise ValueError(f"Support differs at {pos}/{r}")
            prefix, mean = counts_at_prefixes(values[ids], stream(key, r, pos, "conditional"))
            prefixes[row, r, :, :len(ids)] = prefix
            error = np.abs(mean - oracle[r]["weights"][row, :len(ids)])
            if not np.all(np.isfinite(error)):
                raise ValueError("Nonfinite oracle discrepancy")
            maximum = max(maximum, float(error.max()))
    if q_hash.hexdigest() != receipt["q_sha256"]:
        raise ValueError("Active sampler rows differ from the original")
    return dict(q_sha256=q_hash.hexdigest(), rows=n, oracle_max_abs=maximum,
                prefixes=sha256(prefixes).hexdigest(), supports=sha256(supports).hexdigest(),
                counts=sha256(counts).hexdigest())


def replay_group(run, model, tokenizer, valid, rank, seed, block, index):
    from gram11 import _sampler_rows
    from inputs14 import _render
    from runtime11 import draw
    from worker11 import _verify_trace

    start = monotonic()
    folder, original, trace, receipt = run.source_row(seed, index, block)
    question = block[2][index]
    prompt = _render(tokenizer, valid, question)
    if trace["prompt"] != prompt:
        raise ValueError("Prompt identity mismatch")
    actual, parts = draw(model, tokenizer, valid, question, prompt, seed, "probe")
    _verify_trace(actual, question, prompt, seed, "probe", tokenizer, valid, device=f"npu:{rank}")
    for x, y in zip(actual["rng"]["streams"], trace["rng"]["streams"], strict=True):
        if x["device"] != f"npu:{rank}" or y["device"] != "npu:0":
            raise ValueError("Generator device mismatch")
        x["device"] = y["device"]
    if actual != trace:
        raise ValueError(f"Different rollout fields in group {seed}/{index}: "
                         f"{[k for k in actual if actual[k] != trace.get(k)]}")
    lanes = []
    for i, (_, center, lengths) in enumerate(parts):
        raw = _sampler_rows(center, lengths, trace["normalization"][i], trace["outcomes"][2*i:2*i+2])
        lanes.append(lane_audit(raw.numpy(), lengths, receipt["pairs"][i], folder / f"pair_{i}", receipt["key"]))
    emit(kind="rows", rank=rank, seed=seed, index=index, trace=original["trace_sha256"],
         packets=original["packets_sha256"], key=receipt["key"],
         semantic_id=original["semantic_id"], positions=trace["valid_tokens"], lanes=lanes,
         elapsed_s=monotonic()-start)


def worker(release, rank):
    sys.path.insert(0, str(release))
    import run

    run.verify_release(RELEASE)
    run.bind()
    import torch
    import torch_npu
    import verl.utils.activation_offload
    from inputs14 import _load_tokenizer, _verify_tokenizer
    from sampler14 import model
    from runtime11 import release_sampler

    torch.set_num_threads(6)
    torch.npu.set_device(rank)
    torch.use_deterministic_algorithms(True)
    sampler = model().requires_grad_(False).to(f"npu:{rank}")
    tokenizer = _load_tokenizer()
    valid = _verify_tokenizer(tokenizer)
    emit(kind="device", rank=rank, npu=str(torch_npu.__version__), verl=version("verl"))
    try:
        for seed in SEEDS:
            block = run.source_block(seed)
            for index in range(rank, 24, 2):
                replay_group(run, sampler, tokenizer, valid, rank, seed, block, index)
    finally:
        release_sampler(sampler)
    emit(kind="done", rank=rank, groups=36)


def coordinate(release):
    import fcntl
    sys.path.insert(0, str(release))
    import run

    manifest = run.verify_release(RELEASE)
    run.bind()
    children = []
    with (run.STORE / "ckpt/exp002-v17-d22/test.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device_info = run.validate_device(run.source_block(SEEDS[0]))
        emit(kind="source", sha256=sha256(Path(__file__).read_bytes()).hexdigest(), release=RELEASE,
             source_seals=run.SOURCE_HASHES, commit=manifest["commit"],
             model=run.MODEL_SHA, tokenizer=run.TOKENIZER_SHA, devices=device_info["devices"])
        try:
            for rank in range(2):
                command = [sys.executable, "-IBu", str(Path(__file__).resolve()), str(release), "--rank", str(rank)]
                children.append(subprocess.Popen(command))
            while any(child.poll() is None for child in children):
                if any(child.returncode not in (0, None) for child in children):
                    raise RuntimeError("Replay worker failed")
                sleep(5)
            if any(child.returncode for child in children):
                raise RuntimeError("Incomplete replay")
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                child.wait()
    emit(kind="complete", groups=72, updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    path = args.release
    manifest = path / "manifest.json"
    if (not path.is_absolute() or path.resolve() != path or manifest.is_symlink()
            or sha256(manifest.read_bytes()).hexdigest() != RELEASE):
        raise ValueError("Expected the pinned v0.6 release directory")
    if args.rank is None:
        coordinate(path)
    else:
        worker(path, args.rank)


if __name__ == "__main__":
    main()
