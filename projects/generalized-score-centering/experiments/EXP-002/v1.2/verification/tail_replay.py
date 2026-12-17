"""Read-only diagnostic of three sealed groups. Run on the original six-card host.

Reuses the frozen trajectory and model paths. Approximate gradients are decoded
from packet bytes plus learner logits. Only the evaluator receives full q.
No production checkpoints, dispatch state or metrics are opened for writing.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time


RELEASE = Path("/root/work/hajimi2026/exp002-v12-1216/r1")
RUN = Path("/root/work/filestorage/ckpt/exp002-v12/RUN-001")
CORPUS = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6")
RELEASE_SHA = "bb070322973bcffa77a0c35cd42a1f667134133286d5e09495a71544fd54e8cc"
CASES = (
    (2026121401, 6, "a18ef0f6ef8cc0604e36c0f131e12f4d9a6212417305fa9ba35127315f652bdd"),
    (2026121402, 17, "694348db6017248b7c442099fb5988526032b19f33228bb3be861b141fcaa41a"),
    (2026121403, 21, "dc16e2244f298581a94738048604ccf43c496c1763ae67930b66382ddeefa6a3"),
)
LABELS = ("L0", "MC.0", "MC.1", "Ptail.0", "Ptail.1", "TOP32.0", "floor_only",
          "jax_full", "jax_TOP32", "jax_Ptail", "jax_direct_TOP32", "jax_direct_Ptail")
UPSTREAM = Path("/root/work/hajimi2026/exp002-v12-1216/tail-check-1217-a/losses.py")
UPSTREAM_SHA = "c9094e9663d1770badcfc0327c41aa201e408dd0b868d6656444c4f497b04820"
JAX_ROOT = Path("/tmp/gsc-tail-1217-jax-923bc")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_array(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def launch(directory):
    directory.mkdir(exist_ok=False)
    script = Path(__file__).resolve()
    jobs = []
    try:
        for slot in range(len(CASES)):
            pair = f"{2*slot},{2*slot+1}"
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair,
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GSC_LAYOUT="six",
                       OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
            args = ["bash", "-ec", 'source /usr/local/Ascend/ascend-toolkit/set_env.sh\nexec python3 -Bu "$@"',
                    "tail-replay", str(script), str(directory), str(slot)]
            jobs.append(subprocess.Popen(args, cwd=CORPUS, env=env))
        codes = [job.wait() for job in jobs]
        require(codes == [0, 0, 0], f"Replay return codes {codes}")
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()
    print("COMPLETE", file_sha(script), flush=True)


def decode(learner, packet):
    """Construct the full candidate with no access to undisclosed probabilities."""
    import numpy as np
    row = np.arange(len(learner))[:, None]
    ids = packet["id"].astype(np.int64)
    values = packet["prob"]
    tail = learner.copy()
    tail[row, ids] = 0
    leftover = np.array([1 - math.fsum(r) for r in values])[:, None]
    denom = tail.sum(axis=1, keepdims=True)
    require(np.all(denom > 0) and np.all(leftover >= -1e-14), "Bad head or empty learner tail")
    tail *= np.maximum(leftover, 0) / denom
    tail[row, ids] = values
    require(np.max(abs(tail.sum(axis=1) - 1)) < 1e-12, "Invalid decoded distribution")
    return tail, denom[:, 0]


def jax_worker(folder):
    """Differentiate the pinned, unchanged upstream loss on real logits in an isolated CPU process."""
    import importlib.util
    if hasattr(os, "sched_getaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        offset = (int(os.environ["EXP002_PAIR"][0]) + int(os.environ["LANE"])) * 6
        os.sched_setaffinity(0, {cores[(offset+i) % len(cores)] for i in range(6)})
    sys.path.insert(0, str(JAX_ROOT))
    import jax
    import jax.numpy as jnp
    import numpy as np
    require(jax.__version__ == "0.7.2" and jax.default_backend() == "cpu", "Unexpected JAX")
    require(file_sha(UPSTREAM) == UPSTREAM_SHA, "Changed upstream losses.py")
    spec = importlib.util.spec_from_file_location("losses", UPSTREAM)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)

    # One unmasked label per sequence. Cancel the loss sign and normalization
    # to extract individual score cotangents. Apply the frozen reward outside.
    def score(z, evidence):
        hidden = jnp.stack((z, z), axis=1)
        loss, _ = upstream.loss_fn_rl(hidden, lambda t: t, evidence, score_center=True, chunk=1)
        return -len(z) * loss

    derivative = jax.jit(jax.grad(score))
    batch = 16
    logits = np.load(folder/"logits.npy", mmap_mode="r")
    tokens = np.load(folder/"tokens.npy")
    logq = np.load(folder/"logq.npy", mmap_mode="r")
    heads = {method: np.load(folder/f"{method}.npy") for method in ("TOP32", "Ptail")}
    out = np.lib.format.open_memmap(folder/"results.npy", mode="w+", dtype=np.float32,
                                    shape=(3, *logits.shape))
    for start in range(0, len(tokens), batch):
        ids = np.minimum(start + np.arange(batch), len(tokens) - 1)
        n = min(batch, len(tokens)-start)
        z = logits[ids]
        actions = tokens[ids].astype(np.int32)
        base = dict(tokens=np.stack((np.zeros_like(actions), actions), 1),
                    mask=np.broadcast_to(np.array([[False, True]]), (batch, 2)),
                    advantages=np.ones(batch, np.float32),
                    sampling_token_logprobs=np.repeat(logq[ids, actions, None], 2, 1))
        full = dict(base, sampling_vocab_logprobs=np.repeat(logq[ids, None, :], 2, 1))
        out[0, start:start+n] = np.asarray(derivative(z, full))[:n]
        for j, packet in enumerate(heads.values(), start=1):
            p = packet[ids]
            head = dict(base, center_ids=np.repeat(p["id"][:, None].astype(np.int32), 2, 1),
                        center_logprobs=np.repeat(np.log(p["prob"][:, None]).astype(np.float32), 2, 1))
            out[j, start:start+n] = np.asarray(derivative(z, head))[:n]
    out.flush()
    print("JAX", jax.__version__, np.__version__, len(tokens), UPSTREAM_SHA, flush=True)


def author_scores(logits, tokens, q, wire, location, i):
    import numpy as np
    rows, positions = map(np.array, zip(*location))
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        folder = Path(temp)
        np.save(folder/"logits.npy", logits[rows].numpy())
        np.save(folder/"tokens.npy", tokens.flatten()[rows].numpy())
        logq = np.lib.format.open_memmap(folder/"logq.npy", mode="w+", dtype=np.float32,
                                         shape=(len(rows), q.shape[1]))
        for begin in range(0, len(rows), 32):
            raw = q[rows[begin:begin+32]]
            logq[begin:begin+len(raw)] = np.log(raw.astype(np.float64) / raw.sum(
                axis=1, keepdims=True, dtype=np.float64))
        logq.flush()
        for method in ("Ptail", "TOP32"):
            np.save(folder/f"{method}.npy", wire[method, 0][positions])
        env = dict(os.environ, JAX_PLATFORMS="cpu", LANE=str(i % 2), OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, "-IBu", __file__, temp, "jax"], env=env, check=True)
        return np.load(folder/"results.npy")


def auxiliary(folder, row):
    import numpy as np
    for name, expected in row["payload_files"].items():
        require(file_sha(folder / name) == expected, f"Changed payload {name}")
    dtype = np.dtype([("id", "<u4"), ("prob", "<f8")])
    n = row["valid_tokens"]
    wire = {}
    for r in (0, 1):
        for method, width in (("TOP32", 32), ("Ptail", 1)):
            wire[method, r] = np.fromfile(folder / f"{method}_{r}.bin", dtype).reshape(n, width)
        ids = np.fromfile(folder / f"MC_{r}.bin", "<u4")
        require(np.array_equal(ids, wire["Ptail", r]["id"][:, 0]), "Different auxiliary draw")
    require(np.array_equal(wire["TOP32", 0], wire["TOP32", 1]), "Different heads")
    return wire


def weights(author, actions, p, q, positions, wire, factors, counters):
    import numpy as np
    n = len(positions)
    arange = np.arange(n)
    truth = q.astype(np.float64) / q.sum(axis=1, dtype=np.float64, keepdims=True)
    learner = p.astype(np.float64) / p.sum(axis=1, dtype=np.float64, keepdims=True)
    y = np.zeros_like(truth)
    y[arange, actions.numpy()] = 1
    targets = {"L0": y - truth}
    for r in (0, 1):
        packet = wire["Ptail", r][positions]
        sampled = packet["id"][:, 0]
        require(np.array_equal(packet["prob"][:, 0], truth[arange, sampled]), "Wrong q_X")
        point = np.zeros_like(truth)
        point[arange, sampled] = 1
        candidate, _ = decode(learner, packet)
        targets[f"MC.{r}"] = truth - point
        targets[f"Ptail.{r}"] = truth - candidate
    head = wire["TOP32", 0][positions]
    ids = head["id"].astype(np.int64)
    by_rank = np.argsort(-truth, axis=1, kind="stable")[:, :33]
    require(np.array_equal(by_rank[:, :32], ids), "Incorrect top 32 with lowest-ID tie break")
    require(np.array_equal(truth[arange[:, None], ids], head["prob"]), "Incorrect head probability")
    estimate, p_tail = decode(learner, head)
    targets["TOP32.0"] = truth - estimate
    q_tail = np.array([max(0., 1 - math.fsum(h)) for h in head["prob"]])
    rho = q_tail / np.maximum(1e-6, p_tail)
    # Differentiate the head-residual formula analytically with FP64 masses.
    residual = head["prob"] - rho[:, None]*learner[arange[:, None], ids]
    clipped = truth + (residual.sum(1)-1)[:, None]*learner
    clipped[arange[:, None], ids] -= residual
    targets["floor_only"] = clipped
    full, top, single = author.astype(np.float64)
    targets.update(jax_full=full, jax_TOP32=top-full, jax_Ptail=single-full,
                   jax_direct_TOP32=top, jax_direct_Ptail=single)
    counters["positions"] += n
    counters["learner_tail_lt_floor"] += int((p_tail < 1e-6).sum())
    counters["cutoff_tie"] += int((truth[arange, by_rank[:, 31]] == truth[arange, by_rank[:, 32]]).sum())
    counters["main_outside"] += int((ids != actions.numpy()[:, None]).all(axis=1).sum())
    counters["tail_mass_sum"] += float(q_tail.sum())
    for label, value in targets.items():
        require(np.isfinite(value).all(), f"Nonfinite {label}")
        yield label, (value * factors[:, None]).astype(np.float32)


def replay_pair(model, part, i, row, trace, blocks, wire, totals, counters):
    import numpy as np
    import torch
    from policy import probabilities
    from measure12 import _logits, _ranges, _vjp
    from runtime11 import digest
    device = next(model.parameters()).device
    tokens, normalized, lengths = part
    prefix = torch.tensor([trace["prompt"]] * 2, dtype=torch.long, device=device)
    chunks = _logits(model, prefix, tokens.to(device))
    intervals = _ranges(chunks, len(tokens))
    with torch.no_grad():
        p = torch.stack([probabilities(z.detach()) for _, tile in chunks for z in tile.unbind()])
        p = p.cpu().numpy().reshape(-1, 151936)
        logits = torch.cat([tile.detach().cpu() for _, tile in chunks]).reshape(-1, 151936)
    q = normalized.raw_rows.numpy().reshape(p.shape)
    offset = sum(row["lengths"][:2*i])
    location = [(2*t+lane, offset+t+lane*lengths[0]) for t in range(len(tokens))
                for lane in (0, 1) if t < lengths[lane]]
    factors = np.array([(r - sum(trace["rewards"])/8)/7 for r in trace["rewards"][2*i:2*i+2]])
    dense = {name: torch.zeros_like(logits) for name in LABELS}
    author = author_scores(logits, tokens, q, wire, location, i)
    for start in range(0, len(location), 32):
        rows, positions = map(np.array, zip(*location[start:start+32]))
        check = blocks[tuple(positions)]
        for name, value in (("p", p[rows]), ("q", q[rows])):
            require(digest_array(value) == check[name+"_sha256"], f"{name} replay mismatch pair {i}")
        for name, values in weights(author[:, start:start+len(rows)], tokens.flatten()[rows], p[rows], q[rows],
                                    positions, wire, factors[rows % 2], counters):
            dense[name][rows] = torch.from_numpy(values)
    del author
    print("REBUILT", row["seed"], i, len(location), digest(counters), flush=True)
    params = tuple(model.parameters())
    for name in LABELS:
        cotangent = dense.pop(name).view(len(tokens), 2, -1).to(device)
        vector = _vjp(intervals, cotangent, params)
        values = torch.cat([g.reshape(-1) for g in vector]).cpu()
        del vector, cotangent
        require(values.numel() == 596049920, "Partial parameter vector")
        if name in totals:
            totals[name].add_(values)
        else:
            totals[name] = values
        print("BACKWARD", row["seed"], i, name, flush=True)


def worker(directory, slot):
    from collections import Counter
    import numpy as np
    import torch
    import torch_npu
    import verl.utils.activation_offload
    sys.path.insert(0, str(RELEASE / "code"))
    import job12
    import worker12
    import runtime11
    import worker11
    from policy import load
    start = time.time()
    seed, index, pin = CASES[slot]
    require(torch.npu.device_count() == 2, "Expected a pair of logical devices")
    torch.use_deterministic_algorithms(True)
    job12.verify(RELEASE_SHA)
    job12.verify_snapshot(slot)
    row = worker11.retrieve(RUN / f"seeds/{seed}/confirm/row_{index:03d}.json")
    require(runtime11.digest(row) == pin and row["execution"] == runtime11.digest(
        runtime11.read(RUN/"execution_freeze.json")), "Receipt or freeze changed")
    require(not row["smoke_coefficients"] and len(set(row["rewards"])) == 2, "Expected mixed rewards")
    folder = RUN / row["payload_path"]
    wire = auxiliary(folder, row)
    blocks = {tuple(b["positions"]): b for b in runtime11.read(folder/"auxiliary.json")["blocks"]
              if b["replica"] == 0}
    plan, tokenizer, valid = worker12._inputs(seed, False)
    question, prompt = plan["confirm"][index]
    sampler = load(runtime11.MODEL, 0, learner=False)
    try:
        models = [job12.input12.load_snapshot(seed, job12.snapshot(slot), d) for d in (0, 1)]
        policies = worker11.retrieve(RUN / f"seeds/{seed}/policies.json")
        require(worker11._policy_hash(sampler) == policies["sampler"], "Sampler identity")
        torch.npu.set_device(0)
        trace, parts = runtime11.draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
        require(runtime11.digest(trace) == row["trace_sha256"], "Trajectory mismatch")
        print("TRACE", seed, question["split_index"], trace["valid_tokens"], flush=True)

        def branch(device):
            torch.npu.set_device(device)
            totals = {}
            counters = Counter()
            for i in (device, device+2):
                replay_pair(models[device], parts[i], i, row, trace, blocks, wire, totals, counters)
            return totals, counters

        with ThreadPoolExecutor(max_workers=1) as pool:
            right = pool.submit(branch, 1)
            summed, counts = branch(0)
            other, extra = right.result()
        counts.update(extra)
        require(counts["positions"] == row["valid_tokens"], "Missing positions")
        for name in LABELS:
            summed[name].add_(other.pop(name))
        require(all(worker11._policy_hash(m) == policies["learner"] for m in models),
                "Learner changed")
    finally:
        runtime11.release_sampler(sampler)
    matrix = np.zeros((len(LABELS), len(LABELS)))
    for begin in range(0, 596049920, 131072):
        tile = np.stack([summed[name][begin:begin+131072].numpy() for name in LABELS]).astype(np.float64)
        matrix += tile @ tile.T
    old = [row["labels"].index(name) for name in LABELS[:6]]
    expected = np.array(row["gram"])[np.ix_(old, old)]
    delta = matrix[:6, :6] - expected
    error = float(np.max(np.abs(delta) / np.sqrt(np.outer(expected.diagonal(), expected.diagonal()))))
    require(np.isfinite(matrix).all(), "Bad Gram")
    result = dict(seed=seed, index=index, question=question["split_index"], sealed_row_sha256=pin,
                  trace_sha256=row["trace_sha256"], script=file_sha(Path(__file__)), release=RELEASE_SHA,
                  labels=LABELS, gram=matrix.tolist(), counts=counts, normalized_gram_drift=error,
                  pair=os.environ["EXP002_PAIR"], torch=torch.__version__, numpy=np.__version__,
                  upstream=UPSTREAM_SHA, jax="0.7.2", start=start, end=time.time())
    runtime11.publish(directory / f"{seed}.json", result)
    print("RESULT", seed, error, counts, flush=True)


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        launch(output)
    elif sys.argv[2] == "jax":
        jax_worker(output)
    else:
        worker(output, int(sys.argv[2]))
