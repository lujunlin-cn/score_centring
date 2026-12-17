"""Read-only diagnostic of three sealed groups. Run on the original six-card host.

Reuses the frozen trajectory and model paths. Approximate gradients are decoded
from packet bytes plus learner logits. Only the evaluator receives full q.
No production checkpoints, dispatch state or metrics are opened for writing.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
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
LABELS = ("L0", "MC.0", "MC.1", "Ptail.0", "Ptail.1", "TOP32.0", "direct_MC",
          "direct_Ptail", "direct_TOP32", "fp32_TOP32", "swapped_TOP32")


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
    leftover = 1 - values.sum(axis=1, keepdims=True)
    denom = tail.sum(axis=1, keepdims=True)
    require(np.all(denom > 0) and np.all(leftover >= -1e-14), "Bad head or empty learner tail")
    tail *= np.maximum(leftover, 0) / denom
    tail[row, ids] = values
    require(np.max(abs(tail.sum(axis=1) - 1)) < 1e-12, "Invalid decoded distribution")
    return tail, denom[:, 0]


def author_score(logits, actions, packet):
    """Torch FP32 port of upstream losses.py, vanilla SC, with our archived IDs.

    Differentiate the gathered log probabilities, including the log-softmax
    Jacobian. The sampler's original JAX log probabilities are unavailable.
    """
    import torch
    z = logits.detach().requires_grad_()
    logp = z.log_softmax(-1)
    ids = torch.tensor(packet["id"].copy(), dtype=torch.long)
    logq_head = torch.from_numpy(packet["prob"].copy()).log().float()
    logp_head = logp.gather(1, ids)
    p_head = logp_head.detach().exp()
    q_head = logq_head.exp()
    p_tail = 1 - p_head.sum(-1)
    q_tail = 1 - q_head.sum(-1)
    rho = q_tail.clamp_min(0) / p_tail.clamp_min(1e-6)
    residual = q_head - rho.log().exp()[:, None] * p_head
    score = logp.gather(1, actions[:, None]).sum() - (residual * logp_head).sum()
    gradient, = torch.autograd.grad(score, z)
    return gradient.double().numpy(), p_tail.numpy(), q_tail.numpy()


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


def weights(logits, actions, p, q, positions, wire, factors, counters):
    import numpy as np
    n = len(positions)
    arange = np.arange(n)
    truth = q.astype(np.float64)
    truth /= truth.sum(axis=1, keepdims=True)
    learner = p.astype(np.float64)
    learner /= learner.sum(axis=1, keepdims=True)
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
        if r == 0:
            targets["direct_MC"] = y - point
            targets["direct_Ptail"] = y - candidate
    head = wire["TOP32", 0][positions]
    ids = head["id"].astype(np.int64)
    by_rank = np.argsort(-truth, axis=1, kind="stable")[:, :33]
    require(np.array_equal(by_rank[:, :32], ids), "Incorrect top 32 with lowest-ID tie break")
    require(np.array_equal(truth[arange[:, None], ids], head["prob"]), "Incorrect head probability")
    estimate, p_tail = decode(learner, head)
    targets["TOP32.0"] = truth - estimate
    targets["direct_TOP32"] = y - estimate
    direct, fp_p, fp_q = author_score(logits, actions, head)
    targets["fp32_TOP32"] = direct - targets["L0"]
    # Deliberately wrong rank-to-ID alignment. Keep all the same head masses.
    damaged = head.copy()
    damaged["prob"][:, :2] = head["prob"][:, 1::-1]
    targets["swapped_TOP32"] = truth - decode(learner, damaged)[0]
    counters["positions"] += n
    counters["learner_tail_lt_floor"] += int((p_tail < 1e-6).sum())
    counters["fp32_floor"] += int((fp_p < 1e-6).sum())
    counters["fp32_q_nonpositive"] += int((fp_q <= 0).sum())
    counters["cutoff_tie"] += int((truth[arange, by_rank[:, 31]] == truth[arange, by_rank[:, 32]]).sum())
    counters["main_outside"] += int((ids != actions.numpy()[:, None]).all(axis=1).sum())
    counters["tail_mass_sum"] += float((1 - head["prob"].sum(axis=1)).sum())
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
    for start in range(0, len(location), 32):
        rows, positions = map(np.array, zip(*location[start:start+32]))
        check = blocks[tuple(positions)]
        for name, value in (("p", p[rows]), ("q", q[rows])):
            require(digest_array(value) == check[name+"_sha256"], f"{name} replay mismatch pair {i}")
        for name, values in weights(logits[rows], tokens.flatten()[rows], p[rows], q[rows],
                                    positions, wire, factors[rows % 2], counters):
            dense[name][rows] = torch.from_numpy(values)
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
                  pair=os.environ["EXP002_PAIR"], torch=torch.__version__, start=start, end=time.time())
    runtime11.publish(directory / f"{seed}.json", result)
    print("RESULT", seed, error, counts, flush=True)


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        launch(output)
    else:
        worker(output, int(sys.argv[2]))
