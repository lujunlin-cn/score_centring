"""Direct-gradient sensitivity on the existing mixed groups. No parameter updates."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


if os.name == "posix":
    sys.path.insert(0, "/root/work/hajimi2026/exp002-v12-1216/tail-check-1217-b")

import tail_replay as replay
from tail_replay import RUN, RELEASE, file_sha, require


HELPER_SHA = "fd4e2971847229dcb35bb0e53db85a04cebed35899ccb3e909f6f742b59479a1"
EXECUTION = "1d195a6f1007f64e07e1eb46db77c5f348ef9497876642d9312b4d6d4e6a75d1"
LABELS = ["full", "TOP32", "MC.0", "MC.1", "Ptail.0", "Ptail.1"]


def direct_weights(logits, tokens, q, wire, location, i, trace):
    """Compute candidates before reference subtraction. No sampler tail enters a head loss."""
    import numpy as np
    import torch
    rows, pos = map(np.array, zip(*location))
    actions = tokens.flatten()[rows].numpy()
    reward = trace["rewards"]
    weights = np.array([(r - sum(reward)/8)/7 for r in reward])
    factor = weights[2*i + rows % 2, None]
    first = replay.author_scores(logits, tokens, q, wire, location, i)
    other = {("Ptail", 0): wire["Ptail", 1], ("TOP32", 0): wire["TOP32", 0]}
    second = replay.author_scores(logits, tokens, q, other, location, i)
    require(np.array_equal(first[:2], second[:2]), "Shared JAX reference or head changed")
    for name in LABELS:
        dense = torch.zeros_like(logits)
        if name == "full":
            values = first[0]
        elif name == "TOP32":
            values = first[1]
        elif name.startswith("Ptail"):
            values = (first, second)[int(name[-1])][2]
        else:
            ids = wire["Ptail", int(name[-1])]["id"][pos, 0]
            values = np.zeros_like(first[0])
            at = np.arange(len(rows))
            values[at, actions] = 1
            values[at, ids] -= 1
        require(np.all(np.isfinite(values)), "Bad cotangent")
        dense[rows] = torch.from_numpy((values * factor).astype(np.float32))
        yield name, dense.view(len(tokens), 2, -1)


def direct_pair(model, trace, part, i, wire, blocks, totals):
    import numpy as np
    import torch
    from measure12 import _logits, _ranges, _vjp
    from policy import probabilities
    tokens, normalized, pair = part
    lengths = [len(s["tokens"]) for s in trace["outcomes"]]
    base = sum(lengths[:2*i])
    location = [(t*2+lane, base+t+lane*pair[0]) for t in range(len(tokens))
                for lane in (0, 1) if t < pair[lane]]
    device = next(model.parameters()).device
    prefix = torch.tensor([trace["prompt"]]*2, dtype=torch.long, device=device)
    chunks = _logits(model, prefix, tokens.to(device))
    intervals = _ranges(chunks, len(tokens))
    q = normalized.raw_rows.numpy().reshape(-1, 151936)
    with torch.no_grad():
        p = torch.stack([probabilities(z.detach()) for _, tile in chunks for z in tile.unbind()])
        p = p.cpu().numpy().reshape(-1, 151936)
        logits = torch.cat([tile.detach().cpu() for _, tile in chunks]).reshape(-1, 151936)
    for start in range(0, len(location), 32):
        select, pos = map(np.array, zip(*location[start:start+32]))
        b = blocks[tuple(pos)]
        require(replay.digest_array(p[select]) == b["p_sha256"] and
                replay.digest_array(q[select]) == b["q_sha256"], "Changed learner or behavior row")
    del p
    params = tuple(model.parameters())
    for name, weight in direct_weights(logits, tokens, q, wire, location, i, trace):
        vector = _vjp(intervals, weight.to(device), params)
        flat = torch.cat([g.reshape(-1) for g in vector]).cpu()
        del vector
        require(flat.numel() == 596049920, "Wrong parameter count")
        if name in totals:
            totals[name].add_(flat)
        else:
            totals[name] = flat
    print("MICROBATCH", os.environ["EXP002_PAIR"], i, len(location), flush=True)


def measure(models, trace, parts, row):
    import torch
    import runtime11
    from measure12 import _gram
    folder = RUN / row["payload_path"]
    wire = replay.auxiliary(folder, row)
    blocks = {tuple(b["positions"]): b for b in runtime11.read(folder/"auxiliary.json")["blocks"]
              if b["replica"] == 0}

    def branch(device):
        torch.npu.set_device(device)
        totals = {}
        for i in (device, device+2):
            direct_pair(models[device], trace, parts[i], i, wire, blocks, totals)
        return totals

    with ThreadPoolExecutor(max_workers=1) as pool:
        right = pool.submit(branch, 1)
        total = branch(0)
        other = right.result()
    for key in LABELS:
        total[key].add_(other.pop(key))
    return _gram(total, LABELS).tolist()


def audit(folder, slot):
    sys.path.insert(0, str(RELEASE/"code"))
    import torch
    import torch_npu
    import verl.utils.activation_offload
    import job12
    import runtime11
    import worker11
    import worker12
    from policy import load

    torch.use_deterministic_algorithms(True)
    job12.verify(replay.RELEASE_SHA)
    job12.verify_snapshot(slot)
    seed = runtime11.SEEDS[slot]
    require(runtime11.digest(runtime11.read(RUN/"execution_freeze.json")) == EXECUTION, "Execution")
    plan, tokenizer, valid = worker12._inputs(seed, False)
    rows = worker12.collect(RUN, seed)
    selected = [r for r in rows if r["phase"] == "confirm" and len(set(r["rewards"])) == 2]
    require(len(selected) == (17,15,13)[slot], "Missing sealed group")
    sampler = load(runtime11.MODEL, 0, learner=False)
    try:
        models = [job12.input12.load_snapshot(seed, job12.snapshot(slot), d) for d in (0, 1)]
        policy = worker11.retrieve(RUN / f"seeds/{seed}/policies.json")
        require(worker11._policy_hash(sampler) == policy["sampler"], "Changed sampler")
        script_sha = file_sha(Path(__file__))
        records = []
        for row in selected:
            i = row["index"]
            question, prompt = plan["confirm"][i]
            path = folder / f"{seed}_{i}.json"
            stamp = dict(seed=seed, index=i, question=question["split_index"],
                         row_sha256=runtime11.digest(row), trace_sha256=row["trace_sha256"],
                         helper=HELPER_SHA, script=script_sha, upstream=replay.UPSTREAM_SHA, labels=LABELS)
            if path.is_file():
                data = worker11.retrieve(path)
                require(all(data[k]==v for k,v in stamp.items()), "Changed replay receipt")
            else:
                begin = time.time()
                torch.npu.set_device(0)
                trace, parts = runtime11.draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
                require(runtime11.digest(trace) == row["trace_sha256"], "Trace mismatch")
                gram = measure(models, trace, parts, row)
                del parts
                data = dict(stamp, gram=gram, seconds=time.time()-begin)
                worker11.record(path, data)
            records.append(data)
            print("SEALED", seed, i, len(records), round(data["seconds"],2), flush=True)
        require(all(worker11._policy_hash(m)==policy["learner"] for m in models), "Changed learner")
        runtime11.publish(folder / f"{seed}.json", records)
    finally:
        runtime11.release_sampler(sampler)


def launch(folder):
    folder.mkdir(exist_ok=True)
    jobs = []
    try:
        for slot in range(3):
            pair = f"{2*slot},{2*slot+1}"
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair,
                       GSC_LAYOUT="six", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="6", TOKENIZERS_PARALLELISM="false")
            args = ["bash", "-ec", 'source /usr/local/Ascend/ascend-toolkit/set_env.sh\nexec python3 -Bu "$@"',
                    "tail-direct", str(Path(__file__).resolve()), str(folder), str(slot)]
            jobs.append(subprocess.Popen(args, cwd=replay.CORPUS, env=env))
        codes = [job.wait() for job in jobs]
        require(codes == [0, 0, 0], f"Direct replay return codes {codes}")
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()


if __name__ == "__main__":
    require(file_sha(Path(replay.__file__)) == HELPER_SHA, "Wrong audit helper")
    destination = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        launch(destination)
    else:
        audit(destination, int(sys.argv[2]))
