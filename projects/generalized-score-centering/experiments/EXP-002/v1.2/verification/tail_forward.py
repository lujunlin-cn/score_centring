"""Verify both distributions and decoded tail packets on every sealed mixed confirmation group."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter


RELEASE = Path("/root/work/hajimi2026/exp002-v12-1216/r1")
RUN = Path("/root/work/filestorage/ckpt/exp002-v12/RUN-001")
CORPUS = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6")
PIN = "bb070322973bcffa77a0c35cd42a1f667134133286d5e09495a71544fd54e8cc"
EXECUTION = "1d195a6f1007f64e07e1eb46db77c5f348ef9497876642d9312b4d6d4e6a75d1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def check_rows(q, p, actions, top, singles):
    """Check rank membership without using the production partition or sort routine."""
    import numpy as np
    n = len(actions)
    rows = np.arange(n)[:, None]
    ids = top["id"].astype(np.int64)
    prob = top["prob"]
    require(np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0), "Repeated head ID")
    require(np.all(np.diff(prob, axis=1) <= 0), "Unsorted head")
    require(np.all((prob[:, 1:] < prob[:, :-1]) | (ids[:, 1:] > ids[:, :-1])), "Tie order")
    truth = q.astype(np.float64) / q.sum(axis=1, keepdims=True, dtype=np.float64)
    learner = p.astype(np.float64) / p.sum(axis=1, keepdims=True, dtype=np.float64)
    require(np.array_equal(truth[rows, ids], prob), "Incorrect head masses")
    for packet in singles:
        idx = packet["id"]
        require(np.array_equal(packet["prob"], truth[rows[:, 0], idx]), "Wrong winner mass")
    truth[rows, ids] = 0
    learner[rows, ids] = 0
    maxima = truth.argmax(1)
    q33 = truth[rows[:, 0], maxima]
    equal = q33 == prob[:, -1]
    require(np.all(q33 <= prob[:, -1]) and np.all(maxima[equal] > ids[equal, -1]), "Wrong cutoff")
    beta = truth.sum(1)
    alpha = learner.sum(1)
    left = np.array([1 - math.fsum(r) for r in prob])
    require(np.max(abs(beta-left)) < 1e-12 and np.all(alpha > 0), "Wrong tail mass")
    learner *= (np.maximum(0, left)/alpha)[:, None]
    tv = 0.5 * np.abs(truth-learner).sum(1)
    require(np.all(tv <= beta + 1e-12), "Invalid residual")
    return Counter(positions=n, main_outside=int((ids != actions[:, None]).all(1).sum()),
                   winner_outside=int(sum((ids != r["id"][:,None]).all(1).sum() for r in singles)),
                   cutoff_tie=int(equal.sum()), learner_tail_lt_floor=int((alpha < 1e-6).sum()),
                   behavior_tail_lt_floor=int((beta < 1e-6).sum()),
                   floor_and_behavior_ge_floor=int(((alpha < 1e-6) & (beta >= 1e-6)).sum()),
                   sum_behavior_tail=float(beta.sum()), sum_learner_tail=float(alpha.sum()),
                   sum_tv_after_modeling=float(tv.sum()),
                   sum_floor_deficit=float((beta * np.maximum(0, 1-alpha/1e-6)).sum()))


def replay(models, parts, trace, folder):
    import numpy as np
    import torch
    from measure12 import _logits
    from policy import probabilities
    packet = np.dtype([("id", "<u4"), ("prob", "<f8")])
    top = np.fromfile(folder/"TOP32_0.bin", packet).reshape(-1, 32)
    singles = [np.fromfile(folder/f"Ptail_{r}.bin", packet) for r in range(2)]
    blocks = json.loads((folder/"auxiliary.json").read_bytes())["blocks"]
    checks = {(b["replica"], tuple(b["positions"])): b for b in blocks}
    lengths = [len(x["tokens"]) for x in trace["outcomes"]]

    def branch(device):
        torch.npu.set_device(device)
        result = Counter()
        for index in (device, device+2):
            tokens, normalized, pair = parts[index]
            prefix = torch.tensor([trace["prompt"]]*2, dtype=torch.long, device=f"npu:{device}")
            chunks = _logits(models[device], prefix, tokens.to(prefix.device))
            with torch.no_grad():
                prob = torch.stack([probabilities(z.detach()) for _, tile in chunks for z in tile.unbind()])
                p = prob.cpu().numpy().reshape(-1, 151936)
            del prob, chunks
            q = normalized.raw_rows.numpy().reshape(p.shape)
            base = sum(lengths[:2*index])
            order = [(t*2+lane, base+t+lane*pair[0]) for t in range(len(tokens))
                     for lane in (0, 1) if t < pair[lane]]
            for start in range(0, len(order), 32):
                select, pos = map(np.array, zip(*order[start:start+32]))
                qs, ps = q[select], p[select]
                q_id, p_id = digest(qs), digest(ps)
                for r in range(2):
                    b = checks[r, tuple(pos)]
                    require(q_id == b["q_sha256"] and p_id == b["p_sha256"], "Distribution mismatch")
                result["blocks"] += 1
                result.update(check_rows(qs, ps, tokens.numpy().ravel()[select],
                                         top[pos], [r[pos] for r in singles]))
        return result

    with ThreadPoolExecutor(max_workers=1) as pool:
        right = pool.submit(branch, 1)
        total = branch(0)
        total.update(right.result())
    require(total["positions"] == len(top) == sum(lengths) and total["blocks"]*2 == len(blocks),
            "Position coverage")
    return dict(total)


def audit(slot, folder):
    sys.path.insert(0, str(RELEASE/"code"))
    import torch
    import torch_npu
    import verl.utils.activation_offload
    import job12
    import worker11
    import worker12
    import runtime11
    from policy import load
    torch.use_deterministic_algorithms(True)
    job12.verify(PIN)
    job12.verify_snapshot(slot)
    seed = runtime11.SEEDS[slot]
    require(runtime11.digest(runtime11.read(RUN/"execution_freeze.json")) == EXECUTION, "Freeze mismatch")
    plan, tokenizer, valid = worker12._inputs(seed, False)
    rows = worker12.collect(RUN, seed)
    selected = [r for r in rows if r["phase"] == "confirm" and len(set(r["rewards"])) == 2]
    require(len(selected) == (17,15,13)[slot], "Selection mismatch")
    sampler = load(runtime11.MODEL, 0, learner=False)
    try:
        models = [job12.input12.load_snapshot(seed, job12.snapshot(slot), d) for d in (0, 1)]
        records = []
        for row in selected:
            begin = time.time()
            i = row["index"]
            question, prompt = plan["confirm"][i]
            torch.npu.set_device(0)
            trace, parts = runtime11.draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
            require(runtime11.digest(trace) == row["trace_sha256"], "Trace mismatch")
            worker11._verify_trace(trace, question, prompt, seed, "probe", tokenizer, valid,
                                   device=next(sampler.parameters()).device)
            counts = replay(models, parts, trace, RUN/row["payload_path"])
            del parts
            rec = dict(seed=seed, index=i, question=question["split_index"], row_sha256=runtime11.digest(row),
                       trace_sha256=row["trace_sha256"], counts=counts, seconds=time.time()-begin)
            records.append(rec)
            runtime11.publish(folder / f"{seed}_{i}.json", rec)
            print("VERIFIED", seed, i, len(records), counts["positions"], round(rec["seconds"], 2), flush=True)
        runtime11.publish(folder / f"{seed}.json", records)
    finally:
        runtime11.release_sampler(sampler)


def launch(path):
    path.mkdir(exist_ok=False)
    jobs = []
    try:
        for slot in range(3):
            pair = f"{2*slot},{2*slot+1}"
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair, GSC_LAYOUT="six",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="6", TOKENIZERS_PARALLELISM="false")
            command = ["bash", "-ec", 'source /usr/local/Ascend/ascend-toolkit/set_env.sh\nexec python3 -Bu "$@"',
                       "tail-forward", str(Path(__file__).resolve()), str(path), str(slot)]
            jobs.append(subprocess.Popen(command, cwd=CORPUS, env=env))
        codes = [job.wait() for job in jobs]
        require(codes == [0, 0, 0], f"Replay return codes {codes}")
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()


if __name__ == "__main__":
    destination = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        launch(destination)
    else:
        audit(int(sys.argv[2]), destination)
