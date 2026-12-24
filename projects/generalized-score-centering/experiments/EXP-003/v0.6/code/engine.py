"""Two isolated NPU workers. Share only the CPU FP32 sums of the current stage."""
from contextlib import ExitStack
import gc
import mmap
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

# The rank computing the JAX reference handles seven of the fifteen directions.
ASSIGN = (tuple(range(7)), tuple(range(7, 15)))
from nested_messages import METHODS as LABELS, conditional_score

ELEMENTS = 14768307200
TENSORS = 443


def partition(total):
    if sorted(ASSIGN[0] + ASSIGN[1]) != list(range(total)):
        raise ValueError("Missing or repeated directions")
    return ASSIGN


def local_gram(sums, width=131072):
    """Multiply only after every direction contains the sum over all pairs."""
    import torch
    n, count = sums.shape
    gram = torch.zeros((n, n), dtype=torch.float64)
    for start in range(0, count, width):
        block = sums[:, start:start + width].double()
        gram.addmm_(block, block.T)
    if not torch.isfinite(gram).all():
        raise ArithmeticError("Nonfinite full-parameter Gram")
    return gram.numpy()


def roots_for_interval(outputs, weights, start, end):
    cursor = 0
    roots = []
    adjoints = []
    for out in outputs:
        stop = cursor + out.shape[1]
        if stop > start and cursor < end:
            if cursor < start or stop > end:
                raise ValueError("Tile crosses an accumulation interval")
            roots.append(out)
            adjoints.append(weights[cursor:stop].transpose(0, 1).contiguous().to(out))
        cursor = stop
    if sum(value.shape[1] for value in roots) != end - start:
        raise ValueError("Missing active logit tile")
    return roots, adjoints


def sweep(model, inputs, outputs, upstream, weights, intervals, destination, first_pair):
    """Each interval retains full attention history. Sum FP32 before the pair reduction."""
    import torch
    params = tuple(model.parameters())
    carries = []
    accum = None
    for number, (start, end) in enumerate(intervals):
        for value in inputs:
            value.grad = None
        model.zero_grad(set_to_none=True)
        if weights is not None:
            roots, vectors = roots_for_interval(outputs, weights, start, end)
        else:
            roots, vectors = [], []
            for out, vector in zip(outputs, upstream[number], strict=True):
                if vector is not None:
                    roots.append(out)
                    vectors.append(vector.to(out))
        if not roots:
            raise ValueError("No VJP roots")
        torch.autograd.backward(roots, vectors, retain_graph=True)
        if inputs and inputs[0].grad is None:
            raise ArithmeticError("Lost prefill gradient")
        carries.append([None if x.grad is None else x.grad.detach().cpu().clone() for x in inputs])
        if any(p.grad is None for p in params):
            raise ArithmeticError("Lost parameter adjoint")
        if accum is None:
            accum = [p.grad.detach().float().clone() if p.grad.dtype == torch.float32
                     else p.grad.detach().float() for p in params]
        else:
            for value, p in zip(accum, params, strict=True):
                value.add_(p.grad)
        model.zero_grad(set_to_none=True)
    cursor = 0
    for i, value in enumerate(accum):
        stop = cursor + value.numel()
        part = destination[cursor:stop]
        if first_pair:
            part.copy_(value.flatten())
        else:
            part.add_(value.flatten().cpu())
        accum[i] = None
        cursor = stop
    if cursor != destination.numel():
        raise ValueError("Stage length mismatch")
    return carries


def weighted_score(name, direct, actions, packets, active, factors, steps):
    """Decode the public message first, then use the v0.5 weighting and padding."""
    from messages import VOCAB, dense

    if name.startswith("C"):
        direct = {name: conditional_score(name, actions, packets[name], VOCAB)}
    return dense(name, direct, actions, packets, active, factors, steps)


def batch_vjps(activate, names, stage, rank, device, lane, prefix, batch, boundary, upstream,
               sums, trace, folder, receipt, factors, timing, mixed):
    import torch
    from chain14 import pipeline_forward, tensor_hash
    from messages import VOCAB, positions
    from objective import time_intervals
    from original_sc import score_block
    from parity14 import compare_rows

    ids, raw, lengths = batch
    x = [value.to(device).requires_grad_(True) for value in boundary]
    with activate(len(ids)) as net:
        outputs = pipeline_forward(net, stage, x, tile=8, prefix=prefix, ids=ids.to(device))
        if [tensor_hash(v) for v in outputs] != receipt:
            raise ArithmeticError("Stage rematerialization changed")
        if stage == 3:
            proof = compare_rows(outputs, batch, dict(trace, step=1), lane, same_weights=True)
            if not proof["passed"] or proof["checked"] != sum(lengths):
                raise ArithmeticError(f"Same-weight probability discrepancy {proof}")
            timing["parity"].append(proof)
            if not mixed:
                return {}
            before = perf_counter()
            indices, _ = positions([len(o["tokens"]) for o in trace["outcomes"]], lane)
            actions = ids.numpy().reshape(-1)[indices]
            packets = {p.stem: p.read_bytes() for p in (folder / f"pair_{lane}").glob("*.bin")}
            for path in (folder / "conditional_messages" / f"pair_{lane}").glob("*.bin"):
                payload = path.read_bytes()
                if path.stem in packets and packets[path.stem] != payload:
                    raise ValueError("C23 packet changed before differentiation")
                packets[path.stem] = payload
            if rank == 0:
                logits = torch.cat([v.detach().transpose(0, 1).cpu().float() for v in outputs])
                selected = logits.reshape(-1, VOCAB).numpy()[indices]
                direct = score_block(selected, actions, raw.numpy().reshape(-1, VOCAB)[indices],
                                     packets, lane % 2)
                direct = {"L0": direct["L0"]}
                del logits, selected
            else:
                direct = {}
            timing["decode_s"] += perf_counter() - before
        if not mixed:
            return {}
        interval_list = time_intervals(len(ids))
        carry = {}
        for col in partition(len(LABELS))[rank]:
            name = LABELS[col]
            weights = None
            if stage == 3:
                before = perf_counter()
                values = weighted_score(name, direct, actions, packets, indices, factors, len(ids))
                weights = torch.from_numpy(values)
                timing["decode_s"] += perf_counter() - before
            before = perf_counter()
            carry[col] = sweep(net, x, outputs, upstream.get(col), weights, interval_list,
                               sums[col], lane == 0)
            torch.npu.synchronize()
            cost = perf_counter() - before
            timing["backward_s"] += cost
            timing["vjp_count"] += 1
            print("VJP", rank, stage, lane, name, round(cost, 2), flush=True)
        return carry


def barrier(link, stage, signature):
    mark = bytes([stage]) + bytes.fromhex(signature)
    link.settimeout(7200)
    link.sendall(mark)
    received = bytearray()
    while len(received) < len(mark):
        part = link.recv(len(mark) - len(received))
        if not part:
            raise RuntimeError("Worker stopped at a stage barrier")
        received.extend(part)
    if received != mark:
        raise RuntimeError("Worker stopped or disagreed about the gradient layout and logits")


def worker(rank, folder, scratch, fd, link):
    import numpy as np
    import torch
    import torch_npu
    from chain14 import pipeline_forward, tensor_hash
    from messages import digest
    from model_layout import inspect_layout
    from stage14 import stage_model
    from runtime11 import publish, read

    torch.npu.set_device(rank)
    torch.use_deterministic_algorithms(True)
    device = torch.device("npu", rank)
    layout = inspect_layout("14B", 4)
    trace = read(folder / "trace.json")
    factors = (np.asarray(trace["rewards"], dtype=np.float64) - np.mean(trace["rewards"])) / 7
    mixed = bool(np.any(factors))
    batches = torch.load(scratch / "inputs.pt", map_location="cpu", weights_only=True, mmap=True)
    if len(batches) != 4:
        raise ValueError("Expected four width-two pairs")
    prompt = torch.tensor([trace["prompt"]] * 2, device=device)
    boundaries = [[[] for _ in batches]]
    hashes = []
    layouts = []
    timing = dict(rank=rank, vjp_count=0, torch_npu=str(torch_npu.__version__),
                  decode_s=0., backward_s=0., gram_s=0., parity=[])
    for stage in range(4):
        next_boundary, layer_hashes = [], []
        with torch.no_grad(), stage_model(stage, rank) as (activate, names):
            for lane, (ids, raw, lengths) in enumerate(batches):
                inputs = [value.to(device) for value in boundaries[stage][lane]]
                with activate(len(ids)) as net:
                    values = pipeline_forward(net, stage, inputs, tile=8, prefix=prompt, ids=ids.to(device))
                    if lane == 0:
                        layouts.append([(k, tuple(v.shape)) for k, v in zip(names, net.parameters(), strict=True)])
                    layer_hashes.append([tensor_hash(v) for v in values])
                    if stage < 3:
                        next_boundary.append([v.detach().cpu() for v in values])
                del values, inputs
        hashes.append(layer_hashes)
        if stage < 3:
            boundaries.append(next_boundary)
    if digest(layouts) != layout["layout_sha256"] or sum(map(len, layouts)) != TENSORS:
        raise ValueError("Global parameter mapping changed")
    signature = digest([layout["layout_sha256"], hashes, digest(trace)])
    timing["signature"] = signature
    del next_boundary
    gram = np.zeros((len(LABELS), len(LABELS)), dtype=np.float64)
    upstream = [{} for _ in batches]
    count = 0
    for stage in reversed(range(4)):
        shard = layout["shards"][stage]
        size = shard["stop"] - shard["start"]
        count += size
        if not mixed and stage < 3:
            continue
        with ExitStack() as stack:
            sums = None
            if mixed:
                memory = stack.enter_context(mmap.mmap(fd, len(LABELS) * size * 4))
                sums = torch.frombuffer(memory, dtype=torch.float32).view(len(LABELS), size)
            with stage_model(stage, rank) as (activate, names):
                for lane, batch in enumerate(batches):
                    upstream[lane] = batch_vjps(
                        activate, names, stage, rank, device, lane, prompt, batch,
                        boundaries[stage][lane], upstream[lane], sums, trace, folder,
                        hashes[stage][lane], factors[2*lane:2*lane+2], timing, mixed)
            boundaries[stage].clear()
            barrier(link, stage, signature)
            if rank == 0 and mixed:
                start = perf_counter()
                gram += local_gram(sums)
                timing["gram_s"] += perf_counter() - start
                print("GRAM", stage, size, flush=True)
            del sums
            barrier(link, stage, signature)
        gc.collect()
    if count != ELEMENTS:
        raise ArithmeticError("Incomplete parameter coverage")
    timing["tensor_count"] = sum(map(len, layouts))
    timing["directions"] = [LABELS[i] for i in partition(len(LABELS))[rank]]
    timing["parameter_count"] = count
    timing["peak_hbm_bytes"] = torch.npu.max_memory_allocated()
    if rank == 0:
        publish(scratch / "gram.json", gram.tolist())
    publish(scratch / f"rank_{rank}.json", timing)


def paired(folder, scratch):
    """Use an anonymous Linux shared allocation, independent of /dev/shm quota."""
    import time
    partition(len(LABELS))
    children = []
    fd = os.memfd_create("d14-gram")
    try:
        from model_layout import inspect_layout
        shards = inspect_layout("14B", 4)["shards"]
        os.ftruncate(fd, len(LABELS) * max(s["stop"] - s["start"] for s in shards) * 4)
        with ExitStack() as stack:
            links = [stack.enter_context(sock) for sock in socket.socketpair()]
            for rank, link in enumerate(links):
                args = [sys.executable, "-IBu", str(Path(__file__).resolve()), str(rank),
                        str(folder), str(scratch), str(fd), str(link.fileno())]
                children.append(subprocess.Popen(args, pass_fds=(fd, link.fileno())))
        started = time.monotonic()
        while any(child.poll() is None for child in children):
            if time.monotonic() - started > 6 * 3600:
                raise TimeoutError("Two-card VJP exceeded six hours for one group")
            if any(child.returncode not in (0, None) for child in children):
                raise RuntimeError("One VJP worker exited early")
            time.sleep(1)
        if any(child.returncode for child in children):
            raise RuntimeError("Gradient worker failed")
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
        os.close(fd)


if __name__ == "__main__":
    from bindings import bind
    bind()
    with socket.socket(fileno=int(sys.argv[5])) as channel:
        worker(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), channel)
