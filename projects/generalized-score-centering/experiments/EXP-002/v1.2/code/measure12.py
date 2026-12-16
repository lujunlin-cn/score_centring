"""Frozen A32 group reconstruction on one pair. Only errors enter the VJP."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from estimators12 import METHODS, build_block, group_payload
from stats12 import LABELS
from runtime11 import check_time, digest, publish


def _logits(model, prompt, tokens):
    """Use the reviewed 0.6B replay, retaining graph roots before the score loss."""
    import accelerated_learner as learner
    from triton_projection import projection_shapes
    from triton_weight import triton_vjp, torch_reference
    from wide_replay import forward_caps, families
    from ordered_attention import ordered_attention
    from block_replay import teacher_logits

    npu = tokens.device.type == "npu"
    if model.training or model.config.hidden_size != 1024 or model.config.model_type != "qwen3":
        raise ValueError("Expected a frozen Qwen3-0.6B learner")
    with ExitStack() as stack:
        stack.enter_context(forward_caps(model, families("all"), learner.FORWARD_CAP))
        stack.enter_context(ordered_attention(model, chunk=8, which="triton" if npu else "both"))
        stack.enter_context(projection_shapes(
            model, order=learner.ORDERED, dx_widths=dict.fromkeys(learner.PROJECTIONS, 4),
            vjp=triton_vjp if npu else torch_reference))
        return teacher_logits(model, prompt, tokens, learner.TILE, align=True)


def _validate(parts, trace):
    """Check behavior recording and masks before using a sampled probability."""
    import accelerated_learner
    from gram11 import _hash, _sampler_rows
    accelerated_learner._check_group(parts, 151936)
    lengths = [n for _, _, pair in parts for n in pair]
    if (len(trace["outcomes"]) != 8 or sum(lengths) != trace["valid_tokens"]
            or len(trace["normalization"]) != 4):
        raise ValueError("Wrong response or token count")
    for i, (tokens, normalized, pair) in enumerate(parts):
        receipt = trace["normalization"][i]
        if pair != receipt["lengths"] or _hash(normalized) != receipt["effective_sha256"]:
            raise ValueError("Behavior receipt mismatch")
        outcomes = trace["outcomes"][2*i:2*i+2]
        _sampler_rows(normalized, pair, receipt, outcomes)
        for lane, n in enumerate(pair):
            if tokens[:n, lane, 0].tolist() != outcomes[lane]["tokens"]:
                raise ValueError("Sampled actions changed")
    return lengths


def _ranges(chunks, length):
    """Each original time interval can contain both prefill and decode roots."""
    from objective import time_intervals
    current = 0
    result = []
    for start, end in time_intervals(length):
        roots = []
        cursor = start
        while cursor < end:
            t, z = chunks[current]
            if t != cursor or not 0 < len(z) <= end - t:
                raise ValueError("Forward tile crosses an FP32 boundary")
            roots.append(z)
            cursor += len(z)
            current += 1
        result.append((start, end, roots))
    if current != len(chunks):
        raise ValueError("Unexpected extra logits")
    return result


def _vjp(intervals, weights, parameters):
    """Sum the full causal adjoint for each interval before releasing its storage."""
    total = None
    for begin, end, roots in intervals:
        grad_outputs = weights[begin:end].split([len(z) for z in roots])
        gradients = torch.autograd.grad(roots, parameters, grad_outputs, retain_graph=True)
        if total is None:
            total = [g.detach().to(torch.float32, copy=True) for g in gradients]
        else:
            for value, delta in zip(total, gradients, strict=True):
                value.add_(delta)
        del gradients
    return total


def _positions(lengths, pair):
    """One row for each valid token, in the same time-major order as logits."""
    first = 2*pair
    n, m = lengths[first:first+2]
    t, lane = np.nonzero(np.arange(max(n, m))[:, None] < np.array([n, m]))
    return t*2 + lane, sum(lengths[:first]) + t + lane*n


def _dense(q, p, selected, factors, actions, blocks, label, direct):
    """FP64 reconstruction from validated sparse payloads, then one FP32 cast."""
    method, _, stream = label.partition(".")
    dense = np.zeros(q.shape, dtype=np.float32)
    sum_error = 0.
    for pos, next_pos, replicas in blocks:
        indices = selected[pos:next_pos]
        block = replicas[int(stream or 0)]
        value = q[indices].astype(np.float64)
        value /= block._q_sums[:, None]
        if method == "L0":
            np.negative(value, out=value)
            value[np.arange(len(indices)), actions[indices]] += 1.
        else:
            alpha, rows, cols, delta = block.sparse(method)
            learner = p[indices].astype(np.float64)
            learner /= block._p_sums[:, None]
            if direct:
                value.fill(0.)
                value[np.arange(len(indices)), actions[indices]] = 1.
            value += alpha[:, None] * learner
            if method in ("Ptail", "TOP32"):
                if direct:
                    raise ValueError("Direct smoke check is defined only for MC and G")
                value[rows, cols] = 0.
            else:
                np.add.at(value, (rows, cols), delta)
        denom = np.maximum(1., np.abs(value).sum(axis=1))
        residual = float((np.abs(value.sum(axis=1)) / denom).max())
        if not residual <= 1.e-12:
            raise ArithmeticError(f"Nonzero logit mass for {label}: {residual}")
        sum_error = max(sum_error, residual)
        value *= factors[indices % 2, None]
        dense[indices] = value
    if not np.isfinite(dense).all():
        raise ArithmeticError("Non-finite logit cotangent")
    return torch.from_numpy(dense).view(-1, 2, q.shape[-1]), sum_error


def _build(q, p, selected, positions, key, total, lower, upper):
    indices = selected[lower:upper]
    sampler, learner = q[indices], p[indices]
    replicas = tuple(build_block(sampler, learner, key=key, positions=positions[lower:upper],
                                 total_tokens=total, replica=j) for j in range(2))
    for block in replicas:
        if any(not np.array_equal(a, b) for a, b in zip(block.sparse("P"), block.sparse("MC"), strict=True)):
            raise ArithmeticError("Single-query P and MC coefficients differ")
    actual = sampler.astype(np.float64)
    actual /= replicas[0]._q_sums[:, None]
    current = learner.astype(np.float64)
    current /= replicas[0]._p_sums[:, None]
    tv = np.abs(actual - current).sum(-1) * .5
    q_head = np.partition(actual, -32, axis=-1)[:, -32:].sum(-1)
    return lower, upper, replicas, dict(tv_sum=float(tv.sum()), q_head_sum=float(q_head.sum()),
                                        p_max_sum=float(current.max(-1).sum()))


def _host_add(total, gradients):
    """Copy as one contiguous device buffer to avoid 310 host synchronization points."""
    flat = torch.cat([g.reshape(-1) for g in gradients]).cpu()
    if total is None:
        return flat
    total.add_(flat)
    return total


def _microbatch(model, trace, part, pair, key, lengths, coefficients, accum, workers,
                *, replay, smoke):
    from policy import probabilities

    device = next(model.parameters()).device
    tokens, normalized, pair_lengths = part
    start = time.perf_counter()
    prefix = torch.tensor([trace["prompt"]]*2, dtype=torch.long, device=device)
    chunks = _logits(model, prefix, tokens.to(device))
    intervals = _ranges(chunks, len(tokens))
    with torch.no_grad():
        prob = torch.stack([probabilities(row.detach()) for _, z in chunks for row in z.unbind()])
        p = prob.cpu().numpy().reshape(2*len(tokens), -1)
        del prob
    q = normalized.raw_rows.numpy().reshape(p.shape)
    selected, positions = _positions(lengths, pair)
    if len(selected) != sum(pair_lengths):
        raise ValueError("Wrong active row mapping")
    actions = tokens.numpy().reshape(-1)
    t_forward = time.perf_counter()
    jobs = [workers.submit(_build, q, p, selected, positions, key, sum(lengths), lower,
                           min(lower+32, len(selected))) for lower in range(0, len(selected), 32)]
    gathered = [task.result() for task in jobs]
    blocks = [(a, b, replicas) for a, b, replicas, _ in gathered]
    diag = {field: sum(item[3][field] for item in gathered) for field in gathered[0][3]}
    t_build = time.perf_counter()
    params = tuple(model.parameters())
    metrics = dict(pair=pair, device=str(device), forward_s=t_forward-start,
                   build_s=t_build-t_forward, sum_error=0., vjp_s={}, **diag)
    print("AUX_READY", pair, len(selected), round(t_build-start, 2), flush=True)
    if not replay and np.any(coefficients):
        labels = list(LABELS)
        if smoke:
            labels.extend(("direct_MC.0", "direct_G.0"))
        factors = coefficients[2*pair:2*pair+2]

        def prepare(label):
            return _dense(q, p, selected, factors, actions, blocks, label.removeprefix("direct_"),
                          label.startswith("direct_"))

        future = workers.submit(prepare, labels[0])
        for j, label in enumerate(labels):
            check_time()
            begin = time.perf_counter()
            weights, residue = future.result()
            if j+1 < len(labels):
                future = workers.submit(prepare, labels[j+1])
            metrics["sum_error"] = max(metrics["sum_error"], residue)
            vector = _vjp(intervals, weights.to(device), params)
            accum[label] = _host_add(accum.get(label), vector)
            del vector, weights
            metrics["vjp_s"][label] = time.perf_counter() - begin
            if j % 4 == 0 or j+1 == len(labels):
                print("VJP", pair, label, round(metrics["vjp_s"][label], 2), flush=True)
    metrics["elapsed_s"] = time.perf_counter()-start
    return blocks, metrics


def _save_aux(folder, segments, key, total):
    folder.mkdir(parents=True, exist_ok=True)
    records, receipts, bill, timings = [], {}, {}, []
    for replica in range(2):
        blocks = [pair[replica] for _, _, pair in segments]
        for block in blocks:
            metadata = dict(block.metadata)
            timings.append(dict(seconds=metadata.pop("seconds"), build_s=metadata.pop("build_s")))
            records.append(metadata)
        for method in METHODS:
            wire = group_payload(blocks, method)
            if replica and bill[method] != len(wire):
                raise ArithmeticError("Unexpected cost difference between replicates")
            bill[method] = len(wire)
            filename = f"{method}_{replica}.bin"
            receipts[filename] = hashlib.sha256(wire).hexdigest()
            with (folder / filename).open("xb") as handle:
                handle.write(wire)
                handle.flush()
                os.fsync(handle.fileno())
    if receipts["TOP32_0.bin"] != receipts["TOP32_1.bin"]:
        raise ValueError("Deterministic head changed")
    proof = dict(key=key, blocks=records, payload_sha256=receipts)
    publish(folder / "auxiliary.json", proof)
    publish(folder / "cost.json", timings)
    bill["L0"] = total*151936*4
    return digest(proof), bill


def _gram(accum, labels, *, width=131072):
    """FP64 tiled products of summed full gradients. All columns share one layout."""
    rows = [accum[key] for key in labels]
    if len({v.numel() for v in rows}) != 1:
        raise ValueError("Parameter counts differ")
    matrix = torch.zeros((len(rows), len(rows)), dtype=torch.float64)
    storage = torch.empty((len(rows), width), dtype=torch.float64)
    for offset in range(0, rows[0].numel(), width):
        n = min(rows[0].numel()-offset, width)
        block = storage[:, :n]
        torch.stack([v[offset:offset+n] for v in rows], out=block)
        matrix.addmm_(block, block.T)
    from stats11 import check_gram
    return check_gram(matrix.numpy(), len(rows))


def _smoke_errors(gram, labels):
    errors = {}
    for method in ("MC.0", "G.0"):
        coeff = np.zeros(len(labels))
        coeff[labels.index("direct_" + method)] = 1.
        coeff[labels.index("L0")] = -1.
        coeff[labels.index(method)] = -1.
        errors[method] = float(max(0., coeff @ gram @ coeff))
    mc = float(gram[labels.index("MC.0"), labels.index("MC.0")])
    if not mc > 0 or not gram[0, 0] > 0:
        raise ValueError("Missing smoke reference gradient")
    contrast = (gram[labels.index("MC.0"), labels.index("MC.0")]
                - gram[labels.index("G.0"), labels.index("G.0")])
    direct = []
    for name in ("direct_MC.0", "direct_G.0"):
        idx = labels.index(name)
        direct.append(gram[0, 0] + gram[idx, idx] - 2*gram[0, idx])
    drift = abs(float(contrast - (direct[0] - direct[1]))) / mc
    return dict(difference_squared=errors, contrast_mc_relative=drift, warning=drift > .005,
                direct_error_energy=[float(x) for x in direct])


def measure(models, trace, parts, key, folder, *, smoke=False, replay=False):
    import resource
    lengths = _validate(parts, trace)
    rewards = trace["rewards"]
    synthetic = smoke and len(set(rewards)) == 1
    scoring = np.array([1]+[0]*7 if synthetic else rewards, dtype=np.float64)
    factors = (scoring - scoring.mean()) / 7.
    segments = {}
    timings = {}
    peak = {}
    # A single host has three independent seed processes. Each pair gets its own CPU pool.
    with ThreadPoolExecutor(max_workers=12) as workers:
        def branch(device):
            torch.npu.set_device(device)
            torch.npu.reset_peak_memory_stats()
            model = models[device]
            if (next(model.parameters()).device.index != device or model.training
                    or not all(p.requires_grad for p in model.parameters())
                    or sum(p.numel() for p in model.parameters()) != 596049920):
                raise RuntimeError("Learner identity, trainability or logical device changed")
            accumulated = {}
            for i in (device, device+2):
                check_time()
                segments[i], timings[i] = _microbatch(
                    model, trace, parts[i], i, key, lengths, factors, accumulated, workers,
                    replay=replay, smoke=smoke)
            torch.npu.synchronize()
            peak[device] = int(torch.npu.max_memory_allocated())
            return accumulated

        with ThreadPoolExecutor(max_workers=1) as other:
            future = other.submit(branch, 1)
            first = branch(0)
            second = future.result()
    blocks = [b for i in range(4) for b in segments[i]]
    aux_hash, bill = _save_aux(Path(folder), blocks, key, sum(lengths))
    result = dict(aux_sha256=aux_hash, payload_bytes=bill, rewards=rewards, lengths=lengths,
                  valid_tokens=sum(lengths), timing=[timings[i] for i in range(4)],
                  hbm_peak_bytes=[peak[i] for i in (0, 1)], smoke_coefficients=synthetic,
                  coefficients=factors.tolist())
    if replay:
        return result
    start = time.perf_counter()
    labels = list(LABELS)
    if smoke:
        labels.extend(("direct_MC.0", "direct_G.0"))
    if np.any(factors):
        if set(first) != set(labels) or set(second) != set(labels):
            raise ValueError("Incomplete pair gradients")
        for name in labels:
            first[name].add_(second.pop(name))
        matrix = _gram(first, labels)
        if matrix[0, 0] <= 0:
            raise ValueError("Nonpositive true energy in a mixed group")
    else:
        matrix = np.zeros((len(labels), len(labels)))
    if smoke:
        result["linearity"] = _smoke_errors(matrix, labels)
        result["diagnostic_gram"] = matrix.tolist()
    result.update(gram_s=time.perf_counter()-start, labels=list(LABELS),
                  gram=matrix[:len(LABELS), :len(LABELS)].tolist(),
                  max_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return result
