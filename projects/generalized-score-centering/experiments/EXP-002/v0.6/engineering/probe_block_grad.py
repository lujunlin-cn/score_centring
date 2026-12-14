"""Paired full-gradient, SGD and optional checkpoint checks for a tiled author_smoke replay.

Place beside block_replay.py and probe_block_reference.py. The reference folder is
written once by probe_block_reference.py. A seeded, width-two 1024-position smoke
trace supplies eight time intervals for an isolated SGD comparison only.
"""
import argparse
from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path
import socket
import sys
import time

from probe_block_reference import LENGTH, WIDTH, bind, checksum, q_hash, smoke


def reference(folder, identity, model):
    import torch
    from recovery_gate import tensor_digest
    report = json.loads((folder / 'reference.json').read_bytes())
    archive = folder / 'gradients.pt'
    if (report['identity'] != identity or checksum(archive) != report['archive_sha256']
            or len(report['per_token']) != LENGTH):
        raise ValueError('Wrong or incomplete reference')
    gradients = torch.load(archive, weights_only=True, mmap=True, map_location='cpu')
    if list(gradients) != [name for name, _ in model.named_parameters()]:
        raise ValueError('Changed parameter set or order')
    for name, parameter in model.named_parameters():
        if gradients[name].shape != parameter.shape or gradients[name].dtype != torch.float32:
            raise ValueError(f'Changed gradient shape or dtype for {name}')
    if tensor_digest(gradients) != report['gradient_sha256']:
        raise ValueError('Reference digest mismatch')
    return report, gradients


def distances(expected, actual, *, projected=False):
    """Full-vector FP64 comparison. Bound scratch space for embeddings and LM head."""
    import torch
    if not expected or list(actual) != list(expected):
        raise ValueError('Changed parameter order or count')
    details = {}
    for name, value in actual.items():
        base = expected[name]
        if base.shape != value.shape or value.dtype != torch.float32 or base.dtype != torch.float32:
            raise ValueError(f'Changed parameter layout for {name}')
        left = base.detach().reshape(-1)
        right = value.detach().reshape(-1)
        changed = quantized = 0
        reference_squares, squares = [], []
        maximum = 0.
        chunk = 1 << 20
        for offset in range(0, left.numel(), chunk):
            x, y = left[offset:offset+chunk], right[offset:offset+chunk]
            changed += int(torch.count_nonzero(x.view(torch.int32) != y.view(torch.int32)))
            if projected:
                quantized += int(torch.count_nonzero(x.bfloat16().view(torch.int16) != y.bfloat16().view(torch.int16)))
            base64 = x.double()
            delta = y.double().sub_(base64)
            reference_squares.append(torch.dot(base64, base64).item())
            squares.append(torch.dot(delta, delta).item())
            maximum = max(maximum, delta.abs_().max().item())
        item = dict(elements=value.numel(), bit_changes=changed, reference_l2=math.sqrt(math.fsum(reference_squares)),
                    delta_l2=math.sqrt(math.fsum(squares)), max_abs=maximum)
        if projected:
            item['bf16_bit_changes'] = quantized
        details[name] = item
    reference_l2 = math.hypot(*(v['reference_l2'] for v in details.values()))
    delta_l2 = math.hypot(*(v['delta_l2'] for v in details.values()))
    if not math.isfinite(reference_l2) or reference_l2 <= 0 or not math.isfinite(delta_l2):
        raise ValueError('Nonfinite vector or zero reference')
    report = dict(tensors=len(details), elements=sum(v['elements'] for v in details.values()),
                  rel_l2=delta_l2/reference_l2, delta_l2=delta_l2, reference_l2=reference_l2,
                  max_abs=max(v['max_abs'] for v in details.values()),
                  bit_changes=sum(v['bit_changes'] for v in details.values()))
    if projected:
        report['bf16_bit_changes'] = sum(v['bf16_bit_changes'] for v in details.values())
    return report, details


def isolated_update(model, reference_grads, actual_grads, output, identity, checkpoint):
    from build_data import record
    from objective import time_intervals
    from recovery_gate import TrialLearner, tensor_digest
    # Two independently initialized masters. The initial weights are copied before either step.
    baseline = TrialLearner(model)
    trial = TrialLearner(model)
    counts = [WIDTH * (stop - start) for start, stop in time_intervals(LENGTH)]
    before = tensor_digest(baseline.master)
    expected = baseline.step(reference_grads, counts)
    baseline_bf16 = tensor_digest(dict(model.named_parameters()))
    observed = trial.step(actual_grads, counts)
    trial_bf16 = tensor_digest(dict(model.named_parameters()))
    trial_sha = tensor_digest(trial.master)
    delta, details = distances(baseline.master, trial.master, projected=True)
    if (trial_bf16 == baseline_bf16) != (delta['bf16_bit_changes'] == 0):
        raise RuntimeError('Inconsistent BF16 projection')
    result = dict(reference=expected, candidate=observed, before=before, projected_reference=baseline_bf16,
                  projected_candidate=trial_bf16, master_reference=tensor_digest(baseline.master),
                  master_candidate=trial_sha, delta=delta, relative_update_error=delta['delta_l2']/expected['delta_l2'])
    del baseline
    record(output / 'update.json', dict(result=result, by_tensor=details))
    if checkpoint:
        path = output / 'candidate.pt'
        checksum_saved = trial.save(path, identity)
        restored = TrialLearner(model)
        restored.restore(path, checksum_saved, identity)
        if (tensor_digest(restored.master) != trial_sha or tensor_digest(dict(model.named_parameters())) != trial_bf16
                or restored.optimizer.state_dict() != trial.optimizer.state_dict()):
            raise RuntimeError('Restored state differs')
        result['reloaded_sha256'] = checksum_saved
    return result


def compare(args, output, folder, node):
    import torch
    import block_replay
    from build_data import record
    from gradient_gate import inspect
    from objective import backward_fp32, verify_equivalence
    from policy import probabilities
    from recovery_gate import tensor_digest
    identity, model, prompt, tokens, factors = smoke(node, args.arm)
    report, base = reference(folder, identity, model)
    scalar = verify_equivalence()
    files = [Path(__file__), Path(block_replay.__file__), Path(sys.modules['probe_block_reference'].__file__)]
    context = nullcontext()
    if args.preset:
        import exact_forward
        files.append(Path(exact_forward.__file__))
        context = exact_forward.decode_layout(model, args.preset)
    metadata = dict(identity=identity, reference_sha256=checksum(folder / 'reference.json'),
                    reference_gradients=report['gradient_sha256'], scalar_grad_error=scalar,
                    command=sys.argv, host=socket.gethostname(), device=args.device, preset=args.preset,
                    block=args.block, align=not args.unaligned, vectorized=not args.scalar,
                    files={p.name: checksum(p) for p in files})
    record(output / 'input.json', metadata)
    print('VERIFIED_REFERENCE', identity, args.block, args.preset, flush=True)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    start = time.monotonic()
    with context:
        logits = block_replay.teacher_logits(model, prompt, tokens, args.block, align=not args.unaligned)
    torch.npu.synchronize()
    forward_s = time.monotonic() - start
    start = time.monotonic()
    # Compare every FP32 probability byte with the independent, frozen g02 multinomial input.
    # The B score can consume this detached copy only after exact equality is established.
    with torch.no_grad():
        probabilities_t = torch.stack([probabilities(row) for _, rows in logits for row in rows.unbind()])
        digest = q_hash(probabilities_t)
    probability_s = time.monotonic() - start
    forward = dict(forward_s=forward_s, probability_s=probability_s, q_sha256=digest,
                   exact_probability=digest == identity['q_sha256'], tiles=len(logits))
    record(output / 'forward.json', forward)
    print('FORWARD', forward, flush=True)
    if not forward['exact_probability']:
        raise RuntimeError('Full FP32 q mismatch')
    start = time.monotonic()
    terms = block_replay.loss_terms(logits, tokens, probabilities_t, factors, args.arm, vectorized=not args.scalar)
    torch.npu.synchronize()
    loss_s = time.monotonic() - start
    losses = torch.stack(terms).detach().cpu()
    baseline_losses = torch.tensor(report['per_token'], dtype=losses.dtype)
    if not torch.isfinite(losses).all() or losses.shape != (LENGTH,):
        raise RuntimeError('Invalid losses')
    loss = dict(loss_s=loss_s, per_token=losses.tolist(), exact_loss=torch.equal(losses, baseline_losses),
                max_abs=(losses - baseline_losses).abs().max().item())
    record(output / 'loss.json', loss)
    print('LOSS', loss_s, loss['exact_loss'], loss['max_abs'], flush=True)
    if not loss['exact_loss']:
        raise RuntimeError('Per-token loss mismatch')
    grads = {}
    del probabilities_t, logits
    start = time.monotonic()
    backward_fp32(model, terms, grads)
    torch.npu.synchronize()
    backward_s = time.monotonic() - start
    peak = torch.npu.max_memory_allocated(0)
    stats = inspect(model, grads)
    host = {k: v.detach().cpu() for k, v in grads.items()}
    del terms, grads
    delta, details = distances(base, host)
    elapsed = forward_s + loss_s + backward_s
    runtime = dict(forward_s=forward_s, backward_s=backward_s, loss_s=loss_s, peak_bytes=peak,
                   elapsed_s=elapsed, speedup=(report['forward_s']+report['backward_s'])/elapsed)
    gradient = dict(timing=runtime, gradient_sha256=tensor_digest(host), stats=stats, delta=delta,
                    within_tolerance=delta['rel_l2'] <= 2 * torch.finfo(torch.bfloat16).eps)
    record(output / 'gradient.json', dict(**gradient, by_tensor=details))
    print('GRADIENT', runtime, delta, gradient['within_tolerance'], flush=True)
    if not gradient['within_tolerance']:
        raise RuntimeError('Gradient disagreement exceeds 0.015625')
    if args.sgd:
        update = isolated_update(model, base, host, output, metadata, args.checkpoint)
        print('ISOLATED_UPDATE', update, flush=True)
    else:
        update = None
    record(output / 'summary.json', dict(runtime=runtime, delta=delta, update=update, metadata=metadata))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    parser.add_argument('--block', type=int, default=32)
    parser.add_argument('--preset', help='Optional decode_layout preset from exact_forward.py')
    parser.add_argument('--unaligned', action='store_true', help='Tile from the first decode logit')
    parser.add_argument('--scalar', action='store_true', help='Apply the original per-token loss instead of batching')
    parser.add_argument('--sgd', action='store_true', help='Compare real TrialLearner updates on the smoke gradients')
    parser.add_argument('--checkpoint', action='store_true', help='Also save and restore the smoke candidate')
    args = parser.parse_args()
    if args.checkpoint and not args.sgd:
        parser.error('--checkpoint requires --sgd')
    folder = args.reference.resolve()
    output = args.output.resolve()
    node = bind(args.device, args.arm)
    output.mkdir()
    compare(args, output, folder, node)


if __name__ == '__main__':
    main()
