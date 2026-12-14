"""One isolated Qwen3 learner, one author_smoke group, two complete passes per mode.

python3 -Bu probe_embedding_group.py NEW_DIR --device 3

The original fused sampler finishes before changing any global flag. This module is
an isolated engineering measurement. The hook pair is process-global during each
embedding backward, so overlapping in-process sampling must use a different process.
"""
import argparse
from contextlib import contextmanager, ExitStack
import gc
from pathlib import Path
import socket
from statistics import mean
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum, q_hash
from probe_tied_segments import deterministic_state, restore_determinism


@contextmanager
def embedding_control(model, enabled):
    """Keep the same lookup graph. Set strict determinism only for its local VJP."""
    import torch
    initial = deterministic_state()
    counts = dict(forwards=0, starts=0, ends=0)
    if not enabled:
        yield counts
        return
    active = False

    def before(_upstream):
        nonlocal active
        if active or deterministic_state() != initial:
            raise RuntimeError('Overlapping lookup backward or unexpected deterministic setting')
        active = True
        torch.use_deterministic_algorithms(True, warn_only=False)
        counts['starts'] += 1

    def after(_grad_inputs, _grad_outputs):
        nonlocal active
        if not active or deterministic_state() != (True, False):
            raise RuntimeError('Lookup backward was not strict')
        restore_determinism(initial)
        active = False
        counts['ends'] += 1

    with ExitStack() as callbacks:
        def observe(_layer, _args, output):
            node = output.grad_fn
            if node is None or not any(getattr(child, 'variable', None) is _layer.weight for child, _ in node.next_functions):
                raise RuntimeError(f'Unexpected lookup node {type(node).__name__}')
            callbacks.callback(node.register_prehook(before).remove)
            callbacks.callback(node.register_hook(after).remove)
            counts['forwards'] += 1

        callbacks.callback(model.model.embed_tokens.register_forward_hook(observe).remove)
        try:
            yield counts
            if active or not counts['starts'] or counts['starts'] != counts['ends']:
                raise RuntimeError('Incomplete deterministic lookup coverage')
        finally:
            if active or deterministic_state() != initial:
                restore_determinism(initial)


def verify_pairs(pairs, recorded, probabilities):
    import torch
    if len(pairs) != 4 or len(recorded) != len(pairs):
        raise RuntimeError('Missing EOS-aware microbatch')
    hashes = []
    for pair, ((ids, expected, lengths), blocks) in enumerate(zip(pairs, recorded, strict=True)):
        if max(lengths) != len(ids) or len(expected) != len(ids):
            raise ValueError('Invalid EOS mask or q length')
        offset = 0
        for start, logits in blocks:
            actual = torch.stack([probabilities(row) for row in logits.unbind()]).cpu()
            if start != offset or not torch.equal(actual.view(torch.int32), expected[start:start+len(actual)].view(torch.int32)):
                raise RuntimeError(f'Changed complete q at pair {pair}, offset {start}')
            offset += len(actual)
        if offset != len(ids):
            raise RuntimeError('Incomplete full-vocabulary replay')
        hashes.append(q_hash(expected))
    return hashes


def warmup(model, group, arm):
    """Warm the original compiled operators on the shortest scheduled smoke pair."""
    import torch
    import accelerated_learner as learner
    prompt, parts, rewards, _ = group
    index = min(range(4), key=lambda i: len(parts[i][0]))
    ids, q, lengths = parts[index]
    device = next(model.parameters()).device
    mask = torch.arange(len(ids), device=device)[:, None] < torch.tensor(lengths, device=device)
    weights = torch.tensor(learner.advantages(rewards)[2*index:2*index+2], device=device)
    inputs = torch.tensor([prompt]*2, device=device)
    terms = learner.replay(model, inputs, ids.to(device), q.to(device) if arm == 'B' else None, mask*weights, arm)
    learner.backward_fp32(model, terms, {})
    torch.npu.synchronize()
    return index


def measure(model, group, arm, enabled):
    import torch
    import accelerated_learner as learner
    from gradient_gate import inspect
    from policy import probabilities
    from recovery_gate import tensor_digest
    prompt, parts, rewards, valid = group
    original = learner.teacher_logits
    recorded = []

    def remember(*args, **kwargs):
        blocks = original(*args, **kwargs)
        recorded.append([(start, values.detach()) for start, values in blocks])
        return blocks

    gradients = {}
    gc.collect()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    started = time.monotonic()
    with patch.object(learner, 'teacher_logits', remember), embedding_control(model, enabled) as coverage:
        learner.accumulate_group(model, prompt, parts, rewards, arm, gradients)
    torch.npu.synchronize()
    elapsed = time.monotonic()-started
    peak = torch.npu.max_memory_allocated(0)
    hashes = verify_pairs(parts, recorded, probabilities)
    if enabled:
        from objective import time_intervals
        spans = [time_intervals(len(ids)) for ids, _, _ in parts]
        # Each VJP visits the prompt once and all live decode tiles up to its boundary.
        forward_count = 4 + sum(end > 1 for intervals in spans for _, end in intervals)
        expected_calls = sum(1 + sum(1 < end <= stop for _, end in intervals)
                             for intervals in spans for _, stop in intervals)
        if coverage['forwards'] != forward_count or coverage['starts'] != expected_calls:
            raise RuntimeError(f'Incomplete embedding trace {coverage}, expected {forward_count}/{expected_calls}')
    del recorded
    stats = inspect(model, gradients)
    host = {name: tensor.detach().cpu() for name, tensor in gradients.items()}
    del gradients
    return host, dict(elapsed_s=elapsed, valid_tokens=valid, valid_tokens_per_s=valid/elapsed,
                      peak_bytes=peak, q_sha256=hashes, tensors=stats['tensors'], elements=stats['elements'],
                      norm=stats['norm'], gradient_sha256=tensor_digest(host), lookup_coverage=coverage,
                      weights_sha256=tensor_digest(dict(model.named_parameters())))


def distances(first, other):
    from probe_block_grad import distances as compare
    delta, details = compare(first, other)
    return dict(**delta, changed_tensors={key: value for key, value in details.items() if value['bit_changes']})


def run(args, output, node):
    import torch
    import accelerated_learner as learner
    from build_data import record
    from policy import MODELS, load
    from probe_padded_dx import draw
    from recovery_gate import tensor_digest
    model = load(MODELS[node], 0, learner=True)
    if (torch.npu.device_count() != 1 or model.model.embed_tokens.weight is not model.lm_head.weight
            or deterministic_state()[0]):
        raise RuntimeError('Expected one NPU, tied weights, and native default deterministic state')
    modules = ('probe_tied_segments', 'probe_dx_difference', 'probe_block_reference', 'probe_block_grad',
               'probe_padded_dx', 'accelerated_learner', 'block_replay', 'ordered_attention', 'graph_dx',
               'graph_norms', 'triton_kv', 'triton_weight', 'triton_projection', 'fused_rollout', 'fused_behavior')
    files = [Path(__file__), *(Path(__file__).with_name(name+'.py') for name in modules)]
    weights = tensor_digest(dict(model.named_parameters()))
    state = deterministic_state()
    record(output/'controls.json', dict(command=sys.argv, host=socket.gethostname(), model=MODELS[node],
           arm=args.arm, seed=2026121102, weights_sha256=weights, plan=learner.plan(), initial_state=state,
           files={p.name: checksum(p) for p in files}, engineering_only=True, updates=0))
    group = draw(model, node, 2026121102, output)
    torch.npu.synchronize()
    behavior_hashes = [q_hash(q) for _, q, _ in group[1]]
    started = time.monotonic()
    index = warmup(model, group, args.arm)
    record(output/'warmup.json', dict(pair=index, elapsed_s=time.monotonic()-started))
    results = {}
    anchor = None
    for mode in ('native', 'deterministic'):
        for repeat in range(2):
            key = f'{mode}_{repeat}'
            vector, item = measure(model, group, args.arm, mode == 'deterministic')
            if item['q_sha256'] != behavior_hashes or item['weights_sha256'] != weights or deterministic_state() != state:
                raise RuntimeError(f'Changed model, q or deterministic state at {key}')
            if anchor is not None:
                item['against'] = f'{mode}_0' if repeat else 'native_0'
                item['delta'] = distances(anchor, vector)
                if (item['delta']['bit_changes'] == 0) != (results[item['against']]['gradient_sha256'] == item['gradient_sha256']):
                    raise RuntimeError('Bit count and payload hash disagree')
            if repeat == 0:
                anchor = vector
            del vector
            record(output/f'{key}.json', item)
            results[key] = item
            delta = item.get('delta', {})
            print('EMBED_GROUP', MODELS[node], key, item['elapsed_s'], item['gradient_sha256'],
                  delta.get('rel_l2'), delta.get('bit_changes'), list(delta.get('changed_tensors', {}))[:5], flush=True)
    times = {mode: mean(results[f'{mode}_{i}']['elapsed_s'] for i in (0, 1)) for mode in ('native', 'deterministic')}
    identical = {mode: results[f'{mode}_1']['delta']['bit_changes'] == 0 for mode in times}
    delta = results['deterministic_0']['delta']
    ok = identical['deterministic'] and delta['rel_l2'] <= .015625
    report = dict(model=MODELS[node], arm=args.arm, valid_tokens=group[-1], engineering_only=True,
                  full_gradient_bitwise_repeat=identical, verified_weights_sha256=weights,
                  verified_q_sha256=behavior_hashes, timing_s=times, deterministic_vs_native=delta,
                  relative_time_change=times['deterministic']/times['native']-1, accepted=ok,
                  scope='learner group including mask, H2D, eight VJPs and FP32 accumulation, excluding external audits',
                  isolation='single-process standalone probe, sampler completed before control hooks', runs=results)
    record(output/'summary.json', report)
    print('EMBED_SUMMARY', identical, times, report['relative_time_change'], delta['rel_l2'], ok, flush=True)
    if not ok:
        raise RuntimeError('Non-identical deterministic repeats or excessive whole-vector drift')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, args.arm)
    output.mkdir()
    from build_data import record
    try:
        run(args, output, node)
    except BaseException as exc:
        record(output/'failure.json', dict(error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
