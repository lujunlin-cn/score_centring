"""Aligned 1.7B teacher-forcing scan or paired full-gradient check on author_smoke."""
import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum, q_hash, smoke


@contextmanager
def activations(model, limit):
    """Collect only causal positions up through the first changed probability row."""
    import ordered_attention
    saved = {}
    offset = 0
    take = 0
    attention = ''

    def start(_module, _args, kwargs):
        nonlocal take, offset
        if kwargs.get('past_key_values') is None:
            take = 0
            return
        size = kwargs['input_ids'].shape[1]
        take = min(size, max(0, limit - offset))
        offset += size

    def append(key, tensor):
        if take:
            saved.setdefault(key, []).append(tensor[:, :take].detach())

    def tap(key):
        def hook(_module, inputs, output):
            nonlocal attention
            if not take:
                return
            if key.endswith('rotary_emb'):
                append('cos', output[0])
                append('sin', output[1])
                return
            if key.endswith('v_proj'):
                attention = key.rsplit('.', 1)[0]
            if key.endswith(('o_proj', 'down_proj', 'input_layernorm', 'post_attention_layernorm')):
                append(key + '.input', inputs[0])
            append(key, output)
        return hook

    rotate = ordered_attention.apply_rotary_pos_emb

    def capture_rotation(*args, **kwargs):
        q, k = rotate(*args, **kwargs)
        append(attention + '.rotary_q', q.transpose(1, 2))
        append(attention + '.rotary_k', k.transpose(1, 2))
        return q, k

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(start, with_kwargs=True).remove)
        stack.enter_context(patch.object(ordered_attention, 'apply_rotary_pos_emb', capture_rotation))
        for key, module in model.named_modules():
            if key.endswith(('norm', '_proj', 'act_fn', 'rotary_emb', 'embed_tokens', 'lm_head')):
                stack.callback(module.register_forward_hook(tap(key)).remove)
        yield saved


def measure(model, prompt, tokens, block, repair, width):
    import torch
    from block_replay import teacher_logits
    from policy import probabilities
    from wide_exact_layout import exact_layout
    npu = torch.npu if prompt.device.type == 'npu' else None
    if npu:
        npu.synchronize()
        npu.reset_peak_memory_stats(0)
    started = time.monotonic()
    with exact_layout(model, repair, width):
        chunks = teacher_logits(model, prompt, tokens, block, align=True)
    if npu:
        npu.synchronize()
    elapsed = time.monotonic() - started
    peak = npu.max_memory_allocated(0) if npu else None
    with torch.no_grad():
        q = torch.stack([probabilities(row) for _, rows in chunks for row in rows.unbind()])
    if q.shape[:2] != tokens.shape[:2] or q.dtype != torch.float32:
        raise RuntimeError('Wrong probability rows')
    return q, dict(block=block, repair=repair, q_sha256=q_hash(q), forward_s=elapsed,
                   peak_bytes=peak, chunks=[start for start, _ in chunks])


def difference(original, changed):
    import torch
    if original.shape != changed.shape or original.dtype != torch.float32 or changed.dtype != torch.float32:
        raise ValueError('Expected matching full FP32 probabilities')
    counts, maxima = [], []
    for a, b in zip(original.split(32), changed.split(32), strict=True):
        counts.append((a.view(torch.int32) != b.view(torch.int32)).sum((1, 2)))
        maxima.append((a - b).abs().flatten(1).max(1).values)
    counts = torch.cat(counts).cpu()
    maxima = torch.cat(maxima).cpu()
    if not torch.isfinite(maxima).all():
        raise RuntimeError('Nonfinite probability')
    affected = counts.nonzero().flatten()
    result = dict(bit_changes=int(counts.sum()), different_positions=len(affected),
                  max_probability_error=float(maxima.max()), first_q=None)
    if len(affected):
        position = int(affected[0])
        a, b = original[position].cpu(), changed[position].cpu()
        index = tuple((a.view(torch.int32) != b.view(torch.int32)).nonzero()[0].tolist())
        result.update(first_q=position, index=index, reference=float(a[index]), candidate=float(b[index]))
    return result


def locate(model, prompt, tokens, baseline, candidate, width):
    import torch
    from probe_exact_forward import compare
    limit = candidate['first_q']
    if limit == 0:
        raise RuntimeError('Prefill changed before the first decode tile')

    def traced(metadata):
        with activations(model, limit) as saved:
            _, check = measure(model, prompt, tokens, metadata['block'], metadata['repair'], width)
        if check['q_sha256'] != metadata['q_sha256']:
            raise RuntimeError('Instrumentation changed a probability')
        return {name: torch.cat(parts, 1) for name, parts in saved.items()}

    reference = traced(baseline)
    actual = traced(candidate)
    if any(x.shape[1] != limit for series in (reference, actual) for x in series.values()):
        raise RuntimeError('Incomplete causal activation trace')
    mismatches = compare(reference, actual)
    if not mismatches:
        raise RuntimeError('Changed q with identical logits')
    first = min(mismatches, key=lambda item: item['q_index'])
    if 'index' not in first:
        key = first['name']
        first, = compare({key: reference[key]}, {key: actual[key]})
    return dict(through_q=limit, first=first, first_operator=mismatches[0], mismatches=mismatches)


def scan(args, output, node):
    from build_data import record
    identity, model, prompt, tokens, _ = smoke(node, 'A')
    original, baseline = measure(model, prompt, tokens, 32, 'none', args.width)
    record(output / 'baseline.json', dict(identity=identity, **baseline))
    print('BASELINE', baseline, flush=True)
    if baseline['q_sha256'] != identity['q_sha256']:
        raise RuntimeError('32-token baseline changed')
    for index, repair in enumerate(args.scan):
        changed, result = measure(model, prompt, tokens, args.block, repair, args.width)
        result.update(difference(original, changed), exact=result['q_sha256'] == identity['q_sha256'])
        del changed
        record(output / f'forward_{repair}.json', result)
        print('FORWARD', result, flush=True)
        if index == 0 and not result['exact']:
            trace = locate(model, prompt, tokens, baseline, result, args.width)
            record(output / f'trace_{repair}.json', trace)
            print('FIRST', trace['first'], 'OPERATOR', trace['first_operator'], flush=True)


def gradient(args, output, folder, node):
    import block_replay
    import ordered_attention
    import torch
    from build_data import record
    from probe_block_grad import compare
    from wide_exact_layout import QK, exact_layout, operators
    args.arm, args.preset, args.unaligned, args.scalar = 'A', None, False, False
    original = block_replay.teacher_logits
    bank = None

    def transformed(model, *inputs, **kwargs):
        nonlocal bank
        with ExitStack() as layers:
            layers.enter_context(exact_layout(model, args.repair, args.width))
            if args.graph_norms:
                from graph_norms import ReductionGraphs, graph_norms
                from wide_replay import forward_caps
                torch.npu.synchronize()
                start = time.monotonic()
                bank = ReductionGraphs(model, tile=args.block)
                torch.npu.synchronize()
                record(output / 'capture.json', dict(seconds_inside_forward=time.monotonic() - start,
                                                       graphs=len(bank.graphs)))
                layers.enter_context(graph_norms(model, bank))
                # The graph implementation replaces the Q/K calls. Restore the requested cap last.
                norms = operators(args.repair).intersection(QK)
                if norms:
                    layers.enter_context(forward_caps(model, norms, args.width))
            return original(model, *inputs, **kwargs)

    with ExitStack() as stack:
        if args.graph_norms:
            from graph_norms import learner_graph_stream
            stack.enter_context(learner_graph_stream())
        if args.triton_kv:
            from probe_triton_kv import operands
            from triton_kv import accumulate
            reducer = partial(accumulate, strict=args.strict_kv)
            for carry in (False, True):
                inputs = operands(3, 136, device='npu:0', carry=carry)
                expected, actual = ordered_attention.accumulate(*inputs), reducer(*inputs)
                if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
                    raise RuntimeError('KV preflight changed')
            stack.enter_context(patch.object(ordered_attention, 'accumulate', reducer))
        stack.enter_context(patch.object(block_replay, 'teacher_logits', transformed))
        compare(args, output, folder, node)
        if bank is not None:
            record(output / 'graph_calls.json', bank.calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--block', type=int, default=128, choices=(32, 64, 96, 128))
    parser.add_argument('--width', type=int, default=32, choices=(8, 16, 32))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--scan', nargs='+', help='Trace the first case and test each named repair')
    mode.add_argument('--reference', type=Path)
    parser.add_argument('--repair')
    parser.add_argument('--graph-norms', action='store_true')
    parser.add_argument('--triton-kv', action='store_true')
    parser.add_argument('--strict-kv', action='store_true')
    parser.add_argument('--sgd', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    if args.scan and (args.repair or args.graph_norms or args.triton_kv or args.sgd
                      or len(set(args.scan)) != len(args.scan)):
        parser.error('Use unique forward-only cases for --scan')
    if args.reference and not args.repair:
        parser.error('Specify the exact --repair to check')
    if (args.strict_kv and not args.triton_kv) or (args.checkpoint and not args.sgd):
        parser.error('Expected --triton-kv for strict KV and --sgd for a checkpoint check')
    output = args.output.resolve()
    folder = args.reference.resolve() if args.reference else None
    node = bind(args.device, 'A')
    if node != 1:
        parser.error('Use the 1.7B worker')
    import torch
    import torch_npu
    from build_data import record
    from wide_exact_layout import operators
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise ValueError('Expected one visible NPU')
    repairs = {name: sorted(operators(name)) for name in args.scan or [args.repair]}
    files = ['probe_wide_first_difference', 'wide_exact_layout', 'probe_block_reference',
             'probe_block_grad', 'probe_exact_forward', 'block_replay', 'wide_replay',
             'ordered_attention', 'input_shapes', 'exact_forward', 'triton_projection', 'triton_weight']
    if args.graph_norms:
        files.extend(['graph_norms', 'parallel_sampling'])
    if args.triton_kv:
        files.extend(['probe_triton_kv', 'probe_triton_weight', 'triton_kv', 'triton_kv_kernel'])
    sources = {name: checksum(Path(__file__).with_name(name + '.py')) for name in files}
    output.mkdir()
    record(output / 'controls.json', dict(command=sys.argv, sources=sources, repairs=repairs,
                                          block=args.block, cap=args.width))
    if args.scan:
        scan(args, output, node)
    else:
        gradient(args, output, folder, node)


if __name__ == '__main__':
    main()
