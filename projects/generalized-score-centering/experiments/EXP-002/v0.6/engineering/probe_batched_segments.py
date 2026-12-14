"""A/B test batched VJPs over the exact same author_smoke graph in one process.

The only engineering inputs are the archive and SHA-256 checked by probe_block_reference.
Every ordinal is checked before a receipt is published. Each batch uses consecutive
time intervals. Checkpointing, training and rollout scheduling are out of scope.
"""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from probe_block_reference import GATE, bind, checksum, q_hash, smoke


def run(args, output, node):
    import torch
    from batched_segments import OrderedSegments, batch_vjp, segment_sets
    from block_replay import teacher_logits, loss_terms
    from build_data import record
    from policy import probabilities
    from recovery_gate import tensor_digest
    from wide_replay import wide_replay
    identity, model, prompt, tokens, factors = smoke(node, args.arm)
    raw = json.loads((GATE/'parity/merged/summary.json').read_bytes())
    expected, = [r['q_sha256'] for r in raw if (r['model'], r['batch'], r['length']) ==
                 (identity['model'], 2, args.length)]
    names = ('wide_replay', 'batched_segments', 'input_shapes', 'triton_weight_kernel', 'triton_projection',
             'triton_weight', 'ordered_attention', 'block_replay', 'probe_block_reference', 'exact_forward')
    if not node:
        names += ('probe_triton_projection',)
    sources = [Path(__file__), *(Path(__file__).with_name(name + '.py') for name in names)]
    record(output/'input.json', dict(identity=identity, length=args.length, expected_q_sha256=expected,
                                     command=sys.argv, source={p.name: checksum(p) for p in sources}))
    activations = {}

    def save_first(name):
        def retain(_module, _inputs, tensor):
            if name not in activations:
                activations[name] = tensor
        return retain

    # These prefill nodes contribute to every decode VJP via the KV cache,
    # including loss intervals which omit the initial logit. Recording them as
    # additional autograd inputs preserves the live paths into the parameters.
    with ExitStack() as stack:
        taps = [('embedding', model.model.embed_tokens),
                ('first_layer_input', model.model.layers[0].input_layernorm),
                ('last_layer_input', model.model.layers[-1].input_layernorm)]
        for key, module in taps:
            stack.callback(module.register_forward_hook(save_first(key)).remove)
        stack.enter_context(wide_replay(model, large=bool(node), cap='none'))
        logits = teacher_logits(model, prompt, tokens[:args.length], 32)
    if len(activations) != len(taps) or any(t.dtype != torch.bfloat16 for t in activations.values()):
        raise RuntimeError('Missing BF16 activation taps')
    with torch.no_grad():
        q = torch.stack([probabilities(z) for _, chunk in logits for z in chunk.unbind(0)])
    if q_hash(q) != expected:
        raise RuntimeError('Full probability mismatch')
    terms = loss_terms(logits, tokens[:args.length], q, factors[:args.length], args.arm, vectorized=args.arm == 'A')
    del q, logits
    parameter_count = len(list(model.parameters()))
    params = (*model.parameters(), *activations.values())
    reference = OrderedSegments(model, args.length)
    trial = OrderedSegments(model, args.length)
    singles = []
    baseline_time = trial_time = 0.

    def measure(group):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        begin = time.monotonic()
        gradients = batch_vjp(terms, params, group)
        torch.npu.synchronize()
        elapsed = time.monotonic()-begin
        return gradients, elapsed, torch.npu.max_memory_allocated(0)

    if not node:
        from probe_triton_projection import warmup
        warmup(dict(pack=1, rounding='carry'))
    for group in segment_sets(args.length, args.width):
        actual, duration, peak = measure(group)
        trial_time += duration
        receipts = []
        for i, segment in enumerate(group):
            single, elapsed, peak_single = measure((segment,))
            baseline_time += elapsed
            counts = torch.stack([(a[i].view(torch.int16) != b[0].view(torch.int16)).sum()
                                  for a, b in zip(actual, single, strict=True)]).cpu().tolist()
            baseline = torch.stack([g.float().norm() for g in single[:parameter_count]]).cpu().double().norm().item()
            if not 0 < baseline < float('inf'):
                raise RuntimeError('Invalid single-direction norm')
            details = dict(part=asdict(segment), elapsed_s=elapsed, peak_bytes=peak_single,
                           changed=sum(counts), norm=baseline,
                           by_tensor=dict(zip((k for k, _ in reference.named), counts[:parameter_count], strict=True)),
                           activations=dict(zip(activations, counts[parameter_count:], strict=True)))
            record(output/f'ordinal_{segment.ordinal}.json', details)
            if sum(counts):
                print('MISMATCH', segment.ordinal, sum(counts), flush=True)
                raise RuntimeError('Batched activation or parameter VJP changed a BF16 value')
            reference.accept((segment,), single[:parameter_count])
            del single
            receipts.append(segment.ordinal)
        ordinal = trial.accept(group, actual[:parameter_count])
        del actual
        torch.npu.synchronize()
        ack = dict(ordinals=receipts, accepted=ordinal, peak_bytes=peak, batched_s=duration)
        record(output/f'ack_{ordinal}.json', ack)
        singles.append(ack)
        print('ACK', ack, flush=True)
    left, right = reference.finish(), trial.finish()
    first, second = tensor_digest(left), tensor_digest(right)
    result = dict(reference_seconds=baseline_time, batched_seconds=trial_time,
                  gradient_sha256=first, batched_sha256=second, ratio=baseline_time/trial_time,
                  equal=first == second, acknowledgments=singles)
    record(output/'summary.json', result)
    print('PAIRED', result, flush=True)
    if first != second:
        raise RuntimeError('FP32 accumulator mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--width', type=int, choices=(2, 4), default=2)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--length', type=int, choices=(32, 128, 512, 1024), default=32)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    node = bind(args.device, args.arm)
    run(args, output, node)


if __name__ == '__main__':
    main()
