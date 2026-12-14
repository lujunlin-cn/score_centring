"""Trace selected decode adjoint shapes or compare a full-vector smoke gradient.

The 32/128-position trace reuses one incremental reference for all variants.
With --reference the input is the existing 1024-token gradient archive directory.
"""
import argparse
from contextlib import contextmanager, ExitStack
import gc
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import GATE, bind, checksum, smoke


HIDDEN_NORMS = ('norm', 'input_layernorm', 'post_attention_layernorm')
MLP = ('gate_proj', 'up_proj')
ATTN = ('q_proj', 'k_proj', 'v_proj', 'o_proj')


def choices():
    from input_shapes import PROJECTIONS, NORMS
    return {
        'control': ((), ()),
        'head': (('lm_head',), ()),
        'final': ((), ('norm',)),
        'head_final': (('lm_head',), ('norm',)),
        'norm': ((), HIDDEN_NORMS),
        'allnorm': ((), NORMS),
        'mlp': (MLP, ()),
        'attn': (ATTN, ()),
        'linear': (PROJECTIONS, ()),
        'norm_mlp': (MLP, HIDDEN_NORMS),
        'norm_mlp_head': (('lm_head', *MLP), HIDDEN_NORMS),
        'norm_attn': (ATTN, HIDDEN_NORMS),
        'all': (PROJECTIONS, NORMS),
        'manual': ((), ()),
    }


@contextmanager
def apply_shapes(variant, args, *, full_vector):
    import block_replay
    from input_shapes import input_shapes
    from ordered_attention import ordered_attention
    projections, norms = choices()[variant]
    if variant == 'manual':
        projections, norms = args.dx, args.rms
    if set(args.order).intersection(projections):
        raise ValueError('Apply the ordered weight path and shaped dx to separate projections')
    forward = block_replay.teacher_logits

    def transformed(model, *positional, **kwargs):
        with ExitStack() as stack:
            if full_vector and args.which != 'eager':
                stack.enter_context(ordered_attention(model, chunk=args.chunk, which=args.which))
            if args.order:
                from gradient_variants import weight_order
                stack.enter_context(weight_order(model, args.order, 1))
            stack.enter_context(input_shapes(model, projections=projections, norms=norms, width=args.width,
                                             norm_width=args.norm_width, full_norm=args.full_norm,
                                             per_token_mean=args.preset == 'down8_mean'))
            return forward(model, *positional, **kwargs)

    with patch.object(block_replay, 'teacher_logits', transformed):
        yield


def trace_candidates(args, output, node):
    import torch
    from build_data import record
    from probe_backward_trace import run, analyze
    identity, model, prompt, tokens, factors = smoke(node, args.arm)
    table = json.loads((GATE/'parity/merged/summary.json').read_bytes())
    q, = [r['q_sha256'] for r in table if (r['model'], r['batch'], r['length']) ==
          (identity['model'], identity['batch'], args.length)]
    call = model, prompt, tokens[:args.length], factors[:args.length], args, q
    start = time.monotonic()
    ref, loss, missing = run(*call)
    record(output/'reference.json', dict(loss=loss.tolist(), unobserved=missing, keys=sorted(ref),
                                         identity=identity, q_sha256=q))
    print('REFERENCE', len(ref), time.monotonic()-start, 'missing_dx', missing[:3], flush=True)
    for variant in args.variants:
        gc.collect()
        torch.npu.empty_cache()
        start = time.monotonic()
        print('CONTROLS', variant, args.width, args.norm_width, flush=True)
        with apply_shapes(variant, args, full_vector=False):
            test, actual, missing = run(*call, losses=loss)
        elapsed = time.monotonic()-start
        # ATen NPU exposes an MmBackward hook for only some linear implementations.
        # Pair optional branch taps only if the same tap is available on both paths.
        optional = sorted(k for k in set(ref).symmetric_difference(test) if k.endswith('.dx'))
        reference = {k: v for k, v in ref.items() if k not in optional}
        candidate = {k: v for k, v in test.items() if k not in optional}
        result = analyze(reference, candidate, len(model.model.layers))
        result['unpaired_linear_dx'] = optional
        del reference, candidate
        record(output/f'{variant}.json', dict(**result, unobserved=missing, loss=actual.tolist(),
                                             q_sha256=q, elapsed_s=elapsed))
        rows = result['gradients']
        first = next((key for key, item in rows.items() if item['count']), None)
        print('RESULT', variant, 'first', first, 'final_norm', rows[f'{len(model.model.layers)-1}.hidden']['relative_l2'],
              'layer_0', rows['0.input_layernorm.input']['relative_l2'], elapsed, flush=True)
        del test, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--device', choices=(2, 3), type=int, required=True)
    parser.add_argument('--length', type=int, default=128, choices=(32, 128))
    parser.add_argument('--block', type=int, default=32)
    parser.add_argument('--segment', type=int, default=7, choices=range(8))
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--which', choices=('both', 'key', 'value', 'eager', 'control'), default='both')
    parser.add_argument('--preset', choices=('down8_mean',))
    parser.add_argument('--unaligned', action='store_true')
    parser.add_argument('--variants', nargs='+', default=['final', 'norm', 'norm_mlp', 'all'])
    parser.add_argument('--width', type=int, default=1, help='Decode positions per linear dx GEMM')
    parser.add_argument('--norm-width', type=int, default=1, help='Decode positions per RMSNorm backward sum')
    parser.add_argument('--full-norm', action='store_true', help='Reproduce entire RMSNorm row by row')
    parser.add_argument('--dx', nargs='+', default=[], help='Linear families for --variants manual')
    parser.add_argument('--rms', nargs='+', default=[], help='RMSNorm families for --variants manual')
    parser.add_argument('--order', nargs='+', default=[], help='Ordered dW of other, distinct families')
    parser.add_argument('--reference', type=Path, help='Full test against the pinned g02 smoke VJP')
    parser.add_argument('--scalar', action='store_true')
    parser.add_argument('--sgd', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    if args.reference and len(args.variants) != 1:
        parser.error('A full VJP uses exactly one variant')
    if args.checkpoint and not args.sgd:
        parser.error('--checkpoint requires --sgd')
    if len(set(args.variants)) != len(args.variants):
        parser.error('Repeated candidates')
    output = args.output.resolve()
    output.mkdir()
    folder = args.reference.resolve() if args.reference else None
    node = bind(args.device, args.arm)
    from build_data import record
    if not set(args.variants).issubset(choices()):
        parser.error(f'Choose a variant from {list(choices())}')
    modules = ['probe_block_reference', 'block_replay', 'input_shapes', 'ordered_attention',
               'probe_block_grad' if folder else 'probe_backward_trace']
    if args.order:
        modules.append('gradient_variants')
    if args.preset:
        modules.append('exact_forward')
    files = [Path(__file__), *(Path(__file__).with_name(f'{name}.py') for name in modules)]
    record(output/'controls.json', dict(command=sys.argv, host=socket.gethostname(),
                                        files={path.name: checksum(path) for path in files}))
    if folder:
        from probe_block_grad import compare
        with apply_shapes(args.variants[0], args, full_vector=True):
            compare(args, output, folder, node)
    else:
        trace_candidates(args, output, node)


if __name__ == '__main__':
    main()
