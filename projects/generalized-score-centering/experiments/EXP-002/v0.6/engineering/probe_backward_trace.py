"""Locate a BF16 backward divergence on a g02 author_smoke prefix.

Both representations must reproduce the published q and each other's loss at
all positions. Trace one of the eight VJPs through the full prefix up to the
embedding outputs. Capture native tensor adjoints without inserting identity
operations between residual or projection branches.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack
from functools import partial
import gc
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum, GATE, q_hash, smoke


class Trace:
    def __init__(self, length, prompt_length, layer_count):
        self.length = length
        self.prompt_length = prompt_length
        self.layer_count = layer_count
        self.offset = 0
        self.step = 0
        self.layer = None
        self.values = defaultdict(dict)
        self.roots = []
        self.unavailable = set()

    def enter(self, module, args, kwargs):
        self.offset = self.step
        inputs = kwargs['input_ids']
        if self.step == 0:
            self.step = 1
        else:
            self.step += inputs.shape[1]
        self.layer = None

    def save(self, key, offset, tensor, *, forward=False):
        if tensor is None:
            return
        if offset in self.values[key]:
            raise ValueError(f'Duplicate {key} at {offset}')
        self.values[key][offset] = tensor.detach() if forward else tensor.detach().clone()

    def watch(self, key, tensor, *, forward=False):
        if self.offset == 0:
            return
        if forward:
            self.save(key + '.forward', self.offset, tensor, forward=True)
        tensor.register_hook(partial(self.save, key, self.offset))

    def linear_input(self, key, x, y):
        # Read the first argument adjoint before the parent is shared by the
        # q/k/v or up/gate projections. Do not perturb autograd scheduling.
        node = y.grad_fn
        for _ in range(5):
            if node is None:
                break
            name = type(node).__name__
            if 'MmBackward' in name or 'LinearBackward' in name:
                def record(inputs, outputs, offset=self.offset, shape=x.shape):
                    if inputs[0] is not None:
                        self.save(key, offset, inputs[0].reshape(shape))
                node.register_hook(record)
                return
            if len(node.next_functions) != 1:
                break
            node = node.next_functions[0][0]
        self.unavailable.add(key)

    def tap(self, key, module, inputs, output):
        if key == 'embed_tokens':
            self.roots.append(output)
        if self.offset == 0:
            return
        if isinstance(output, tuple):
            output = output[0]
        self.watch(key, output, forward=key.endswith(('layernorm', 'q_norm', 'k_norm', '.hidden')))
        if key.endswith(('down_proj', 'o_proj', 'input_layernorm', 'post_attention_layernorm')):
            self.watch(key + '.input', inputs[0])
        if key.endswith(('q_proj', 'k_proj', 'v_proj', 'up_proj', 'gate_proj')):
            self.linear_input(key + '.dx', inputs[0], output)

    def attn_enter(self, module, _inputs):
        self.layer = int(module.layer_idx)

    def export(self):
        import torch
        if self.step != self.length:
            raise ValueError('Trace did not cover the complete prefix')
        rows = {}
        for key, by_position in self.values.items():
            rope = key.endswith(('.q_rope', '.k_rope'))
            scores = '.softmax_' in key
            packed = []
            prev = 1
            for offset, tensor in sorted(by_position.items()):
                if rope or scores:
                    tensor = tensor.transpose(1, 2)
                width = tensor.shape[1]
                if scores:
                    right = self.prompt_length + self.length - 1 - tensor.shape[-1]
                    tensor = torch.nn.functional.pad(tensor, (0, right))
                if offset > prev:
                    packed.append(tensor.new_zeros((len(tensor), offset-prev, *tensor.shape[2:])))
                if offset < prev:
                    raise ValueError(f'Overlapping observations for {key}')
                packed.append(tensor)
                prev = offset + width
            if packed:
                if prev < self.length:
                    tensor = packed[0]
                    packed.append(tensor.new_zeros((len(tensor), self.length-prev, *tensor.shape[2:])))
                x = torch.cat(packed, dim=1).cpu()
                if scores:
                    # dL/dP includes masked future values in a block. These are
                    # outside the reference domain and vanish at softmax input.
                    valid = torch.arange(x.shape[-1])[None, :] < (
                        self.prompt_length + torch.arange(1, self.length)[:, None])
                    x.masked_fill_(~valid[None, :, None, :], 0.)
                rows[key] = x
        return rows


@contextmanager
def instruments(model, trace):
    import torch
    from transformers.models.qwen3 import modeling_qwen3 as hf
    import ordered_attention as kv
    rope = hf.apply_rotary_pos_emb
    softmax = torch.nn.functional.softmax
    original = kv.ReverseKV

    def capture_rope(*args, **kwargs):
        q, k = rope(*args, **kwargs)
        trace.watch(f'{trace.layer}.q_rope', q)
        trace.watch(f'{trace.layer}.k_rope', k)
        return q, k

    def capture_softmax(scores, *args, **kwargs):
        result = softmax(scores, *args, **kwargs)
        if trace.offset and trace.layer is not None and scores.ndim == 4:
            trace.watch(f'{trace.layer}.softmax_input', scores)
            trace.watch(f'{trace.layer}.softmax_output', result, forward=True)
        return result

    class TracedKV(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            ctx.position = trace.offset
            ctx.tag = str(trace.layer)
            result = original.forward(ctx, *args)
            trace.save(ctx.tag+'.softmax_output.forward', ctx.position, ctx.to_save[-1], forward=True)
            return result

        @staticmethod
        def backward(ctx, incoming, later_k, later_v):
            if incoming is None:
                return original.backward(ctx, incoming, later_k, later_v)
            op = torch.ops.aten._softmax_backward_data

            def capture(dy, probs, dim, dtype):
                dx = op(dy, probs, dim, dtype)
                trace.save(ctx.tag+'.softmax_output', ctx.position, dy)
                trace.save(ctx.tag+'.softmax_input', ctx.position, dx.to(incoming.dtype))
                return dx

            with patch.object(torch.ops.aten, '_softmax_backward_data', capture):
                return original.backward(ctx, incoming, later_k, later_v)

    with ExitStack() as stack:
        stack.enter_context(patch.object(hf, 'apply_rotary_pos_emb', capture_rope))
        stack.enter_context(patch.object(kv, 'apply_rotary_pos_emb', capture_rope))
        stack.enter_context(patch.object(kv, 'ReverseKV', TracedKV))
        stack.enter_context(patch.object(torch.nn.functional, 'softmax', capture_softmax))
        stack.callback(model.register_forward_pre_hook(trace.enter, with_kwargs=True).remove)
        for name, module in model.named_modules():
            if name in ('model.norm', 'model.embed_tokens', 'lm_head'):
                key = name.split('.')[-1]
            elif name.startswith('model.layers.'):
                parts = name.split('.')
                if parts[-1] == 'self_attn':
                    stack.callback(module.register_forward_pre_hook(trace.attn_enter).remove)
                    continue
                if len(parts) == 3:
                    key = f'{parts[2]}.hidden'
                elif parts[-1].endswith(('_proj', 'norm', 'act_fn')):
                    key = f'{parts[2]}.{parts[-1]}'
                else:
                    continue
            else:
                continue
            stack.callback(module.register_forward_hook(partial(trace.tap, key)).remove)
        yield


def run(model, prompt, tokens, factors, options, expected_q, losses=None):
    import torch
    from block_replay import teacher_logits, loss_terms
    from objective import time_intervals
    from policy import probabilities
    from ordered_attention import ordered_attention
    candidate = losses is not None
    trace = Trace(len(tokens), prompt.shape[1], len(model.model.layers))
    with ExitStack() as stack:
        if candidate and options.preset:
            from exact_forward import decode_layout
            stack.enter_context(decode_layout(model, options.preset))
        if candidate and options.which != 'eager':
            stack.enter_context(ordered_attention(model, chunk=options.chunk, which=options.which))
        stack.enter_context(instruments(model, trace))
        logits = teacher_logits(model, prompt, tokens, options.block if candidate else 1,
                                align=not options.unaligned)
        with torch.no_grad():
            q = torch.stack([probabilities(z) for _, values in logits for z in values.unbind()])
            digest = q_hash(q)
        if digest != expected_q:
            raise ValueError(f'Full q changed for {candidate=}, got {digest} expected {expected_q}')
        terms = loss_terms(logits, tokens, q, factors, options.arm, vectorized=candidate)
        actual = torch.stack(terms).detach().cpu()
        if not torch.isfinite(actual).all() or (candidate and not torch.equal(actual, losses)):
            raise ValueError('Nonfinite or differing per-token losses')
        left, right = time_intervals(len(tokens))[options.segment]
        print('FORWARD', 'candidate' if candidate else 'reference', digest, 'loss', float(actual.sum()),
              'VJP', left, right, flush=True)
        torch.autograd.grad(torch.stack(terms[left:right]).sum(), trace.roots, allow_unused=True)
    trace.roots.clear()
    rows = trace.export()
    return rows, actual, sorted(trace.unavailable)


def key_order(count):
    yield 'lm_head'
    yield 'norm'
    sequence = ['hidden', 'down_proj', 'down_proj.input', 'act_fn', 'gate_proj', 'up_proj',
                'gate_proj.dx', 'up_proj.dx', 'post_attention_layernorm', 'post_attention_layernorm.input',
                'o_proj', 'o_proj.input', 'softmax_output', 'softmax_input', 'q_rope', 'k_rope', 'v_proj',
                'q_norm', 'k_norm', 'q_proj', 'k_proj', 'q_proj.dx', 'k_proj.dx', 'v_proj.dx',
                'input_layernorm', 'input_layernorm.input']
    for i in reversed(range(count)):
        for key in sequence:
            yield f'{i}.{key}'
    yield 'embed_tokens'


def delta(x, y):
    import torch
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError('Different trace shapes or dtypes')
    x = x.float().transpose(0, 1).flatten(1)
    y = y.float().transpose(0, 1).flatten(1)
    diff = y-x
    base = x.double().square().sum(1)
    change = diff.double().square().sum(1)
    maximum = diff.abs().amax(1)
    count = (x != y).sum(1)
    if not torch.isfinite(change).all():
        raise ValueError('Nonfinite trace')
    changed = count.nonzero().flatten()
    ref = float(base.sum())
    ratio = float((change.sum()/ref).sqrt()) if ref else None
    return dict(relative_l2=ratio, max_abs=float(maximum.max()), count=int(count.sum()),
                first_position=int(changed[0])+1 if len(changed) else None,
                last_position=int(changed[-1])+1 if len(changed) else None,
                per_position=dict(reference_ss=base.tolist(), delta_ss=change.tolist(),
                                  max_abs=maximum.tolist(), count=count.tolist()))


def analyze(ref, test, layers):
    common = set(ref).intersection(test)
    missing = sorted(set(ref).symmetric_difference(test))
    if missing:
        raise RuntimeError(f'Observation mismatch {missing}')
    gradients = {}
    forward = {}
    for key in key_order(layers):
        if key not in common:
            continue
        result = delta(ref[key], test[key])
        gradients[key] = result
        if result['count'] and len([v for v in gradients.values() if v['count']]) <= 12:
            print('DIFF', key, result['count'], result['first_position'], result['last_position'],
                  result['relative_l2'], result['max_abs'], flush=True)
        if key.endswith('.input_layernorm.input'):
            print('HIDDEN', key, result['relative_l2'], flush=True)
    for name in sorted(common):
        if name.endswith('.forward'):
            result = delta(ref[name], test[name])
            forward[name] = result
            if result['count'] and len([v for v in forward.values() if v['count']]) <= 5:
                print('PRIMAL_DIFF', name, result['count'], result['relative_l2'], flush=True)
    for layer in range(layers):
        for kind in ('q_rope', 'k_rope', 'softmax_output', 'softmax_input', 'input_layernorm.input'):
            if f'{layer}.{kind}' not in gradients:
                raise ValueError(f'Missing observation {layer}.{kind}')
    return dict(gradients=gradients, forward=forward)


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
    parser.add_argument('--preset')
    parser.add_argument('--unaligned', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    node = bind(args.device, args.arm)
    import torch
    import ordered_attention
    import block_replay
    from build_data import record
    identity, model, prompt, tokens, factors = smoke(node, args.arm)
    rows = json.loads((GATE/'parity/merged/summary.json').read_bytes())
    q, = [r['q_sha256'] for r in rows if (r['model'], r['batch'], r['length']) ==
          (identity['model'], identity['batch'], args.length)]
    files = [__file__, ordered_attention.__file__, block_replay.__file__, sys.modules['probe_block_reference'].__file__]
    if args.preset:
        import exact_forward
        files.append(exact_forward.__file__)
    record(output/'input.json', dict(identity=identity, digest=q, host=socket.gethostname(), command=sys.argv,
                                     files={Path(p).name: checksum(Path(p)) for p in files}))
    call = model, prompt, tokens[:args.length], factors[:args.length], args, q
    start = time.monotonic()
    ref, loss, missing = run(*call)
    record(output/'reference.json', dict(loss=loss.tolist(), unobserved=missing, keys=sorted(ref)))
    print('REFERENCE', len(ref), time.monotonic()-start, 'missing_dx', missing[:3], flush=True)
    gc.collect()
    torch.npu.empty_cache()
    test, actual, missing = run(*call, losses=loss)
    record(output/'candidate.json', dict(loss=actual.tolist(), unobserved=missing, keys=sorted(test)))
    print('CANDIDATE', len(test), time.monotonic()-start, 'missing_dx', missing[:3], flush=True)
    result = analyze(ref, test, len(model.model.layers))
    record(output/'delta.json', result)
    print('COMPLETE', time.monotonic()-start, flush=True)


if __name__ == '__main__':
    main()
