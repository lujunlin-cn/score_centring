"""Diagnostic controls for gradient sensitivity to BF16 reduction order.

Keep the original forward values and the reviewed eight FP32 accumulations. A
selected bias-free linear projection can form its BF16 weight gradient per
(time, batch) slice, still using a batched input VJP. Its parameter is shared
across chunks. The fold starts from the later chunks, matching the reverse
causal order of the token-at-a-time reference as far as autograd traversal permits.
"""
from collections import defaultdict
from contextlib import contextmanager, ExitStack
import math

import torch


class _OrderedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, chunk, forward):
        ctx.save_for_backward(x, weight)
        ctx.chunk = chunk
        ctx.set_materialize_grads(False)
        return forward(x), weight.view_as(weight)

    @staticmethod
    def backward(ctx, grad, later):
        x, weight = ctx.saved_tensors
        if grad is None:
            return None, later, None, None
        dy = grad.contiguous()
        dx = torch.matmul(dy, weight)
        # The identity output carries later tiles' adjoints into this tile.
        # Its gradient is shared with other graph edges, hence the private copy.
        state = None if later is None else later.clone()
        for end in range(x.size(1), 0, -ctx.chunk):
            begin = max(0, end - ctx.chunk)
            lhs = dy[:, begin:end].reshape(-1, dy.size(-1))
            rhs = x[:, begin:end].reshape(-1, x.size(-1))
            update = torch.mm(lhs.T, rhs)
            if state is None:
                state = update
            else:
                state.add_(update)
        return dx, state, None, None


def _restore(module, original):
    if original is None:
        del module.forward
    else:
        module.forward = original


@contextmanager
def weight_order(model, names, chunk):
    """Expose one projection family at a time. Prompt and sampler remain untouched."""
    if model.training or chunk < 1 or not names:
        raise ValueError('Expected eval-mode learner, projection names and a positive chunk size')
    decoding = False
    names = set(names)
    found = set()
    weights = {}

    def update(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None

    with ExitStack() as stack:
        handle = model.register_forward_pre_hook(update, with_kwargs=True)
        stack.callback(handle.remove)
        for name, module in model.named_modules():
            family = name.split('.')[-1]
            key = family if family in names else name
            if key not in names:
                continue
            if not isinstance(module, torch.nn.Linear) or module.bias is not None:
                raise ValueError(f'Expected bias-free projection {name}')
            found.add(key)

            def forward(x, layer=module, original=module.forward):
                if not decoding:
                    weights.pop(layer, None)
                    return original(x)
                previous = weights.get(layer, layer.weight)
                output, weights[layer] = _OrderedLinear.apply(x, previous, chunk, original)
                return output

            stack.callback(_restore, module, module.__dict__.get('forward'))
            module.forward = forward
        if found != names:
            raise ValueError(f'Missing projections {sorted(names - found)}')
        yield


def groups(details):
    """Decompose squared full-vector error by projection family and layer."""
    def summarize(rows):
        norm = math.hypot(*(row['reference_l2'] for row in rows))
        error = math.hypot(*(row['delta_l2'] for row in rows))
        return dict(reference_l2=norm, delta_l2=error, rel_l2=error/norm if norm else None,
                    elements=sum(row['elements'] for row in rows),
                    bit_changes=sum(row['bit_changes'] for row in rows))

    by_layer = defaultdict(list)
    by_family = defaultdict(list)
    for name, row in details.items():
        parts = name.split('.')
        layer = parts[2] if parts[:2] == ['model', 'layers'] else 'outside_layers'
        by_layer[layer].append(row)
        by_family[parts[-2]].append(row)
    total = summarize(list(details.values()))

    def aggregate(grouped):
        table = {key: summarize(rows) for key, rows in grouped.items()}
        for row in table.values():
            row['fraction_of_error_sq'] = (row['delta_l2']/total['delta_l2'])**2 if total['delta_l2'] else None
        return dict(sorted(table.items(), key=lambda pair: -pair[1]['delta_l2']))

    return dict(total=total, projection=aggregate(by_family), layer=aggregate(by_layer))
