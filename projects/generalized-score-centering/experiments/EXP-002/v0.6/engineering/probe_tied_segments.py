"""Inspect individual shared-parameter gradient sources on retained author_smoke VJPs.

python3 -Bu probe_tied_segments.py NEW_DIR --device 3 --pairs 0 --segments 7
python3 -Bu probe_tied_segments.py NEW_DIR --device 3 --modes native deterministic
"""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import partial
from pathlib import Path
import sys
import time

from probe_block_reference import bind, checksum
from probe_dx_difference import digest, differences


def deterministic_state():
    import torch
    return torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()


def restore_determinism(state):
    import torch
    torch.use_deterministic_algorithms(state[0], warn_only=state[1])


def fixed_rows(ids, incoming, padding, rows):
    """Explicit BF16 input-order reference for repeated IDs, no overlapping writes."""
    import torch
    flat = incoming.detach().reshape(-1, incoming.shape[-1])
    groups = {}
    for position, token in enumerate(ids.detach().cpu().flatten().tolist()):
        if token != padding:
            groups.setdefault(token, []).append(position)
    result = flat.new_zeros((rows, flat.size(1)))
    for occurrence in range(max(map(len, groups.values()), default=0)):
        batch = [(token, positions[occurrence]) for token, positions in groups.items()
                 if len(positions) > occurrence]
        targets, positions = zip(*batch, strict=True)
        target = torch.tensor(targets, device=flat.device, dtype=torch.long)
        index = torch.tensor(positions, device=flat.device, dtype=torch.long)
        values = result.index_select(0, target) + flat.index_select(0, index)
        result.index_copy_(0, target, values)
    return result


def head_edges(output, weight):
    """Find only the direct projection-to-weight path, never traverse the transformer."""
    stack = [(output.grad_fn, 0)]
    visited = set()
    while stack:
        node, depth = stack.pop()
        if node is None or node in visited or depth > 5:
            continue
        visited.add(node)
        for index, (child, _) in enumerate(node.next_functions):
            if getattr(child, 'variable', None) is weight:
                yield node, index
            elif child is not None and type(child).__name__.startswith(('TBackward', 'MmBackward',
                    'UnsafeViewBackward', 'ViewBackward', 'TransposeBackward', 'ProjectionBackward', 'CloneBackward')):
                stack.append((child, depth+1))


class TiedEdges:
    """Save compact touched-row snapshots before AccumulateGrad can reuse storage."""
    def __init__(self, model, support):
        import torch
        self.embed = model.model.embed_tokens
        self.head = model.lm_head
        if self.embed.weight is not self.head.weight or self.embed.weight.dtype != torch.bfloat16:
            raise ValueError('Expected one tied BF16 parameter')
        self.rows = sorted(set(support))
        self.index = torch.tensor(self.rows, dtype=torch.long, device=self.embed.weight.device)
        self.sequence = Counter()
        self.callbacks = ExitStack()
        self.mode = 'native'
        self.items = []
        self.saved_state = None

    def capture(self, kind, name, index, ids, inputs, upstream):
        if kind == 'lookup' and self.saved_state is not None:
            restore_determinism(self.saved_state)
            self.saved_state = None
        if inputs[index] is None:
            return
        actual = inputs[index]
        replacement = None
        if kind == 'lookup' and self.mode == 'fixed':
            actual = fixed_rows(ids, upstream[0], self.embed.padding_idx, self.embed.num_embeddings)
            replacement = list(inputs)
            replacement[index] = actual
        if actual.shape != self.embed.weight.shape or actual.dtype != self.embed.weight.dtype:
            raise RuntimeError(f'Expected a complete BF16 parameter contribution at {name}')
        # Retaining original gradient buffers can change autograd accumulation decisions.
        selected = actual.detach().index_select(0, self.index)
        dy = upstream[0].detach().clone() if kind == 'lookup' else None
        self.items.append((name, selected, dy))
        if replacement is not None:
            return tuple(replacement)

    def before_embedding(self, _upstream):
        import torch
        if self.mode == 'deterministic':
            if self.saved_state is not None:
                raise RuntimeError('Nested embedding backward execution')
            self.saved_state = deterministic_state()
            torch.use_deterministic_algorithms(True, warn_only=False)

    def observe(self, module, args, output):
        kind = 'lookup' if module is self.embed else 'head'
        name = f'{kind}_{self.sequence[kind]}'
        self.sequence[kind] += 1
        if kind == 'lookup':
            edges = [(output.grad_fn, 0)]
            ids = args[0]
            handle = output.grad_fn.register_prehook(self.before_embedding)
            self.callbacks.callback(handle.remove)
        else:
            edges = list(head_edges(output, self.head.weight))
            ids = None
            if len(edges) != 1:
                raise RuntimeError(f'Cannot uniquely isolate LM-head edge {name}: {len(edges)}')
        for node, index in edges:
            handle = node.register_hook(partial(self.capture, kind, name, index, ids))
            self.callbacks.callback(handle.remove)

    @contextmanager
    def installed(self):
        with self.callbacks:
            for layer in (self.embed, self.head):
                self.callbacks.callback(layer.register_forward_hook(self.observe).remove)
            try:
                yield
            finally:
                if self.saved_state is not None:
                    restore_determinism(self.saved_state)
                    self.saved_state = None

    def take(self, gradient):
        import torch
        if not self.items or not any(name.startswith('head_') for name, _, _ in self.items):
            raise RuntimeError('Missing shared head contribution')
        actual = gradient.index_select(0, self.index)
        rebuilt = self.items[0][1].clone()
        data = {}
        for index, (name, values, upstream) in enumerate(self.items):
            if index:
                rebuilt.add_(values)
            if name in data:
                raise RuntimeError('Repeated source edge in one VJP')
            data[name] = values.cpu()
            if upstream is not None:
                data['upstream_'+name] = upstream.cpu()
        self.items.clear()
        data['edge_order_sum'] = rebuilt.cpu()
        data['tied'] = actual.cpu()
        if not torch.isfinite(data['tied']).all():
            raise RuntimeError('Nonfinite shared gradient')
        return data


def changed_rows(a, b, support):
    import torch
    result = differences(a, b)
    if not result['bit_changes']:
        return None
    if a.ndim == 2:
        changed = (a.view(torch.int16) != b.view(torch.int16)).any(dim=1)
        result['token_rows'] = [support[index] for index in changed.nonzero().flatten().tolist()]
    return result


def compare(reference, current, support):
    if set(reference) != set(current):
        raise RuntimeError('Changed tied-weight source edge set')
    changes = {}
    for name, source in reference.items():
        delta = changed_rows(source, current[name], support)
        if delta:
            changes[name] = delta
    return dict(same_edge_order=list(reference)==list(current), changes=changes)


def observe_segment(model, edges, terms, span, modes, repeats):
    import torch
    start, stop = span
    loss = torch.stack(terms[start:stop]).sum()
    original = None
    report = {}
    for mode in modes:
        edges.mode = mode
        first = None
        history = []
        for trial in range(repeats):
            model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=True)
            gradient = edges.embed.weight.grad.detach()
            data = edges.take(gradient)
            same_full = None
            if first is None:
                first = data
                first_full = gradient.clone()
            else:
                same_full = torch.equal(first_full.view(torch.int16), gradient.view(torch.int16))
            if original is None:
                original = data
            item = dict(repeat=trial, full_weight_bitwise_repeat=same_full,
                        tied_rows_sha256=digest(data['tied']), edge_order=list(data),
                        rebuilt_delta=changed_rows(data['edge_order_sum'], data['tied'], edges.rows),
                        against_first_native=compare(original, data, edges.rows),
                        against_first_in_mode=compare(first, data, edges.rows))
            history.append(item)
            del gradient
        del first_full
        report[mode] = history
    model.zero_grad(set_to_none=True)
    return report

def run_pair(model, group, pair, args, output):
    import accelerated_learner as learner
    import torch
    from build_data import record
    from objective import time_intervals
    from policy import probabilities
    from unittest.mock import patch
    prompt, parts, rewards, _ = group
    tokens, q, lengths = parts[pair]
    device = next(model.parameters()).device
    mask = torch.arange(len(tokens), device=device)[:, None] < torch.tensor(lengths, device=device)
    advantage = torch.tensor(learner.advantages(rewards)[2*pair:2*pair+2], device=device)
    inputs = torch.tensor([prompt]*2, device=device)
    edges = TiedEdges(model, prompt+tokens[:-1].reshape(-1).tolist())
    original = learner.teacher_logits

    def checked(*positional, **kwargs):
        chunks = original(*positional, **kwargs)
        with torch.no_grad():
            for start, logits in chunks:
                actual = torch.stack([probabilities(row) for row in logits.unbind()]).cpu()
                if not torch.equal(actual.view(torch.int32), q[start:start+len(logits)].view(torch.int32)):
                    raise RuntimeError(f'Complete q failed at pair {pair} position {start}')
        return chunks

    with edges.installed(), patch.object(learner, 'teacher_logits', checked):
        terms = learner.replay(model, inputs, tokens.to(device), None, mask*advantage, 'A')
        intervals = time_intervals(len(terms))
        report = []
        for ordinal in args.segments:
            started = time.monotonic()
            outcomes = observe_segment(model, edges, terms, intervals[ordinal], args.modes, args.repeats)
            item = dict(pair=pair, ordinal=ordinal, interval=intervals[ordinal], lengths=lengths,
                        elapsed_s=time.monotonic()-started, support=len(edges.rows), modes=outcomes)
            record(output/f'pair_{pair}_segment_{ordinal}.json', item)
            counts = {mode: [list(result['against_first_in_mode']['changes']) for result in rows[1:]]
                      for mode, rows in outcomes.items()}
            same = {mode: all(r['full_weight_bitwise_repeat'] for r in rows[1:]) for mode, rows in outcomes.items()}
            brief = dict(pair=pair, segment=ordinal, identical_full_weight=same, changed_sources=counts,
                         same_edge_order=all(result['against_first_native']['same_edge_order']
                                             for results in outcomes.values() for result in results),
                         reconstruction_exact=all(result['rebuilt_delta'] is None
                                                  for results in outcomes.values() for result in results))
            print('TIED_SEGMENT', brief, flush=True)
            report.append(brief)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--pairs', type=int, nargs='+', choices=range(4), default=list(range(4)))
    parser.add_argument('--segments', type=int, nargs='+', choices=range(8), default=list(range(8)))
    parser.add_argument('--repeats', type=int, choices=(2, 3, 4), default=2)
    parser.add_argument('--modes', choices=('native', 'deterministic', 'fixed'), nargs='+',
                        default=['native', 'deterministic'])
    args = parser.parse_args()
    if args.modes[0] != 'native' or any(len(set(vals)) != len(vals) for vals in (args.pairs, args.segments, args.modes)):
        parser.error('Native first, distinct modes, pair IDs and segment IDs')
    output = args.output.resolve()
    if bind(args.device, 'A') != 1:
        parser.error('Expected the 1.7B Worker')
    output.mkdir()
    from build_data import record
    from policy import MODELS, load
    from probe_padded_dx import draw
    state = deterministic_state()
    try:
        model = load(MODELS[1], 0, learner=True)
        files = [Path(__file__), *(Path(__file__).with_name(name+'.py') for name in (
            'probe_block_reference', 'probe_padded_dx', 'probe_dx_difference', 'accelerated_learner',
            'graph_dx', 'graph_norms', 'block_replay', 'triton_kv', 'triton_kv_kernel', 'ordered_attention'))]
        record(output/'controls.json', dict(command=sys.argv, state=state, engineering_only=True,
               device=args.device, seed=2026121102, files={path.name: checksum(path) for path in files}))
        group = draw(model, 1, 2026121102, output)
        reports = [item for pair in args.pairs for item in run_pair(model, group, pair, args, output)]
        record(output/'summary.json', dict(segments=reports, initial_state=state,
               final_state=deterministic_state(), scope='all shared-weight bits and all touched-row source edges'))
    except BaseException as exc:
        record(output/'failure.json', dict(error=repr(exc)))
        raise
    finally:
        restore_determinism(state)


if __name__ == '__main__':
    main()
