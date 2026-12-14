"""Isolate a changed dX graph hash on the exact same live 1.7B smoke group.

python3 -Bu probe_dx_difference.py OUTPUT --device 3 --mode operators
python3 -Bu probe_dx_difference.py OUTPUT --device 3 --mode repeat
python3 -Bu probe_dx_difference.py OUTPUT --device 3 --mode trace --pair 3

The first mode compares all observed shapes in each projection family. The
second repeats the uninstrumented original and candidate on one saved group,
then switches off padding using the same graph storage. The third compares
every live projection against the original eager GEMMs on its own upstream
gradient, preserving the first disagreement. These are engineering checks only.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum


def digest(tensor):
    import torch
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw).cast('B')).hexdigest()


def differences(left, right):
    """Quantify changed bits, signed zeros and FP64 distance with bounded scratch."""
    import torch
    if left.shape != right.shape or left.dtype != right.dtype or left.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('Compared tensors need identical FP32 or BF16 layouts')
    bits = torch.int32 if left.dtype == torch.float32 else torch.int16
    x, y = left.detach().cpu().contiguous().view(-1), right.detach().cpu().contiguous().view(-1)
    changed = values = 0
    squares = []
    maximum = 0.
    first = None
    for offset in range(0, x.numel(), 1 << 20):
        a, b = x[offset:offset+(1 << 20)], y[offset:offset+(1 << 20)]
        unequal = a.view(bits) != b.view(bits)
        count = int(unequal.count_nonzero())
        if not count:
            continue
        if first is None:
            i = int(unequal.to(torch.uint8).argmax())
            first = dict(flat_index=offset+i, expected=float(a[i]), actual=float(b[i]),
                         expected_bits=int(a.view(bits)[i]), actual_bits=int(b.view(bits)[i]))
        changed += count
        values += int((a != b).count_nonzero())
        delta = a.double().sub_(b.double())
        squares.append(torch.dot(delta, delta).item())
        maximum = max(maximum, delta.abs_().max().item())
    return dict(bit_changes=changed, value_changes=values, signed_zero_changes=changed-values,
                delta_l2=math.sqrt(math.fsum(squares)), max_abs=maximum, first=first)


def shapes(group):
    from objective import time_intervals
    from padded_dx import route
    rows = []
    for index, (tokens, _, lengths) in enumerate(group[1]):
        sizes = [end-max(1, begin) for begin, end in time_intervals(len(tokens)) if end > max(1, begin)]
        rows.append(dict(pair=index, lengths=lengths, widths=sizes,
                         padded=[size for size in sizes if any(tile > live for tile, live in route(size))]))
    return rows


def direct_case(bank, layer, incoming):
    """Use a controlled input twice, then change all static input slots in place."""
    import torch
    from graph_dx import tiled_dx
    from padded_dx import route
    weight = layer.weight
    length = incoming.shape[1]
    expected = tiled_dx(incoming, weight)
    eager_repeat = tiled_dx(incoming, weight)
    baseline_input = digest(incoming)
    bank.max_padding = 4
    first = bank.apply(layer, incoming, weight)
    saved = first.clone()
    second = bank.apply(layer, incoming, weight)
    bank.max_padding = 0
    exact = bank.apply(layer, incoming, weight)
    bank.max_padding = 4
    # Disturb even the part of a padded graph which the next replay will not write.
    for graph in bank.graphs[layer][1].values():
        graph.inputs[0].fill_(-0.375)
    perturbed = bank.apply(layer, incoming, weight)
    bank.apply(layer, -incoming, weight)
    return dict(length=length, shape=list(incoming.shape), stride=list(incoming.stride()),
                route=route(length, bank.buckets, max_padding=0 if layer.out_features == 151936 else 4),
                input_unchanged=baseline_input == digest(incoming), expected_sha256=digest(expected),
                checks={key: differences(a, b) for key, a, b in (
                    ('eager_repeat', expected, eager_repeat), ('graph_vs_eager', expected, saved),
                    ('graph_repeat', saved, second), ('no_padding_vs_eager', expected, exact),
                    ('stale_slots', saved, perturbed), ('output_lifetime', saved, first))})


def operators(model, bank, sizes, output):
    """Use live model weights and deterministic dy values at all triggered shapes."""
    import torch
    from build_data import record
    seen = set()
    failures = []
    with torch.no_grad():
        rng = torch.Generator(device='cpu').manual_seed(20261214)
        for name, layer in model.named_modules():
            family = name.split('.')[-1]
            if layer not in bank.graphs or family in seen:
                continue
            seen.add(family)
            before = digest(layer.weight)
            values = torch.randn(2, max(sizes), layer.out_features, generator=rng).bfloat16().to(bank.device)
            results = []
            for size in sizes:
                incoming = values[:, :size]
                # Full contiguous and strided history views exercise both DMA paths.
                for data in (incoming.contiguous(), incoming):
                    item = direct_case(bank, layer, data)
                    results.append(item)
                    bad = [key for key, delta in item['checks'].items() if delta['bit_changes']]
                    if bad or not item['input_unchanged']:
                        failures.append(dict(layer=name, width=size, stride=item['stride'], checks=bad))
            if digest(layer.weight) != before:
                raise RuntimeError(f'Changed projection weight {name}')
            record(output/f'operator_{family}.json', dict(name=name, weight_sha256=before, rows=results))
            print('DX_OPERATOR', family, len(results), len(failures), flush=True)
    if seen != bank.families:
        raise RuntimeError('Incomplete family checks')
    return dict(families=sorted(seen), shapes=sizes, failures=failures)


class Shadow:
    """Compare every live dX against eager without a host sync per layer."""
    def __init__(self, model, bank, output):
        self.original = bank.apply
        self.names = {layer: name for name, layer in model.named_modules() if layer in bank.graphs}
        self.output = output
        self.checked = 0
        self.counts = Counter()
        self.pending = []

    def __call__(self, layer, incoming, weight):
        from graph_dx import tiled_dx
        import torch
        with torch.no_grad():
            # Save independent live copies before the next replay can modify slots.
            original = incoming.contiguous().clone()
            actual = self.original(layer, incoming, weight)
            expected = tiled_dx(original, weight)
            ok = (actual.view(torch.int16) == expected.view(torch.int16)).all()
            self.counts[incoming.shape[1]] += 1
            self.pending.append((self.names[layer], ok, expected, actual, original, tuple(incoming.stride())))
            if len(self.pending) >= 32 or layer.out_features == 151936:
                self.flush()
            return actual

    def flush(self):
        import torch
        from build_data import record
        if not self.pending:
            return
        matches = torch.stack([item[1] for item in self.pending]).cpu().tolist()
        if not all(matches):
            index = matches.index(False)
            name, _, expected, actual, upstream, stride = self.pending[index]
            evidence = dict(index=self.checked+index, layer=name, shape=list(upstream.shape), stride=stride,
                            upstream=digest(upstream), expected=digest(expected), actual=digest(actual),
                            delta=differences(expected, actual))
            record(self.output/'first_projection_difference.json', evidence)
            with (self.output/'first_projection_difference.pt').open('xb') as handle:
                torch.save(dict(upstream=upstream.cpu(), expected=expected.cpu(), actual=actual.cpu()), handle)
            print('DX_FIRST', evidence, flush=True)
            raise RuntimeError('Live projection dX differs from its original tiled GEMMs')
        self.checked += len(matches)
        self.pending.clear()


def group_gradient(model, group, pair, *, verify_q=True):
    """Run the ordinary accumulation and optional one-pair isolation with true masks."""
    import accelerated_learner as learner
    import torch
    from gradient_gate import inspect
    from policy import probabilities
    prompt, parts, rewards, _ = group
    accumulated = {}
    original = learner.teacher_logits
    seen = []

    def verify(*args, **kwargs):
        rows = original(*args, **kwargs)
        expected = parts[len(seen) if pair is None else pair][1]
        with torch.no_grad():
            for start, logits in rows:
                actual = torch.stack([probabilities(row) for row in logits.unbind()]).cpu()
                if not torch.equal(actual.view(torch.int32), expected[start:start+len(logits)].view(torch.int32)):
                    raise RuntimeError('Changed sampler q before dX comparison')
        seen.append(len(expected))
        return rows

    with patch.object(learner, 'teacher_logits', verify) if verify_q else nullcontext():
        if pair is None:
            learner.accumulate_group(model, prompt, parts, rewards, 'A', accumulated)
        else:
            device = next(model.parameters()).device
            ids, _, lengths = parts[pair]
            inputs = torch.tensor([prompt]*2, device=device, dtype=torch.long)
            advantage = torch.tensor(learner.advantages(rewards)[2*pair:2*pair+2], device=device)
            mask = torch.arange(len(ids), device=device)[:, None] < torch.tensor(lengths, device=device)
            terms = learner.replay(model, inputs, ids.to(device), None, mask*advantage, 'A')
            learner.backward_fp32(model, terms, accumulated)
    if verify_q and len(seen) != (4 if pair is None else 1):
        raise RuntimeError('Incomplete forward verification')
    stats = inspect(model, accumulated)
    return accumulated, stats['norm']




def embedding_rows(left, right, ids):
    """Report only changed embedding rows, grouped by occurrence in the replay input."""
    import torch
    histogram = Counter(ids)
    rows = []
    for begin in range(0, left.shape[0], 512):
        a = left[begin:begin+512]
        b = right[begin:begin+512]
        bits = torch.int32 if left.dtype == torch.float32 else torch.int16
        different = (a.view(bits) != b.view(bits)).sum(dim=1)
        for row in torch.nonzero(different).flatten().tolist():
            token = begin + row
            rows.append(dict(token=token, occurrences=histogram[token], bit_changes=int(different[row])))
    return dict(changed_rows=len(rows), repeated_rows=sum(row['occurrences'] > 1 for row in rows),
                absent_rows=sum(row['occurrences'] == 0 for row in rows), first_rows=rows[:128])


def replay_ids(group, pair):
    prompt, parts, _, _ = group
    records = []
    for index, (tokens, _, _) in enumerate(parts):
        if pair is None or pair == index:
            records.extend(prompt*2)
            records.extend(tokens[:-1].reshape(-1).tolist())
    return records


def embedding_control(model, group, pair, output):
    """Isolate repeated token scatter on a captured real embedding adjoint.

    Record the BF16 inputs to the lookup backward on the original model, then
    replay that exact local VJP multiple times without LM-head contributions.
    """
    import torch
    from build_data import record
    module = model.model.embed_tokens
    watches = []
    inputs = []

    def capture(_layer, positional, result):
        indices = positional[0]
        inputs.append(indices.detach().clone())
        # Limit host traffic to one complete reverse traversal. Prefer late
        # segments, where each block contributes through the full prefix.
        def save(dy):
            watches.append((indices.detach(), dy.detach().clone()))
        result.register_hook(save)

    hook = module.register_forward_hook(capture)
    try:
        gradients, norm = group_gradient(model, group, pair)
    finally:
        hook.remove()
    del gradients
    if not watches:
        raise RuntimeError('Missing embedding adjoints')
    # Pick one prompt and the body tile with the highest within-call token multiplicity.
    prompt_size = len(group[0])
    classified = {}
    for indices, dy in watches:
        flat = indices.cpu().flatten().tolist()
        repeated = len(flat)-len(set(flat))
        kind = 'prompt' if indices.shape[1] == prompt_size else 'decode'
        if kind not in classified or repeated >= classified[kind][0]:
            classified[kind] = (repeated, indices, dy)
    reports = {}
    for kind, (repeated, ids, dy) in classified.items():
        reference = None
        entries = []
        for repetition in range(4):
            prediction = module(ids)
            grad, = torch.autograd.grad(prediction, (module.weight,), dy)
            if grad.dtype != torch.bfloat16 or grad.shape != module.weight.shape:
                raise RuntimeError('Wrong embedding adjoint type or layout')
            actual = grad.detach().cpu()
            entry = dict(repetition=repetition, sha256=digest(actual))
            if reference is None:
                reference = actual
            elif entry['sha256'] != entries[0]['sha256']:
                entry['delta'] = differences(reference, actual)
                entry['support'] = embedding_rows(reference, actual, ids.cpu().flatten().tolist())
            entries.append(entry)
            del prediction, grad, actual
        reports[kind] = dict(repeated_indices=repeated, inputs=list(ids.shape), dy_sha256=digest(dy),
                             deterministic=len({entry['sha256'] for entry in entries}) == 1, repeats=entries)
        record(output/f'embedding_{kind}.json', reports[kind])
        print('EMBEDDING', kind, repeated, reports[kind]['deterministic'], flush=True)
    return dict(checked=len(watches), forward_calls=len(inputs), norm=norm,
                tied_to_head=model.lm_head.weight.data_ptr()==module.weight.data_ptr(), cases=reports)


def repeats(model, group, base, bank, norms, args, output):
    import torch
    from build_data import record
    from probe_padded_dx import candidate
    from recovery_gate import tensor_digest
    anchor = None
    scores = {}
    before = tensor_digest(dict(model.named_parameters()))
    labels = ('baseline', 'baseline_repeat')
    if args.mode == 'repeat':
        labels += ('padded', 'padded_repeat', 'exact_buckets')
    embedding_ids = replay_ids(group, args.pair)
    for label in labels:
        gc.collect()
        graph = not label.startswith('baseline')
        if graph:
            bank.max_padding = 0 if label == 'exact_buckets' else 4
            bank.reset_counts()
        else:
            base.calls = dict.fromkeys(base.calls, 0)
        torch.npu.synchronize()
        start = time.monotonic()
        with candidate(model, True, bank, norms) if graph else nullcontext():
            accumulated, norm = group_gradient(model, group, args.pair)
        torch.npu.synchronize()
        elapsed = time.monotonic()-start
        host = {key: value.detach().cpu() for key, value in accumulated.items()}
        del accumulated
        fingerprint = tensor_digest(host)
        keys = {name: digest(value) for name, value in host.items()}
        changed = {}
        if anchor is None:
            anchor = host
            first_names = keys
        else:
            if list(anchor) != list(host):
                raise RuntimeError('Changed parameter order')
            for name, value in host.items():
                if keys[name] != first_names[name]:
                    changed[name] = differences(anchor[name], value)
                    if name.endswith('embed_tokens.weight'):
                        changed[name]['support'] = embedding_rows(anchor[name], value, embedding_ids)
        if tensor_digest(dict(model.named_parameters())) != before:
            raise RuntimeError('Policy changed across a no-update probe')
        delta = math.hypot(*(entry['delta_l2'] for entry in changed.values()))
        report = dict(elapsed_s=elapsed, norm=norm, gradient_sha256=fingerprint, weights_sha256=before,
                      rel_l2=delta/scores.get('baseline', {}).get('norm', norm),
                      bit_changes=sum(row['bit_changes'] for row in changed.values()),
                      value_changes=sum(row['value_changes'] for row in changed.values()),
                      changed_tensors=list(changed), calls=bank.calls if graph else dict(base.calls))
        record(output/f'{label}.json', dict(**report, details=changed, tensor_sha256=keys))
        print('DX_REPEAT', label, fingerprint, report['rel_l2'], report['bit_changes'],
              report['value_changes'], report['changed_tensors'][:6], flush=True)
        del host
        scores[label] = report
    if args.mode == 'baseline':
        return dict(runs=scores, baseline_deterministic=not scores['baseline_repeat']['bit_changes'])
    return dict(runs=scores, baseline_deterministic=scores['baseline']['gradient_sha256']==scores['baseline_repeat']['gradient_sha256'],
                candidate_deterministic=scores['padded']['gradient_sha256']==scores['padded_repeat']['gradient_sha256'],
                match_without_padding=not scores['exact_buckets']['bit_changes'],
                match_with_padding=not scores['padded']['bit_changes'])


def run(args, output):
    import accelerated_learner as learner
    from build_data import record
    from policy import MODELS, load, torch
    from probe_padded_dx import candidate, capture, draw
    model = load(MODELS[1], 0, learner=True)
    if torch.npu.device_count() != 1 or learner.TILE != 128:
        raise RuntimeError('Expected one visible 1.7B learner on a 128-position tile')
    files = [Path(__file__), *(Path(__file__).with_name(name+'.py') for name in (
        'probe_padded_dx', 'padded_dx', 'graph_dx', 'graph_norms', 'accelerated_learner',
        'block_replay', 'ordered_attention', 'triton_kv', 'triton_kv_kernel', 'probe_block_reference'))]
    record(output/'controls.json', dict(command=sys.argv, files={path.name: checksum(path) for path in files},
                                       plan=learner.plan(), engineering_only=True, mode=args.mode, pair=args.pair))
    group = draw(model, 1, args.seed, output)
    widths = shapes(group)
    record(output/'shapes.json', widths)
    print('DX_WIDTHS', widths, flush=True)
    if args.mode in ('baseline', 'embedding'):
        norms, base = learner._graphs(model, next(model.parameters()).device)
        bank = None
    else:
        norms, base, bank, _ = capture(model, 1, args, output)
    if args.mode == 'embedding':
        report = embedding_control(model, group, args.pair, output)
    elif args.mode == 'operators':
        sizes = sorted({size for row in widths for size in row['widths']})
        report = operators(model, bank, sizes, output)
    elif args.mode in ('repeat', 'baseline'):
        report = repeats(model, group, base, bank, norms, args, output)
    else:
        shadow = Shadow(model, bank, output)
        with candidate(model, True, bank, norms), patch.object(bank, 'apply', shadow):
            vector, norm = group_gradient(model, group, args.pair)
            shadow.flush()
        from recovery_gate import tensor_digest
        report = dict(checked=shadow.checked, widths=shadow.counts, norm=norm, gradient_sha256=tensor_digest(vector))
    record(output/'summary.json', report)
    print('DX_DIAGNOSED', args.mode, {key: value for key, value in report.items() if key != 'runs'}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--mode', choices=('operators', 'repeat', 'trace', 'baseline', 'embedding'), required=True)
    parser.add_argument('--pair', type=int, choices=range(4), help='Use one pair and its original group advantage')
    parser.set_defaults(seed=2026121102, buckets=(16, 32, 64, 128), max_padding=4)
    args = parser.parse_args()
    if args.mode == 'embedding' and args.pair is None:
        args.pair = 0
    output = args.output.resolve()
    if bind(args.device, 'A') != 1:
        parser.error('This diagnosis requires the original 1.7B Worker')
    output.mkdir()
    try:
        run(args, output)
    except BaseException as error:
        with (output/'failure.json').open('x') as handle:
            json.dump(dict(error=repr(error)), handle)
        raise


if __name__ == '__main__':
    main()
