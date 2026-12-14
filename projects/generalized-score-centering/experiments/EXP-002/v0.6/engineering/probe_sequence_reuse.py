"""Engineering-only exact VJP reuse screen on one g02 author_smoke pair.

The raw and centered scores both depend only on the live output-head tensors.
For every original loss interval, compare all BF16 cotangents at these tensors,
including the unused lane, inactive times, and signed zeros. For a matching
interval optionally verify the full parameter gradient hash via two actual
backward calls. No gradients or policies are substituted in formal runs.

    python -Bu probe_sequence_reuse.py NEW_DIR --device 2 --length 128 --verify
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
from time import perf_counter

from probe_block_reference import GATE, bind, checksum, smoke


def capture(model, prefix, ids, q, replay):
    """Retain the actual BF16 tensors preceding the diagnostic FP32 cast."""
    import torch
    heads = []

    def save(_module, _args, value):
        if (not value.requires_grad or value.ndim != 3 or value.dtype != torch.bfloat16
                or value.shape[0] != 2 or value.shape[1] < 1 or value.shape[2] != q.shape[-1]):
            raise RuntimeError('Expected the original width-two BF16 output-head tile')
        heads.append(value)

    if (model.training or not all(p.requires_grad for p in model.parameters())
            or q.shape[:2] != ids.shape[:2] or q.dtype != torch.float32 or q.requires_grad
            or ids.ndim != 3 or ids.shape[1:] != (2, 1)):
        raise ValueError('Expected full learner and detached width-two behavior')
    with model.lm_head.register_forward_hook(save):
        outputs = replay(model, prefix, ids, q, None, 'B', trace=True)
    if len(outputs) != len(ids) or sum(head.shape[1] for head in heads) != len(ids):
        raise RuntimeError('Incomplete output-head coverage')
    index = 0
    with torch.no_grad():
        for head in heads:
            actual = torch.stack([z for _, z in outputs[index:index+head.shape[1]]])
            expected = head.transpose(0, 1).contiguous().float()
            if not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
                raise RuntimeError('Output head differs from the recorded logits')
            index += head.shape[1]
    return outputs, tuple(heads)


def adjoint_digest(parts):
    """Return one digest and one byte string per exact output-head adjoint."""
    import torch
    digest = hashlib.sha256()
    arrays = []
    for value in parts:
        if value is None:
            digest.update(b'missing')
            arrays.append(None)
            continue
        if value.dtype != torch.bfloat16 or value.requires_grad:
            raise ValueError('Expected detached BF16 adjoint')
        host = value.contiguous().view(torch.int16).cpu()
        if not torch.isfinite(host.view(torch.bfloat16)).all():
            raise ValueError('Nonfinite output-head adjoint')
        digest.update(str(tuple(host.shape)).encode('ascii'))
        digest.update(memoryview(host.numpy()).cast('B'))
        arrays.append(host)
    return digest.hexdigest(), arrays


def compare_cuts(raw, centered, heads, start, stop):
    import torch
    sides = []
    for loss in (raw, centered):
        values = torch.autograd.grad(loss, heads, retain_graph=True, allow_unused=True)
        index = 0
        for head, value in zip(heads, values, strict=True):
            end = index + head.shape[1]
            active = start < end and stop > index
            if (value is not None) != active or (active and value.shape != head.shape):
                raise ValueError('Incomplete interval or unexpected causal dependency')
            index = end
        if not 0 <= start < stop <= index:
            raise ValueError('Invalid loss interval')
        sides.append(adjoint_digest(values))
        del values
    first, second = sides
    count = sum(int(torch.count_nonzero(x != y)) for x, y in zip(first[1], second[1], strict=True)
                if x is not None)
    if (count == 0) != (first[0] == second[0]):
        raise RuntimeError('Output-head hash disagrees with exact byte comparison')
    return dict(start=start, stop=stop, changed_bf16=count, raw_hash=first[0], centered_hash=second[0])


def full_digest(loss, named):
    import torch
    from recovery_gate import tensor_digest
    params = tuple(value for _, value in named)
    if params[0].device.type == 'npu':
        torch.npu.synchronize()
    start = perf_counter()
    vector = torch.autograd.grad(loss, params, retain_graph=True)
    if params[0].device.type == 'npu':
        torch.npu.synchronize()
    seconds = perf_counter()-start
    if any(grad.shape != p.shape or grad.dtype != p.dtype for grad, p in zip(vector, params, strict=True)):
        raise ValueError('Incomplete parameter VJP')
    digest = tensor_digest({k: g for (k, _), g in zip(named, vector, strict=True)})
    return dict(sha256=digest, seconds=seconds, tensors=len(params), elements=sum(p.numel() for p in params))


def screen(model, outputs, heads, ids, lengths, *, verify=False, save=None):
    import torch
    from objective import objective, time_intervals
    if len(lengths) != 2 or not 1 <= min(lengths) <= max(lengths) == len(ids):
        raise ValueError('Expected two unpadded response lengths')
    named = tuple(model.named_parameters())
    rows = []
    for lane, length in enumerate(lengths):
        raw = [objective(outputs[t][1][lane], ids[t, lane], None, 'A') for t in range(length)]
        centered = [outputs[t][0][lane] for t in range(length)]
        for index, (start, stop) in enumerate(time_intervals(length)):
            a = torch.stack(raw[start:stop]).sum()
            b = torch.stack(centered[start:stop]).sum()
            result = compare_cuts(a, b, heads, start, stop)
            result.update(lane=lane, interval=index)
            if verify and result['changed_bf16'] == 0:
                result['raw_vjp'] = full_digest(a, named)
                result['centered_vjp'] = full_digest(b, named)
                result['verified'] = result['raw_vjp']['sha256'] == result['centered_vjp']['sha256']
            if save:
                save(result)
            if result.get('verified') is False:
                raise RuntimeError('Repeated full VJP differs despite identical adjoints')
            rows.append(result)
    hits = [row for row in rows if row['changed_bf16'] == 0]
    return dict(lengths=lengths, pairs=len(rows), full_sequence_calls=2*len(rows), candidates=len(hits),
                verified=sum(bool(row.get('verified')) for row in hits),
                matching_centered_vjp_s=sum(row['centered_vjp']['seconds'] for row in hits if row.get('verified')),
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, required=True, choices=range(4))
    parser.add_argument('--length', type=int, choices=(32, 128, 512, 1024), default=128)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, 'A')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    output.mkdir()
    import torch
    from accelerated_learner import replay
    from build_data import record
    from parallel_sampling import hashes, replay as sample
    from policy import load, probabilities
    from recovery_gate import tensor_digest
    identity, model, prompt, expected, _ = smoke(node, 'A')
    initial = load(identity['model'], 0, learner=False)
    weights = tensor_digest(dict(model.named_parameters()))
    if weights != tensor_digest(dict(initial.named_parameters())):
        raise ValueError('Changed shared initialization')
    parity = json.loads((GATE/'parity/merged/summary.json').read_bytes())
    digest, = [r['q_sha256'] for r in parity if (r['model'], r['batch'], r['length']) ==
               (identity['model'], 2, args.length)]
    with torch.no_grad():
        actions, q = sample(initial, prompt, identity['seed'], args.length)
        if (not torch.equal(actions, expected[:args.length, :, 0].cpu())
                or hashes(actions, q)[args.length] != digest):
            raise ValueError('Changed g02 token or behavior bytes')
    del initial
    ids = expected[:args.length]
    q = q.to(prompt.device)
    record(output/'input.json', dict(engineering_only=True, training_updates=0, parity=identity,
           host=socket.gethostname(), device=args.device, q_sha256=digest, length=args.length,
           weights=weights, command=sys.argv, files={p.name: checksum(p) for p in Path(__file__).parent.glob('*.py')}))
    outputs, heads = capture(model, prompt, ids, q, replay)
    with torch.no_grad():
        for start in range(0, len(ids), 8):
            p = torch.stack([probabilities(z) for _, z in outputs[start:start+8]])
            if not torch.equal(p.view(torch.int32), q[start:start+8].view(torch.int32)):
                raise ValueError('Shared learner and behavior differ')

    def save(row):
        record(output/f"lane_{row['lane']}_segment_{row['interval']}.json", row)
        print('COTANGENTS', row['lane'], row['interval'], row['changed_bf16'], row.get('verified'), flush=True)

    started = perf_counter()
    summary = screen(model, outputs, heads, ids, [len(ids)]*2, verify=args.verify, save=save)
    summary['elapsed_s'] = perf_counter()-started
    if tensor_digest(dict(model.named_parameters())) != weights:
        raise RuntimeError('Weights changed during engineering probe')
    record(output/'summary.json', summary)
    print('SEQUENCE_REUSE', summary['candidates'], summary['verified'], summary['pairs'], flush=True)


if __name__ == '__main__':
    main()
