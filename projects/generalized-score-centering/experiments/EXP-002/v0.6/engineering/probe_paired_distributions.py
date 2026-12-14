"""Compare the two independent graph replays with fast_diagnostics on one g02 pressure trace.

    python3 -Bu probe_paired_distributions.py NEW_OUTPUT --device 2 --length 128

The original post-update witness is restored in the same model storage. This
engineering-only process never performs backward, SGD or a training draw.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import sys
import time

from probe_adapted_diagnostics import SEEDS, checkpoint_path, read, restore_engineering
from probe_block_reference import GATE, bind, checksum, q_hash, smoke


COLUMNS = ('numerical_max', 'policy_max', 'kl_qp', 'kl_p0p', 'log_ratio', 'logit_proxy',
           'centered_logit_residual', 'raw_logit_mean_norm', 'tv_qp')


def compare(reference, candidate):
    import torch
    left, stored = reference
    right, observed = candidate
    if (left.shape != right.shape or left.ndim != 3 or left.shape[1:] != (2, len(COLUMNS))
            or left.dtype != torch.float64 or right.dtype != torch.float64 or set(stored) != set(observed)):
        raise ValueError('Missing FP64 metric, token, lane or replay site')
    by_column = {}
    for index, name in enumerate(COLUMNS):
        x, y = left[:, :, index].contiguous(), right[:, :, index].contiguous()
        by_column[name] = dict(exact=torch.equal(x.view(torch.int64), y.view(torch.int64)),
                               max_abs=(x-y).abs().max().item())
    vectors = {}
    for key in stored:
        fields = {}
        for kind, a, b in zip(('p0', 'p', 'repeat'), stored[key], observed[key], strict=True):
            if a.dtype != torch.float32 or b.dtype != torch.float32 or a.shape != b.shape or a.ndim != 1:
                raise ValueError('Changed distribution layout')
            fields[kind] = dict(expected=q_hash(a), observed=q_hash(b),
                                exact=torch.equal(a.view(torch.int32), b.view(torch.int32)),
                                max_abs=(a-b).abs().max().item())
        vectors[f'{key[0]}_{key[1]}'] = fields
    exact = (all(v['exact'] for v in by_column.values())
             and all(v['exact'] for group in vectors.values() for v in group.values()))
    return dict(exact=exact, columns=by_column, sites=vectors, expected=q_hash(left), observed=q_hash(right))


def timed(method, args, **kwargs):
    import torch
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    start = time.perf_counter()
    result = method(*args, **kwargs)
    torch.npu.synchronize()
    seconds = time.perf_counter()-start
    return result, dict(seconds=seconds, peak_gib=torch.npu.max_memory_allocated(0)/(1 << 30))


def snapshot(model, prompt, ids):
    """Obtain a separate fixed learner trace without building any parameter-gradient graph."""
    import torch
    from policy import incremental
    outputs = []
    past = None
    with torch.no_grad():
        for t in range(len(ids)):
            z, past = incremental(model, prompt if t == 0 else ids[t-1], past)
            outputs.append((None, z.detach().clone()))
    return outputs


def run(output, node, args):
    import torch
    import diagnostics
    import fast_diagnostics
    import paired_distributions
    from frozen_logits import FrozenLogits
    from build_data import record, rows
    from parallel_sampling import hashes, replay
    from policy import DATA, load, seed_for
    from recovery_gate import tensor_digest
    identity, model, prompt, tokens, _ = smoke(node, 'A')
    name = identity['model']
    question_file = DATA/'smoke.jsonl'
    split = read(DATA/'data_manifest.json')['splits']['smoke']
    if split['source'] != 'author_smoke' or checksum(question_file) != split['sha256']:
        raise ValueError('Unverified pressure question')
    row, = rows(question_file)
    expected, = [r['q_sha256'] for r in read(GATE/'parity/merged/summary.json')
                 if (r['model'], r['batch'], r['length']) == (name, 2, args.length)]
    sites = [(t, lane) for lane in range(2) for t, _ in diagnostics.positions(
        args.length, seed_for(SEEDS[0], 'positions', row['semantic_id'], lane))]
    modules = ('policy', 'diagnostics', 'graph_sampling', 'parallel_sampling', 'fast_diagnostics',
               'paired_distributions', 'frozen_logits', 'probe_block_reference', 'probe_adapted_diagnostics')
    sources = [Path(__file__), *(Path(sys.modules[key].__file__) for key in modules)]
    record(output/'input.json', dict(engineering_only=True, updates=0, source=identity, command=sys.argv,
           host=socket.gethostname(), model=name, device=args.device, length=args.length, sites=sites,
           numeric_columns=COLUMNS, smoke_sha256=split['sha256'], expected_q=expected,
           candidate=paired_distributions.plan(), workers=args.workers, omp_threads=torch.get_num_threads(),
           files={file.name: checksum(file) for file in sources}, started=datetime.now(timezone.utc).isoformat()))
    initial = load(name, 0, learner=False)
    with torch.no_grad():
        ids, q = replay(initial, prompt, identity['seed'], args.length)
    if not torch.equal(ids, tokens[:args.length, :, 0].cpu()) or hashes(ids, q)[args.length] != expected:
        raise RuntimeError('Different g02 parity tokens or full FP32 q')
    ids = ids.unsqueeze(-1).to(prompt.device)
    q = q.to(prompt.device)
    verification = dict(semantic_id=row['semantic_id'], prompt=prompt[0].cpu().tolist())
    print('VERIFIED_G02_PRESSURE', name, args.length, expected, flush=True)
    cache = FrozenLogits(initial) if args.cache else None
    first_hash = tensor_digest(dict(initial.named_parameters()))
    if first_hash != tensor_digest(dict(model.named_parameters())):
        raise ValueError('Different initial policies')
    summary = {}
    for stage in ('initial', 'restored'):
        shared = stage == 'initial'
        if not shared:
            checkpoint = restore_engineering(model, checkpoint_path(node), name, verification)
            record(output/'restore.json', checkpoint)
            print('RESTORED', name, checkpoint['projected'], flush=True)
        before = tensor_digest(dict(model.named_parameters()))
        outputs, prepare = timed(snapshot, (model, prompt, ids))
        tail = initial, model, prompt, ids, q, outputs, sites, shared
        reference = paired_distributions.distributions if cache is not None else fast_diagnostics.distributions
        baseline, clock = timed(reference, tail)
        record(output/f'{stage}_reference.json', dict(current=before, setup=prepare, clock=clock,
               rows=baseline[0].tolist(), q_site_hashes={f'{t}_{lane}':q_hash(q[t, lane]) for t, lane in sites}))
        print('REFERENCE_DISTRIBUTIONS', stage, clock, flush=True)
        measurements = {}
        for run_name in ('first', 'reuse'):
            detail = {}
            candidate, measured = timed(paired_distributions.distributions, tail, workers=args.workers,
                                         timings=detail, cache=cache)
            if cache is not None:
                detail.update(hits=cache.hits, misses=cache.misses, bytes=cache.size)
                if cache.misses != 1 or not cache.size:
                    raise RuntimeError('Expected one cold initial replay per process')
            comparison = compare(baseline, candidate)
            measurement = dict(timing=measured, detail=detail, speedup=clock['seconds']/measured['seconds'],
                               comparison=comparison)
            record(output/f'{stage}_{run_name}.json', dict(**measurement, rows=candidate[0].tolist()))
            print('PAIRED_DISTRIBUTIONS', stage, run_name, comparison['exact'], measured, detail, flush=True)
            if not comparison['exact']:
                raise RuntimeError('Changed FP64 metric or full-vocabulary probability bytes')
            measurements[run_name] = dict(seconds=measured['seconds'], speedup=measurement['speedup'],
                                          peak_gib=measured['peak_gib'], exact=True)
            del candidate
        if before != tensor_digest(dict(model.named_parameters())):
            raise RuntimeError('Learner changed during distribution comparison')
        summary[stage] = dict(before=before, reference=clock, measured=measurements)
        del outputs, tail, baseline
    if first_hash != tensor_digest(dict(initial.named_parameters())) or q_hash(q) != expected:
        raise RuntimeError('Frozen policy or behavior changed')
    record(output/'summary.json', dict(engineering_only=True, training_updates=0, model=name,
           length=args.length, results=summary, finished=datetime.now(timezone.utc).isoformat(),
           evidence={p.name: checksum(p) for p in sorted(output.iterdir()) if p.is_file()}))
    print('PAIRED_DISTRIBUTION_SUMMARY', json.dumps(summary, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cache', action='store_true', help='Compare initial-logit caching to the paired replay')
    parser.add_argument('--length', choices=(128, 512, 1024), default=128, type=int)
    parser.add_argument('--device', choices=range(4), required=True, type=int)
    parser.add_argument('--workers', choices=range(1, 5), default=1, type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, 'A')
    output.mkdir()
    try:
        run(output, node, args)
    except BaseException as error:
        with (output/'failure.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(error=repr(error), time=datetime.now(timezone.utc).isoformat()), stream)
        raise


if __name__ == '__main__':
    main()
