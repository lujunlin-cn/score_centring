"""Time component boundaries without changing the reference block size or FP64 reductions."""
import multiprocessing as mp
import json
import os
import sys
from time import perf_counter
from types import SimpleNamespace

from probe import NAME, ROOT, initialize, pair_slot
from gram_probe import load_point


def instrument(optimized, events, bank=None):
    import torch
    import accelerated_learner
    import gram11
    import fast_learner
    import paired_distributions
    from probe_paired_step import scoped
    provider = paired_distributions.distributions
    if bank is not None:
        from frozen_blocks import distributions
        provider = distributions(bank)

    def record(label, fn):
        def wrapped(*args, **kwargs):
            torch.npu.synchronize()
            start = perf_counter()
            result = fn(*args, **kwargs)
            torch.npu.synchronize()
            duration = perf_counter()-start
            events.append(dict(stage=label, seconds=duration))
            if label in ('distribution', 'direct', 'matrix', 'gradient'):
                print('TIME', torch.npu.current_device(), label, duration, flush=True)
            return result
        return wrapped

    def replay(*args, **kwargs):
        if optimized:
            return fast_learner.replay(*args, **kwargs, tail=True, vector_b=True)
        return accelerated_learner.replay(*args, **kwargs)

    def distribution(*args, **kwargs):
        clocks = {}
        result = provider(*args, **kwargs, timings=clocks)
        events.append(dict(stage='distribution_breakdown', **clocks))
        return result

    def host_gradient(scores, params):
        gradient = record('gradient', gram11.sequence_gradient)(scores, params)
        return record('transfer', lambda: [g.detach().to('cpu').contiguous() for g in gradient])()

    if optimized:
        from host_gram import accelerated_reductions
        matrix, direct = accelerated_reductions()
    else:
        matrix, direct = gram11.gram_matrix, gram11._verification
    pair = scoped(gram11._pair, accelerated_learner=SimpleNamespace(replay=record('forward', replay)),
                  distributions=record('distribution', distribution), _host_gradient=host_gradient,
                  _sampler_rows=record('q_checks', gram11._sampler_rows))
    return scoped(gram11.measure, _pair=pair, gram_matrix=record('matrix', matrix),
                  _verification=record('direct', direct))


def run(folder, checkpoint, rank, threads, optimized, barrier, detailed):
    initialize(folder/f'rank_{rank}')
    import torch
    from accelerated_learner import _graphs
    from gram11 import _warm_decoder
    from policy import DATA, load
    from probe_paired_step import smoke_inputs, scoped
    from runtime11 import SEEDS, draw, digest, publish, read, release_sampler
    from transformers import AutoTokenizer
    import verl.utils.activation_offload
    torch.set_num_threads(threads)
    torch.npu.set_device(rank)
    base, prefix, _ = scoped(smoke_inputs, MODEL=NAME)(DATA)
    tok = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[NAME]['path'], local_files_only=True)
    sampler = load(NAME, rank, learner=False)
    row = dict(base, semantic_id=digest(['engineering_probe', base['semantic_id'], 0]))
    t = perf_counter()
    seed = SEEDS[pair_slot()]
    valid = set(tok.get_vocab().values())
    trace, parts = draw(sampler, tok, valid, row, prefix, seed, 'probe')
    sample_s = perf_counter()-t
    release_sampler(sampler)
    del sampler
    name = 'other_trace' if rank else 'trace'
    if pair_slot() == 0 and trace != read(ROOT/'gram01'/f'{name}.json'):
        raise ValueError('Changed draw')
    if 'GSC_ACCEPT17_SLOT' in os.environ:
        from worker11 import _verify_trace
        _verify_trace(trace, row, prefix, seed, 'probe', tok, valid, device=f'npu:{rank}')
        publish(folder/f'{name}.json', trace)
    model = load_point(checkpoint, rank)
    frozen = load(NAME, rank, learner=False)
    if optimized:
        from fast_learner import prepare_buckets, release_buckets
        prepare_buckets(model)
    else:
        _graphs(model, torch.device(f'npu:{rank}'))
    _warm_decoder(frozen, prefix, parts[0][0])
    if detailed:
        _warm_decoder(model, prefix, parts[0][0])
    events = []
    bank = None
    if optimized:
        from frozen_blocks import frozen_bank
        bank = frozen_bank(frozen)
    compute = instrument(optimized, events, bank)
    if barrier is not None:
        barrier.wait(timeout=480)
    print('READY', rank, threads, sample_s, flush=True)
    batch = None
    if detailed:
        from gram11 import BatchAccumulator
        batch = BatchAccumulator()
        original_add = batch.add

        def timed_add(*args):
            started = perf_counter()
            original_add(*args)
            events.append(dict(stage='basis', seconds=perf_counter()-started))

        batch.add = timed_add
    torch.npu.reset_peak_memory_stats()
    t = perf_counter()
    result = compute(model, frozen, trace, parts, seed=seed, detailed=detailed,
                     repeat=detailed, verify=True, cache=None, batch=batch, parallel=None, timings={})
    elapsed = perf_counter()-t
    matrix = result.pop('gram_s')
    repeat = result.pop('repeat_s')
    publish(folder/f'gram_{rank}.json', result)
    if pair_slot() == 0:
        expected = read(ROOT/'gram01'/'gram_0_0.json')
        for field in ('gram','lengths','rewards','proxy','verification'):
            if expected[field] != result[field]:
                raise ValueError(f'Mismatch {field}')
        if not detailed and result != expected:
            raise ValueError('Diagnostic value changed')
    if 'GSC_ACCEPT17_SLOT' in os.environ:
        from stats11 import check_gram, verify_diagnostic
        verify_diagnostic(dict(result, trace_sha256=digest(trace),
                               truncated=[item['truncated'] for item in trace['outcomes']]), seed)
        check_gram(result['gram'], 8)
    if detailed:
        from recovery_gate import tensor_digest
        from stats11 import check_gram
        import numpy as np
        cross = np.array(result['cross_gram'])
        joint = np.block([[np.array(result['gram']), cross], [cross.T, np.array(result['raw_gram'])]])
        check_gram(joint, 16)
        expected_sites = sum(min(length, 4) for length in result['lengths'])
        if (batch.groups != 1 or batch.tokens != trace['valid_tokens'] or len(result['points']) != expected_sites
                or sum(len(r['repeat_positions']) for r in result['trajectories']) != expected_sites):
            raise RuntimeError('Missing detailed probe or first batch contribution')
        vectors = {f'{i}_{j}': tensor for i, row in enumerate(batch.basis) for j, tensor in enumerate(row)}
        result['basis_sha256'] = tensor_digest(vectors)
        publish(folder/f'basis_{rank}.json', dict(tokens=batch.tokens, groups=batch.groups,
                                                sha256=result['basis_sha256']))
    report = dict(rank=rank, threads=threads, optimized=optimized, elapsed_s=elapsed, matrix_s=matrix,
                  draw_s=sample_s, repeat_s=repeat, peak=torch.npu.max_memory_allocated(),
                  digest=digest(result), events=events)
    publish(folder/f'timing_{rank}.json', report)
    print('DONE', rank, elapsed, matrix, digest(result), flush=True)
    if optimized:
        release_buckets(model)
        for capture in bank.graphs.values():
            capture.graph.reset()
    release_sampler(frozen)
    release_sampler(model)


if __name__ == '__main__':
    if '--after' in sys.argv:
        from check_series import wait_for
        wait_for(sys.argv[sys.argv.index('--after')+1])
    folder = ROOT/sys.argv[1]
    folder.mkdir(exist_ok=False)
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(2)
    threads = [int(x) for x in sys.argv[3:5]]
    if threads != [6, 6]:
        raise ValueError("Keep the reference's six CPU threads per process")
    candidate = 0 if '--reverse' in sys.argv else 1
    jobs = [ctx.Process(target=run, args=(folder, sys.argv[2], i, threads[i], i == candidate,
                                         barrier, '--detailed' in sys.argv)) for i in (0, 1)]
    for p in jobs:
        p.start()
    try:
        while any(p.is_alive() for p in jobs):
            if any(p.exitcode not in (None, 0) for p in jobs):
                raise RuntimeError('Worker failed')
            for p in jobs:
                p.join(timeout=2)
        if any(p.exitcode for p in jobs):
            raise RuntimeError('Worker exit code')
    finally:
        for p in jobs:
            if p.is_alive():
                p.terminate()
            p.join(15)
    rows = [json.loads((folder/f'timing_{rank}.json').read_bytes()) for rank in (0, 1)]
    if rows[0]['digest'] != rows[1]['digest']:
        raise RuntimeError('Full diagnostic mismatch')
    result = dict(reference=1-candidate, candidate=candidate, digest=rows[0]['digest'],
                  ratio=rows[1-candidate]['elapsed_s'] / rows[candidate]['elapsed_s'])
    with (folder/'result.json').open('x') as output:
        json.dump(result, output)
    print('VERIFIED', result, flush=True)
