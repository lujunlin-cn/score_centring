"""Three synchronous timing streams on author_smoke and restored engineering weights."""
import argparse
from pathlib import Path
import time

from runtime11 import SEEDS, MODEL, check_time, digest, draw, publish, read
from smoke11 import prepare


def synchronize(folder, key, seed):
    barrier = folder/'barrier'/key
    publish(barrier/f'{seed}.json', dict(ready=time.time()))
    while not all((barrier/f'{s}.json').exists() for s in SEEDS):
        check_time()
        time.sleep(.1)


def _evidence(result, trace, seed, *, paired=None):
    import stats11
    result.update(trace_sha256=digest(trace), truncated=[item['truncated'] for item in trace['outcomes']])
    stats11.verify_diagnostic(result, seed, initial=paired is not None)
    if paired is not None:
        stats11.verify_pair(paired, result, seed)


def main(folder, slot, source, *, single=False):
    import torch
    import gram11
    from worker11 import _verify_trace
    from policy import load
    from train11 import restore_arm
    base, prompt, _, sampler, tokenizer, valid = prepare(slot)
    seed = SEEDS[slot]
    case = source / str(seed)
    identity = read(case/'training_identity.json')['identity']
    if not identity['engineering'] or read(case/'result_2.json')['resumed_from'] != 1:
        raise ValueError('Missing paired restart')
    out = folder/str(seed)
    out.mkdir(parents=True)
    sampler_device = next(sampler.parameters()).device
    if str(sampler_device) != 'npu:0':
        raise ValueError('Unexpected probe sampler device')

    def sample(row):
        torch.npu.set_device(sampler_device.index)
        trace, parts = draw(sampler, tokenizer, valid, row, prompt, seed, 'probe')
        _verify_trace(trace, row, prompt, seed, 'probe', tokenizer, valid, device=sampler_device)
        return trace, parts

    learner = restore_arm(case, identity, seed, 'A', 2)
    initial = load(MODEL, 1, learner=False)
    original = load(MODEL, 1, learner=True)
    cache = gram11.FrozenLogits(initial)
    parallel = gram11.parallel_replay(learner, initial, case, identity, seed, 2)
    original_parallel = parallel.original(original, initial) if parallel is not None else None
    batch = gram11.BatchAccumulator(verify=True)
    timings = []
    for i in range(1 if single else 8):
        row = dict(base, semantic_id=digest(['engineering_probe', base['semantic_id'], i]))
        if not single:
            synchronize(folder, f'group_{i}', seed)
        started = time.time()
        trace, parts = sample(row)
        sampling = time.time()-started
        publish(out/f'trace_{i}.json', trace)
        print('DRAW', seed, i, sampling, trace['valid_tokens'], trace['rewards'], flush=True)
        detail = i < 2
        torch.npu.set_device(next(learner.parameters()).device.index)
        clocks = {}
        result = gram11.measure(learner, initial, trace, parts, seed=seed, detailed=detail, repeat=detail,
                                batch=batch, cache=cache, verify=True, parallel=parallel, timings=clocks)
        _evidence(result, trace, seed)
        publish(out/f'gram_{i}.json', result)
        if i == 7:
            publish(out/'batch.json', batch.result())
        ended = time.time()
        report = dict(index=i, detailed=detail, **clocks, started=started, ended=ended, seconds=ended-started,
                      sample_s=sampling, repeat_s=result['repeat_s'], gram_s=result['gram_s'],
                      valid_tokens=trace['valid_tokens'], cache_bytes=gram11.cache_totals(cache, parallel)[2])
        print('MEASURE', seed, report, flush=True)
        del parts
        if detail:
            if not single:
                synchronize(folder, f'initial_{i}', seed)
            report['initial_start'] = time.time()
            replay, parts = sample(row)
            if digest(trace) != digest(replay):
                raise ValueError('Diagnostic RNG or probability replay failed')
            torch.npu.set_device(next(original.parameters()).device.index)
            baseline = gram11.measure(original, initial, replay, parts, seed=seed, detailed=True,
                                      repeat=False, cache=cache, verify=True, parallel=original_parallel)
            _evidence(baseline, replay, seed, paired=result)
            publish(out/f'initial_{i}.json', baseline)
            report['initial_end'] = time.time()
            report['initial_s'] = report['initial_end']-report['initial_start']
            if gram11.cache_totals(cache, parallel)[0] != (i+1)*4:
                raise ValueError('Initial cache did not hit')
            del parts
        timings.append(report)
        publish(out/f'timing_{i}.json', report)
    if single:
        # A standalone single-prompt check never produces a full qualification record.
        hits, misses, size = gram11.cache_totals(cache, parallel)
        if (hits, misses) != (4, 4):
            raise ValueError('Invalid engineering slice cache receipts')
        publish(out/'slice.json', dict(seed=seed, rows=timings, cache_hits=hits, cache_bytes=size,
                                       dual_replay=parallel is not None,
                                       peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)]))
        return
    # Validate all other cached keys and their checksums after re-generating their behavior.
    from paired_distributions import CHUNK
    for i in range(2,8):
        row = dict(base, semantic_id=digest(['engineering_probe', base['semantic_id'], i]))
        trace, parts = sample(row)
        if digest(trace) != digest(read(out/f'trace_{i}.json')):
            raise ValueError('Changed normalized q or sampling state')
        for index, (ids, _, _) in enumerate(parts):
            target, owner = cache, initial
            if parallel is not None and index % 2:
                target, owner = parallel.cache, parallel.frozen
            _, saved = target.lookup(owner, torch.tensor([prompt, prompt]), ids)
            if saved is None or len(saved) != (len(ids)+CHUNK-1)//CHUNK:
                raise ValueError('Incomplete cached batch')
            for block in saved:
                target.unpack(block, 'cpu')
        del parts
    hits, misses, size = gram11.cache_totals(cache, parallel)
    if hits != 32 or misses != 32:
        raise ValueError('Missing cache checks')
    if not all(any(read(out/f'{kind}_{i}.json')['verification']['tolerance'] > 0 for i in range(2))
               for kind in ('gram','initial')):
        raise ValueError('Missing mixed engineering control')
    publish(out/'summary.json', dict(seed=seed, rows=timings, cache_hits=hits, cache_bytes=size,
                                     dual_replay=parallel is not None,
                                     peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0,1)]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('slot', type=int, choices=range(len(SEEDS)))
    parser.add_argument('phase', type=int, choices=(0,))
    parser.add_argument('source', type=Path)
    parser.add_argument('--slice', action='store_true', help='One paired diagnostic without cross-seed barriers')
    args = parser.parse_args()
    main(args.folder, args.slot, args.source, single=args.slice)
