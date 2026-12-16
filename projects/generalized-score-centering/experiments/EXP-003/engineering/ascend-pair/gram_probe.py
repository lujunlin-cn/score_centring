"""Compare full parameter-space diagnostics at identical learner and behavior weights.

Each rank owns its complete question. Alternate strategies on the two ranks.
The only question read belongs to author_smoke, independently keyed for diagnostics.
"""
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import multiprocessing as mp
import sys
import time

from probe import NAME, PARAMS, ROOT, initialize, smoke


def load_point(reference, device):
    import torch
    from checkpoints import file_hash, read
    from learner_state import load_rank
    from policy import load
    from recovery_gate import TrialLearner
    from train11 import _model_receipt
    result = read(ROOT/reference/'result.json')
    folder = Path(result['checkpoint'])
    head = folder.parents[1]/'head_000001.json'
    if file_hash(folder/'manifest.json') != read(head) or read(head) != read(folder/'seal.json'):
        raise ValueError('Changed checkpoint')
    manifest = read(folder/'manifest.json')
    weights = next(x for x in manifest['files'] if x['path'] == 'A_000.pt')
    if weights['sha256'] != file_hash(folder/'A_000.pt'):
        raise ValueError('Corrupt learner')
    learner = TrialLearner(load(NAME, device, learner=True))
    load_rank(folder, 'A', 0, learner.master, learner.optimizer)
    learner.project()
    if _model_receipt(learner) != result['updates']['A']['update']['state']:
        raise ValueError('Incorrect updated model')
    return learner.model


def measurement(fast):
    import gram11
    from probe_paired_step import scoped
    from fast_learner import replay
    if not fast:
        return gram11.measure
    optimized = SimpleNamespace(replay=partial(replay, tail=True, vector_b=True))
    pair = scoped(gram11._pair, accelerated_learner=optimized)
    # The reference caches the independent P0 logits between measurements.
    return scoped(gram11.measure, _pair=pair)


def rank_main(folder, reference, rank, barrier, detailed):
    initialize(folder/f'rank_{rank}')
    import torch
    from accelerated_learner import _graphs
    from gram11 import _warm_decoder
    from policy import load
    from runtime11 import SEEDS, draw, digest, publish, release_sampler
    torch.npu.set_device(rank)
    start = time.perf_counter()
    if rank == 0:
        inputs = smoke()
        base, prefix, _, sampler, tokenizer, valid = inputs
        row = dict(base, semantic_id=digest(['engineering_probe', base['semantic_id'], 0]))
        trace, parts = draw(sampler, tokenizer, valid, row, prefix, SEEDS[0], 'probe')
        release_sampler(sampler)
        publish(folder/'trace.json', trace)
        # One q copy per rank reconstructed from identical behavior in a separate process.
        del inputs, sampler
    else:
        from probe_paired_step import smoke_inputs, scoped
        from policy import DATA
        from transformers import AutoTokenizer
        from runtime11 import read
        import verl.utils.activation_offload
        base, prefix, _ = scoped(smoke_inputs, MODEL=NAME)(DATA)
        tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[NAME]['path'], local_files_only=True)
        valid = set(tokenizer.get_vocab().values())
        sampler = load(NAME, rank, learner=False)
        row = dict(base, semantic_id=digest(['engineering_probe', base['semantic_id'], 0]))
        trace, parts = draw(sampler, tokenizer, valid, row, prefix, SEEDS[0], 'probe')
        release_sampler(sampler)
        publish(folder/'other_trace.json', trace)
        del sampler
    arm = load_point(reference, rank)
    frozen = load(NAME, rank, learner=False)
    _graphs(arm, torch.device(f'npu:{rank}'))
    _warm_decoder(frozen, prefix, parts[0][0])
    if detailed:
        _warm_decoder(arm, prefix, parts[0][0])
    print('READY', rank, trace['valid_tokens'], [x[2] for x in parts], time.perf_counter()-start, flush=True)
    barrier.wait(timeout=500)
    from runtime11 import read
    expected = read(folder/'trace.json')
    # Logical generator devices differ between ranks. The complete state and samples must agree.
    if rank:
        for s in expected['rng']['streams']:
            s['device'] = 'npu:1'
    if trace != expected:
        raise ValueError('Different behavior or RNG')
    for trial, fast in enumerate([bool(rank), not bool(rank)]):
        torch.npu.reset_peak_memory_stats()
        compute = measurement(fast)
        barrier.wait(timeout=2400)
        t = time.perf_counter()
        result = compute(arm, frozen, trace, parts, seed=SEEDS[0], detailed=detailed, repeat=detailed,
                         batch=None, cache=None, verify=True, parallel=None, timings={})
        torch.npu.synchronize()
        elapsed = time.perf_counter()-t
        profile = dict(rank=rank, fast=fast, elapsed_s=elapsed, trial=trial, peak=torch.npu.max_memory_allocated(),
                       gram_s=result.pop('gram_s'), repeat_s=result.pop('repeat_s'),
                       elements=PARAMS, digest=digest(result))
        publish(folder/f'gram_{rank}_{trial}.json', result)
        publish(folder/f'timing_{rank}_{trial}.json', profile)
        print('GRAM', profile, flush=True)
        del result
    for model in (arm, frozen):
        release_sampler(model)


def main(folder, reference, detailed):
    folder.mkdir(exist_ok=False)
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(2)
    processes = [ctx.Process(target=rank_main, args=(folder, reference, rank, barrier, detailed))
                 for rank in range(2)]
    for p in processes:
        p.start()
    try:
        while any(p.is_alive() for p in processes):
            if any(p.exitcode not in (None, 0) for p in processes):
                raise RuntimeError('Diagnostic worker failed')
            for p in processes:
                p.join(timeout=1)
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError('Diagnostic rank exit error')
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(20)
    import json
    times = [json.loads(f.read_bytes()) for f in sorted(folder.glob('timing_*.json'))]
    if len(times) != 4 or len({x['digest'] for x in times}) != 1:
        raise ValueError('Full diagnostic result changed')
    ratio = sum(t['elapsed_s'] for t in times if not t['fast'])/sum(t['elapsed_s'] for t in times if t['fast'])
    with (folder/'result.json').open('x') as f:
        json.dump(dict(timings=times, ratio=ratio, detailed=detailed), f)
    print('VERIFIED', ratio, flush=True)


if __name__ == '__main__':
    main(ROOT/sys.argv[1], sys.argv[2], '--detailed' in sys.argv)
