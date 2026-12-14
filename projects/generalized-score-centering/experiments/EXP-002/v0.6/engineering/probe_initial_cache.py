"""Compare real g02 logits, q, FP64 metrics and independent replay under cache hits."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
import time

from probe_block_reference import GATE, bind, checksum, smoke


def probe(initial, model, prefix, ids, q, site, *, save):
    import torch
    import fast_diagnostics
    from initial_cache import InitialCache, _add, reference_distributions
    from policy import incremental
    cache = InitialCache(initial)
    device = prefix.device
    npu = device.type == 'npu'
    digest = hashlib.sha256()
    outputs = []
    history = None
    with torch.no_grad():
        for pos in range(len(ids)):
            logits, history = incremental(model, prefix if pos == 0 else ids[pos-1], history)
            outputs.append((None, logits))
    del history

    def reference(**kwargs):
        result = initial(**kwargs)
        if result.logits.dtype != torch.bfloat16:
            raise RuntimeError('Frozen initial logits are not BF16')
        _add(digest, result.logits)
        return result

    def measure(key, method, args):
        if npu:
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(device.index)
        start = time.perf_counter()
        values, vectors = method(*args)
        if npu:
            torch.npu.synchronize()
        timing = dict(seconds=time.perf_counter()-start, peak_bytes=torch.npu.max_memory_allocated(device.index) if npu else None)
        print('MEASURED', key, timing, flush=True)
        return values, vectors, timing

    summary = {}
    for phase, sites in [('no_sites', []), ('site', [site])]:
        tail = model, prefix, ids, q, outputs, sites, True
        digest = hashlib.sha256()
        original, observed, clock = measure('reference_'+phase, reference_distributions, (reference, *tail))
        results = {'reference': clock}
        methods = [('graph', fast_diagnostics.distributions), ('cache', cache.distributions),
                   ('reuse', cache.distributions)]
        for stage, method in methods:
            values, saved, stats = measure(stage+'_'+phase, method, (initial, *tail))
            if not torch.equal(values, original) or set(saved) != set(observed):
                raise RuntimeError(f'Changed distribution diagnostics {phase} {stage}')
            for key, triple in saved.items():
                if not all(torch.equal(a.view(torch.int32), b.view(torch.int32))
                           for a, b in zip(triple, observed[key], strict=True)):
                    raise RuntimeError(f'Changed site {key}')
            if stage != 'graph':
                entry, = cache.entries.values()
                if entry.digest != digest.hexdigest():
                    raise RuntimeError('Cached initial logits differ from the original full logits')
                stats.update(misses=cache.misses, hits=cache.hits, bytes=cache.size_bytes,
                             original_sha256=digest.hexdigest(), decoded_sha256=entry.digest)
            results[stage] = stats
        results['reuse_speedup_over_graph'] = results['graph']['seconds']/results['reuse']['seconds']
        save(phase, results)
        summary[phase] = results
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, required=True, choices=(2, 3))
    parser.add_argument('--length', type=int, default=32, choices=(32, 128, 512, 1024))
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, 'A')
    output.mkdir()
    import torch
    import diagnostics
    import initial_cache
    from build_data import record
    from parallel_sampling import hashes, replay
    from policy import load
    identity, model, prompt, tokens, _ = smoke(node, 'A')
    rows = json.loads((GATE/'parity/merged/summary.json').read_bytes())
    expected, = [row['q_sha256'] for row in rows if (row['model'], row['batch'], row['length']) ==
                 (identity['model'], 2, args.length)]
    modules = ('initial_cache', 'fast_diagnostics', 'diagnostics', 'graph_sampling', 'parallel_sampling',
               'policy', 'probe_block_reference')
    files = [Path(__file__), *(Path(sys.modules[name].__file__) for name in modules)]
    record(output/'input.json', dict(identity=identity, q_sha256=expected, host=socket.gethostname(),
           command=sys.argv, length=args.length, files={p.name: checksum(p) for p in files}))
    initial = load(identity['model'], 0, learner=False)
    with torch.no_grad():
        ids, q = replay(initial, prompt, identity['seed'], args.length)
        if not torch.equal(ids, tokens[:args.length, :, 0].cpu()) or hashes(ids, q)[args.length] != expected:
            raise ValueError('Frozen g02 parity trace changed')
        site = (args.length - 1, 0)
        result = probe(initial, model, prompt, tokens[:args.length], q.to(prompt.device), site,
                       save=lambda label, values: record(output/f'{label}.json', values))
    print('COMPARED', {key: row['reuse_speedup_over_graph'] for key, row in result.items()}, flush=True)


if __name__ == '__main__':
    main()
