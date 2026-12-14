"""Compare the v0.6 diagnostic kernels on the archived width-two author_smoke trace.

Place beside fast_diagnostics.py and probe_block_reference.py on the probe host.
The paired outputs contain timings and all site statistics, not model parameters.
"""
import argparse
import json
from pathlib import Path
import socket
import sys
import time

from probe_block_reference import GATE, bind, checksum, smoke


def paired(output, node, length, device):
    import torch
    import diagnostics
    import fast_diagnostics as candidate
    from build_data import record
    from kv_replay import prefix_replay
    from parallel_sampling import hashes, replay
    from policy import load

    def measure(fn, *args):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        start = time.monotonic()
        result = fn(*args)
        torch.npu.synchronize()
        elapsed = time.monotonic() - start
        return result, dict(seconds=elapsed, peak_bytes=torch.npu.max_memory_allocated(0))

    identity, model, prompt, tokens, _ = smoke(node, 'A')
    name = identity['model']
    parity = GATE / 'parity/merged'
    if length < 32:
        expected = json.loads((parity / f'{name}_2.json').read_bytes())['short_q'][str(length)]
    else:
        expected, = [r['q_sha256'] for r in json.loads((parity / 'summary.json').read_bytes())
                     if (r['model'], r['batch'], r['length']) == (name, 2, length)]
    metadata = dict(host=socket.gethostname(), device=device, source=identity, length=length,
                    q_sha256=expected, command=sys.argv, version=torch.__version__,
                    code={Path(path).name: checksum(Path(path)) for path in
                          (__file__, candidate.__file__, diagnostics.__file__, sys.modules['probe_block_reference'].__file__)})
    record(output / 'input.json', metadata)
    frozen = load(name, 0, learner=False)
    with torch.no_grad():
        ids, weights = replay(frozen, prompt, identity['seed'], length)
    if not torch.equal(ids, tokens[:length, :, 0].cpu()) or hashes(ids, weights)[length] != expected:
        raise ValueError('Frozen smoke trajectory or FP32 q mismatch')
    print('INPUT_VERIFIED', name, length, expected, flush=True)
    tokens, q = tokens[:length], weights.to(prompt.device)
    outputs = prefix_replay(model, prompt, tokens, q, None, 'B', trace=True)
    sites = [(length - 1, 0)]
    args = frozen, model, prompt, tokens, q, outputs, sites, True
    (values, saved), timing = measure(diagnostics.distributions, *args)
    record(output / 'reference_distribution.json', dict(**timing, rows=values.tolist()))
    for stage in ('capture', 'reuse'):
        (actual, measured), clock = measure(candidate.distributions, *args)
        equal = (torch.equal(actual, values) and measured.keys() == saved.keys() and
                 all(torch.equal(a, b) for key in saved
                     for a, b in zip(saved[key], measured[key], strict=True)))
        record(output / f'{stage}_distribution.json', dict(**clock, equal=equal, rows=actual.tolist()))
        print('DISTRIBUTIONS', stage, timing, clock, equal, flush=True)
        if not equal:
            raise RuntimeError('Changed distribution or replay error on the frozen trace')
    t, lane = sites[0]
    p0, p, other = saved[t, lane]
    args = (outputs[t][1][lane], q[t, lane], p0, p, tuple(model.parameters()),
            t, 1, outputs[t][0][lane], other)
    reference, first = measure(diagnostics.local_point, *args)
    record(output / 'reference_site.json', dict(**first, site=reference))
    actual, second = measure(candidate.local_point, *args)
    record(output / 'candidate_site.json', dict(**second, site=actual, equal=actual == reference))
    print('LOCAL_POINT', first, second, actual == reference, flush=True)
    if actual != reference:
        raise RuntimeError('Changed conditional parameter statistic on the frozen trace')
    result = dict(engineering_only=True, length=length, model=name, position=t,
                  distribution_speedup=timing['seconds'] / clock['seconds'],
                  site_speedup=first['seconds'] / second['seconds'],
                  sources={p.name: checksum(p) for p in sorted(output.iterdir())})
    record(output / 'paired.json', result)
    print('PAIRED_SMOKE', result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--length', type=int, choices=(3, 8, 32, 128), default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, 'A')
    output.mkdir()
    paired(output, node, args.length, args.device)


if __name__ == '__main__':
    main()
