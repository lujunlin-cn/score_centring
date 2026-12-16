"""Compare independent reference and optimized full-parameter Gram on three updated learners."""
import argparse
import re

from probe import ROOT
from six17 import inventory, phase


def pair_result(folder, reference, detailed):
    from runtime11 import digest, read
    expected = read(folder/'trace.json')
    for stream in expected['rng']['streams']:
        stream['device'] = 'npu:1'
    if expected != read(folder/'other_trace.json'):
        raise ValueError('Inconsistent independent sampler replay')
    timings = [read(folder/f'timing_{rank}.json') for rank in (0, 1)]
    for rank, timing in enumerate(timings):
        info = read(folder/f'rank_{rank}'/'environment.json')
        if info['visible'] != reference['pair'] or info['seed'] != reference['seed']:
            raise ValueError('Incorrect device or seed identity')
        gram = read(folder/f'gram_{rank}.json')
        if (gram['rewards'] != expected['rewards'] or sum(gram['lengths']) != expected['valid_tokens']
                or gram['semantic_id'] != expected['semantic_id'] or not gram['verification']['zero_control']):
            raise ValueError('Incomplete or mismatched diagnostic')
        if detailed:
            gram['basis_sha256'] = read(folder/f'basis_{rank}.json')['sha256']
        if (timing['digest'] != digest(gram) or timing['rank'] != rank
                or timing['optimized'] != bool(rank)):
            raise ValueError('Changed timing or output digest')
    if timings[0]['digest'] != timings[1]['digest']:
        raise ValueError('Reference and optimized results differ')
    return dict(seed=reference['seed'], pair=reference['pair'], source=reference['run'],
                valid_tokens=expected['valid_tokens'], q_sha256=expected['q_sha256'],
                digest=timings[0]['digest'], ratio=timings[0]['elapsed_s']/timings[1]['elapsed_s'],
                max_abs=max(t['max_numerical_error'] for t in gram['trajectories']),
                peak_bytes=[t['peak'] for t in timings], seconds=[t['elapsed_s'] for t in timings])


def main(label, source, detailed):
    info = inventory()
    from runtime11 import publish, read
    inputs = read(ROOT/source/'result.json')['pairs']
    commands = []
    for i, (entry, seed, pair) in enumerate(zip(inputs, info['seeds'], info['pairs'], strict=True)):
        run = f'{source}-s{i}'
        model = read(ROOT/run/'result.json')
        if (entry['run'] != run or entry['seed'] != seed or entry['pair'] != pair
                or entry['restore']['run'] != run or entry['restore']['groups'] != 8
                or entry['updates'] != model['updates'] or entry['checkpoint'] != model['checkpoint']):
            raise ValueError('Mismatched update or restoration receipt')
        args = ['gram_timing.py', f'{label}-s{i}', run, '6', '6']
        if detailed:
            args.append('--detailed')
        commands.append(args)
    folder = ROOT/label
    folder.mkdir(exist_ok=False)
    publish(folder/'run_manifest.json', dict(info, source_run=source, detailed=detailed))
    wall = phase(folder, 'gram', info['pairs'], commands)
    rows = [pair_result(ROOT/command[1], entry, detailed)
            for command, entry in zip(commands, inputs, strict=True)]
    publish(folder/'result.json', dict(pairs=rows, gram_wall_s=wall, detailed=detailed))
    print('VERIFIED', folder/'result.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('source')
    parser.add_argument('--detailed', action='store_true')
    arg = parser.parse_args()
    if not all(re.fullmatch('[a-z][a-z0-9-]{1,39}', s) for s in (arg.label, arg.source)):
        parser.error('Expected lowercase engineering names')
    main(arg.label, arg.source, arg.detailed)
