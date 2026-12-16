"""Crossover with no concurrent A/B work. Keep both direct and ordinary elapsed times."""
import argparse
import json
import multiprocessing as mp

from check_series import wait_for
from gram_timing import run
from probe import ROOT


def main(name, point):
    folder = ROOT/name
    folder.mkdir(exist_ok=False)
    ctx = mp.get_context('spawn')
    results = []
    for rank, optimized in ((0, False), (0, True), (1, True), (1, False)):
        target = folder/f'case_{rank}_{int(optimized)}'
        job = ctx.Process(target=run, args=(target, point, rank, 6, optimized, None, False))
        job.start()
        job.join()
        if job.exitcode != 0:
            raise RuntimeError(f'Isolated diagnostic failed: {rank} optimized={optimized}')
        record = json.loads((target/f'timing_{rank}.json').read_bytes())
        direct, = [e['seconds'] for e in record['events'] if e['stage'] == 'direct']
        record['ordinary_s'] = record['elapsed_s'] - direct
        results.append(record)
        if len({x['digest'] for x in results}) != 1:
            raise RuntimeError('Full result changed')
    with (folder/'result.json').open('x') as file:
        json.dump(results, file)
    for key in ('elapsed_s', 'ordinary_s'):
        speed = sum(r[key] for r in results if not r['optimized']) / sum(r[key] for r in results if r['optimized'])
        print('VERIFIED', key, speed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--point', default='step01opt')
    parser.add_argument('--after')
    args = parser.parse_args()
    if args.after:
        wait_for(args.after)
    main(args.name, args.point)
