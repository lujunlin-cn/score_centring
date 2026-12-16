"""Read an already sealed checkpoint without acquiring the training writer lock."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from checkpoints import Checkpoints, digest, file_hash, read, publish
from policy_storage import Policy
from probe import ROOT

STORE = Path('/root/work/filestorage/ckpt/exp003/engineering-opt2-20261215')


def compare(model, name):
    case = STORE/model/name/'seeds/2026121401'
    data = read(case/'policy.json')
    policy = Policy.for_model(model, name, 2026121401, data['execution_sha256'],
                              ranks=data['ranks'], milestones=data['milestones'])
    folder = case/'steps/000001'
    manifest = read(folder/'manifest.json')
    seal = file_hash(folder/'manifest.json')
    if (read(folder/'seal.json') != seal or read(case/'head_000001.json') != seal
            or policy.identity() != data or any(manifest[k] != v for k, v in data.items())
            or digest(manifest) != seal):
        raise ValueError('Unrecognized checkpoint identity')
    modes = [1, 2] if policy.ranks == 1 else [1, 2, 4, 8]
    rows = []
    for workers in modes + modes[::-1]:
        store = Checkpoints(STORE, policy, hash_workers=workers)
        start = perf_counter()
        files = store._hashes(folder, ['trace.json', *store.shards])
        elapsed = perf_counter() - start
        if files != manifest['files']:
            raise ValueError('Checkpoint contents changed')
        row = dict(workers=workers, seconds=elapsed, bytes=sum(x['bytes'] for x in files))
        rows.append(row)
        print('HASH', name, row, flush=True)
    return dict(model=model, name=name, seal=seal, times=rows,
                median_s={str(n): median(r['seconds'] for r in rows if r['workers'] == n) for n in modes})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--small', default='step02opt')
    parser.add_argument('--large')
    parser.add_argument('--after')
    args = parser.parse_args()
    if args.after:
        from check_series import wait_for
        wait_for(args.after)
    path = ROOT / args.run
    path.mkdir(exist_ok=False)
    publish(path/'small.json', compare('1.7B', args.small))
    if args.large:
        publish(path/'large.json', compare('14B', args.large))
