"""Isolate host reductions from model VJPs, using one real 1.7B tensor per row."""
import sys
import time
from pathlib import Path
from statistics import median
from concurrent.futures import ThreadPoolExecutor

from probe import ROOT, initialize


def compare(folder, source):
    from runtime11 import publish
    import torch
    import gram11
    from probe_paired_step import scoped
    import numpy as np
    import platform
    import os
    source = Path('/root/work/filestorage/ckpt/exp003/engineering-opt2-20261215/1.7B') / source
    master = torch.load(source/'seeds/2026121401/steps/000001/A_000.pt',
                        map_location='cpu', weights_only=True, mmap=True)['master']
    name = 'model.embed_tokens.weight'
    # Eight disjoint, ordered slices from the real engineering FP32 master.
    vectors = [[v.contiguous()] for v in master[name].flatten().chunk(8)]
    rewards = [0,1,0,1,1,0,1,0]
    torch.set_num_threads(6)
    setup = dict(cpu=platform.machine(), affinity=sorted(os.sched_getaffinity(0)),
                 config=torch.__config__.parallel_info(), parameters=sum(v[0].numel() for v in vectors))
    publish(folder/'config.json', setup)
    expected = gram11.gram_matrix(vectors)
    modes = [(6,262144),(1,262144),(2,262144),(4,262144),(1,65536),(2,65536),(4,65536),
             (6,65536),(1,1048576),(4,1048576)]
    measurements = []
    for i, (threads, block) in enumerate(modes):
        torch.set_num_threads(threads)
        tiles = scoped(gram11._tiles, BLOCK=block)
        matrix = scoped(gram11.gram_matrix, _tiles=tiles)
        check = scoped(gram11._verification, _tiles=tiles)
        start = time.perf_counter()
        actual = matrix(vectors)
        gram_s = time.perf_counter()-start
        start = time.perf_counter()
        direct = check(vectors, actual, rewards)
        check_s = time.perf_counter()-start
        row = dict(threads=threads, block=block, gram_s=gram_s, check_s=check_s, direct=direct,
                   identical=np.array_equal(actual,expected), max_abs=float(np.max(np.abs(actual-expected))))
        publish(folder/f'row_{i}.json', row)
        print('CPU', i, threads, block, gram_s, check_s, row['identical'], row['max_abs'], flush=True)
        measurements.append(row)
    publish(folder/'summary.json', measurements)


if __name__ == '__main__':
    dest = ROOT/sys.argv[1]
    initialize(dest)
    compare(dest, sys.argv[2])
