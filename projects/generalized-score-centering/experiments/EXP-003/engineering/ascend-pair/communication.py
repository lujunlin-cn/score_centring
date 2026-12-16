"""Two-rank HCCL test for the hidden states and the layer shards of Qwen3-14B."""
from datetime import timedelta
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from probe import ROOT


def run(folder, rank):
    import torch
    import torch.distributed as dist
    import torch_npu
    torch.npu.set_device(rank)
    device = torch.device('npu', rank)
    dist.init_process_group(backend='hccl', timeout=timedelta(seconds=120))
    if dist.get_world_size() != 2:
        raise ValueError('This probe uses only two local devices')
    try:
        configs = [('hidden', (2, n, 5120)) for n in (1, 32, 128, 1024)]
        configs += [('column', (17408 // 2, 5120)), ('layer', (165155968,))]
        reports = []
        for name, shape in configs:
            x = torch.full(shape, 1+rank, dtype=torch.bfloat16, device=device)
            y = x.new_empty((2 * shape[0], *shape[1:]))
            target = x.numel() * x.element_size()
            for operation in (('send_recv', 'all_reduce') if name=='hidden' else ('all_gather',)):
                samples = []
                for iteration in range(25):
                    x.fill_(rank+1)
                    dist.barrier()
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    if operation == 'send_recv':
                        if rank:
                            dist.recv(x, src=0)
                        else:
                            dist.send(x, dst=1)
                    elif operation == 'all_reduce':
                        dist.all_reduce(x)
                    else:
                        dist.all_gather_into_tensor(y, x)
                    torch.npu.synchronize()
                    elapsed = time.perf_counter()-start
                    if iteration >= 5:
                        samples.append(elapsed)
                    if iteration in (0, 24):
                        if operation == 'all_gather':
                            a,b = y.chunk(2)
                            if not (a.eq(1).all().item() and b.eq(2).all().item()):
                                raise RuntimeError('AllGather data mismatch')
                        elif not x.eq(3 if operation == 'all_reduce' else 1).all().item():
                            raise RuntimeError('Collective data mismatch')
                reports.append(dict(name=name, shape=shape, dtype='bf16', op=operation, rank=rank,
                                    bytes_per_input=target, samples_s=samples, p50_s=median(samples),
                                    p95_s=sorted(samples)[18], effective_gbs=target/median(samples)/1e9))
                if rank == 0:
                    print('HCCL', operation, shape, median(samples), flush=True)
            del x,y
        with (folder/f'rank_{rank}.json').open('x') as f:
            json.dump(reports, f)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    folder = ROOT/sys.argv[1]
    if 'LOCAL_RANK' in os.environ:
        run(folder, int(os.environ['LOCAL_RANK']))
    else:
        folder.mkdir(exist_ok=False)
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nproc-per-node=2', __file__, sys.argv[1]], check=True, timeout=520)
