"""Compare actual Ascend reduction layouts at the original width-two decode shapes."""
from pathlib import Path
import json
import os
import sys
import time

os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
import torch
import torch_npu


def rows(data, width, mean):
    fn = torch.mean if mean else torch.sum
    return torch.cat([fn(x.contiguous(), -1, keepdim=True) for x in data.split(width, 1)], 1)


def diff(a, b):
    return torch.stack([(a != b).float().sum(), (a-b).abs().amax()])


def measure(device):
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(36215)
    print('CARD', device, torch.npu.get_device_name(device), flush=True)
    target = f'npu:{device}'
    report = []
    if device == 0:
        for shape, mean in [((2048,), True), ((2048,), False), ((16,128),False),
                            ((8,128),False), ((5120,),True), ((5120,),False), ((40,128),False)]:
            a = torch.randn((2,128,*shape), generator=generator)
            x = (a.square() if mean else a).to(target)
            ref = rows(x, 1, mean)
            for width in [2, 4, 8, 16, 32, 64, 128]:
                for layout in ('batch','time'):
                    other = rows(x, width, mean) if layout=='batch' else rows(x.transpose(0,1),2,mean).transpose(0,1)
                    report.append([list(shape), mean, width, layout, *diff(other, ref).tolist()])
                    if width != 128:
                        break
    else:
        for src, dst in [(2048,2048),(1024,2048),(6144,2048),(2048,6144),(151936,2048),
                         (5120,5120),(17408,5120),(1024,5120),(5120,17408)]:
            x = torch.randn((128,2,src), generator=generator, dtype=torch.bfloat16).to(target)
            w = torch.randn((src,dst), generator=generator, dtype=torch.bfloat16).to(target)
            def mm(width):
                return torch.cat([chunk.flatten(0,1) @ w for chunk in x.split(width)])
            ref = mm(4)
            for width in [4, 8, 16, 32, 64, 128]:
                probe = mm(width)
                val = diff(probe.float(),ref.float()).tolist()
                torch.npu.synchronize()
                start = time.perf_counter()
                for _ in range(8):
                    out = mm(width)
                torch.npu.synchronize()
                ms = (time.perf_counter()-start)*125
                report.append([src, dst, width, *val, round(ms,4)])
            del w, ref, x
    return report


if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    root = Path('/root/work/hajimi2026/gsc-opt2-20261215') / sys.argv[1]
    root.mkdir(exist_ok=False)
    with ThreadPoolExecutor(2) as pool:
        for device, result in enumerate(pool.map(measure, [0, 1])):
            (root / f'shapes_{device}.json').write_text(json.dumps(result))
            for r in result:
                print(r)
