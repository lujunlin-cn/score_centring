"""Identify 14B forward-layout differences on fixed smoke tokens, without weight changes."""
import sys
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from probe import ROOT, initialize
from sampler14 import model


def run(rank, folder):
    import torch
    from runtime11 import read, publish
    from probe_exact_forward import capture, compare
    from policy import probabilities
    from wide_replay import forward_caps
    from exact_forward import decode_layout
    from input_shapes import PROJECTIONS
    from hashlib import sha256
    torch.npu.set_device(rank)
    net = model().to(f'npu:{rank}').requires_grad_(False)
    trace = read(ROOT/'sample14a/trace.json')
    prompt = torch.tensor([trace['prompt']]*2,device=f'npu:{rank}')
    ids = torch.tensor([out['tokens'][:65] for out in trace['outcomes'][:2]],device=prompt.device).T.contiguous()
    with torch.no_grad():
        duration, ref, activations = capture(net,prompt,ids,1,probabilities)
        print('TRACE',rank,len(activations),duration,sha256(ref.tobytes()).hexdigest(),flush=True)
        layout = [('down8_mean',32),('all8_mean',32),('down8_mean',8),('mean',16),
                  ('mean',8),('down8_mean',16),('mean',4),('mean',32)]
        for variant, cap in layout[rank::2]:
            with decode_layout(net,variant), forward_caps(net,PROJECTIONS,cap):
                elapsed,q,current=capture(net,prompt,ids,64,probabilities)
            changes=compare(activations,current)
            delta=abs(q-ref).max(axis=(1,2)).tolist()
            info=dict(rank=rank,variant=variant,cap=cap,total_s=elapsed,reference_s=duration,
                      changes=changes,per_token=delta,reference=sha256(ref.tobytes()).hexdigest(),
                      measured=sha256(q.tobytes()).hexdigest(),max_error=max(delta))
            publish(folder/f'{variant}_{cap}.json',info)
            print('DIAG',variant,cap,len(changes),max(delta),changes[:1],flush=True)
            del q,current


if __name__=='__main__':
    folder=ROOT/sys.argv[1]
    initialize(folder)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run,i,folder) for i in (0,1)]
        for job in jobs:
            job.result()
