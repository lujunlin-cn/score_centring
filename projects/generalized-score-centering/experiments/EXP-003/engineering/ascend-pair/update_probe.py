"""Profile and compare real-width paired CPU SGD with shared staging of device gradients."""
import multiprocessing as mp
import os
import sys
import time

from probe import initialize, NAME, ROOT
from paired_step import learner_for, consume


def stages(learner, arm, gradients, *, reuse, tokens):
    import torch
    from recovery_gate import tensor_digest
    from train11 import _model_receipt
    index = int(arm == 'B')
    torch.npu.set_device(index)
    torch.npu.synchronize()
    clock = {'start': time.perf_counter()}

    def stamp(name):
        torch.npu.synchronize()
        clock[name] = time.perf_counter()

    if reuse:
        inputs = {key: g.detach().to('cpu', dtype=torch.float32, copy=True)
                  for key, g in gradients.items()}
    else:
        inputs = gradients
    stamp('stage')
    grad_sha = tensor_digest(inputs)
    stamp('grad_sha')
    with torch.no_grad():
        for key, master in learner.master.items():
            master.grad = inputs[key].to('cpu', dtype=torch.float32, copy=not reuse).div_(tokens)
        stamp('d2h_div')
        norm = torch.nn.utils.clip_grad_norm_(list(learner.master.values()), 1., error_if_nonfinite=True).item()
        stamp('norm')
        before = {name: master.detach().clone() for name, master in learner.master.items()}
        stamp('clones')
        learner.optimizer.step()
        learner.optimizer.zero_grad(set_to_none=True)
        stamp('sgd')
        squared_delta = 0.
        changed = 0
        for name, p in learner.model.named_parameters():
            value = learner.master[name]
            original = before.pop(name)
            squared_delta += (value-original).norm().item() ** 2
            changed += (original.to(p.dtype) != value.to(p.dtype)).sum().item()
        stamp('compare')
        learner.project()
        stamp('project')
    receipt = _model_receipt(learner)
    stamp('weights_sha')
    last = clock.pop('start')
    timed = {}
    for name, finish in clock.items():
        timed[name] = finish-last
        last = finish
    return dict(arm=arm, timing=timed, seconds=sum(timed.values()), state=receipt, grad=grad_sha,
                norm=norm, delta=squared_delta**.5, bf16_changes=changed)


def worker(rank, folder, barrier):
    initialize(folder / str(rank))
    import torch
    from policy import load
    from recovery_gate import TrialLearner
    from runtime11 import publish
    # A deterministic dense full-shape gradient, shared by all variants of the same arm.
    model = load(NAME, rank, learner=True)
    arm = 'AB'[rank]
    initial = {k: p.detach().cpu().float() for k,p in model.named_parameters()}
    gradients = {k: p.detach().float().mul_(256.) for k,p in model.named_parameters()}
    expected = None
    for i, (threads, concurrent, reuse) in enumerate([(6, True, False), (6, False, False),
                                                     (6, False, True), (6, True, True),
                                                     (6, True, True), (6, True, False)]):
        torch.set_num_threads(threads)
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_(initial[name])
        learner = TrialLearner(model)
        torch.npu.synchronize()
        barrier.wait(timeout=600)
        if not concurrent and rank == 1:
            barrier.wait(timeout=600)
        row = stages(learner, arm, gradients, reuse=reuse, tokens=25545)
        if not concurrent and rank == 0:
            barrier.wait(timeout=600)
        identity = {k:v for k,v in row.items() if k not in ('timing','seconds')}
        if expected is None:
            expected = identity
        row.update(index=i, threads=threads, concurrent=concurrent, reuse=reuse, equal=identity==expected)
        publish(folder / f'update_{rank}_{i}.json', row)
        print('STEP', i, arm, row['seconds'], row['timing'], row['equal'], flush=True)
        if not row['equal']:
            raise ValueError('Different SGD result')
        del learner


if __name__ == '__main__':
    folder = ROOT / sys.argv[1]
    folder.mkdir(exist_ok=False)
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(2)
    procs = [ctx.Process(target=worker, args=(i,folder,barrier)) for i in (0,1)]
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):
        if any(p.exitcode not in (None,0) for p in procs):
            barrier.abort()
        for p in procs:
            p.join(1)
    if any(p.exitcode for p in procs):
        raise RuntimeError('Update comparison failed')
