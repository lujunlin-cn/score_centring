"""Check actual accelerated trajectories and per-response prefix references."""
from pathlib import Path
import sys
import time

from runtime11 import MODEL, SEEDS, digest, draw, publish
from smoke11 import prepare


def run(folder, slot):
    import torch
    from policy import load
    from equivalence11 import verify_pair
    from train11 import _learner
    started = time.time()
    seed = SEEDS[slot]
    base, prompt, _, sampler, tokenizer, valid = prepare(slot)
    row = dict(base, semantic_id=digest(['engineering_probe', base['semantic_id'], 0]))
    trace, parts = draw(sampler, tokenizer, valid, row, prompt, seed, 'probe')
    publish(folder/f'trace_{slot}.json', trace)
    print('DRAW', seed, trace['valid_tokens'], flush=True)
    initial = load(MODEL, 1, learner=False)
    learner = _learner()
    master = list(learner.master.values())
    optimized = learner.optimizer.param_groups[0]['params']
    if ([k for k, _ in learner.model.named_parameters()] != list(learner.master)
            or any(a is not b for a,b in zip(master, optimized, strict=True))
            or len({p.data_ptr() for p in master}) != 310):
        raise ValueError('Inconsistent master or SGD indexing')
    proof = verify_pair(learner.model, initial, trace, parts)
    proof.update(seed=seed, parameters=sum(p.numel() for p in master), master_sgd_slots=len(master),
                 started=started, ended=time.time(), peak_bytes=torch.npu.max_memory_allocated(1))
    publish(folder/f'short_{slot}.json', proof)
    print('REFERENCE', seed, proof['replay'], flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), int(sys.argv[2]))
