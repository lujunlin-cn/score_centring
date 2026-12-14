"""Run one independent two-card slice of the six-card topology on author_smoke."""
from pathlib import Path
import sys
import time

from runtime11 import SEEDS, digest, dual, draw, publish, release_sampler
from smoke11 import prepare


def run(folder, slot, strict):
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from train11 import ARMS, _learner, _accumulate, _model_receipt, training_device
    if not dual():
        raise ValueError('Requires two exclusive device roles per seed')
    torch.use_deterministic_algorithms(strict)
    base, prompt, _, sampler, tokenizer, valid = prepare(slot)
    seed = SEEDS[slot]
    learners = {arm: _learner(training_device(arm)) for arm in ARMS}
    if _model_receipt(learners['A']) != _model_receipt(learners['B']):
        raise ValueError('Initial learner weights or SGD identity differ')
    def group(i):
        torch.npu.set_device(0)
        row = dict(base, semantic_id=digest([base['semantic_id'], 'smoke', i]))
        return draw(sampler, tokenizer, valid, row, prompt, seed, 'train')
    trace, parts = group(0)
    publish(folder/f'trace_{slot}.json', trace)
    if not any(trace['advantages']):
        raise ValueError('Need a mixed real training group')
    print('DRAW', seed, trace['valid_tokens'], flush=True)
    def arm_grad(arm):
        from recovery_gate import tensor_digest
        torch.npu.set_device(training_device(arm))
        before = time.monotonic()
        gradients = {}
        _accumulate(learners[arm], trace, parts, arm, gradients)
        elapsed = time.monotonic()-before
        if len(gradients) != 310:
            raise ValueError('Missing parameter gradients')
        return dict(gradient=tensor_digest(gradients), seconds=elapsed,
                    parameters=sum(g.numel() for g in gradients.values()))
    started = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        prefetch = pool.submit(group, 1)
        other = pool.submit(arm_grad, 'B')
        result = {'A': arm_grad('A'), 'B': other.result()}
        subsequent, _ = prefetch.result()
    elapsed = time.time()-started
    release_sampler(sampler)
    publish(folder/f'proof_{slot}.json', dict(strict=strict, seed=seed, arms=result,
            next_q=subsequent['q_sha256'], seconds=elapsed, started=started,
            peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0,1)]))
    print('DUAL', seed, elapsed, result, flush=True)


if __name__ == '__main__':
    if sys.argv[2] == '0':
        run(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])))
