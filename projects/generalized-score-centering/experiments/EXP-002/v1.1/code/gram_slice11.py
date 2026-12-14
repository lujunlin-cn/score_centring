"""Single independent pair of the six-card schedule. Reads one committed engineering case."""
from pathlib import Path
import sys
import time

from runtime11 import SEEDS, MODEL, digest, draw, publish, read, release_sampler
from smoke11 import prepare


def main(out, source):
    import torch
    import torch_npu
    import gram11
    from train11 import restore_arm
    from policy import load
    torch.use_deterministic_algorithms(True)
    base, prompt, _, sampler, tokenizer, valid = prepare(0)
    seed = SEEDS[0]
    case = source/str(seed)
    identity = read(case/'training_identity.json')['identity']
    if identity.get('engineering') is not True:
        raise ValueError('Engineering checkpoint required')
    learner = restore_arm(case, identity, seed, 'A', 1)
    initial = load(MODEL, 1, learner=False)
    parallel = gram11.parallel_replay(learner, initial, case, identity, seed, 1)
    cache = gram11.FrozenLogits(initial)
    for i in (0, 1):
        started = time.time()
        row = dict(base, semantic_id=digest(['engineering_probe', base['semantic_id'], i]))
        torch.npu.set_device(0)
        trace, parts = draw(sampler, tokenizer, valid, row, prompt, seed, 'probe')
        publish(out/f'trace_{i}.json', trace)
        print('DRAW', i, trace['valid_tokens'], flush=True)
        torch.npu.set_device(1)
        result = gram11.measure(learner, initial, trace, parts, seed=seed, detailed=bool(i), repeat=bool(i),
                                cache=cache, parallel=parallel, verify=True)
        result.update(started=started, ended=time.time(), trace_sha256=digest(trace),
                      truncated=[o['truncated'] for o in trace['outcomes']])
        publish(out/f'gram_{i}.json', result)
        print('MEASURE', i, result['ended']-started, result['verification'], flush=True)
        del parts
    release_sampler(sampler)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
