"""Fixed engineering self-sampling clocks on author_smoke, using the real decoder."""
from pathlib import Path
import sys
import time

from runtime11 import SEEDS, digest, draw, publish, read
from smoke11 import prepare


def main(folder, slot, label, source=None):
    import torch
    base, prompt, pins, sampler, tokenizer, valid = prepare(slot)
    seed = SEEDS[slot]
    output = folder/str(seed)
    output.mkdir(exist_ok=True)
    if label == 'initial':
        policy = sampler
        weight = pins['weights_sha256']
    else:
        from train11 import restore_arm
        if label not in ('A2', 'B2'):
            raise ValueError('Unknown engineering arm')
        case = source/str(seed)
        identity = read(case/'training_identity.json')['identity']
        if identity.get('engineering') is not True:
            raise ValueError('Engineering weights only')
        policy = restore_arm(case, identity, seed, label[0], 2)
        policy.requires_grad_(False)
        weight = read(case/'checkpoints/step_02.json')['arms'][label[0]]['sha256']
    torch.npu.set_device(next(policy.parameters()).device.index)
    summary = dict(seed=seed, label=label, weight=weight, count=32, started=time.time(), seconds=[])
    for i in range(32):
        started = time.perf_counter()
        row = dict(base, semantic_id=digest(['engineering_eval', base['semantic_id'], i]))
        trace, parts = draw(policy, tokenizer, valid, row, prompt, seed, 'eval')
        del parts
        publish(output/label/f'{i:02d}.json', trace)
        elapsed = time.perf_counter()-started
        summary['seconds'].append(elapsed)
        print('EVAL', seed, label, i, elapsed, trace['valid_tokens'], flush=True)
    summary['ended'] = time.time()
    publish(output/f'eval_{label}.json', summary)


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]), ('initial', 'A2', 'B2')[int(sys.argv[3])],
         Path(sys.argv[4]) if len(sys.argv)>4 else None)
