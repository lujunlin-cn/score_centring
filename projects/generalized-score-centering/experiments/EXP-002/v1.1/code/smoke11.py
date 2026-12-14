"""Run only author_smoke. Provide identical sources.json files in two fresh roots.

For each slot 0, 1, 2, use its assigned NPU pair and a new process per command.
Run slots concurrently within each phase. Complete phase 1 before phase 2.

    python -B smoke11.py continuous SLOT 2 --continuous
    python -B smoke11.py restarted SLOT 1
    python -B smoke11.py restarted SLOT 2
    python -B compare11.py continuous restarted --output parity.json

To time strict determinism in isolation, add --deterministic to all three
smoke11.py commands in a new pair of roots. The setting is process-wide.
"""
import argparse
import os
from pathlib import Path
import uuid

from runtime11 import MODEL, SEEDS, digest, pair_for, publish, read, release_sampler


# One nonce per interpreter prevents a second call from standing in for a restart.
# The PID also distinguishes forked processes.
PROCESS = uuid.uuid4().hex


def prepare(slot):
    import torch
    import torch_npu
    import verl.utils.activation_offload
    from transformers import AutoTokenizer
    from policy import DATA, load
    from probe_paired_step import smoke_inputs
    row, prompt, pins = smoke_inputs(DATA)
    if torch.npu.device_count()!=2 or os.environ['EXP002_PAIR'] != pair_for(slot):
        raise RuntimeError('Unexpected NPU pair')
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[MODEL]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    return row, prompt, pins, load(MODEL, 0, learner=False), tokenizer, valid


def main(folder, slot, steps, *, continuous=False, deterministic=False):
    if slot not in range(len(SEEDS)) or steps not in (1, 2) or (continuous and steps != 2):
        raise ValueError('Expected slot 0, 1 or 2 and a two-step continuous or 1/2 restart run')
    seed = SEEDS[slot]
    case = Path(folder) / str(seed)
    process = f'{os.getpid()}-{PROCESS}'
    resumed = steps == 2 and not continuous
    previous = None
    if resumed:
        first = read(case / 'result_1.json')
        previous = digest(read(case / 'checkpoints/step_01.json'))
        if (first['seed'] != seed or first['steps'] != 1 or first['resumed_from'] != 0
                or first['last_index_sha256'] != previous or first['process'] == process):
            raise ValueError('Expected a completed first step from a separate process')
    elif (case / 'checkpoints/step_01.json').exists() or (case / 'result_1.json').exists():
        raise ValueError('Initial run requires a fresh case')
    if (case / 'checkpoints/step_02.json').exists() or (case / 'result_2.json').exists():
        raise ValueError('Second step already committed')

    import torch
    from train11 import train
    # A backward-only global switch could race the prefetching sampler thread.
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
    base, prompt, pins, sampler, tokenizer, valid = prepare(slot)
    identity = dict(engineering=True, model=MODEL, pins=pins, seed=seed, sources=read(case.parent / 'sources.json'),
                    smoke=dict(semantic_id=base['semantic_id'], torch=str(torch.__version__),
                               deterministic=torch.are_deterministic_algorithms_enabled(),
                               warn_only=torch.is_deterministic_algorithms_warn_only_enabled()))
    if deterministic and (not identity['smoke']['deterministic'] or identity['smoke']['warn_only']):
        raise RuntimeError('Could not activate strict deterministic algorithms')
    questions = [dict(base, semantic_id=digest([base['semantic_id'], 'smoke', i])) for i in range(16)]
    result = train(case, identity, seed, sampler, tokenizer, valid, questions, [prompt]*16, steps, engineering=True)
    release_sampler(sampler)
    if result['resumed_from'] != int(resumed) or not all(u['mixed_groups'] for u in result['updates']):
        raise ValueError('Engineering restart or mixed-group check failed')
    result.update(process=process, resumed_index_sha256=previous)
    publish(case / f'result_{steps}.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('slot', type=int, choices=range(len(SEEDS)))
    parser.add_argument('steps', type=int, choices=(1, 2))
    parser.add_argument('--continuous', action='store_true', help='Save step 1 and continue directly to step 2')
    parser.add_argument('--deterministic', action='store_true', help='Enable strict algorithms for this process')
    main(**vars(parser.parse_args()))
