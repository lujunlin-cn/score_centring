"""Single-host author_smoke pressure step with one fixed sampler for all learner arms.

Assign each process two logical NPUs via ASCEND_RT_VISIBLE_DEVICES=0,1 (or 0,2 / 0,3).
python -Bu single_training.py NEW_OUTPUT --model 0 --seed 2026121102 --mode verl --prefetch 2 --groups 8
--groups 2 or 3 checks forward/backward only. A full 8 runs SGD, checkpoint and fused replay.
--reference PATH points to a prior engineering seed case containing logs/group_000.json etc.
--code PATH defaults to /root/work/hajimi2026/releases/gsc06-formal-0fef241/code.
Deploy with probe_paired_step.py and linked_sampling.py next to the script.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
import json
import os
from pathlib import Path
import socket
import sys
from time import monotonic

from probe_paired_step import SEEDS, now, schedule, scoped, smoke_inputs


DEFAULT_CODE = Path('/root/work/hajimi2026/releases/gsc06-formal-0fef241/code')


def prefetched(draw, start, stop, pool, *, depth):
    """Return the current group plus at most depth pending results within one step."""
    if depth not in (1, 2):
        raise ValueError('Invalid prefetch depth')
    pending = deque(pool.submit(draw, pos) for pos in range(start, min(start+depth, stop)))
    try:
        for pos in range(start, stop):
            begin = monotonic()
            item = pending.popleft().result()
            wait = monotonic()-begin
            if pos + depth < stop:
                pending.append(pool.submit(draw, pos+depth))
            yield pos, item, wait
            del item
    finally:
        for job in pending:
            job.cancel()


def resolve_reference(path, name, seed):
    if path is None:
        return None
    if (path/'cases').is_dir():
        path = path/'cases'/name/str(seed)
    if not (path/'logs/group_000.json').is_file():
        raise FileNotFoundError(path/'logs/group_000.json')
    return path


def archived_match(reference, position, trace, hashes):
    if reference is None:
        return
    name = f'group_{position:03d}.json'
    if json.loads((reference/'logs'/name).read_bytes()) != trace:
        raise RuntimeError(f'Archived trace or q mismatch at {position}')
    # A previous single-host job stores the paired receipts locally. The
    # original two-host pressure job keeps one set under each arm's receipts.
    receipts = [reference/'pairs']
    if reference.parent.parent.name == 'cases':
        folder = reference.parents[2]/'receipts'/reference.name
        receipts = [folder/'A', folder/'B']
    for directory in receipts:
        if json.loads((directory/name).read_bytes()) != hashes:
            raise RuntimeError(f'Archived microbatch mismatch at {directory/name}')


def restore_check(out, config, plan, learners, reference):
    from build_data import digest, encode, sha
    from policy import load
    from recovery_gate import TrialLearner, tensor_digest
    from training import checkpoint, read, restore
    history = [sha(out/'logs/update_01.json')]
    identity = digest(encode([config, plan]))
    expected = {arm: tensor_digest(learner.master) for arm, learner in learners.items()}
    start = monotonic()
    entries = checkpoint(out/'checkpoints', learners, identity, 1, history)
    save_s = monotonic()-start
    start = monotonic()
    fresh = {arm: TrialLearner(load(config['model'], 1)) for arm in learners}
    if restore(out/'checkpoints', fresh, identity, 1, history) != entries:
        raise RuntimeError('Checkpoint index changed')
    for arm, learner in fresh.items():
        if (tensor_digest(learner.master) != expected[arm]
                or learner.optimizer.state_dict() != learners[arm].optimizer.state_dict()):
            raise RuntimeError(f'Restored state changed for {arm}')
    projected = {arm: entry['bf16'] for arm, entry in entries.items()}
    if reference is not None:
        if (reference/'engineering_summary.json').is_file():
            arms = read(reference/'engineering_summary.json')['arms']
            prior = {a: arms[a]['recovery']['master_sha256'] for a in learners}
            bf16 = {a: arms[a]['recovery']['bf16_sha256'] for a in learners}
        else:
            previous = read(reference/'summary.json')['recovery']
            prior, bf16 = previous['master_sha256'], previous['bf16_sha256']
        if expected != prior or projected != bf16:
            raise RuntimeError('Restored model differs from the matched engineering reference')
    return dict(master_sha256=expected, bf16_sha256=projected, optimizer_verified=True,
                save_s=save_s, restore_s=monotonic()-start)


def run(args):
    start = monotonic()
    from build_data import CORPUS, MODELS, digest, encode, sha
    from policy import DATA, load, torch
    from recovery_gate import TrialLearner, tensor_digest
    from reward_gate import arms
    from training import publish, read, take_step
    import accelerated_learner
    import paired_training
    import linked_sampling
    from transformers import AutoTokenizer

    if args.mode == 'verl':
        import verl.utils.activation_offload
    os.chdir(CORPUS)
    name = MODELS[args.model]
    out = args.output
    reference = resolve_reference(args.reference, name, args.seed)
    question, prompt, inputs = scoped(smoke_inputs, MODEL=name)(DATA)
    plan = schedule(args.seed, [question])[:args.groups]
    config = dict(engineering_only=True, model=name, seed=args.seed, width=2, split='author_smoke',
                  groups=len(plan), group_size=8, mode=args.mode, prefetch=args.prefetch, arms=list(arms(name)),
                  inputs=inputs, command=sys.argv, started=now(), host=socket.gethostname(), pid=os.getpid(),
                  visible=os.environ['ASCEND_RT_VISIBLE_DEVICES'], code=str(args.code),
                  reference=str(reference) if reference else None,
                  sources={p.name: sha(p) for p in (Path(__file__), Path(linked_sampling.__file__),
                           Path(paired_training.__file__), Path(accelerated_learner.__file__),
                           Path(sys.modules['probe_paired_step'].__file__), Path(sys.modules['training'].__file__))})
    publish(out/'input.json', config)
    publish(out/'schedule.json', plan)
    for folder in ('logs', 'pairs', 'checkpoints'):
        (out/folder).mkdir()
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[name]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    sampler = load(name, 0, learner=False)
    if torch.npu.device_count() != 2 or tokenizer.eos_token_id != 151645:
        raise ValueError('Expected two process-local NPUs and the pinned EOS')
    learners = {arm: TrialLearner(load(name, 1)) for arm in config['arms']}
    gradients = {arm: {} for arm in learners}
    stats = [{} for _ in plan]

    def draw(position, mode):
        begin = monotonic()
        settings = dict(config, seed=plan[position]['engineering_seed'])
        sample = paired_training.draw
        if mode != 'fused':
            generate = partial(linked_sampling.generate, mode=mode, statistics=stats[position])
            sample = scoped(sample, generate=generate)
        trace, parts, hashes = sample(sampler, tokenizer, valid, question, prompt, settings, position)
        if mode == 'verl' and not stats[position].get('verl_offload'):
            raise RuntimeError('veRL offload was not used')
        return trace, parts, hashes, monotonic()-begin

    counts, pins, timings, q_pins = [], [], [], []
    mixed = correct = 0
    for device in (0, 1):
        torch.npu.reset_peak_memory_stats(device)
    print('SINGLE_READY', name, args.seed, args.mode, args.prefetch, now(), flush=True)
    begin = monotonic()
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        closing(prefetched(partial(draw, mode=args.mode), 0, len(plan), pool, depth=args.prefetch)) as stream,
    ):
        for index, (trace, parts, hashes, sampling_s), wait in stream:
            archived_match(reference, index, trace, hashes)
            key = f'group_{index:03d}.json'
            publish(out/'logs'/key, trace)
            publish(out/'pairs'/key, hashes)
            pins.append(sha(out/'logs'/key))
            if hashes['trace'] != pins[-1]:
                raise RuntimeError('Unexpected published trace')
            counts.append(trace['valid_tokens'])
            q_pins.append(trace['q_sha256'])
            rewards = trace['rewards']
            correct += sum(rewards)
            timing = dict(group=index, sampling_s=sampling_s, wait_s=wait, tokens=counts[-1],
                          backend=stats[index], backward_s={}, rewards=rewards)
            print('SINGLE_SAMPLE', index, args.seed, sampling_s, wait, counts[-1], rewards, flush=True)
            if len(set(rewards)) > 1:
                mixed += 1
                for arm, learner in learners.items():
                    clock = monotonic()
                    accelerated_learner.accumulate_group(learner.model, prompt, parts, rewards, arm, gradients[arm])
                    torch.npu.synchronize(1)
                    timing['backward_s'][arm] = monotonic()-clock
                    print('SINGLE_BACKWARD', index, arm, timing['backward_s'][arm], flush=True)
            del parts
            publish(out/f'timing_{index}.json', timing)
            timings.append(timing)
    compute_s = monotonic()-begin
    if not mixed:
        raise RuntimeError('No mixed group in the engineering pressure batch')
    update = {}
    if len(plan) == 8:
        for arm, learner in learners.items():
            update[arm] = take_step(learner, gradients.pop(arm), counts, mixed)
    training_s = monotonic()-begin
    peak = [torch.npu.max_memory_allocated(i) for i in (0, 1)]
    step = dict(model=name, seed=args.seed, prompt_groups=len(plan), responses=8*len(plan),
                valid_tokens=sum(counts), correct=correct, mixed_groups=mixed, groups_sha256=pins,
                q_sha256=digest(encode(q_pins)), arms=update, elapsed_s=training_s, peak_bytes=peak, finished=now())
    recovery = None
    if update:
        publish(out/'logs/update_01.json', step)
        if reference is not None and read(reference/'logs/update_01.json')['arms'] != update:
            raise RuntimeError('SGD scalars differ from matched reference')
        print('SINGLE_UPDATE', step, flush=True)
        recovery = restore_check(out, config, plan, learners, reference)
        publish(out/'restored.json', recovery)
    else:
        for arm, values in gradients.items():
            if len(values) != len(learners[arm].master):
                raise RuntimeError('Missing full-parameter gradients')
            norm = torch.linalg.vector_norm(torch.stack([p.norm() for p in values.values()])).item()
            if not 0 < norm < float('inf'):
                raise RuntimeError('Invalid gradient norm')
            publish(out/f'backward_{arm}.json', dict(norm=norm, gradient_sha256=tensor_digest(values)))
    replay_begin = monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for index in range(len(plan)):
            trace, parts, hashes, _ = pool.submit(draw, index, 'fused').result()
            key = f'group_{index:03d}.json'
            if trace != read(out/'logs'/key) or hashes != read(out/'pairs'/key):
                raise RuntimeError(f'Fused replay mismatch at {index}')
            del parts
            print('SINGLE_REPLAY', index, flush=True)
    summary = dict(engineering_only=True, model=name, seed=args.seed, mode=args.mode, prefetch=args.prefetch,
                   groups=len(plan), steps=int(bool(update)), training_s=training_s, sampling_backward_s=compute_s,
                   sgd_s=training_s-compute_s if update else None, replayed=len(plan), replay_s=monotonic()-replay_begin,
                   timings=timings, recovery=recovery, update=step, elapsed_s=monotonic()-start)
    publish(out/'summary.json', summary)
    print('SINGLE_VERIFIED', name, args.seed, training_s, summary['elapsed_s'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=int, choices=(0, 1), default=0)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument('--mode', choices=('fused', 'copy', 'verl'), default='verl')
    parser.add_argument('--prefetch', type=int, choices=(1, 2), default=2)
    parser.add_argument('--groups', type=int, choices=(2, 3, 8), default=8)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--code', type=Path, default=DEFAULT_CODE)
    args = parser.parse_args()
    visible = os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '')
    if visible not in ('0,1', '0,2', '0,3', '1,2', '2,3', '1,3') or os.environ.get('EXP002_PAIR', visible) != visible:
        parser.error('Assign one sampler and one learner via ASCEND_RT_VISIBLE_DEVICES')
    os.environ.update(EXP002_PAIR=visible, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    args.output = args.output.resolve()
    args.code = args.code.resolve()
    if args.reference:
        args.reference = args.reference.resolve()
    sys.path.insert(1, str(args.code))
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except BaseException as exc:
        with (args.output/'failure.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(error=repr(exc), time=now()), stream)
        raise


if __name__ == '__main__':
    main()
