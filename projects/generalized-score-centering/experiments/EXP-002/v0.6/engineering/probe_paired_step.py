"""One isolated real paired SGD on author_smoke, on both 0.6B hosts.

On each host run the same command with a new shared label:
    python3 -Bu probe_paired_step.py LABEL                 # visible 2,3
    python3 -Bu probe_paired_step.py LABEL --all-seeds     # 0,1 / 0,2 / 0,3

Use a deployment containing the engineering modules and the existing v0.6 code
on both machines. No formal run, train, validation, or test file is required.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from types import FunctionType


HERE = Path(__file__).resolve().parent
DEFAULT_CODE = Path('/root/work/hajimi2026/releases/gsc06-formal-2210709/code')
ROOT = Path('/root/work/filestorage/ckpt/exp002-v06/engineering-paired-step')
SEEDS = (2026121102, 2026121103, 2026121104)
MODEL = 'Qwen3-0.6B'


def now():
    return datetime.now(timezone.utc).isoformat()


def jobs(seed=None):
    if seed is None:
        return {base: f'0,{i+1}' for i, base in enumerate(SEEDS)}
    if seed not in SEEDS:
        raise ValueError('Unexpected engineering seed')
    return {seed: '2,3'}


def schedule(seed, questions):
    if seed not in SEEDS or len(questions) != 1:
        raise ValueError('Expected one engineering question and a registered seed')
    # All 24 group seeds are distinct. Group zero keeps the original seed.
    return [dict(index=0, semantic_id=questions[0]['semantic_id'], engineering_seed=seed+len(SEEDS)*i)
            for i in range(8)]


def smoke_inputs(data):
    from build_data import rows, sha
    from training import read
    from verify_inputs import MANIFESTS
    for filename in ('data_manifest.json', 'weights.json', MODEL+'.json'):
        if sha(data/filename) != MANIFESTS[filename]:
            raise ValueError(f'Changed input manifest {filename}')
    split = read(data/'data_manifest.json')['splits']['smoke']
    rendered = read(data/f'{MODEL}.json')['splits']['smoke']
    source, prompts = data/'smoke.jsonl', data/f'{MODEL}_smoke.jsonl'
    if (split['source'] != 'author_smoke' or sha(source) != split['sha256']
            or sha(prompts) != rendered['sha256']):
        raise ValueError('Wrong engineering split or rendered prompt')
    question, = rows(source)
    prompt, = rows(prompts)
    return question, prompt, dict(source='author_smoke', source_sha256=split['sha256'],
                                  prompt_sha256=rendered['sha256'], weights_sha256=MANIFESTS['weights.json'])


def scoped(function, **bindings):
    """Run the original function body with private bindings, including in sampler threads."""
    # This keeps the original module, all concurrent seeds and later callers isolated.
    return FunctionType(function.__code__, {**function.__globals__, **bindings}, function.__name__,
                        function.__defaults__, function.__closure__)


def train_one(case, pair, sampler, tokenizer, valid, config, question, prompt):
    import paired_training as paired
    import torch
    import verify_case
    from training import publish
    if (not config['engineering_only'] or config['model'] != MODEL or paired.GROUPS != 8
            or tuple(paired.SEEDS) != SEEDS):
        raise ValueError('Unexpected paired learner settings')
    plan = schedule(config['seed'], [question])
    seeds = [entry['engineering_seed'] for entry in plan]
    observations = []
    mixed_positions = deque()
    learner = None
    counts = None
    update_s = None

    def rows(path):
        # The train and verifier entry points request these two keys. Resolve in
        # memory only. Never pass either key to a filesystem reader.
        if path == paired.DATA/'train.jsonl':
            return [question]
        if path == paired.DATA/f'{MODEL}_train.jsonl':
            return [prompt]
        raise ValueError(f'Unexpected row key {path.name}')

    def trace_check(trace, source, inputs, settings, purpose, tok, allowed):
        group_config = dict(settings, seed=seeds[trace['position']])
        return verify_case.verify_trace(trace, source, inputs, group_config, purpose, tok, allowed)

    def draw(model, tok, allowed, source, inputs, settings, position):
        if source != question or inputs != prompt or position != len(observations):
            raise ValueError('Unexpected engineering rollout')
        started = time.monotonic()
        result = paired.draw(model, tok, allowed, source, inputs, dict(settings, seed=seeds[position]), position)
        trace, _, hashes = result
        item = dict(position=position, engineering_seed=seeds[position], microbatch_seeds=trace['seeds'],
                    q_sha256=trace['q_sha256'], pair_sha256=hashes['parts'], valid_tokens=trace['valid_tokens'],
                    rewards=trace['rewards'], sampling_and_verification_s=time.monotonic()-started)
        observations.append(item)
        if len(set(trace['rewards'])) > 1:
            mixed_positions.append(position)
        publish(pair.folder/f'sampled_{position:02d}.json', item)
        print('STEP_SAMPLE', pair.arm, position, item['sampling_and_verification_s'], item['rewards'], flush=True)
        return result

    def accumulate(model, inputs, parts, rewards, arm, gradients):
        position = mixed_positions.popleft()
        if arm != pair.arm or rewards != observations[position]['rewards']:
            raise ValueError('Wrong mixed group or arm')
        started = time.monotonic()
        paired.accumulate_group(model, inputs, parts, rewards, arm, gradients)
        if next(model.parameters()).device.type == 'npu':
            torch.npu.synchronize(1)
        elapsed = time.monotonic()-started
        observations[position]['learner_s'] = elapsed
        publish(pair.folder/f'backward_{position:02d}.json', dict(learner_s=elapsed, tensors=len(gradients)))
        print('STEP_BACKWARD', arm, position, elapsed, flush=True)

    def take_step(local, gradients, denominators, mixed):
        nonlocal learner, counts, update_s
        if (learner is not None or len(observations) != 8 or mixed_positions
                or denominators != [entry['valid_tokens'] for entry in observations]):
            raise RuntimeError('Unexpected SGD attempt or token denominator')
        learner = local
        counts = list(denominators)
        started = time.monotonic()
        result = paired.take_step(local, gradients, counts, mixed)
        update_s = time.monotonic()-started
        return result

    verify = scoped(verify_case.verify_training, rows=rows, DATA=paired.DATA,
                    schedule=schedule, verify_trace=trace_check)
    update = scoped(paired.update, take_step=take_step)
    train = scoped(paired.train, UPDATES=1, rows=rows, schedule=schedule, draw=draw,
                   verify_training=verify, accumulate_group=accumulate, update=update)
    started = time.monotonic()
    initial = train(case, sampler, tokenizer, valid, config, pair)
    training_s = time.monotonic()-started
    if learner is None or set(initial) != {'shared0'} or not counts:
        raise RuntimeError('Expected one real paired update before the first scheduled checkpoint')
    return learner, plan, observations, dict(loader_and_train_s=training_s, sgd_s=update_s,
                                             counts=counts, denominator=sum(counts))


def checkpoint_and_replay(case, pair, learner, config, plan, sampler, tokenizer, valid, question, prompt):
    import paired_training as paired
    from build_data import digest, encode, sha
    from training import read
    history = [sha(case/'logs/update_01.json')]
    identity = digest(encode([config, plan]))
    folder = case/'checkpoints'
    master = paired.tensor_digest(learner.master)
    # The production cadence is eight steps. This separate engineering checkpoint
    # has actual step number one and its own paired receipt.
    started = time.monotonic()
    entries = paired.checkpoint(pair, folder, learner, identity, 1, history)
    save_s = time.monotonic()-started
    started = time.monotonic()
    committed = read(folder/'step_01.json')
    if committed != entries:
        raise RuntimeError('Checkpoint index changed between commit and restore')
    entry = committed[pair.arm]
    metadata = dict(identity=identity, step=1, arm=pair.arm, traces=history)
    if entry['metadata'] != metadata:
        raise RuntimeError('Checkpoint identity mismatch')
    fresh = paired.TrialLearner(paired.load(MODEL, 1))
    fresh.restore(folder/entry['path'], entry['sha256'], metadata)
    restored = paired.tensor_digest(fresh.master)
    projected = paired.tensor_digest(dict(fresh.model.named_parameters()))
    if (restored != master or projected != entry['bf16']
            or fresh.optimizer.state_dict() != learner.optimizer.state_dict()):
        raise RuntimeError('Restored FP32 master, BF16 parameters or SGD state differ')
    restore_s = time.monotonic()-started
    del fresh
    pair.agree('restored_step_01', dict(history=history, checkpoints=digest(encode(entries))))
    print('STEP_RESTORED', pair.arm, save_s, restore_s, flush=True)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for position, group in enumerate(plan):
            settings = dict(config, seed=group['engineering_seed'])
            trace, parts, hashes = pool.submit(paired.draw, sampler, tokenizer, valid, question, prompt,
                                               settings, position).result()
            key = f'group_{position:03d}'
            if (trace != read(case/'logs'/f'{key}.json') or hashes != read(pair.folder/f'{key}.json')
                    or hashes['trace'] != sha(case/'logs'/f'{key}.json')):
                raise RuntimeError(f'Rollout or q changed on recovery at {position}')
            pair.agree(f'replayed_{position:02d}', hashes)
            del parts
    return dict(save_s=save_s, restore_s=restore_s, replay_s=time.monotonic()-started,
                verified_groups=len(plan), checkpoint_sha256=entry['sha256'], master_sha256=restored,
                bf16_sha256=projected, optimizer_verified=True, checkpoint=entry['path'])


def execute(root, pair, seed, common, sampler, tokenizer, question, prompt):
    from build_data import digest, encode, sha
    from training import publish, read
    case = root/'cases'/MODEL/str(seed)
    config = dict(model=MODEL, seed=seed, width=2, arms=['A', 'B'], execution_sha256=digest(encode(common)),
                  engineering_only=True, groups=8, updates=1, split='author_smoke')
    pair.agree('engineering', dict(common=common, config=config))
    if pair.arm == 'A':
        case.mkdir(parents=True, exist_ok=False)
    pair.agree('fresh_case', case.name)
    valid = set(tokenizer.get_vocab().values())
    start = time.monotonic()
    learner, plan, observed, timers = train_one(case, pair, sampler, tokenizer, valid, config, question, prompt)
    update = read(case/'logs/update_01.json')
    denominator = timers['denominator']
    if (update['q_sha256'] != digest(encode([row['q_sha256'] for row in observed]))
            or update['valid_tokens'] != denominator or update['responses'] != 64
            or any(info['valid_tokens'] != denominator for info in update['arms'].values())):
        raise RuntimeError('Paired token counts or q journal changed')
    restored = checkpoint_and_replay(case, pair, learner, config, plan, sampler, tokenizer, valid, question, prompt)
    local = dict(arm=pair.arm, host=socket.gethostname(), visible=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),
                 groups=observed, update=update['arms'][pair.arm], recovery=restored, **timers)
    opposite = pair.exchange('measurements', local)
    arms = {item['arm']: item for item in (local, opposite)}
    if (set(arms) != {'A', 'B'} or any(item['counts'] != timers['counts'] or item['denominator'] != denominator
            or item['update'] != update['arms'][arm] for arm, item in arms.items())):
        raise RuntimeError('Different arm evidence or denominator')
    summary = dict(engineering_only=True, model=MODEL, seed=seed, split='author_smoke', steps=1,
                   groups=8, responses=64, q_sha256=update['q_sha256'], mixed_groups=update['mixed_groups'],
                   valid_tokens=denominator, correct=update['correct'], training_s=update['elapsed_s'],
                   signal=bool(update['mixed_groups']), update_sha256=sha(case/'logs/update_01.json'),
                   checkpoint_index_sha256=sha(case/'checkpoints/step_01.json'),
                   arms={arm: arms[arm] for arm in ('A', 'B')})
    pair.commit(case/'engineering_summary.json', summary)
    pair.agree('engineering_complete', sha(case/'engineering_summary.json'))
    publish(pair.folder/'done.json', dict(time=now(), seconds=time.monotonic()-start,
                                           summary_sha256=sha(case/'engineering_summary.json')))
    print('STEP_VERIFIED', seed, pair.arm, summary['training_s'], update['mixed_groups'], denominator, flush=True)
    return summary


def worker(root, node, child, plan, code):
    import ctypes
    import signal
    # Workers must exit when the engineering supervisor is interrupted.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot bind child to engineering supervisor')
    if (child not in plan or os.environ.get('EXP002_PAIR') != plan[child]
            or os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != plan[child]):
        raise RuntimeError('Unexpected sampler/learner pair')
    sys.path.insert(1, str(code))
    from build_data import CORPUS, sha
    from paired_training import Pair
    from policy import DATA, load, torch
    from training import publish, read
    from transformers import AutoTokenizer
    arm = ('A', 'B')[node]
    pair = Pair(root/'receipts'/str(child), arm, timeout=1800)
    with pair.guard():
        os.chdir(CORPUS)
        question, prompt, inputs = smoke_inputs(DATA)
        files = {}
        for base in (code, HERE):
            for source in sorted(base.glob('*.py')):
                if not source.name.startswith(('test_', 'probe_')):
                    files[source.name] = sha(source)
        files[Path(__file__).name] = sha(Path(__file__))
        common = dict(engineering_only=True, label=root.name, inputs=inputs,
                      jobs={str(k): v for k, v in plan.items()}, files=dict(sorted(files.items())))
        publish(pair.folder/'inputs.json', dict(common=common, host=socket.gethostname(), time=now(),
                command=sys.argv, pid=os.getpid(), visible=plan[child], arm=arm, seed=child,
                question=question['semantic_id'], prompt=prompt, schedule=schedule(child, [question])))
        pair.agree('deployment', common)
        sampler = load(MODEL, 0, learner=False)
        tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[MODEL]['path'], local_files_only=True)
        if torch.npu.device_count() != 2 or tokenizer.eos_token_id != 151645:
            raise RuntimeError('Wrong device count or EOS')
        execute(root, pair, child, common, sampler, tokenizer, question, prompt)


def publish_status(path, value):
    pending = path.with_suffix('.pending')
    with pending.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(path)


def supervise(root, node, plan, code):
    from contextlib import ExitStack
    import signal
    folder, peer = root/f'node_{node}', root/f'node_{1-node}'
    folder.mkdir(parents=True, exist_ok=False)
    workers = {}
    started = time.monotonic()

    def stop(signum, _frame):
        raise InterruptedError(f'Engineering step interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, stop)
    with ExitStack() as stack:
        try:
            config = dict(label=root.name, jobs={str(k): v for k, v in plan.items()})
            publish_status(folder/'configuration.json', config)
            while not (peer/'configuration.json').exists():
                if (peer/'failure.json').exists() or time.monotonic()-started > 1800:
                    raise RuntimeError('Missing engineering peer')
                time.sleep(.2)
            if json.loads((peer/'configuration.json').read_bytes()) != config:
                raise RuntimeError('Different job assignments on engineering peer')
            for seed, visible in plan.items():
                command = [sys.executable, '-Bu', str(Path(__file__).resolve()), root.name,
                           '--code', str(code), '--child', str(seed)]
                if len(plan) == 3:
                    command.append('--all-seeds')
                else:
                    command.extend(['--seed', str(seed)])
                env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=visible, EXP002_PAIR=visible,
                           OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
                stream = stack.enter_context((folder/f'{seed}.log').open('xb'))
                workers[seed] = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            publish_status(folder/'started.json', dict(time=now(), host=socket.gethostname(), command=sys.argv,
                           workers={seed: proc.pid for seed, proc in workers.items()}))
            print('STEP_STARTED', root, node, plan, flush=True)
            while True:
                states = {seed: proc.poll() for seed, proc in workers.items()}
                if (peer/'failure.json').exists() or any(status not in (None, 0) for status in states.values()):
                    raise RuntimeError(f'Engineering pressure job failed {states}')
                if all(status == 0 for status in states.values()):
                    break
                time.sleep(.5)
            summaries = [json.loads((root/'cases'/MODEL/str(seed)/'engineering_summary.json').read_bytes())
                         for seed in plan]
            if [item['seed'] for item in summaries] != list(plan):
                raise RuntimeError('Missing seed evidence')
            report = dict(engineering_only=True, node=node, host=socket.gethostname(), started_to_finish_s=
                          time.monotonic()-started, time=now(), seeds=list(plan), summaries=summaries)
            publish_status(folder/'summary.json', report)
            print('STEP_FINISHED', root, node, report['started_to_finish_s'], flush=True)
        except BaseException as error:
            for proc in workers.values():
                if proc.poll() is None:
                    proc.terminate()
            publish_status(folder/'failure.json', dict(time=now(), error=repr(error)))
            for proc in workers.values():
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    selection.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--code', type=Path, default=DEFAULT_CODE)
    parser.add_argument('--child', type=int, choices=SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', args.label):
        parser.error('Expected a new engineering label')
    root = ROOT/args.label
    if root.resolve() != ROOT.resolve()/args.label:
        parser.error('Unexpected engineering output location')
    plan = jobs(None if args.all_seeds else args.seed)
    node = int('worker' in socket.gethostname())
    if args.child is not None:
        worker(root, node, args.child, plan, args.code.resolve())
    else:
        if os.environ.get('EXP002_PAIR'):
            parser.error('Expected an isolated engineering supervisor')
        supervise(root, node, plan, args.code.resolve())


if __name__ == '__main__':
    main()
