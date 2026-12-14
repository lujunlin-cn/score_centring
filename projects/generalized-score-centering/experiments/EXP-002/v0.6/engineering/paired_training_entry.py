"""Supervised 0.6B split worker for parallel_cases' cases_0 stage.

A and B are children of the existing two-host coordinators. They use the same
five positional arguments as the original worker. The B key is B_<seed>
to distinguish it from the same seed in the later 1.7B stage.
The coordinator passes this script name in both jobs and checks the canonical
node_0 receipt after the two-host completion barrier.
"""
import argparse
import ctypes
import os
import re
import signal

from build_data import CORPUS, MODELS, sha
from continue_recovery import allocation_timer
from paired_training import Pair, train
from parallel_cases import receipt, validate_worker
from preflight_8card import interrupt, load_tokenizer
from policy import load
from run_experiment import WORK
from training import SEEDS, publish
from verify_case import check_case


def execute(root, freeze, seed, pair, tokenizer):
    """Complete one paired seed, then run the assigned diagnostic conditions on each node."""
    from parallel_diagnostics import LABELS, OWNERS, evaluate
    name = MODELS[0]
    case = root / name / str(seed)
    config = dict(model=name, seed=seed, width=freeze['gates']['widths'][name],
                  execution_sha256=sha(root / 'execution_freeze.json'), arms=['A', 'B'])
    completed = (case / 'outcome.json').exists()
    pair.agree('resume_status', dict(config=config, completed=completed))
    if completed:
        check_case(case)
        return
    sampler = load(name, 0, learner=False)
    valid = set(tokenizer.get_vocab().values())
    checkpoints = train(case, sampler, tokenizer, valid, config, pair)
    results = evaluate(case, sampler, tokenizer, valid, config, checkpoints, pair)
    expected = LABELS if pair.arm == 'A' else OWNERS['B']
    if tuple(results) != expected:
        raise RuntimeError('Missing or reordered paired diagnostic results')
    if pair.arm == 'A':
        outcome = dict(status='MEASURED', conditions=list(results), updates=64, responses=4096,
                       checkpoints=sha(case / 'checkpoint_manifest.json'),
                       measurements={k: sha(case / 'verification' / k / 'summary.json') for k in results})
        check_case(case, outcome)
        publish(case / 'outcome.json', outcome)


def worker(root, node, key, pin, session):
    seed = int(key.removeprefix('B_'))
    if seed not in SEEDS or key != (f'B_{seed}' if node else str(seed)):
        raise ValueError('Unexpected A/B seed key')
    import fcntl
    folder, freeze = validate_worker(root, node, key, pin, session, script=__file__)
    if freeze['gates']['widths'][MODELS[0]] != 2:
        raise ValueError('Mismatched paired A/B deployment')
    with (root / f'worker_{node}_{seed}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.chdir(CORPUS)
        pair = Pair(folder.parent / 'pairs' / str(seed), ('A', 'B')[node])
        with pair.guard():
            tokenizer = load_tokenizer(CORPUS / 'data', MODELS[0])
            execute(root, freeze, seed, pair, tokenizer)
            if node == 0:
                publish(folder / f'case_{seed}.json', receipt(root, 0, seed, pin, session))


def main():
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot bind worker to coordinator')
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('node', type=int, choices=(0, 1))
    parser.add_argument('key')
    parser.add_argument('pin')
    parser.add_argument('session')
    args = parser.parse_args()
    if (not re.fullmatch('[a-zA-Z0-9_-]+', args.run_id)
            or any(not re.fullmatch('[0-9a-f]{64}', value) for value in (args.pin, args.session))):
        parser.error('Invalid run ID, freeze or session')
    with allocation_timer():
        worker(WORK / 'runs' / args.run_id, args.node, args.key, args.pin, args.session)


if __name__ == '__main__':
    main()
