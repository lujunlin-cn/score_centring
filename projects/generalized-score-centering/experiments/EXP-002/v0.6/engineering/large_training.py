"""Split the three 1.7B cases by complete conditions after the 0.6B handoff.

Node 0 handles shared0. Node 1 owns the sole training arm A, checkpoint
recovery, A64, independent verification and final seed outcome publication.
"""
import time

import torch

from build_data import MODELS, digest, encode, rows, sha
from paired_training import Pair
import parallel_diagnostics
from policy import DATA, load
from recovery_gate import TrialLearner, tensor_digest
from training import SEEDS, publish, read, train
from verify_case import check_case

LABELS = ('shared0', 'A64')


def plan():
    """A JSON-stable description folded into the two-host execution freeze."""
    diagnostics = parallel_diagnostics.parallel_plan()
    diagnostics['frozen_logits'] = None
    diagnostics.update(conditions=list(LABELS), owners={'node_0': ['shared0'], 'node_1': ['A64']})
    return dict(model=MODELS[1], arms=['A'], training_node=1, publisher=1, diagnostics=diagnostics,
                replay='fused_rollout.generate', gradient='accelerated_learner.accumulate_group',
                lookahead=1, prefetch_scope='within one update', dependencies=['verify_0'])


def train_a(case, sampler, tokenizer, valid, config):
    from accelerated_learner import accumulate_group
    from fused_rollout import generate
    return train(case, sampler, tokenizer, valid, config, sample_group=generate,
                 accumulate=accumulate_group, prefetch=True)


def measure(case, sampler, tokenizer, valid, config, pair, checkpoints):
    """Use one complete original diagnostic stream, including its ordered reductions."""
    import diagnostics
    label = pair.arm
    name = config['model']
    torch.npu.empty_cache()
    model = load(name, 1)
    if label == 'A64':
        if read(case/'checkpoint_manifest.json') != checkpoints:
            raise ValueError('1.7B training checkpoint manifest changed')
        entry = checkpoints['64']['A']
        learner = TrialLearner(model)
        learner.restore(case/'checkpoints'/entry['path'], entry['sha256'], entry['metadata'])
        if tensor_digest(dict(model.named_parameters())) != entry['bf16']:
            raise RuntimeError('Restored A64 policy differs from checkpoint')
        del learner
    initial = load(name, 1, learner=False)
    test = rows(DATA/'test.jsonl')
    prompts = rows(DATA/f'{name}_test.jsonl')
    with parallel_diagnostics.kernels(pair):
        with parallel_diagnostics.prefetch(sampler, tokenizer, valid, config, test, prompts, pair):
            return diagnostics.condition(case, label, model, initial, sampler, tokenizer, valid, config, test, prompts)


def collect(case, pair, report, identity):
    """Only A64 validates both receipts and publishes a single canonical seed outcome."""
    root = case/'verification'
    path = root/pair.arm/'summary.json'
    if (report.get('label') != pair.arm or not report.get('behavior_hashes')
            or sha(path) != digest(encode(report)+b'\n')):
        raise ValueError('Incomplete or modified 1.7B diagnostic summary')
    own_hash = sha(path)
    publish(pair.folder/'diagnostics.json', dict(identity=identity, label=pair.arm, summary=own_hash))
    if pair.arm == 'shared0':
        return
    # Recovery can require a full shared0 recomputation after A64 was already saved.
    # The two live coordinators supervise this wait under the allocation deadline.
    receipt = pair.peer/'diagnostics.json'
    while not receipt.exists():
        if (pair.peer/'failure.json').exists():
            raise RuntimeError('The shared0 worker failed')
        time.sleep(1.)
    peer = pair.wait(receipt)
    files = {label: root/label/'summary.json' for label in LABELS}
    hashes = {label: sha(file) for label, file in files.items()}
    if own_hash != hashes['A64']:
        raise RuntimeError('Changed A64 summary after publication')
    if peer != dict(identity=identity, label='shared0', summary=hashes['shared0']):
        raise RuntimeError('Mismatched 1.7B shared0 receipt')
    if read(files['shared0'])['behavior_hashes'] != read(files['A64'])['behavior_hashes']:
        raise RuntimeError('Different 1.7B diagnostic behavior across conditions')
    outcome = dict(status='MEASURED', conditions=list(LABELS), updates=64, responses=4096,
                   checkpoints=sha(case/'checkpoint_manifest.json'), measurements=hashes)
    check_case(case, outcome)
    publish(case/'outcome.json', outcome)


def run_seed(root, freeze, session, node, seed, tokenizer):
    """Called in one isolated worker process per role and per seed."""
    name = MODELS[1]
    if (node not in (0, 1) or seed not in SEEDS or freeze['gates']['widths'][name] != 2
            or freeze['parallel_cases']['large'] != plan()):
        raise ValueError('Unexpected 1.7B configuration or role')
    pair = Pair(session/'large'/str(seed), LABELS[node], roles=('A64', 'shared0'))
    case = root/name/str(seed)
    with pair.guard():
        config = dict(model=name, seed=seed, width=2, arms=['A'],
                      execution_sha256=sha(root/'execution_freeze.json'))
        complete = (case/'outcome.json').exists()
        if (case/'logs'/'stopped.json').exists():
            raise RuntimeError('Frozen 1.7B training stop already recorded')
        identity = digest(encode([config, sha(DATA/'weights.json'), session.name, plan()]))
        pair.agree('resume_status', dict(identity=identity, complete=complete))
        if complete:
            check_case(case)
            return
        (case/'logs').mkdir(parents=True, exist_ok=True)
        pair.commit(case/'run_manifest.json', config)
        sampler = load(name, 0, learner=False)
        valid = set(tokenizer.get_vocab().values())
        checkpoints = None
        if node == 1:
            checkpoints = train_a(case, sampler, tokenizer, valid, config)
        if (pair.peer/'failure.json').exists():
            raise RuntimeError('1.7B partner failed before diagnostics')
        report = measure(case, sampler, tokenizer, valid, config, pair, checkpoints)
        collect(case, pair, report, identity)
