"""Run disjoint 0.6B diagnostic conditions in existing paired seed workers.

Both processes have already completed the paired training journal. Only the
original diagnostics.condition creates the condition files and summaries. A
publishes the combined outcome in its caller once all five summaries have been
verified. The process for B exits after its two summaries are committed.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import re
from threading import RLock, get_ident
import time
from unittest.mock import patch

import torch

from build_data import MODELS, digest, encode, rows, sha
import paired_distributions
from policy import ATOL, DATA, load
from recovery_gate import TrialLearner, tensor_digest
from training import publish, read


# Each formal seed owns a process. Serialize the original diagnostics module's
# scoped bindings if the same process is also used from multiple host threads.
_bindings = RLock()
LABELS = ('shared0', 'A16', 'B16', 'A64', 'B64')
OWNERS = {'A': ('shared0', 'A16', 'A64'), 'B': ('B16', 'B64')}


def parallel_plan():
    from frozen_logits import BUDGET
    return dict(frozen_logits=dict(model=MODELS[0], capacity_bytes_per_seed=BUDGET,
                                    key='two full int64 lanes: prompt and response including padding',
                                    scope='one arm and one initial policy across 0.6B checkpoints'),
                conditions=list(LABELS), owners={arm: list(labels) for arm, labels in OWNERS.items()},
                replay='accelerated_learner.replay', conditional='fast_diagnostics.local_point',
                distributions='paired_distributions.distributions', distribution_plan=paired_distributions.plan(),
                evaluation='fused_rollout.generate',
                lookahead=1, behavior='fused_rollout.generate', rollout='training.rollout', full_pair_hashes=True,
                evaluation_identity='one learner, device, dtype, parameter pointer and version per condition',
                handoff='one immutable behavior trace per seed and semantic ID')


def commit_behavior(pair, path, value):
    """One publisher per behavior trace per fresh paired session, with exact replay."""
    if not re.fullmatch(r'behavior_[0-9]{3}\.json', path.name):
        raise ValueError('Unexpected behavior trace path')
    # mkdir is an atomic election in the existing session-specific shared pair
    # directory. This excludes racing publishers without relying on NFS flock.
    slot = pair.folder.parent / f'{path.parent.name}_{path.stem}'
    try:
        slot.mkdir()
    except FileExistsError:
        if not slot.is_dir() or pair.wait(path) != value:
            raise RuntimeError(f'Changed paired diagnostic behavior at {path.name}')
    else:
        publish(path, value)
    if sha(path) != digest(encode(value)+b'\n'):
        raise RuntimeError(f'Changed paired diagnostic bytes at {path.name}')


def fused_group(model, tokenizer, valid, row, prompt, width, seed, purpose):
    """Select fusion explicitly for this call, including a trainable evaluation policy."""
    import fused_rollout
    import training
    from verify_case import verify_trace
    if purpose not in ('diagnostic', 'evaluation') or width != 2:
        raise ValueError('Expected a width-two diagnostic or evaluation group')
    trace, parts = training.rollout(model, tokenizer, valid, row, prompt, width, seed, purpose,
                                    sample_group=fused_rollout.generate)
    lengths = verify_trace(trace, row, prompt, dict(seed=seed, width=width), purpose, tokenizer, valid)
    if len(parts) != 4:
        raise ValueError('Incomplete fused diagnostic group')
    for index, (ids, q, pair_lengths) in enumerate(parts):
        if (pair_lengths != lengths[2*index:2*index+2] or q.requires_grad or q.dtype != torch.float32
                or q.device.type != 'cpu' or q.shape != (max(pair_lengths), width, model.config.vocab_size)
                or ids.shape != (*q.shape[:2], 1)):
            raise ValueError('Changed EOS, width or vocabulary in diagnostic group')
        # fused_rollout._grade_pair already validates all live rows of both lanes.
        # The shorter lane's masked tail is included in the paired replay hashes.
        for lane, length in enumerate(pair_lengths):
            if length < len(q):
                tail = q[length:, lane]
                error = (tail.sum(-1, dtype=torch.float64)-1.).abs().max().item()
                if not 0 <= error <= ATOL or tail.min().item() < 0:
                    raise ValueError('Invalid masked FP32 probability row')
    return trace, parts


@contextmanager
def prefetch(sampler, tokenizer, valid, config, test, prompts, pair=None):
    """Prepare at most one subsequent frozen group while the learner runs.

    The generated pair is consumed in canonical order. The evaluation policy
    runs on the learner, so evaluation requests are passed through serially.
    """
    import diagnostics
    from fused_rollout import _Session
    from paired_training import group_hashes
    owner = get_ident()
    evaluation = None
    seed, width = config['seed'], config['width']
    order, _ = diagnostics.ordered_rows(test, seed, config['model'])
    cursor = 0
    pending = None

    def draw(i):
        device = next(sampler.parameters()).device
        if device.type == 'npu':
            torch.npu.set_device(device.index)
        result = fused_group(sampler, tokenizer, valid, test[i], prompts[i], width, seed, 'diagnostic')
        if pair is not None:
            path = pair.folder.parent / f'behavior_{i:03d}.json'
            commit_behavior(pair, path, group_hashes(*result))
        return result

    def ordered(model, tok, allowed, row, prompt, actual_width, actual_seed, purpose):
        nonlocal cursor, pending, evaluation
        if get_ident() != owner:
            return original(model, tok, allowed, row, prompt, actual_width, actual_seed, purpose)
        if purpose == 'evaluation':
            if cursor != len(order) or pending is not None:
                raise ValueError('Evaluation preceded completion of behavior replay')
            if tok is not tokenizer or allowed is not valid or actual_width != width or actual_seed != seed:
                raise ValueError('Changed evaluation inputs')
            signature = _Session.parameters(model)
            if evaluation is None:
                evaluation = (model, signature)
            elif model is not evaluation[0] or signature != evaluation[1]:
                raise RuntimeError('Evaluation weights changed within one condition')
            # The fused session rebuilds its graph when a checkpoint is copied
            # into existing storage or a parameter acquires a new data pointer.
            return fused_group(model, tok, allowed, row, prompt, actual_width, actual_seed, purpose)
        if (purpose != 'diagnostic' or cursor >= len(order) or model is not sampler
                or tok is not tokenizer or allowed is not valid or actual_width != width or actual_seed != seed
                or row != test[order[cursor]] or prompt != prompts[order[cursor]]):
            raise ValueError('Unscheduled diagnostic request')
        if pending is None:
            pending = pool.submit(draw, order[cursor])
        result = pending.result()
        cursor += 1
        pending = pool.submit(draw, order[cursor]) if cursor < len(order) else None
        return result

    with _bindings, ThreadPoolExecutor(max_workers=1) as pool:
        original = diagnostics.rollout
        with patch.object(diagnostics, 'rollout', ordered):
            yield
        # A complete existing summary skips the entire schedule on recovery.
        if cursor and cursor != len(order):
            raise RuntimeError('Partial diagnostic group sequence')


@contextmanager
def kernels(pair=None, *, cache=None):
    """Bind once per isolated seed process, after all training threads have joined."""
    import diagnostics
    import fast_diagnostics
    from accelerated_learner import replay

    def write(path, value):
        if (pair.peer/'failure.json').exists():
            raise RuntimeError('Diagnostic partner failed')
        if path.name.startswith('behavior_'):
            commit_behavior(pair, path, value)
        else:
            publish(path, value)

    with _bindings, ExitStack() as stack:
        stack.enter_context(patch.object(diagnostics, 'replay', replay))
        distribution = paired_distributions.distributions
        if cache is not None:
            from functools import partial
            distribution = partial(distribution, cache=cache)
        stack.enter_context(patch.object(diagnostics, 'distributions', distribution))
        stack.enter_context(patch.object(diagnostics, 'local_point', fast_diagnostics.local_point))
        if pair is not None:
            stack.enter_context(patch.object(diagnostics, 'publish', write))
        yield


def collect(case, pair, own_reports, identity):
    """B has no dependency on A's longer schedule. A checks both manifests."""
    arm = pair.arm
    if tuple(own_reports) != OWNERS[arm]:
        raise ValueError('Missing or out-of-order diagnostic conditions')
    root = case/'verification'
    measured = {}
    for label, values in own_reports.items():
        file = root/label/'summary.json'
        if values.get('label') != label or sha(file) != digest(encode(values)+b'\n'):
            raise ValueError('Diagnostic condition differs from its committed summary')
        measured[label] = sha(file)
    publish(pair.folder/'diagnostics.json', dict(identity=identity, arm=arm, summaries=measured))
    if arm == 'B':
        return own_reports
    # Resume may leave B with two full conditions while A has none. The
    # enclosing allocation timer and process coordinator bound this wait.
    receipt = pair.peer/'diagnostics.json'
    while not receipt.exists():
        if (pair.peer/'failure.json').exists():
            raise RuntimeError('Partner failed during diagnostic replay')
        time.sleep(1.)
    peer = pair.wait(receipt)
    if (peer.get('identity') != identity or peer.get('arm') != 'B'
            or set(peer.get('summaries', {})) != set(OWNERS['B'])):
        raise RuntimeError('Partner stage or execution identity mismatch')
    measured.update(peer['summaries'])
    combined = {}
    behavior = None
    for label in LABELS:
        file = root/label/'summary.json'
        if measured[label] != sha(file):
            raise RuntimeError(f'Changed diagnostic summary for {label}')
        report = read(file)
        if report.get('label') != label or not report.get('behavior_hashes'):
            raise ValueError(f'Incomplete summary for {label}')
        if behavior is None:
            behavior = report['behavior_hashes']
        if behavior != report['behavior_hashes']:
            raise RuntimeError('Behavior hash mismatch across checkpoints')
        combined[label] = report
    return combined


def evaluate(case, sampler, tokenizer, valid, config, checkpoints, pair):
    """Drop-in diagnostic stage for two 0.6B workers, called on both arms."""
    import diagnostics
    name = config['model']
    if (name != MODELS[0] or config['width'] != 2 or config['arms'] != ['A', 'B'] or pair.arm not in OWNERS
            or case.name != str(config['seed']) or case.parent.name != name):
        raise ValueError('A width-two 0.6B paired case is required')
    manifest = case/'checkpoint_manifest.json'
    if read(manifest) != checkpoints:
        raise ValueError('Diagnostic checkpoint manifest changed')
    identity = digest(encode([config, sha(manifest), parallel_plan()]))
    pair.agree('diagnostics_start', dict(identity=identity, plan=parallel_plan()))
    test = rows(DATA/'test.jsonl')
    prompts = rows(DATA/f'{name}_test.jsonl')
    torch.npu.empty_cache()
    learner = TrialLearner(load(name, 1))
    initial = load(name, 1, learner=False)
    from frozen_logits import FrozenLogits
    cache = FrozenLogits(initial)
    results = {}
    with kernels(pair, cache=cache):
        for label in OWNERS[pair.arm]:
            if (pair.peer/'failure.json').exists():
                raise RuntimeError('Peer failed before diagnostic replay')
            if label != 'shared0':
                entry = checkpoints[label[1:]][label[0]]
                learner.restore(case/'checkpoints'/entry['path'], entry['sha256'], entry['metadata'])
                if tensor_digest(dict(learner.model.named_parameters())) != entry['bf16']:
                    raise RuntimeError(f'Changed checkpoint {label}')
            with prefetch(sampler, tokenizer, valid, config, test, prompts, pair):
                results[label] = diagnostics.condition(case, label, learner.model, initial, sampler, tokenizer,
                                                       valid, config, test, prompts)
            print('FROZEN_LOGITS', pair.arm, label, cache.size, cache.hits, cache.misses, flush=True)
    return collect(case, pair, results, identity)
