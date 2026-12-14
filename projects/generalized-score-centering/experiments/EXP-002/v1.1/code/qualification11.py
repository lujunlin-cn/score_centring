"""Three independent six-card author_smoke workers per phase, under the job lock.

The controller supplies run_group(name, work, entry, args) and a Unix deadline.
Each entry is a filename in release/code. The controller inserts WORK and SLOT.

    smoke11.py WORK SLOT 2 --continuous --deterministic
    smoke11.py WORK SLOT 1 --deterministic
    smoke11.py WORK SLOT 2 --deterministic  # fresh processes, sealed step 1 linked in
    compare11.compare(continuous, restarted)  # coordinator, CPU only
    probe11.py WORK SLOT 0 RESTARTED
    eval_probe11.py WORK SLOT {0,1,2} RESTARTED  # initial, A2, B2 separately

Only completed phases can be reused. An interrupted phase gets a fresh directory
on retry, preserving all prior process logs, partial checkpoints and barriers.
"""
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import traceback
from types import SimpleNamespace
import uuid

import numpy as np

import stats11
from runtime11 import SEEDS, digest, publish, read


def _check_clock(deadline):
    if not math.isfinite(deadline) or time.time() >= deadline:
        raise TimeoutError('Engineering allocation expired')


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _inventory(work, deadline):
    files = {}
    for path in sorted(work.rglob('*')):
        if path.suffix in ('.json', '.pt'):
            _check_clock(deadline)
            files[path.relative_to(work).as_posix()] = _sha(path)
    if not files:
        raise ValueError(f'No engineering evidence in {work}')
    return files


def _stage(folder, name, previous, deadline, action):
    _check_clock(deadline)
    attempts = folder/'attempts'/name
    index = folder/'completed'/f'{name}.json'
    if index.exists():
        receipt = read(index)
        if (receipt['name'] != name or receipt['previous'] != previous
                or not re.fullmatch('[a-f0-9]{32}', receipt['attempt'])):
            raise ValueError(f'Invalid engineering chain at {name}')
        attempt = attempts/receipt['attempt']
        work = attempt/'work'
        if read(attempt/'prepared.json') != receipt or receipt['files'] != _inventory(work, deadline):
            raise ValueError(f'Changed engineering evidence at {name}')
    else:
        if any(attempts.glob('*/sealed.json')) or (folder/'qualification.json').exists():
            raise ValueError(f'Missing engineering index at {name}')
        attempt = attempts/uuid.uuid4().hex
        work = attempt/'work'
        work.mkdir(parents=True)
        started = time.time()
        publish(attempt/'started.json', dict(name=name, previous=previous, started=started, deadline=deadline))
        try:
            action(work)
            files = _inventory(work, deadline)
            _check_clock(deadline)
            receipt = dict(name=name, previous=previous, attempt=attempt.name, files=files,
                           started=started, ended=time.time())
            publish(attempt/'prepared.json', receipt)
            publish(index, receipt)
        except BaseException as exc:
            error = dict(name=name, attempt=attempt.name, at=time.time(), error=traceback.format_exc())
            publish(attempt/'failure.json', error)
            if isinstance(exc, ValueError):
                publish(folder/'failed.json', error)
            raise
    checksum = digest(receipt)
    publish(attempt/'sealed.json', dict(sha256=checksum))
    return work, checksum


def _check_smoke(work, steps, resumed):
    for seed in SEEDS:
        case = work/str(seed)
        result = read(case/f'result_{steps}.json')
        settings = read(case/'training_identity.json')['identity']['smoke']
        if (settings['deterministic'] is not True or settings['warn_only'] is not False
                or result['seed'] != seed or result['steps'] != steps or result['resumed_from'] != resumed
                or result['last_index_sha256'] != digest(read(case/f'checkpoints/step_{steps:02d}.json'))):
            raise ValueError(f'Unexpected smoke checkpoint at {case}')


def _compare(work, continuous, restarted):
    from compare11 import compare
    report = compare(continuous, restarted)
    publish(work/'parity.json', report)
    if (report['status'] != 'COMPLETE' or report['exact'] is not True
            or [row['seed'] for row in report['seeds']] != list(SEEDS)):
        raise ValueError(f'Paired restart comparison failed, see {work / "parity.json"}')


def _verify_moments(row):
    """Recompute F-U from the stored quadratic form and check its direct VJP reference."""
    h = stats11.check_gram(row['gram'], 8)
    rewards = row['rewards']
    if (h.shape != (8, 8) or len(rewards) != 8 or not set(rewards) <= {0, 1}
            or (h.diagonal() <= 0).any() or not np.isfinite(row['proxy']).all() or min(row['proxy']) < 0):
        raise ValueError('Invalid engineering score or reward')
    proof = row['verification']
    direct = np.asarray(proof['direct'], dtype=float)
    measured = np.asarray(proof['quadratic'], dtype=float)
    coeff = [stats11.coefficients(rewards, weights)[0] for weights in (np.ones(8), h.diagonal())]
    predicted = np.array([[np.dot(c*c, h.diagonal()), c @ h @ c] for c in coeff])
    if (proof['zero_control'] is not True or direct.shape != (2, 2) or measured.shape != (2, 2)
            or not np.isfinite(direct).all() or (direct < 0).any()
            or not np.allclose(measured, predicted, atol=0, rtol=1e-12)):
        raise ValueError('Invalid direct VJP or F-U quadratic form')
    denominator = direct[0, 1]
    errors = np.abs((measured[1] - measured[0]) - (direct[1] - direct[0]))
    expected = [proof['delta_D_error'], proof['delta_M_error']]
    if (not np.array_equal(errors, expected) or proof['tolerance'] != .005 * denominator
            or (errors > .005 * denominator).any()):
        raise ValueError('F-U numerical error or tolerance mismatch')
    if len(set(rewards)) == 1:
        if direct.any() or measured.any():
            raise ValueError('Constant rewards changed the engineering gradient')
        return None
    if denominator <= 0:
        raise ValueError('Missing positive M_U for mixed rewards')
    return errors / denominator


def _check_batch(batch, tokens):
    """Check H5 against both saved U/P vectors for every scaling and mixture."""
    proof = batch['verification']
    h = stats11.check_gram(batch['gram'], 2)
    direct = stats11.check_gram(proof['direct_UP'], 2)
    transform = np.array([[1., 0.], [1., 1.]])
    predicted = transform @ h @ transform.T
    delta = np.abs(predicted - direct).max()
    scale = np.abs(direct).max()
    if (batch['tokens'] != tokens or proof['token_factor'] != 14 / tokens
            or direct.shape != (2, 2) or h.shape != (2, 2) or scale <= 0
            or not np.array_equal(predicted, proof['predicted_UP'])
            or proof['max_abs'] != delta or proof['scale'] != scale or delta > 1e-6 * scale):
        raise ValueError('Invalid H5 direct vector reconstruction')
    factors = {'token': 14 / tokens, 'count': 14 / 64, 'raw': 1 / 8}
    pairs = {(mode, weight) for mode in factors for weight in (0., .125, .5, 1.)}
    for item in proof['scaling']:
        key = item['mode'], item['coefficient']
        if key not in pairs:
            raise ValueError('Unexpected H5 scaling or coefficient')
        pairs.remove(key)
        mode, coefficient = key
        for matrix, mix, prefix in ((h, [1., coefficient], ''), (direct, [1.-coefficient, coefficient], 'direct_')):
            norm = factors[mode] * math.sqrt(max(0., np.array(mix) @ matrix @ mix))
            clipped = norm * min(1., 1. / (norm + 1e-6))
            if (not math.isclose(item[prefix + 'norm'], norm, rel_tol=1e-12)
                    or not math.isclose(item[prefix + 'clipped'], clipped, rel_tol=1e-12)):
                raise ValueError('H5 norm or clipping mismatch')
        if abs(item['clipped'] - item['direct_clipped']) > 1e-6 * max(1., item['direct_clipped']):
            raise ValueError('H5 direct clipped vector mismatch')
    if pairs:
        raise ValueError('Incomplete H5 scaling checks')


def _check_gram(work, source):
    bounds = np.zeros(2)
    for seed in SEEDS:
        case = work/str(seed)
        smoke = read(source/str(seed)/'training_identity.json')['identity']['smoke']
        summary = read(case/'summary.json')
        timings = [read(case/f'timing_{i}.json') for i in range(8)]
        if (summary['seed'] != seed or summary['cache_hits'] != 32 or summary['rows'] != timings
                or summary['dual_replay'] is not True):
            raise ValueError(f'Incomplete engineering Gram and cache evidence at {case}')
        tokens = 0
        positive_pair = False
        for i, timing in enumerate(timings):
            trace = read(case/f'trace_{i}.json')
            row = read(case/f'gram_{i}.json')
            if (trace['semantic_id'] != digest(['engineering_probe', smoke['semantic_id'], i])
                    or row['semantic_id'] != trace['semantic_id'] or row['trace_sha256'] != digest(trace)
                    or row['rewards'] != trace['rewards'] or row['lengths'] != [len(t['tokens']) for t in trace['outcomes']]
                    or row['truncated'] != [t['truncated'] for t in trace['outcomes']]
                    or timing['valid_tokens'] != trace['valid_tokens'] or sum(row['lengths']) != trace['valid_tokens']
                    or timing['gram_s'] != row['gram_s'] or timing['repeat_s'] != row['repeat_s']
                    or (row['local'] is not None) != (i < 2) or (row['local2'] is not None) != (i < 2)):
                raise ValueError(f'Invalid engineering trajectory binding at {case}, group {i}')
            tokens += trace['valid_tokens']
            stats11.verify_diagnostic(row, seed)
            error = _verify_moments(row)
            if error is not None:
                bounds = np.maximum(bounds, error)
            if i < 2:
                initial = read(case/f'initial_{i}.json')
                stats11.verify_pair(row, initial, seed)
                baseline = _verify_moments(initial)
                if baseline is not None and error is not None:
                    positive_pair = True
                    bounds = np.maximum(bounds, baseline)
        if not positive_pair:
            raise ValueError(f'Missing initial and updated paired positive M_U at {case}')
        _check_batch(read(case/'batch.json'), tokens)
    return {'d': float(bounds[0]), 'g': float(bounds[1])}


def _check_eval(work, source, label):
    for seed in SEEDS:
        case = source/str(seed)
        identity = read(case/'training_identity.json')['identity']
        if label == 'initial':
            weight = identity['pins']['weights_sha256']
        else:
            weight = read(case/'checkpoints/step_02.json')['arms'][label[0]]['sha256']
        target = work/str(seed)
        summary = read(target/f'eval_{label}.json')
        if (summary['label'] != label or summary['seed'] != seed or summary['weight'] != weight
                or summary['count'] != 32 or len(summary['seconds']) != 32):
            raise ValueError(f'Unexpected evaluation identity at {target}')
        for i in range(32):
            trace = read(target/label/f'{i:02d}.json')
            if trace['semantic_id'] != digest(['engineering_eval', identity['smoke']['semantic_id'], i]):
                raise ValueError(f'Unexpected engineering evaluation input at {target}, row {i}')


def _clocks(continuous, gram, evaluations):
    import engineering_summary
    hashes = {}
    # timings validates all three concurrent training, Gram and evaluation clocks.
    # Its historical four-card scenarios are excluded from the six-card handoff.
    args = SimpleNamespace(train=continuous, gram=gram, eval=evaluations, fixed=Decimal(0))
    details = engineering_summary.timings(args, hashes)
    if details['evaluation_points'] != list(engineering_summary.LABELS) or details['extrapolated_points']:
        raise ValueError('Expected all three measured 32-question evaluations')
    timings = {key: float(details['budget_inputs'][key])
               for key in ('step', 'group', 'detailed', 'repeat', 'evaluation')}
    if not all(0 < value < math.inf for value in timings.values()):
        raise ValueError('Invalid engineering timing')
    clocks = {key: details[key] for key in ('rounds', 'seed_clocks', 'stage_clocks', 'setup',
                                           'evaluation_points', 'projected_32_step_checkpoint_bytes')}
    return dict(timings=timings, input_sha256=hashes, clocks=json.loads(json.dumps(clocks, default=float,
                                                                                 allow_nan=False)))


def qualify(folder, release, run_group, deadline):
    """Return only measured timing inputs and audit evidence to the six-card controller."""
    _check_clock(deadline)
    folder, release = Path(folder).resolve(), Path(release).resolve()
    manifest = read(release/'release.json')
    sources = dict(commit=manifest['commit'], release_sha256=_sha(release/'release.json'), layout='six')
    identity = dict(engineering=True, sources=sources, seeds=list(SEEDS), deadline=deadline)
    publish(folder/'identity.json', identity)
    if (folder/'failed.json').exists():
        raise ValueError('Refusing to bypass a recorded engineering failure')
    previous = digest(identity)
    stages = {}

    def stage(name, action):
        nonlocal previous
        work, previous = _stage(folder, name, previous, deadline, action)
        stages[name] = dict(work=str(work), receipt_sha256=previous)
        return work

    def smoke(work, name, args, first=None):
        publish(work/'sources.json', sources)
        if first is not None:
            # The same frozen step-1 tensors, indexes and process receipts survive
            # a failed resume. Step 2 always writes its own new attempt directory.
            for seed in SEEDS:
                shutil.copytree(first/str(seed), work/str(seed), copy_function=os.link)
        run_group(name, work, 'smoke11.py', [*args, '--deterministic'])
        _check_smoke(work, int(args[0]), int(first is not None))

    continuous = stage('continuous', lambda work: smoke(work, 'continuous', ['2', '--continuous']))
    first = stage('first', lambda work: smoke(work, 'first', ['1']))
    restarted = stage('restarted', lambda work: smoke(work, 'restarted', ['2'], first))
    parity = stage('compare', lambda work: _compare(work, continuous, restarted))

    def probe(work):
        run_group('gram', work, 'probe11.py', ['0', str(restarted)])
        publish(work/'error_bounds.json', _check_gram(work, restarted))

    gram = stage('gram', probe)
    evaluations = []
    for index, label in enumerate(('initial', 'A2', 'B2')):
        name = 'eval_' + label.lower()

        def evaluate(work):
            run_group(name, work, 'eval_probe11.py', [str(index), str(restarted)])
            _check_eval(work, restarted, label)

        evaluations.append(stage(name, evaluate))
    _check_clock(deadline)
    result = _clocks(continuous, gram, evaluations)
    result.update(identity=identity, stages=stages, parity_sha256=_sha(parity/'parity.json'),
                  error_bounds=read(gram/'error_bounds.json'))
    _check_clock(deadline)
    publish(folder/'qualification.json', result)
    return result
