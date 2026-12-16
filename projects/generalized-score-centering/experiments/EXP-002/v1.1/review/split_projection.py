"""Evaluate directions on disjoint responses using the stored joint parameter Gram."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from group_evidence import K, SEEDS, checked_matrix, draw, read_data
from token_evidence import ARCHIVE, HASHES_SHA, sha


def splits(size, intact):
    for selected in combinations(range(K), size):
        left = np.zeros(K, dtype=bool)
        left[list(selected)] = True
        if not intact or np.array_equal(left[::2], left[1::2]):
            yield left


def coefficients(rewards, selected, baseline=None):
    weights = np.zeros(K)
    subset = rewards[selected]
    if baseline is None:
        weights[selected] = (subset - subset.mean()) / (len(subset) - 1)
    else:
        weights[selected] = (subset - baseline) / len(subset)
    return weights


def normalize(coeff, gram):
    if not np.any(coeff):
        return coeff
    length = np.sqrt(coeff @ gram @ coeff)
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Degenerate direction')
    return coeff / length


def record(row, size, intact, baseline):
    y = np.array(row['rewards'], float)
    centered = np.array(row['gram'], float)
    ordinary = np.array(row['raw_gram'], float)
    joint = np.array(row['cross_gram'], float)
    matrix = checked_matrix(np.block([[centered, joint], [joint.T, ordinary]]), 2 * K)
    values = []
    for left in splits(size, intact):
        c = coefficients(y, left)
        target = coefficients(y, ~left, baseline)
        s = normalize(c, centered)
        x = normalize(c, ordinary)
        first = target @ centered @ s
        second = target @ joint @ x
        # Check against the difference of two squared errors in the joint space.
        sc_error = np.r_[s - target, np.zeros(K)]
        raw_error = np.r_[-target, x]
        difference = raw_error @ matrix @ raw_error - sc_error @ matrix @ sc_error
        if not np.isclose(difference, 2 * (first - second), rtol=1e-8, atol=1e-6):
            raise ValueError('Inconsistent matched-step identity')
        ordinary_target = None if baseline is not None else target @ (joint.T @ s - ordinary @ x)
        values.append((first, second, ordinary_target, bool(np.any(c) and np.any(target))))
    sc, raw, other, usable = zip(*values)
    return dict(id=row['semantic_id'], seed=row['binding']['seed'], correct=int(y.sum()),
                splits=len(sc), usable=sum(usable), centered=float(np.mean(sc)),
                ordinary=float(np.mean(raw)), gap=float(np.mean(sc) - np.mean(raw)),
                alternate_target=float(np.mean(other)) if baseline is None else None)


def summarize(rows, indices):
    groups = [r for seed_rows in rows for r in seed_rows]
    def metric(key):
        samples = np.array([[q[key] for q in group] for group in rows])
        draws = np.take_along_axis(samples[:, None, :], indices, axis=2).mean(axis=2)
        combined = draws.mean(axis=0)
        return dict(by_seed=draws[:, 0].tolist(), mean=float(combined[0]),
                    ci95=np.quantile(combined[1:], [0.025, 0.975]).tolist())

    summary = {name: metric(name) for name in ('centered', 'ordinary', 'gap')}
    if groups[0]['alternate_target'] is not None:
        summary['alternate_target'] = metric('alternate_target')
    summary.update(questions=len(groups), with_both=sum(q['usable'] > 0 for q in groups),
                   mixed=sum(0 < q['correct'] < K for q in groups),
                   nonzero_pairs=sum(q['usable'] for q in groups),
                   partitions=sum(q['splits'] for q in groups),
                   positive=sum(q['gap'] > 0 for q in groups),
                   negative=sum(q['gap'] < 0 for q in groups))
    return summary


def calculate():
    inventory = (ARCHIVE / 'hashes.json').read_bytes()
    if sha(inventory) != HASHES_SHA:
        raise ValueError('Source inventory mismatch')
    manifest = {r['path']: r for r in json.loads(inventory)['files']}
    data = [read_data(None, manifest, seed) for seed in SEEDS]
    original = json.loads(Path(__file__).with_name('group_evidence.json').read_bytes())
    modes = [(4, True, None), (4, False, None), (2, True, None), (6, True, None)]
    modes.extend((n, n == 6, b) for n in (6, 7) for b in (0, 0.5, 1))
    result = dict(analysis='Post-hoc projections, disjoint folds at fixed A32', seeds=SEEDS,
                  inventory_sha256=HASHES_SHA)
    for split in ('cal', 'hold'):
        indices = []
        for seed in SEEDS:
            key = 'detail_' + split
            hashes = {}
            indices.append(draw(seed, key, 8, hashes))
            if hashes[key] != original['resampling'][str(seed)][key]:
                raise ValueError('Resampling mismatch')
        reports = []
        for size, intact, baseline in modes:
            groups = [[record(r, size, intact, baseline) for r in part[split][:8]] for part in data]
            summary = summarize(groups, np.array(indices))
            reports.append(dict(direction_n=size, preserve_pairs=intact, reference_baseline=baseline,
                                summary=summary))
            if size == 4 and intact:
                reports[-1]['rows'] = groups
        result[split] = reports
    return result


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Use Python without -O')
    print(json.dumps(calculate(), indent=2, allow_nan=False))
