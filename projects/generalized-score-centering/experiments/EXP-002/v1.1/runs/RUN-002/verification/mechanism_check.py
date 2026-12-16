"""Post-hoc algebra on the unchanged A32 holdout. No sampling or model execution."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'code'))
from stats11 import SEEDS, terms, weights_for
from runtime11 import digest


def read_rows(folder):
    rows = []
    for i in range(64):
        record = json.loads((folder / f'row_{i:03d}.json').read_bytes())
        row = record['data']
        if digest(row) != record['sha256'] or row['binding']['index'] != i:
            raise ValueError('Unsealed or reordered row')
        rows.append(row)
    return rows


def benefit_bound(stats, variable):
    linear = stats[f'M_{variable}_uv'].mean()
    quadratic = stats[f'M_{variable}_vv'].mean()
    weight = float(np.clip(-linear / quadratic, 0, 1)) if quadratic > 0 else 0.0
    improvement = -(2 * linear + weight * quadratic) * weight
    return dict(weight=weight, improvement=improvement)


def components(rows):
    stats = terms(rows)
    k = 8
    reward = np.array([r['rewards'] for r in rows], dtype=float)
    gram = np.asarray([r['gram'] for r in rows])
    energy = gram.diagonal(axis1=1, axis2=2)
    total = energy.sum(axis=1, keepdims=True)
    h = energy / total
    if not np.isfinite(h).all() or (h >= 1).any():
        raise ValueError('Post-hoc decomposition requires nondegenerate positive peer sums')
    p = reward.mean(axis=1, keepdims=True)
    q = (h * reward).sum(axis=1, keepdims=True)
    a = (k / (k-1))**2
    fitting = -a * total[:, 0] * (q[:, 0] - p[:, 0])**2 / k**2
    leverage = (energy * (reward-q)**2 * ((1-h)**(-2) - a)).sum(axis=1) / k**2
    diag = stats['D_F'] - stats['D_U']
    full = stats['M_F'] - stats['M_U']
    np.testing.assert_allclose(fitting+leverage, diag, rtol=1e-11, atol=1e-7)
    # Center each ordered pair's two baselines on the same six remaining draws.
    # Under conditional independence and zero-mean scores this targets P_F - P_U.
    contrast = np.zeros(len(rows))
    for sign, w in [(1, energy), (-1, np.ones_like(energy))]:
        for i in range(k):
            for j in range(i+1, k):
                other = [t for t in range(k) if t not in (i, j)]
                denom = w[:, other].sum(axis=1)
                if (denom <= 0).any():
                    raise ValueError('Cannot center a pair on zero total weight')
                base = (w[:, other] * reward[:, other]).sum(axis=1) / denom
                def shift(index):
                    return w[:, index] * (reward[:, index]-base) / (denom+w[:, index])
                contrast += sign * 2 * gram[:, i, j] * shift(i) * shift(j) / k**2
    values = dict(B=stats['M_U'], d=diag, g=full, r=full-diag, fit=fitting,
                  leverage=leverage, pair_contrast=contrast, pair_minus_r=contrast-full+diag)
    bounds = {name: benefit_bound(stats, name) for name in ('P', 'F')}
    return values, bounds


def calculate(root):
    original = json.loads((root/'result/logs/statistics.json').read_bytes())
    samples, ceilings = [], {}
    for seed, reference in zip(SEEDS, original['seeds'], strict=True):
        rows = read_rows(root/'seeds'/str(seed)/'diagnostics/hold')
        vectors, bounds = components(rows)
        idx = {}
        weights = weights_for(seed,'hold',64,idx)
        if idx['hold'] != reference['index_hashes']['hold']:
            raise ValueError('Resampling mismatch')
        averages = {k: weights @ v for k, v in vectors.items()}
        if (averages['B'] <= 0).any():
            raise ValueError('Missing reference energy in a seed or bootstrap sample')
        samples.append(averages)
        ceilings[str(seed)] = bounds
    pooled = {k: np.mean([s[k] for s in samples],axis=0) for k in samples[0]}
    denom = pooled.pop('B')
    effects = {}
    for k, u in pooled.items():
        ratio = u / denom
        effects[k] = dict(value=ratio[0])
        if k in ('d', 'g'):
            interval = np.quantile(ratio[1:], [.0125, .9875])
            np.testing.assert_allclose(interval, original['metrics'][k]['ci975'], atol=1e-13, rtol=0)
            effects[k]['ci975'] = interval.tolist()
        else:
            effects[k]['ci95'] = np.quantile(ratio[1:], [.025,.975]).tolist()
        if k in ('d','g','r'):
            np.testing.assert_allclose(ratio[0],original['metrics'][k]['value'],atol=1e-13,rtol=0)
    ceiling = {k: float(np.mean([c[k]['improvement'] for c in ceilings.values()])/denom[0])
               for k in ('P','F')}
    return dict(scope='Exploratory, conditional on RUN-002 A32, 192 holdout groups, equal seed weights',
                effects=effects, in_sample_max_gain_vs_U=ceiling, in_sample_maximizers=ceilings,
                nonpositive_d_draws=int((pooled['d'][1:]<=0).sum()), draws=len(denom)-1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(json.dumps(calculate(args.run), allow_nan=False, indent=2))
