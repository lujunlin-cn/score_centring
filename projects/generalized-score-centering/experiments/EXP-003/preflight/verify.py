"""Verify each archived probability row and summarize the paired preflight."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs' / 'RUN-001'
SIZES = ('0.6B', '1.7B')
BACKENDS = ('eager', 'sdpa')
ATOL = 2e-6


def load_array(archive, name):
    with archive.extractfile('results/' + name) as f:
        return np.load(io.BytesIO(f.read()), allow_pickle=False)


def verify(archive, size, case, data, backend):
    result = data[backend]
    key = f'{size}_{case}'
    q = load_array(archive, key + '_vllm.npy')
    assert hashlib.sha256(q.tobytes()).hexdigest() == data['q_sha256']
    with load_array(archive, f'{key}_{backend}.npz') as arrays:
        paths = dict(vllm=q, **arrays)
    reference = 'prefix' if case == 'fixed' else 'full'
    assert reference == result['reference']
    assert len(data['targets']) == len(result['positions']) == len(data['sampler_errors'])
    assert len(data['targets']) == (13 if case == 'fixed' else 8)
    assert max(data['sampler_errors']) <= ATOL
    if case == 'rollout':
        assert data['targets'] == data['draws']
    for values in paths.values():
        assert values.shape == (len(data['targets']), 151936)
        assert np.isfinite(values).all() and values.min() >= 0
        assert np.abs(values.sum(axis=1, dtype=np.float64) - 1).max() <= ATOL
    for name, peak in result['maxima'].items():
        a, b = name.split('_')
        errors = np.abs(paths[a] - paths[b]).max(axis=1)
        np.testing.assert_array_equal(errors, [r['max_errors'][name] for r in result['positions']])
        assert float(errors.max()) == peak
    p = paths[reference].astype(np.float64)
    q = q.astype(np.float64)
    p /= p.sum(axis=1, keepdims=True)
    q /= q.sum(axis=1, keepdims=True)
    for i, row in enumerate(result['positions']):
        assert i == row['position'] and row['token'] == data['targets'][i]
        diff = q[i] - p[i]
        bias_sq = np.dot(diff, diff)
        variance = np.dot(q[i], 1 - q[i])
        second = 1 - 2 * np.dot(p[i], q[i]) + np.dot(p[i], p[i])
        np.testing.assert_allclose([bias_sq, variance, second, np.abs(diff).sum() / 2],
                                   [row['bias_sq'], row['var_trace'], bias_sq + variance, row['tv']],
                                   rtol=1e-11, atol=1e-13)
        assert row['q_top'] == q[i].argmax() and row['p_top'] == p[i].argmax()
    errors = [r['max_errors']['vllm_' + reference] for r in result['positions']]
    assert result['gate'] == ('PASS' if max(errors) <= ATOL else 'FAIL')
    return errors


def verify_replay():
    run = ROOT / 'runs' / 'RUN-002'
    logs = run / 'logs'
    for index in logs.glob('*/index.json'):
        for entry in json.loads(index.read_text()):
            assert hashlib.sha256((index.parent / entry['path']).read_bytes()).hexdigest() == entry['sha256']
    path = run / 'paired-probabilities.tar.gz'
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == 'e2b5546f64bba216bfcbc51b7de16237621118c389b15365a18760eee037d45b'
    rows = []
    with tarfile.open(path) as archive:
        for size in SIZES:
            original, = logs.glob(f'paired_replay/j-*/artifacts/d/{size}/summary.json')
            rerun, = logs.glob(f'default/j-*/artifacts/final/{size}/summary.json')
            before = json.loads(original.read_text())['cases']
            after = json.loads(rerun.read_text())['cases']
            for case, count in [('rollout', 8), ('fixed', 13), ('long', 32), ('repeat', 8)]:
                key = 'NRMA_' + case
                item = after[key]
                for name in ('q_sha256', 'ids', 'errors', 'seed', 'prompt'):
                    assert item[name] == before[key][name], (size, case, name)
                if case == 'repeat':
                    assert item['q_sha256'] == after['NRMA_rollout']['q_sha256']
                if case == 'rollout':
                    assert item['first_grad_norm'] > 0 and item['grad_forward_error'] == 0
                assert item['pass'] and len(item['events']) == count
                for i, event in enumerate(item['events']):
                    end = len(item['prompt']) + i
                    assert event['kv'] == [end] * 28
                    assert event['positions'] == (list(range(end)) if case == 'fixed' or not i else [end-1])
                with archive.extractfile(f'd/{size}/{key}.npz') as f:
                    with np.load(io.BytesIO(f.read()), allow_pickle=False) as arrays:
                        q, p, raw = (arrays[name] for name in ('q', 'p', 'direct'))
                assert q.shape == p.shape == (count, 151936)
                assert hashlib.sha256(q.tobytes()).hexdigest() == item['q_sha256']
                np.testing.assert_array_equal(raw, p)
                diff = np.abs(q - p).max(axis=1)
                np.testing.assert_array_equal(diff, item['errors'])
                assert max(float(diff.max()), item['learner_row_error'], item['row_error']) <= ATOL
                a, b = q.astype(np.float64), p.astype(np.float64)
                for matrix in (a, b):
                    for row in matrix:
                        row /= math.fsum(row)
                bias = np.mean(np.einsum('ij,ij->i', a-b, a-b))
                var = np.mean(np.einsum('ij,ij->i', a, 1-a))
                # Rounding in the two near-unit normalizers affects the L2 norm at FP64 scale.
                rms_error = abs(math.sqrt(bias) - math.sqrt(item['mean_bias_sq']))
                assert rms_error <= 16 * np.finfo(np.float64).eps
                np.testing.assert_allclose(var, item['mean_var_trace'], rtol=1e-11, atol=1e-27)
                rows.append(dict(model=size, case=case, n=count, max_abs=float(diff.max()),
                                 direct_error=item['direct'], sampler_row_error=item['row_error'],
                                 learner_row_error=item['learner_row_error'], mean_bias_sq=bias,
                                 mean_var_trace=var, rms_crosscheck_error=rms_error,
                                 grad_norm=item.get('first_grad_norm'),
                                 q_sha256=item['q_sha256'], gate='PASS'))
    with (run / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Verified Qwen3 cache replay and default entry point', sum(r['n'] for r in rows), 'positions')


def main():
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    run_dir = RUN / 'logs'
    for entry in json.loads((run_dir / 'index.json').read_text()):
        assert hashlib.sha256((run_dir / entry['path']).read_bytes()).hexdigest() == entry['sha256']
    job, = run_dir.glob('j-*')
    raw = job / 'artifacts' / 'results'
    source = RUN / 'results.tar.gz'
    with source.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == '43a55f1fbab51e073b97ba3175a93068aa46ddfd0a6c911daa391c02432bb4ac'
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.0), sharey=True)
    with tarfile.open(source) as archive:
        for index, size in enumerate(SIZES):
            filename = size + '.json'
            contents = (raw / filename).read_bytes()
            assert archive.extractfile('results/' + filename).read() == contents
            model = json.loads(contents)
            assert model['threshold'] == ATOL
            for j, case in enumerate(('fixed', 'rollout')):
                data = model['cases'][case]
                ax = axes[index, j]
                for backend, color, marker in zip(BACKENDS, ('#2a5892', '#c14f25'), ('o', '^')):
                    errors = verify(archive, size, case, data, backend)
                    values = data[backend]
                    positions = values['positions']
                    peak = int(np.argmax(errors))
                    means = {f'mean_{key}': np.mean([r[key] for r in positions])
                             for key in ('bias_sq', 'var_trace', 'tv', 'kl')}
                    rows.append(dict(model=size, case=case, backend=backend, n=len(errors),
                                     peak=peak, max_abs=max(errors), mean_abs_max=np.mean(errors),
                                     over_limit=sum(v > ATOL for v in errors),
                                     top1_changes=sum(r['q_top'] != r['p_top'] for r in positions),
                                     **means, **values['maxima'], sampler_row_error=max(data['sampler_errors']),
                                     hf_row_error=max(values['row_sum_error'].values()), gate=values['gate']))
                    ax.plot(range(len(errors)), errors, color=color, marker=marker, ms=4, label=backend)
                ax.set_title(f'Qwen3-{size}-Base   /   ' + ('Fixed prefixes' if case == 'fixed' else 'Sampled continuation'), loc='left', fontsize=11)
                ax.axhline(ATOL, color='#535b64', ls='--', lw=1, label='Gate 2e-6')
                ax.set_yscale('log')
                ax.set_ylim(1e-7, .15)
                ax.set_xticks(range(len(errors)))
                ax.grid(axis='y', alpha=.21)
                ax.spines[['top', 'right']].set_visible(False)
    fig.supylabel('Max absolute probability difference', x=.025, fontsize=11)
    fig.supxlabel('Response position (zero-based)', fontsize=11, y=.045)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=(.04, .07, 1, .935), h_pad=1.8)
    (RUN / 'figures').mkdir(exist_ok=True)
    fig.savefig(RUN / 'figures' / 'position_errors.png', dpi=160)
    with (RUN / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Verified', len(rows), 'comparisons,', sum(r['n'] for r in rows), 'positions')


if __name__ == '__main__':
    main()
    verify_replay()
