"""Verify the immutable two-host preflight snapshot and write the gate metrics to stdout."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / 'logs/g02_parity_short.tar.gz'
PIN = '9f87f2d4cfcc9c97ef491b29c20b2737febe7278f95b74c3fd617e6ee59e0062'


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_short(get, node, model, raw, length, emit):
    suffix = 'short' if length == 3 else 'short_8'
    baseline = None
    for arm in ('A', 'B') if node == 0 else ('A',):
        row = get(f'g02/node_{node}/gradient/pair_0_1/{model}_{arm}_{suffix}.json')
        require(row['tokens'] == raw['ids'][:length] and row['q_sha256'] == raw['short_q'][str(length)],
                'Short replay lost trajectory binding')
        data = row['cached']
        require(data['elements'] == (596049920, 1720574976)[node] and len(data['data']) == data['tensors'] == 310,
                'Incomplete gradient')
        comparisons = [('prefix', row['prefix'], data)]
        if arm == 'A':
            baseline = data
        else:
            comparisons.append(('initial_ab', data, baseline))
        for name, measured, reference in comparisons:
            require(measured['data'].keys() == reference['data'].keys(), 'Missing tensors')
            for tensor, vector in measured['data'].items():
                require(all(0 <= x < math.inf for x in vector), tensor)
                require(math.isclose(vector[1], reference['data'][tensor][0], rel_tol=1e-6), tensor)
            expected = math.hypot(*(v[1] for v in measured['data'].values()))
            delta = math.hypot(*(v[2] for v in measured['data'].values()))
            rel = delta / expected
            require(math.isclose(rel, measured['rel_l2'], rel_tol=1e-12), 'Relative L2')
            emit(model, arm, 8, length, name + '_rel_l2', rel, 0.015625)


def main():
    require(sha(SNAPSHOT.read_bytes()) == PIN, 'Snapshot mismatch')
    launch = json.loads((ROOT / 'formal_launch.json').read_text())
    freeze = json.loads((ROOT / 'gate_freeze_g02.json').read_text())
    marks = []

    def emit(model, arm, width, length, metric, value, limit=None):
        require(math.isfinite(value), metric)
        if limit is not None:
            require(0 <= value <= limit, metric)
        marks.append([model, arm, width, length, metric, value, limit, 'PASS' if limit is not None else 'observed'])

    with tarfile.open(SNAPSHOT) as archive:
        def raw(path):
            return archive.extractfile(path).read()

        def get(path):
            return json.loads(raw(path))

        require(sha(raw('jobs/chain.py')) == launch['sources']['continue_after_gates.py'], 'Supervisor')
        states = [get(f'g02/node_{i}/run_manifest.json') for i in (0, 1)]
        require(states[0]['identity'] == states[1]['identity'], 'Identity mismatch')
        matrix = get('g02/parity/merged/summary.json')
        require(len(matrix) == 32, 'Matrix length')
        rows = {(r['model'],r['batch'],r['length']): r for r in matrix}
        for node, state in enumerate(states):
            model = ('Qwen3-0.6B', 'Qwen3-1.7B')[node]
            require(state['host'] == freeze['host'][node] and state['model'] == model, 'Host or model')
            require(state['peer_id'] == states[1-node]['instance'], 'Peer mismatch')
            require(state['training_updates'] == 0 and state['passed'][-1] == 'parity', 'Unexpected stage')
            expected = {k:v for k,v in freeze['release']['files'].items()
                        if k not in ('data_manifest.json', 'prompt_manifest.json', 'launch_experiment.sh')}
            require(state['code'] == expected, 'Frozen files')
            log = raw('jobs/gsc06-chain-' + ('master', 'worker')[node] + '.log').decode()
            require(ast.literal_eval(log.split(' WAIT '+launch['gate']+' ')[1]) == launch['commands'][node],
                    'Supervisor command differs')
            grad_log = raw(f'g02/node_{node}/logs/gradient_pair_0_1.log').decode(errors='replace').splitlines()
            scalar, = [float(line.split()[1]) for line in grad_log if line.startswith('SCALAR ')]
            emit(model, 'B', None, None, 'objective_error', scalar, 1e-12)
            for width in (1, 2, 4, 8):
                file = f'{model}_{width}.json'
                pair = '0_1' if width in (1, 8) else '2_3'
                source = get(f'g02/node_{node}/parity/pair_{pair}/{file}')
                require(source == get('g02/parity/merged/' + file), 'Merged payload')
                seed = json.dumps([2026121102, 'parity', model, width], separators=(',', ':')).encode()
                expected_seed = int(sha(seed)[:16],16) & ((1<<63)-1)
                require(len(source['ids']) == len(source['metrics']) == 1024 and
                        all(len(row) == width for row in source['ids'] + source['metrics']), 'Missing positions')
                for length in (32, 128, 512, 1024):
                    row = rows[model, width, length]
                    require(row['seed'] == expected_seed, 'Parity seed mismatch')
                    measures = [r for position in source['metrics'][:length] for r in position]
                    require(all(len(r) == 5 and all(math.isfinite(x) for x in r) for r in measures), 'Nonfinite')
                    maxima = list(map(max, zip(*measures)))
                    for metric, value in zip(('max_abs','max_tv','max_kl','max_row_error'),
                                             [*maxima[:3], max(maxima[3:])], strict=True):
                        require(row[metric] == value, metric)
                        limit = 2e-6 if metric in ('max_abs', 'max_row_error') else None
                        emit(model, '', width, length, metric, value, limit)
                if width == 8:
                    for length in (3,8):
                        check_short(get, node, model, source, length, emit)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['model','arm','batch','length','metric','value','upper_limit','status'])
    writer.writerows(marks)


if __name__ == '__main__':
    main()
