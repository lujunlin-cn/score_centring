"""Recompute the engineering tables from hx evidence without loading weights on Windows."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import tarfile


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value, *, ascii_only=False):
    data = json.dumps(value, ensure_ascii=ascii_only, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class Evidence:
    def __init__(self, archive):
        self.files = {}
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                require(not path.is_absolute() and '..' not in path.parts and member.isfile(), member.name)
                require(member.name not in self.files, 'Duplicate evidence member')
                self.files[member.name] = tar.extractfile(member).read()
        self.rows = []
        self.jobs = {}
        for name in self.files:
            if name.startswith('jobs/') and name.endswith('/status.json'):
                key = name.split('/')[1]
                status = self.read(name)
                require(status['state'] in ('SUCCEEDED', 'FAILED', 'CANCELLED'), key)
                source = f'jobs/{key}/source.py'
                if source in self.files:
                    require(self.sha(source) == status['script_sha256'], key)
                self.jobs[key] = {k:status[k] for k in ('job_id', 'request_id', 'state', 'exit_code',
                                                        'started_at', 'finished_at', 'script_sha256')}

    def read(self, name):
        return json.loads(self.files[name])

    def sha(self, name):
        return hashlib.sha256(self.files[name]).hexdigest()

    def metric(self, model, run, name, value, unit, source):
        require(source in self.files and math.isfinite(value), f'Invalid metric {name} for {run}')
        self.rows.append([model, run, name, value, unit, source])

    def successful(self, *names):
        for key in names:
            require(self.jobs[key]['state'] == 'SUCCEEDED' and self.jobs[key]['exit_code'] == 0, key)

    def checkpoint(self, model, run, step, receipt):
        base = f'ckpt/{model}/{run}/seeds/2026121401'
        folder = f'{base}/steps/{step:06d}'
        row = self.read(f'{folder}/manifest.json')
        seal = self.sha(f'{folder}/manifest.json')
        require(seal == self.read(f'{base}/head_{step:06d}.json') == self.read(f'{folder}/seal.json'), folder)
        policy = self.read(f'{base}/policy.json')
        require(row['step'] == step and all(row[k] == v for k, v in policy.items()), 'Policy drift')
        previous = digest(policy) if step == 1 else self.read(f'{base}/head_{step-1:06d}.json')
        require(row['previous'] == previous, 'Broken checkpoint history')
        records = row['files']
        expected = ['trace.json'] + [f'{a}_{r:03d}.pt' for a in 'AB' for r in range(policy['ranks'])]
        require([f['path'] for f in records] == expected, 'Incomplete checkpoint')
        trace_key = f'{folder}/trace.json'
        require(self.sha(trace_key) == records[0]['sha256'], 'Checkpoint trace hash')
        binding = digest([policy, step, previous, records[0]['sha256']])
        require(self.read(f'{folder}/binding.json') == binding == row['binding'], 'Step binding')
        saved = self.read(trace_key)
        require(saved['updates'] == receipt['updates'] and len(saved['groups']) == 8, 'Unpaired learner step')
        if 'keys' in receipt:
            require([digest(t) for t in saved['groups']] == receipt['keys'], 'Changed behavior')
        else:
            require(digest(saved['groups']) == receipt['proof']['trace'], 'Changed 14B behavior')
        for group in saved['groups']:
            rewards = [o['reward'] for o in group['outcomes']]
            require(len(rewards) == 8 and group['rewards'] == rewards, 'Reward mismatch')
            require(group['advantages'] == [2*(r - sum(rewards)/8) for r in rewards], 'Advantage mismatch')
            require(group['valid_tokens'] == sum(len(o['tokens']) for o in group['outcomes']), 'Mask error')
            require(group['q_sha256'] == digest([o['q_sha256'] for o in group['outcomes']]), 'q hash')
        stats = receipt.get('stats') or receipt['proof']['stats']
        require(stats['mixed_groups'] == sum(len(set(t['rewards'])) == 2 for t in saved['groups']), 'Mixed')
        require(stats['valid_tokens'] == sum(t['valid_tokens'] for t in saved['groups']), 'Token count')
        require(stats['correct'] == sum(sum(t['rewards']) for t in saved['groups']), 'Correct count')
        require(stats['q_sha256'] == digest([t['q_sha256'] for t in saved['groups']]), 'Group q hash')
        return seal

    @staticmethod
    def same_step(x, y):
        require(x['keys'] == y['keys'] and x['stats'] == y['stats'], 'Unmatched behavior')
        for arm in 'AB':
            left, right = x['updates'][arm], y['updates'][arm]
            require(left['grad_sha256'] == right['grad_sha256'] and left['update'] == right['update'],
                    f'Gradient or SGD mismatch in {arm}')
            update = left['update']
            require(update['valid_tokens'] == x['stats']['valid_tokens'] and
                    0 < update['norm'] < math.inf and 0 < update['delta_l2'] < math.inf, 'Invalid SGD')

    def small(self):
        self.successful('step01', 'step02', 'baseline01')
        reference = self.read('step01ref/result.json')
        for number in ('01', '02'):
            totals = []
            for suffix in ('ref', 'opt'):
                run = f'step{number}{suffix}'
                source = f'{run}/result.json'
                row = self.read(source)
                self.same_step(reference, row)
                seal = self.checkpoint('1.7B', run, 1, row)
                for key in ('forward_backward_s', 'update_s', 'save_s', 'total_s', 'startup_s'):
                    self.metric('1.7B', run, key, row[key], 's', source)
                require(abs(row['total_s'] - sum(row[k] for k in ('forward_backward_s','update_s','save_s')))
                        < 1e-6, 'Elapsed components')
                totals.append(row['total_s'])
                if suffix == 'opt':
                    proof = f'step{number}reload/restored.json'
                    loaded = self.read(proof)
                    require(loaded['seal'] == seal and loaded['groups'] == 8 and loaded['arms'] == 2, 'Reload')
                    for key in ('load_s', 'replay_s'):
                        self.metric('1.7B', run, key, loaded[key], 's', proof)
            self.metric('1.7B', f'step{number}', 'speedup', totals[0]/totals[1], 'x', source)
        for n, length in enumerate((196, 1024, 383, 932)):
            for arm in 'AB':
                for k in range(5):
                    path = f'compare01/comparison_{n:02d}_{k:02d}_{arm}.json'
                    row = self.read(path)
                    if not k:
                        expected = row['sha256']
                    require(row['arm'] == arm and row['positions'] == length and row['elements'] == 1720574976
                            and row['tensors'] == 310 and row['sha256'] == expected and row['same_gradient'], path)
                    self.metric('1.7B', f'compare_{length}_{arm}', f'variant_{k}', row['seconds'], 's', path)
        path = 'gram03force/done.json'
        gate = self.read(path)
        require(gate['trace'] == digest(self.read('baseline01/trace.json')), path)
        require(gate['forced']['tokens'] == sum(r['tokens'] for r in gate['parts']) ==
                self.read('baseline01/trace.json')['valid_tokens'] and len(gate['parts']) == 4, 'Partial gate')
        error = max(gate['forced']['max_abs'], *(r['max_abs'] for r in gate['parts']))
        require(error <= gate['tolerance'] == 2e-6, 'Probability drift')
        self.metric('1.7B', 'gram03force', 'max_abs', error, 'probability', path)

    def diagnostics(self):
        self.successful('gram01','gram04')
        expected = self.read('gram01/gram_0_0.json')
        verification = expected['verification']
        require(verification['zero_control'] and max(verification['delta_M_error'], verification['delta_D_error'])
                <= verification['tolerance'], 'Direct comparison failed')
        for run in ('gram04a','gram04b'):
            for rank in (0,1):
                source = f'{run}/timing_{rank}.json'
                row = self.read(source)
                require(self.read(f'{run}/gram_{rank}.json') == expected and row['digest'] == digest(expected), run)
                self.timing(run, row, source)
        for rank in (0, 1):
            for trial in (0, 1):
                require(self.read(f'gram01/gram_{rank}_{trial}.json') == expected, 'First Gram mismatch')

    def timing(self, name, row, source):
        totals = defaultdict(float)
        for event in row['events']:
            if 'seconds' in event:
                totals[event['stage']] += event['seconds']
        totals['elapsed'] = row['elapsed_s']
        totals['without_direct'] = row['elapsed_s'] - totals['direct']
        totals['draw'] = row['draw_s']
        totals['slowest_transfer'] = max(e['seconds'] for e in row['events'] if e['stage'] == 'transfer')
        mode = 'opt' if row['optimized'] else 'ref'
        for key, seconds in totals.items():
            self.metric('1.7B', f'{name}_{mode}', key, seconds, 's', source)

    def restart(self, name):
        self.successful(name)
        for n, backup in ((1, name+'first'), (2, name+'next')):
            run = name+'intact'
            left = self.read(f'{run}/step_{n}.json')
            right = self.read(f'{backup}/step_{n}.json')
            self.same_step(left, right)
            if n == 1:
                self.same_step(left, self.read('step01ref/result.json'))
            else:
                require(self.read(f'{backup}/startup.json')['loaded'], 'Missing step-one recovery')
            for anchor, saved, row in ((run, run, left), (backup, name+'resumed', right)):
                self.checkpoint('1.7B', saved, n, row)
                for key in ('forward_backward_s', 'update_s', 'save_s', 'total_s'):
                    self.metric('1.7B', f'{anchor}_{n}', key, row[key], 's', f'{anchor}/step_{n}.json')

    def isolated(self, name):
        self.successful(name)
        table = self.read(name+'/result.json')
        require([(x['rank'], x['optimized']) for x in table] ==
                [(0, False), (0, True), (1, True), (1, False)], 'Broken isolated crossover')
        expected = self.read('gram01/gram_0_0.json')
        for row in table:
            rank = row['rank']
            path = f"{name}/case_{rank}_{int(row['optimized'])}"
            source = f'{path}/timing_{rank}.json'
            require(self.read(f'{path}/gram_{rank}.json') == expected and row['digest'] == digest(expected),
                    'Isolated diagnostic drift')
            require(self.read(source) == {k:v for k,v in row.items() if k != 'ordinary_s'}, 'Timing mismatch')
            direct, = [e['seconds'] for e in row['events'] if e['stage'] == 'direct']
            require(row['ordinary_s'] == row['elapsed_s'] - direct, 'Invalid ordinary seconds')
            self.timing(f'{name}_{rank}', row, source)

    def host(self):
        self.successful('pages01', 'pages02', 'hash01')
        source = 'pages02/result.json'
        rows = self.read(source)['rows']
        for disabled in (0, 1):
            samples = [item['elapsed_s'] for item in rows if item['disabled'] == disabled]
            require(len(samples) == 3, 'Missing page trial')
            self.metric('host', 'pages02', f'disable_thp_{disabled}', statistics.median(samples), 's', source)
        for size in ('small','large'):
            source = f'hash01/{size}.json'
            row = self.read(source)
            path = f"ckpt/{row['model']}/{row['name']}/seeds/2026121401"
            require(row['seal'] == self.read(path+'/head_000001.json'), 'Hash probe identity')
            for k, elapsed in row['median_s'].items():
                samples = [x['seconds'] for x in row['times'] if x['workers'] == int(k)]
                require(len(samples) == 2 and statistics.median(samples) == elapsed, 'Hash timing')
                self.metric(row['model'], 'hash01', f'hash_{k}_workers', elapsed, 's', source)

    def paired_large(self, run, prefixes):
        self.successful(run, prefixes)
        short = self.read(prefixes+'/done.json')
        require(short['tolerance'] == 0.015625 and len(short['rows']) == 4, 'Short VJP gate')
        for length in (3,8):
            for arm in 'AB':
                source = f'{prefixes}/prefix_{length}_{arm}.json'
                row = self.read(source)
                require(row in short['rows'] and row['elements'] == 14768307200 and row['tensors'] == 443 and
                        0 <= row['rel_l2'] <= short['tolerance'], 'Prefix drift')
                self.metric('14B', prefixes, f'prefix_{length}_{arm}', row['rel_l2'], 'rel_l2', source)
        source = run+'/result.json'
        row = self.read(source)
        seal = self.checkpoint('14B', run, 1, row)
        receipt = self.read(run+'reload/restored.json')
        require(receipt['seal'] == seal and receipt['groups'] == 8 and receipt['trace'] == row['proof']['trace']
                and len(receipt['times']) == 8, '14B restore')
        for key in ('load_s', 'replay_s'):
            self.metric('14B', run, key, receipt[key], 's', run+'reload/restored.json')
        for key in ('draw_s', 'compute_s', 'save_s', 'total_s'):
            self.metric('14B', run, key, row[key], 's', source)
        proofs = self.read(run+'/probabilities.json')
        require(proofs['A'] == proofs['B'] == row['proof'] and proofs == self.read('step14b/probabilities.json'),
                'Initial probability comparison')
        traces = [self.read(f'{run}/group_{i}.json') for i in range(8)]
        require(digest(traces) == row['proof']['trace'] and
                traces == [self.read(f'step14b/group_{i}.json') for i in range(8)], 'Changed after restart')
        active = [i for i in range(32) if any(traces[i//4]['advantages'])]
        for arm in 'AB':
            prefix = f'{run}/{arm}'
            update = row['updates'][arm]
            require(self.read(prefix+'/update.json') == update and update['trace'] == row['proof']['trace'] and
                    update['valid_tokens'] == row['proof']['stats']['valid_tokens'] and
                    0 < update['norm'] < math.inf and 0 < update['delta_l2'] < math.inf, 'Invalid 14B update')
            for key in ('norm','delta_l2','bf16_changes','forward_s','backward_s','update_s'):
                unit = 's' if key.endswith('_s') else 'count' if key == 'bf16_changes' else 'l2'
                self.metric('14B', run+'_'+arm, key, update[key], unit, prefix+'/update.json')
            checks = self.read(prefix+'/forward_3.json')
            require(len(checks) == 32 and all(c['parity']['passed'] for c in checks) and
                    sum(c['parity']['checked'] for c in checks) == update['valid_tokens'] and
                    max(c['parity']['max_error'] for c in checks) == row['proof']['max_error'] <= 2e-6,
                    'Incomplete probabilities')
            stages = []
            for index in range(4):
                path = f'{prefix}/back_{index}.json'
                measured = self.read(path)
                reference = self.read(f'{prefix}/ref_{index}.json')
                require([r['index'] for r in measured['rows']] == active and
                        all(reference[k] == measured['rows'][0][k] for k in ('gradient', 'carry', 'index')) and
                        measured['grad_sha256'] == update['grad_shards'][index], 'Changed stage gradient')
                stages.append(measured)
                for key in ('forward_s', 'vjp_s'):
                    total = sum(r[key] for r in measured['rows'])
                    self.metric('14B', run+'_'+arm, f'stage_{index}_{key}', total, 's', path)
                peak = max(r['peak_bytes'] for r in measured['rows'])
                self.metric('14B', run+'_'+arm, f'stage_{index}_peak', peak, 'bytes', path)
            require(sum(r['elements'] for r in stages) == 14768307200 and
                    sum(r['tensors'] for r in stages) == 443, 'Incomplete full model')

    def large(self):
        self.successful('inventory01','kv01','comm02','sample14a','loc14a','chain14b','chain14c')
        inventory = self.read('inventory01/model.json')
        require(inventory['verified'] and inventory['elements'] == 14768307200 and inventory['tensors'] == 443
                and all(f['ok'] for f in inventory['files'].values()), 'Wrong 14B inventory')
        sample = self.read('sample14a/result.json')
        require(sample['force']['tokens'] == sample['valid_tokens'] and sample['force']['max_abs'] <= 2e-6,
                'Wrong eager comparison')
        require(sample['trace'] == digest(self.read('sample14a/trace.json')), 'Wrong 14B trace')
        for i in range(24):
            key = f'kv01/timing_{i:02d}.json'
            row = self.read(key)
            require(row['index'] == i and row['immutable'] and row['bit_changes'] == row['MERE'] == row['MARE'] == 0,
                    'KV mismatch')
            observed = statistics.median(row['samples_us']['torch'])/statistics.median(row['samples_us']['triton'])
            require(math.isclose(row['ratio'], observed), 'Wrong KV speedup')
            self.metric('14B', 'kv01', f'speedup_{i:02d}', observed, 'x', key)
        for rank in (0,1):
            source = f'comm02/rank_{rank}.json'
            require(len(self.read(source)) == 10, 'Incomplete communication probe')
            for event in self.read(source):
                median = statistics.median(event['samples_s'])
                require(len(event['samples_s']) == 20 and event['p50_s'] == median, source)
                label = event['op'] + '_' + 'x'.join(map(str, event['shape']))
                self.metric('14B', f'comm02_rank{rank}', label, 1000*median, 'ms', source)
        for run in ('chain14b','chain14c'):
            source = run+'/done.json'
            summary = self.read(source)
            require(summary['parity']['checked'] == sum(summary['lengths']) and
                    summary['parity']['max_error'] <= 2e-6, '14B probability error')
            for arm in 'AB':
                reference = None
                for k, name in enumerate(('reference_s','optimized_s')):
                    records = [self.read(f'{run}/backward_{arm}_{k}_{i}.json') for i in range(4)]
                    require(sum(r['parameters'] for r in records) == 14768307200
                            and sum(r['tensors'] for r in records) == 443, 'Missing 14B gradient')
                    fingerprint = [(r['stage'],r['gradient'],r['cotangents'],r['grad_norm']) for r in records]
                    if reference is not None:
                        require(fingerprint == reference, '14B gradient or cotangent drift')
                    reference = fingerprint
                    total = sum(x['forward_s'] + x['vjp_s'] for x in records)
                    require(math.isclose(total, summary['times'][arm][name]), 'Wrong stage timing')
                    self.metric('14B', f'{run}_{arm}', name, total, 's', source)

    def csv(self):
        handle = io.StringIO()
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['model','run','metric','value','unit','source'])
        writer.writerows(self.rows)
        return handle.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    evidence = Evidence(args.archive)
    evidence.small()
    evidence.diagnostics()
    evidence.large()
    evidence.paired_large('step14c', 'prefix14b')
    evidence.restart('resume03')
    evidence.isolated('solo02')
    evidence.host()
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='') as file:
            file.write(evidence.csv())
    print('VERIFIED', len(evidence.files), 'members,', len(evidence.jobs), 'jobs,', len(evidence.rows), 'metrics')
