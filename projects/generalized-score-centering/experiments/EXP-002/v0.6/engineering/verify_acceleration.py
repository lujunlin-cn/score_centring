"""Offline verification of archived g02 engineering measurements. Outputs one JSON document."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import struct
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ACCEL = '9861857bc9d6469bfb7b2abc62cc6d982b4a7ca9aba5d17c948911465fda4713'
PARITY = '9f87f2d4cfcc9c97ef491b29c20b2737febe7278f95b74c3fd617e6ee59e0062'
FREEZE = '0106918d5dd4cce98f14563cc550425846b1fec374e03d358cfe57d1237de901'
MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
SIZES = (596049920, 1720574976)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return digest(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())


def seed(*parts):
    return int(canonical([2026121102, *parts])[:16], 16) & ((1 << 63) - 1)


def archive(name, expected):
    path = ROOT / 'logs' / name
    require(digest(path.read_bytes()) == expected, f'Archive digest {name}')
    result = {}
    with tarfile.open(path) as tar:
        for file in tar:
            if file.isfile():
                require(file.name not in result, f'Duplicate entry {file.name}')
                result[file.name] = tar.extractfile(file).read()
    return result


def sources(files, folder, pins, frozen):
    for name, expected in pins.items():
        path = f'source/{folder}/{name}'
        actual = digest(files[path]) if path in files else frozen['release']['files']['code/' + name]
        require(actual == expected, f'Source digest {path}')


def verify_draw(record, trace, length):
    q = {k: value for k, value in trace['q'].items() if int(k) <= length}
    require(record['seed'] == trace['seed'] and record['tokens'] == trace['ids'][:length]
            and record['q_sha256'] == q, 'Sampling trajectory or FP32 probabilities')
    require(record['elapsed_s'] > 0 and math.isclose(record['tokens_per_second'],
            2*length/record['elapsed_s'], rel_tol=1e-12), 'Sampling throughput')


def sampling(files, node, trace, logs):
    results = {}
    for attempt, length in ((1, 128), (2, 1024)):
        base = f'evidence/engineering-sampling-graph0{attempt}/node_{node}/'
        summary = json.loads(files[base+'summary.json'])
        require(summary['source_sha256'] == digest(files['source/gsc06-graph-01.py'])
                and summary['host'] == trace['host'] and summary['devices'] == [2]
                and summary['width'] == 2 and summary['length'] == length, 'Sampler identity')
        times = {}
        for mode in ('hf', 'graph'):
            data = json.loads(files[base+f'device_2_{mode}.json'])
            verify_draw(data, trace, length)
            times[mode] = data['end'] - data['begin']
            require(data['model'] == MODELS[node] and data['mode'] == mode and data['batch'] == 2
                    and data['elapsed_s'] == times[mode] == summary[mode]['span_s']
                    and data['tokens_per_second'] == summary[mode]['tokens_per_second'], 'Sampler timing')
            require(f"2 {length} {mode} {times[mode]} {trace['q'][str(length)]}" in logs, 'Sampler log')
        ratio = times['hf']/times['graph']
        require(math.isclose(ratio, summary['throughput_ratio'], rel_tol=1e-12), 'Sampler speed ratio')
        results[length] = dict(hf_s=times['hf'], graph_s=times['graph'], speedup=ratio,
                               graph_tokens_s=2*length/times['graph'])
    return results


def group(files, node, trace, logs, frozen):
    base = f'evidence/engineering-graph-graph01/node_{node}/card_2/'
    info = json.loads(files[base+'input.json'])
    sources(files, 'gsc06-graph-iface-a', info['sources'], frozen)
    require(info['host'] == trace['host'] and info['model'] == MODELS[node] and info['width'] == 2
            and info['prompt'] == trace['prompt'] and info['seed'] == trace['seed'], 'Graph input')
    lengths = [next((i for i, token in enumerate(lane, 1) if token == 151645), 1024)
               for lane in zip(*trace['ids'], strict=True)]
    extent = 16 * math.ceil(max(lengths)/16)
    for label, length in (('pressure', 1024), ('eos', extent), ('pressure_repeat', 1024)):
        draw = json.loads(files[base+label+'.json'])
        verify_draw(draw, trace, length)
        require(draw['eos'] == (151645 if label == 'eos' else -1)
                and draw['lengths'] == (lengths if label == 'eos' else [1024, 1024]), 'EOS lengths')
        require(f"DRAW {label} {draw['elapsed_s']} {length} {draw['lengths']}" in logs, 'Graph timing log')
    original = json.loads(files[base+'group_hf.json'])
    candidate = json.loads(files[base+'group_graph.json'])
    hf_s, graph_s = original.pop('elapsed_s'), candidate.pop('elapsed_s')
    require(original == candidate and len(original['outcomes']) == 8 and 0 <= original['row_error'] <= 2e-6,
            'Smoke group parity')
    for mode, seconds in [('hf', hf_s), ('graph', graph_s)]:
        require(seconds > 0 and f"GROUP {mode} {seconds} {original['lengths']}" in logs, 'Group timing log')
    sid = canonical([[19, 60, 65, 77], 221])
    manifest = (ROOT/'data_manifest.json').read_bytes()
    require(digest(manifest) == frozen['release']['files']['data_manifest.json'] and
            canonical([sid]) == json.loads(manifest)['splits']['author_smoke']['ids_sha256'], 'Smoke ID')
    require(original['seeds'] == [seed('graph_smoke', sid, i) for i in range(0, 8, 2)], 'Group subseeds')
    for item, length in zip(original['outcomes'], sum(original['lengths'], []), strict=True):
        tokens = item['tokens']
        require(canonical(tokens) == item['token_sha256'] and len(tokens) == length and 1 <= length <= 1024
                and 151645 not in tokens[:-1] and (tokens[-1] == 151645 or length == 1024)
                and re.fullmatch('[a-f0-9]{64}', item['q_sha256']), 'Token, EOS or q digest')
    summary = json.loads(files[base+'summary.json'])
    require(summary['group_checked'] and summary['full_repeats'] == 2 and summary['lengths'] == lengths
            and summary['eos_extent'] == extent and summary['full_q_sha256'] == trace['q']['1024'], 'Graph summary')
    return dict(q_matches=8, tokens=sum(map(sum, original['lengths'])), row_error=original['row_error'],
                eos_extent=extent, hf_s=hf_s, graph_s=graph_s, speedup=hf_s/graph_s)


def full_gradient(files, node, trace, logs):
    base = f'experiments/gsc06-kv-pair-{node}-2-a/'
    info = json.loads(files[base+'input.json'])
    require(info['tokens'] == trace['ids'] and info['q_sha256'] == trace['q']['1024'] and info['node'] == node
            and f"REPLAY {MODELS[node]} 2 {info['q_sha256']} {info['replay_s']}" in logs, 'KV trajectory')
    original, candidate = [json.loads(files[base+f'A_{mode}.json']) for mode in ('g02', 'prefix')]
    for data in (original, candidate):
        stats = data['stats']
        require(data['arm'] == 'A' and data['length'] == 1024 and data['width'] == 2
                and len(data['per_token']) == 1024 and stats['elements'] == SIZES[node]
                and len(stats['data']) == stats['tensors'] == 310, 'Full gradient coverage')
        norm = math.hypot(*(row[0] for row in stats['data'].values()))
        require(math.isclose(norm, stats['norm'], rel_tol=1e-12) and 0 < norm < math.inf, 'Gradient norm')
        require(0 < data['forward_s'] < data['elapsed_s'] and
                f"RESULT A {data['mode']} {data['elapsed_s']} {data['peak_bytes']} {data['gradient_sha256']}" in logs,
                'Gradient timing or hash')
    require(original['gradient_sha256'] == candidate['gradient_sha256'] and original['loss'] == candidate['loss']
            and original['per_token'] == candidate['per_token'], 'Gradient or loss mismatch')
    stats = original['stats']
    require(stats['data'].keys() == candidate['stats']['data'].keys(), 'Parameter set mismatch')
    for key, (norm, ref, delta, maximum) in stats['data'].items():
        require(norm == ref == candidate['stats']['data'][key][0] and delta == maximum == 0, key)
    require(stats['rel_l2'] == 0, 'Nonzero full gradient difference')
    result = dict(arm='A', tensors=310, rel_l2=stats['rel_l2'], sha256=original['gradient_sha256'],
                  g02_s=original['elapsed_s'], prefix_s=candidate['elapsed_s'],
                  speedup=original['elapsed_s']/candidate['elapsed_s'],
                  peak_bytes=[original['peak_bytes'], candidate['peak_bytes']])
    if node == 0:
        result['B_paired'] = base+'B_g02.json' in files and base+'B_prefix.json' in files
    return result


def block_probe(files, node, trace):
    # This probe tested a different forward shape. Keep its mismatches visible.
    layout = json.loads(files[f'experiments/gsc06-layout-{node}-a/results.json'])
    differences = {}
    for row in layout:
        largest = max(row['per_step'])
        require(row['model'] == MODELS[node] and largest == row['max_probability_difference'], 'Block maximum')
        differences[row['block']] = largest
    base = f'experiments/gsc06-block-{node}-a/'
    exact = {}
    for path, data in files.items():
        if path.startswith(base+'forward_'):
            record = json.loads(data)
            match = record['probability_hash'] == trace['q']['1024']
            require(match == record['exact_probability'] and record['length'] == 1024, 'Block probability')
            exact[record['block']] = match
    result = dict(max_abs_129=differences, full_q_equal=exact)
    if not node:
        forward = json.loads(files[base+'gradient_32.json'])
        ref = json.loads(files['experiments/gsc06-kv-pair-0-2-a/A_g02.json'])
        result['losses_equal'] = forward['loss'] == ref['per_token']
        result['gradient_hash_equal'] = forward['gradient_sha256'] == ref['gradient_sha256']
    return result


def recovery(files, node, trace):
    base = f'evidence/engineering-sgd-{node}-2-a/'
    log = files[f'logs/gsc06-sgd-{node}-2-a.log'].decode(errors='replace')
    kv_sha = digest(files['source/gsc06-probe-sgd-01/kv_replay.py'])
    require(f"INPUT {MODELS[node]} 2 {trace['q']['8']} {kv_sha}" in log
            and f'MATCH {MODELS[node]} 2 masked gradients, update, recovery and diagnostics' in log, 'SGD input')
    steps = {}
    for arm in ('A', 'B') if node == 0 else ('A',):
        original, candidate = [json.loads(files[base+f'{arm}_{mode}.json']) for mode in ('g02', 'prefix')]
        require(original == candidate, 'SGD and checkpoint evidence changed')
        result = original['result']
        for mode in ('g02', 'prefix'):
            line, = [line for line in log.splitlines() if line.startswith(f'STEP {arm} {mode} ')]
            require(json.loads(line.split(' ', 3)[3]) == result, 'SGD log')
        step = result['step']
        require(step['valid_tokens'] == 288 and 0 < step['norm'] < math.inf and 0 < step['delta_l2'] < math.inf
                and result['empty'] == dict(valid_tokens=288, norm=0., delta_l2=0., bf16_changes=0), 'SGD update')
        steps[arm] = dict(delta_l2=step['delta_l2'], changes=step['bf16_changes'], checkpoint_hash_equal=True)
    times = {}
    for shared in (True, False):
        results = []
        for mode in ('g02', 'prefix'):
            filename = f'diagnostic_{shared}_{mode}.json'
            record = json.loads(files[base+filename])
            require(f"DIAGNOSTIC {filename} {record['elapsed_s']} {record['peak_bytes']} {record['result']['sums']}" in log,
                    'Diagnostic log')
            results.append(record)
        require(results[0]['result'] == results[1]['result'], 'Repeated VJP mismatch')
        times['initial' if shared else 'updated'] = [item['elapsed_s'] for item in results]
    return dict(synthetic=steps, paired_vjp_s=times)


def process_overlap(files, node, trace, frozen):
    base = f'evidence/engineering-process-a/node_1/pair_{2-2*node}_model_{node}/'
    info = json.loads(files[base+'input.json'])
    sources(files, 'gsc06-process-a', info['sources'], frozen)
    require(info['host'] == frozen['host'][1] and info['group']['prompt'] == trace['prompt']
            and info['tokens'] == trace['ids'][:8] and info['group']['q_sha256'] == trace['q']['8']
            and info['seed'] == trace['seed'], 'Process inputs')
    witnesses = {}
    for path, data in files.items():
        if path.startswith(base+'witness_') and path.endswith('.json'):
            item = json.loads(data)
            require(files[path[:-5]+'.receipt'].decode().strip() == item['transfer_sha256']
                    and item['pid'] != info['sampler_pid'] and item['model'] == MODELS[node], 'Process receipt')
            witnesses[item['mode']] = item
    a, b = witnesses['serial'], witnesses['overlap']
    comparison = json.loads(files[base+'comparison.json'])
    require(a['sizes'] == b['sizes'] and a['hashes'].keys() == b['hashes'].keys() == comparison['results'].keys(),
            'Process coverage')
    log = files[f'logs/gsc06-process-{node}-a.log'].decode(errors='replace')
    for arm, report in comparison['results'].items():
        for record in (a, b):
            hashes = record['hashes'][arm]
            digest_map = digest(json.dumps(hashes, sort_keys=True).encode())
            require(hashes.keys() == record['sizes'][arm].keys() and sum(record['sizes'][arm].values()) == SIZES[node]
                    and f"GRADIENT {record['mode']} {arm} 310 {digest_map}" in log, 'Gradient map digest')
        changed = [key for key, value in a['hashes'][arm].items() if b['hashes'][arm][key] != value]
        start, end = b['intervals'][arm]
        overlaps = sum(t0 < end and t1 > start for t0, t1 in comparison['draws'])
        first, last = a['intervals'][arm]
        require(report == dict(serial_s=last-first, overlap_s=end-start, overlapping_draws=overlaps,
                gradient_checks=len(a['hashes'][arm]), changed_tensors=changed, serial_norm=a['norms'][arm],
                overlap_norm=b['norms'][arm]) and overlaps > 0 and report['gradient_checks'] == 310, 'Process compare')
    equal = a['hashes'] == b['hashes'] and a['norms'] == b['norms']
    require((f'MATCH {MODELS[node]} ' in log) == equal, 'Process verdict')
    return dict(worker_process_exact=equal, arms=comparison['results'])


def thread_delta(files, trace, frozen):
    lines = files['logs/gsc06-delta-1-a.log'].decode(errors='replace').splitlines()
    def tagged(tag):
        return [json.loads(line.split(' ', 1)[1]) for line in lines if line.startswith(tag+' ')]
    info, = tagged('INPUT')
    sources(files, 'gsc06-probe-sgd-01', info['sources'], frozen)
    report, = tagged('MEASURED')
    for row in (info, report):
        require(row['q_sha256'] == trace['q']['8'] and row['tokens'] == trace['ids'][:8], 'Thread inputs')
    tensors = tagged('TENSOR')
    results = {}
    for mode in ('main_1', 'main_2', 'thread_serial', 'thread_overlap'):
        rows = {item['key']: item for item in tensors if item['mode'] == mode}
        require(len(rows) == 310 and sum(r['elements'] for r in rows.values()) == SIZES[1], 'Thread coverage')
        if mode == 'main_1':
            reference = rows
        changed = [k for k, r in rows.items() if reference[k]['sha256'] != r['sha256']]
        require(changed == [k for k, r in rows.items() if r['bit_changes']], 'Tensor hash vs bit differences')
        for key in changed:
            row = rows[key]
            for field in ('first_value', 'first_bit', 'maximum'):
                point = row[field]
                for source in ('reference', 'actual'):
                    require(struct.pack('>f', point[source]).hex() == point[source+'_bits'], 'FP32 bits')
            point = row['maximum']
            require(abs(point['reference']-point['actual']) == row['max_abs'], 'Maximum discrepancy')
        data = report['results'][mode]['A']
        delta = math.hypot(*(r['delta_l2'] for r in rows.values()))
        norm = math.hypot(*(r['reference_l2'] for r in rows.values()))
        values = sum(r['value_changes'] for r in rows.values())
        maximum = max(r['max_abs'] for r in rows.values())
        require(math.isclose(delta/norm, data['rel_l2'], rel_tol=1e-12) and values == data['value_changes']
                and maximum == data['max_abs']
                and data['seconds'] == data['end'] - data['begin'], 'Thread delta summary')
        results[mode] = dict(changed=changed, values=values, rel_l2=delta/norm, max_abs=maximum)
    return results


def utilization(files, node, trace, frozen):
    data = files[f'evidence/engineering-utilization-g02b/node_{node}.jsonl']
    samples = [json.loads(line) for line in data.splitlines()]
    cards = {k: [] for k in frozen['physical_ids'][node].split(',')}
    previous = datetime.fromisoformat(trace['started'])
    for item in samples:
        current = datetime.fromisoformat(item['time'])
        require(current > previous and item['host'] == trace['host'] and item['stage'] == 'gradient', 'Time or host')
        previous = current
        found = set()
        for line in item['raw'].splitlines():
            fields = [field.strip() for field in line.split('|')]
            if '910B2' in line:
                card = fields[1].split()[0]
            elif len(fields) > 3 and re.fullmatch(r'[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:\d+\.\d+', fields[2]):
                found.add(card)
                raw = fields[3].split()
                core = int(raw[0]) if raw[0].isdigit() else None
                hbm = int(fields[3].split('/')[-2].split()[-1])
                record = item['devices'][card]
                require(core == record['ai_core_percent'] and hbm == record['hbm_mb'], 'Raw core or HBM')
                cards[card].append((core, hbm))
        require(found == cards.keys(), 'Physical device coverage')
    stats = {}
    for card, rows in cards.items():
        cores = [c for c, _ in rows if c is not None]
        stats[card] = dict(n=len(cores), mean_core_pct=mean(cores) if cores else None,
                           peak_core_pct=max(cores, default=None), peak_hbm_mb=max(h for _, h in rows))
    return dict(start=samples[0]['time'], end=samples[-1]['time'], physical_cards=stats)


def main():
    files = archive('g02_acceleration_a.tar.gz', ACCEL)
    parity = archive('g02_parity_short.tar.gz', PARITY)
    freeze = (ROOT/'gate_freeze_g02.json').read_bytes()
    require(digest(freeze) == FREEZE, 'Execution freeze changed')
    frozen = json.loads(freeze)
    logs = '\n'.join(data.decode(errors='replace') for name, data in files.items() if name.startswith('logs/'))
    table = json.loads(parity['g02/parity/merged/summary.json'])
    results = {}
    for node, model in enumerate(MODELS):
        state = json.loads(parity[f'g02/node_{node}/run_manifest.json'])
        require(state['host'] == frozen['host'][node] and state['model'] == model
                and datetime.fromisoformat(state['started']) > datetime.fromisoformat(frozen['created'])
                and all(frozen['release']['files'][k] == v for k, v in state['code'].items()), 'Frozen g02 source')
        trace = json.loads(parity[f'g02/parity/merged/{model}_2.json'])
        q = {str(r['length']): r['q_sha256'] for r in table if r['model'] == model and r['batch'] == 2}
        trace.update(seed=seed('parity', model, 2), q={**trace['short_q'], **q}, host=state['host'], started=state['started'])
        results[model] = dict(sampling=sampling(files, node, trace, logs),
                              group=group(files, node, trace, logs, frozen),
                              full_gradient=full_gradient(files, node, trace, logs),
                              block_probe=block_probe(files, node, trace),
                              recovery=recovery(files, node, trace),
                              process=process_overlap(files, node, trace, frozen),
                              utilization=utilization(files, node, trace, frozen))
        if node == 1:
            results[model]['threads'] = thread_delta(files, trace, frozen)
    print(json.dumps(dict(archive_sha256=ACCEL, parity_sha256=PARITY, scope='author_smoke',
                          evidence='archived metrics and digests, full q and checkpoint bytes excluded',
                          models=results), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
