"""Estimate this EXP-002 v0.6 0.6B stage from an indexed two-host snapshot.

    python -B engineering/formal_timing.py logs/formal_three_steps_20261214.tar.gz

For a stopped run, summarize utilization through the first coordinator exit
and return observed values only. Live snapshots end at the earlier last sample.
Each paired update is counted once. Project each seed from its own last commit,
then take the slowest concurrent seed for each sequential model stage. Dates
are Beijing time. Positive deadline gaps are overruns. This is a throughput
scenario, excluding retries, extra verification, bootstrap and archival work.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import io
import json
import math
from pathlib import Path
from statistics import fmean
import tarfile

from summarize_devices import load_monitor, monitor_window, stamp
from verify_acceleration_14 import SEEDS, close, digest, read_archive, require


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / 'engineering/estimate_concurrent_dec14.csv'
TABLE_PIN = '64cff020dfc44ef9de56b8baf9035f61f90d83bbf4a734f59c875ace7b526b45'
FREEZE = 'dd2bc523f1d12c5fa2039f14618c02228b4871b87d842c9b43db7b379b9fd1c0'
SMALL, LARGE = 'Qwen3-0.6B', 'Qwen3-1.7B'
DEADLINE = stamp('2026-12-15T14:00:00+08:00')
ZONE = timezone(timedelta(hours=8))


def local(seconds):
    return datetime.fromtimestamp(seconds, ZONE).isoformat(timespec='milliseconds')


class Monitor:
    def __init__(self, name, raw):
        self.name, self.raw = name, raw

    def open(self, mode):
        require(mode == 'rb', 'Monitor is read-only')
        return io.BytesIO(self.raw)

    def __str__(self):
        return self.name


def snapshot(path, pin):
    tables = defaultdict(list)
    files = read_archive(path, pin, tables)
    hashes = {row['member']: row['sha256'] for row in tables['members']}
    config = files['formal']['execution_freeze.json']
    plan = config['parallel_cases']
    require(files['formal']['_hashes']['execution_freeze.json'] == FREEZE and config['updates'] == 64
            and config['seeds'] == list(SEEDS) and plan['stages'] == ['cases_0', 'verify_0', 'cases_1', 'summary']
            and plan['paired']['diagnostics']['owners'] == {'A': ['shared0', 'A16', 'A64'], 'B': ['B16', 'B64']}
            and plan['large']['diagnostics']['owners'] == {'node_0': ['shared0'], 'node_1': ['A64']},
            'Expected the frozen 0.6B A/B allocation and 1.7B shared0 overlap')
    stop = files['formal'].get('formal_stop_notice_20261214.json')
    expected_status = 'BLOCKED' if stop else 'RUNNING'
    manifests, monitors = [], []
    rounds = {k.rsplit('/', 1)[0] for k in files if k.startswith('formal/rounds/') and k.endswith('/node_0')}
    require(len(rounds) == 1, 'Expected one active parallel round')
    root, = rounds
    with tarfile.open(path, 'r:gz') as archive:
        for node in (0, 1):
            meta = files[f'{root}/node_{node}']['run_manifest.json']
            jobs = meta['jobs']['cases_0']
            prefix = 'B_' if node else ''
            require(meta['node'] == node and meta['freeze'] == FREEZE and meta['status'] == expected_status
                    and meta['stage'] == 'cases_0' and meta['model'] == SMALL
                    and {j['key']: j['visible'] for j in jobs} == {prefix+str(s): f'0,{i+1}' for i, s in enumerate(SEEDS)},
                    'Unexpected coordinator status or seed assignment')
            name = f'utilization/node_{node}.jsonl'
            raw = archive.extractfile(name).read()
            require(digest(raw) == hashes[name], 'Monitor changed during read')
            monitor = load_monitor(Monitor(name, raw))
            require(monitor['host'] == meta['host'] and len(monitor['ids']) == 4, 'Monitor allocation mismatch')
            manifests.append(meta)
            monitors.append(monitor)
    require(manifests[0]['host'] != manifests[1]['host'], 'Repeated host')
    start = max(stamp(m['started']) for m in manifests)
    end = min(log['samples'][-1][0] for log in monitors)
    if stop:
        require(stop['status'] == 'PARTIAL' and stop['freeze_sha256'] == FREEZE
                and [n['finished'] for n in stop['nodes']] == [m['finished'] for m in manifests],
                'Stop times disagree with coordinator manifests')
        end = min(end, *(stamp(m['finished']) for m in manifests))
    require(end > start, 'Missing common monitoring interval')
    return files, root, tables['archives'][0], start, end, monitors


def utilization(monitors, start, end):
    window = monitor_window(monitors, start, end, 30.)
    nodes = []
    roles = defaultdict(list)
    for index, node in enumerate(window['nodes']):
        cards = node['physical_devices']
        # A shared sampler has the three workers' PIDs. Require direct evidence
        # for the mapping rather than assuming physical card 0 on either host.
        pids = {k: set(c['process_samples_by_pid']) for k, c in cards.items()}
        sampler, = [k for k, workers in pids.items() if len(workers) >= 3 and
                    all(workers & other for j, other in pids.items() if j != k)]
        by_card = {}
        for key, card in cards.items():
            values = card['ai_core_percent']
            roles['sampler' if key == sampler else 'learner'].append(values)
            by_card[key] = round(values['time_weighted_mean'], 2)
        nodes.append(dict(node=index, samples=node['samples_in_window'], sampler_physical_id=sampler,
                          mean_pct_by_physical_id=by_card, long_gaps=node['long_gaps'], errors=node['errors']))
    overall = window['ai_core_percent']
    result = dict(start=local(start), end=local(end), seconds=round(end-start, 3),
                  mean_pct=round(overall['time_weighted_mean'], 3),
                  coverage_pct=round(100*overall['allocation_time_coverage'], 3), nodes=nodes)
    for key, cards in roles.items():
        seconds = sum(card['covered_s'] for card in cards)
        integral = sum(card['time_weighted_mean']*card['covered_s'] for card in cards)
        result[key] = dict(cards=len(cards), mean_pct=round(integral/seconds, 3),
                           coverage_pct=round(100*seconds/(len(cards)*(end-start)), 3))
    return result


def calibration():
    raw = TABLE.read_bytes().replace(b'\r\n', b'\n')
    require(digest(raw) == TABLE_PIN, 'Unexpected calibration CSV')
    values = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf8'))):
        if row['mix'] != 'confirmation' or row['train_fraction'] != '0.5' or row['diagnostic_fraction'] != '0.5':
            continue
        model, seed = row['model'], int(row['seed'])
        require(float(row['repeat_share']) == .5 and (model, seed) not in values, 'Unexpected timing calibration')
        record = {key: float(v)*3600 for key, v in row.items() if key.endswith('_h')}
        total = record['training_h'] + record['checkpoint_writes_h']
        initial, trained = record['initial_with_eval_h'], record['trained_with_eval_h']
        baseline = total + initial + 2*trained if model == SMALL else max(initial, total+trained)
        require(close(baseline, record['stage_h']), 'Calibration changed the stage dependencies')
        values[model, seed] = dict(save_s=record['checkpoint_writes_h']/8, stage_s=baseline,
                                   fallback_step_s=float(row['estimated_step_s']),
                                   hot_s=record['stage_hot_h']-total, cold_s=record['stage_all_misses_h']-total)
    require(set(values) == {(m, seed) for m in (SMALL, LARGE) for seed in SEEDS}, 'Incomplete calibration')
    return values


def progress(files, root, seed, start, as_of, recent, cal):
    case = f'formal/{SMALL}/{seed}'
    cfg, logs = files[case]['run_manifest.json'], files.get(case+'/logs', {})
    require(cfg['seed'] == seed and cfg['model'] == SMALL and cfg['execution_sha256'] == FREEZE
            and 'stopped.json' not in logs, 'Stopped or mismatched case')
    keys = sorted(k for k in logs if k.startswith('update_') and k.endswith('.json'))
    n = len(keys)
    require(n <= 64 and keys == [f'update_{i:02d}.json' for i in range(1, n+1)],
            f'Seed {seed} requires a contiguous update history')
    elapsed, gaps = [], []
    latest = start
    for step, key in enumerate(keys, 1):
        event = logs[key]
        seconds, finish = event['elapsed_s'], stamp(event['finished'])
        require(event['step'] == step and event['model'] == SMALL and event['seed'] == seed
                and event['responses'] == 64 and event['prompt_groups'] == 8 and 0 < seconds < math.inf
                and set(event['arms']) == {'A', 'B'} and finish-seconds >= latest-.01,
                f'Invalid update clock or identity {seed}/{step}')
        for arm in ('A', 'B'):
            receipts = files[f'{root}/pairs/{seed}/{arm}']
            require(receipts[key]['result'] == event['arms'][arm]
                    and receipts[f'journal_{step:02d}.json'] == logs['_hashes'][key], 'Unmatched paired journal')
        if step > 1 and (step-1) % 8 == 0:
            gaps.append(finish-seconds-latest)
        elapsed.append(seconds)
        latest = finish
    # Saving happens after update 8, 16, ... . The first timestamp after each
    # write is the next step's start. A boundary save may still be in progress.
    save_s = cal['save_s']
    remaining = 64-n
    writes = 8-len(gaps)
    average = fmean(elapsed[-recent:]) if elapsed else cal['fallback_step_s']
    future = remaining*average + writes*save_s
    # Credit elapsed time since the last journal at most once, while avoiding
    # a forecast in the past for an unusually slow in-progress step.
    current = (average if remaining else 0.) + (save_s if n and n % 8 == 0 else 0.)
    eta = latest+future+max(0., as_of-latest-current) if remaining else latest+future
    return dict(steps=n, elapsed_s=[round(x, 3) for x in elapsed], last_commit=local(latest) if n else None,
                mean_s=round(fmean(elapsed), 3) if n else None, recent_mean_s=round(average, 3) if n else None,
                projection_s_per_step=round(average, 3), rate_source='recent' if n else 'calibration',
                checkpoint_gaps_s=[round(x, 3) for x in gaps], estimated_save_s=round(save_s, 3),
                remaining_writes_from_last_commit=writes, remaining_steps=remaining,
                train_and_save_finish=local(eta)), eta


def report(path, pin=None, recent=8, hot_share=.5):
    require(1 <= recent <= 64 and 0 < hot_share < 1, 'Invalid averaging window or cache share')
    files, root, archive, start, end, monitors = snapshot(path, pin)
    if 'formal_stop_notice_20261214.json' in files['formal']:
        return dict(archive=path.name, sha256=archive['sha256'], status='PARTIAL',
                    snapshot=local(stamp(archive['snapshot_utc'])), ai_core=utilization(monitors, start, end))
    cal = calibration()
    as_of = stamp(archive['snapshot_utc'])
    seeds, finishes = {}, {}
    for seed in SEEDS:
        seeds[seed], finishes[seed] = progress(files, root, seed, start, as_of, recent, cal[SMALL, seed])
    # The two diagnostic streams for each seed begin at its own training end.
    # All three must finish before 1.7B starts. On 1.7B the initial diagnostics
    # overlap A training, while A64 requires the trained checkpoint.
    large_s = max(cal[LARGE, seed]['stage_s'] for seed in SEEDS)
    scenarios = {}
    for key, share in [('hot', 1.), ('intermediate', hot_share), ('all_misses', 0.)]:
        handoffs = {}
        for seed, finish in finishes.items():
            costs = cal[SMALL, seed]
            handoffs[seed] = finish+share*costs['hot_s']+(1-share)*costs['cold_s']
        slowest = max(handoffs, key=handoffs.get)
        transfer = handoffs[slowest]
        final = transfer+large_s
        scenarios[key] = dict(hot_share=share, critical_seed=slowest, handoff=local(transfer),
                              finish=local(final), total_stage_h=round((final-start)/3600, 3),
                              remaining_h=round((final-as_of)/3600, 3), deadline_gap_h=round((final-DEADLINE)/3600, 3))
    return dict(archive=path.name, sha256=archive['sha256'], snapshot=local(as_of),
                ai_core=utilization(monitors, start, end), recent_limit=recent, seeds=seeds,
                training_finish=local(max(finishes.values())), large_stage_h=round(large_s/3600, 3),
                total_committed_steps=sum(s['steps'] for s in seeds.values()),
                deadline=local(DEADLINE), scenarios=scenarios,
                basis='Per-seed recent update mean, modeled saves after each 8th step, confirmation 0.5/0.5/0.5. '
                      'Positive gap = hours late. Additional verification, recovery, bootstrap and archive time excluded.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', default=ROOT/'logs/formal_three_steps_20261214.tar.gz')
    parser.add_argument('--sha256', help='Optional additional pin for the entire archive')
    parser.add_argument('--recent', type=int, default=8)
    parser.add_argument('--hot-share', type=float, default=.5)
    args = parser.parse_args()
    pins = json.loads((ROOT/'run_manifest.json').read_bytes())['files']
    pin = args.sha256 or pins['logs/'+args.archive.name]
    print(json.dumps(report(args.archive, pin, args.recent, args.hot_share), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
