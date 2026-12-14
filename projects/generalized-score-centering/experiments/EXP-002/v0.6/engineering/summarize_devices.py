"""Read-only device and throughput summary for the EXP-002 2x4 Ascend allocation.

python3 -B summarize_devices.py --monitor /path/to/engineering-utilization-dec14
python3 -B summarize_devices.py --monitor node_0.jsonl node_1.jsonl --updates RUN_ROOT
python3 -B summarize_devices.py --probe G03_REFERENCE WIDE_CANDIDATE DX_CANDIDATE

Use --start and --end with explicit time zones to inspect a shorter window.
The nominal cadence of monitor_allocation.py is 30 seconds. Use --cadence 2
for archived utilization.py captures. Missing or stale readings have zero
coverage. Each output is a fresh JSON snapshot, suitable for periodic use.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, median


METRICS = ('ai_core_percent', 'power_w', 'hbm_mb')


def stamp(text):
    value = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if value.tzinfo is None:
        raise ValueError('An explicit UTC offset is required')
    return value.timestamp()


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def ratio(total, seconds):
    return total / seconds if seconds > 0 else None


def number(value, *, positive=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def read(path):
    return json.loads(path.read_bytes())


def check_raw(raw, devices):
    """Cross-check the two distinct npu-smi lines, including sparse physical IDs."""
    found = set()
    card = None
    for line in raw.splitlines():
        columns = [field.strip() for field in line.split('|')]
        if len(columns) < 5:
            continue
        if '910B2' in columns[1]:
            card = columns[1].split()[0]
            if card not in devices or float(columns[3].split()[0]) != devices[card]['power_w']:
                raise ValueError('Raw 910B2 power column differs from monitor record')
        elif re.fullmatch(r'[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.\d+', columns[2], re.I):
            head = columns[3].split()[0]
            core = int(head) if head.isdigit() else None
            hbm = re.search(r'(\d+)\s*/\s*(\d+)$', columns[3])
            if (card is None or card in found or hbm is None or int(hbm[1]) > int(hbm[2])
                    or devices[card]['ai_core_percent'] != core or devices[card]['hbm_mb'] != int(hbm[1])):
                raise ValueError('Raw AICore or HBM column differs from monitor record')
            found.add(card)
    if found != devices.keys():
        raise ValueError('Incomplete raw physical-device coverage')


def load_monitor(path):
    samples = []
    hosts = set()
    ids = set()
    partial = False
    raw_checks = 0
    with path.open('rb') as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                if raw.endswith(b'\n'):
                    raise ValueError(f'Invalid complete monitor row {path}:{line_number}') from None
                partial = True
                break
            t = stamp(row['time'])
            hosts.add(row['host'])
            if len(hosts) != 1 or (samples and samples[-1][0] >= t):
                raise ValueError(f'Changed host or non-increasing time in {path}:{line_number}')
            devices = row.get('devices', {}) if 'error' not in row else {}
            if not isinstance(devices, dict) or any(not key.isdigit() for key in devices):
                raise ValueError(f'Invalid physical devices at {path}:{line_number}')
            if row.get('raw') and devices:
                check_raw(row['raw'], devices)
                raw_checks += 1
            for card, fields in devices.items():
                for key in METRICS:
                    value = fields.get(key)
                    if value is not None and (not number(value) or (key == 'ai_core_percent' and value > 100)):
                        raise ValueError(f'Bad {key} on card {card} at {path}:{line_number}')
            ids.update(devices)
            # Retain only the structured data. Raw npu-smi output is much larger.
            samples.append((t, devices, row.get('error')))
    if not samples or len(ids) > 4:
        raise ValueError(f'Empty capture or changed four-card allocation in {path}')
    return dict(path=str(path), host=hosts.pop(), ids=sorted(ids, key=int), samples=samples,
                incomplete_tail_ignored=partial, checked_raw_samples=raw_checks)


def metric_series(points, metric, begin, end, max_gap):
    # Integrate only between adjacent valid samples. Missing rows break the
    # interval. Interpolate the endpoints if a selected window cuts an interval.
    observed = [value for t, value in points if begin <= t <= end and value is not None]
    covered = integral = 0.
    for (t0, left), (t1, right) in zip(points, points[1:]):
        gap = t1-t0
        lo, hi = max(t0, begin), min(t1, end)
        if lo >= hi or gap > max_gap or left is None or right is None:
            continue
        average = left + (right-left)*((lo-t0)+(hi-t0))/(2*gap)
        integral += average*(hi-lo)
        covered += hi-lo
    result = dict(samples=len(observed), sample_mean=fmean(observed) if observed else None,
                  sampled_peak=max(observed, default=None), covered_s=covered,
                  time_coverage=ratio(covered, end-begin), time_weighted_mean=ratio(integral, covered))
    if metric == 'power_w':
        result['observed_energy_wh'] = integral / 3600 if covered else None
    if metric == 'ai_core_percent':
        result['zero_sample_fraction'] = ratio(observed.count(0), len(observed))
    return result


def summarize_monitor(log, begin, end, cadence):
    rows = log['samples']
    inside = [(t, devices, error) for t, devices, error in rows if begin <= t <= end]
    gaps = [right[0]-left[0] for left, right in zip(rows, rows[1:]) if left[0] < end and right[0] > begin]
    result = {key: value for key, value in log.items() if key not in ('samples', 'ids')}
    result.update(first_observation=utc(rows[0][0]), last_observation=utc(rows[-1][0]),
                  samples_in_window=len(inside), errors=sum(error is not None for _, _, error in inside),
                  median_gap_s=median(gaps) if gaps else None, max_gap_s=max(gaps, default=None),
                  long_gaps=sum(delta > cadence*1.5 for delta in gaps), physical_devices={})
    for card in log['ids']:
        device = {}
        for key in METRICS:
            points = [(t, values.get(card, {}).get(key)) for t, values, _ in rows]
            device[key] = metric_series(points, key, begin, end, cadence*1.5)
        pids = Counter(pid for _, values, _ in inside for pid in values.get(card, {}).get('processes', []))
        device['process_samples_by_pid'] = dict(sorted(pids.items()))
        result['physical_devices'][card] = device
    return result


def monitor_logs(paths):
    files = [file for path in paths for file in (sorted(path.glob('node_[01].jsonl')) if path.is_dir() else [path])]
    logs = [load_monitor(path) for path in files]
    if not logs or len(logs) > 2 or len({log['host'] for log in logs}) != len(logs):
        raise ValueError('Expected one monitor file per host, up to two hosts')
    return logs


def monitor_window(logs, start, end, cadence):
    if not number(cadence, positive=True):
        raise ValueError('Cadence must be finite and positive')
    begin = min(log['samples'][0][0] for log in logs) if start is None else start
    finish = max(log['samples'][-1][0] for log in logs) if end is None else end
    if finish < begin or (finish == begin and (start is not None or end is not None)):
        raise ValueError('Invalid monitor window')
    nodes = [summarize_monitor(log, begin, finish, cadence) for log in logs]
    cards = [card for node in nodes for card in node['physical_devices'].values()]
    total = dict(start_utc=utc(begin), end_utc=utc(finish), window_s=finish-begin, cadence_s=cadence,
                 maximum_integrated_gap_s=cadence*1.5, expected_cards=8, detected_cards=len(cards), nodes=nodes)
    for metric in METRICS:
        items = [card[metric] for card in cards]
        covered = sum(item['covered_s'] for item in items)
        integral = sum(item['time_weighted_mean']*item['covered_s'] for item in items if item['covered_s'])
        total[metric] = dict(covered_card_seconds=covered, allocation_time_coverage=ratio(covered, 8*(finish-begin)),
                             time_weighted_mean=ratio(integral, covered),
                             sampled_peak=max((i['sampled_peak'] for i in items if i['samples']), default=None))
        if metric == 'power_w':
            total[metric]['observed_energy_wh'] = integral / 3600 if covered else None
    return total


def summarize_monitors(paths, start=None, end=None, cadence=30.):
    return monitor_window(monitor_logs(paths), start, end, cadence)


def find_updates(path):
    if path.is_file():
        return [path]
    # Only traverse canonical journals. Receipts such as A/update_01.json,
    # diagnostic groups and recovery replays must not count as new updates.
    base = path/'cases' if (path/'cases').is_dir() else path
    patterns = ['update_??.json'] if base.name == 'logs' else [
        'logs/update_??.json', '*/logs/update_??.json', 'Qwen3-*/*/logs/update_??.json']
    return sorted({file for pattern in patterns for file in base.glob(pattern)})


def update_event(path):
    row = read(path)
    model, step = row['model'], row['step']
    expected = {'Qwen3-0.6B': {'A', 'B'}, 'Qwen3-1.7B': {'A'}}
    if (model not in expected or set(row['arms']) != expected[model] or type(step) is not int
            or not 1 <= step <= 64 or path.name != f'update_{step:02d}.json'
            or row['responses'] != 64 or row['prompt_groups'] != 8
            or not 0 <= row['mixed_groups'] <= 8 or not number(row['elapsed_s'], positive=True)
            or type(row['valid_tokens']) is not int or not 64 <= row['valid_tokens'] <= 64*1024
            or any(value['valid_tokens'] != row['valid_tokens'] for value in row['arms'].values())
            or len(row['peak_bytes']) != 2 or not all(number(value) for value in row['peak_bytes'])):
        raise ValueError(f'Invalid paired update or denominator at {path}')
    case = path.parent.parent
    manifest = case/'run_manifest.json'
    config = read(manifest) if manifest.is_file() else {}
    if config and (config['model'], config['seed']) != (model, row['seed']):
        raise ValueError(f'Changed seed/model in {case}')
    finish = stamp(row['finished'])
    return dict(case=str(case.resolve()), model=model, seed=row['seed'], step=step,
                engineering_only=bool(config.get('engineering_only') or (case/'engineering_summary.json').exists()),
                elapsed_s=row['elapsed_s'], begin=finish-row['elapsed_s'], finish=finish,
                valid_tokens=row['valid_tokens'], responses=row['responses'], mixed_groups=row['mixed_groups'],
                peak_bytes=row['peak_bytes'])


def throughput(events):
    begin = min(row['begin'] for row in events)
    end = max(row['finish'] for row in events)
    span = end - begin
    tokens = sum(row['valid_tokens'] for row in events)
    responses = sum(row['responses'] for row in events)
    return dict(first_update_start_utc=utc(begin), last_update_end_utc=utc(end), wall_s=span,
                updates=len(events), responses=responses, valid_tokens=tokens,
                mixed_groups=sum(row['mixed_groups'] for row in events),
                valid_tokens_per_wall_s=ratio(tokens, span), responses_per_wall_s=ratio(responses, span),
                allocated_peak_bytes_by_role={role: max(row['peak_bytes'][i] for row in events)
                                              for i, role in enumerate(('sampler', 'learner'))})


def summarize_updates(paths, start=None, end=None, recent=8):
    # Filter on fully contained committed steps and retain per-seed evidence.
    files = sorted({file.resolve() for path in paths for file in find_updates(path)})
    cases = defaultdict(list)
    out_of_window = 0
    for path in files:
        item = update_event(path)
        if ((start is not None and item['begin'] < start) or (end is not None and item['finish'] > end)):
            out_of_window += 1
            continue
        cases[item['case']].append(item)
    models = defaultdict(list)
    result = []
    for case, events in sorted(cases.items()):
        events.sort(key=lambda item: item['step'])
        last = events[-1]
        if (len({(r['model'], r['seed'], r['engineering_only']) for r in events}) != 1
                or any(b['step'] != a['step']+1 or b['finish'] <= a['finish']
                       for a, b in zip(events, events[1:]))):
            raise ValueError(f'Nonconsecutive or inconsistent update journal in {case}')
        report = throughput(events)
        observed = events[-recent:]
        # Completion gaps include real checkpoint I/O between commits. A single
        # step can estimate training cost only, with no observed checkpoint gaps.
        gaps = [b['finish']-a['finish'] for a, b in zip(observed, observed[1:])]
        seconds = fmean(gaps) if gaps else observed[-1]['elapsed_s']
        stopped = (Path(case)/'logs/stopped.json').exists()
        remaining = None if last['engineering_only'] or stopped else 64-last['step']
        report.update(case=case, model=last['model'], seed=last['seed'], first_step=events[0]['step'],
                      last_step=last['step'], engineering_only=last['engineering_only'], stopped=stopped,
                      recent_committed_steps=len(observed), mean_observed_step_s=seconds,
                      estimate_basis='commit_intervals' if gaps else 'one_update_excluding_checkpoint',
                      remaining_steps=remaining, estimated_remaining_training_s=seconds*remaining if remaining is not None else None,
                      scenario_64_steps_s=64*seconds)
        summary = Path(case)/'engineering_summary.json'
        if last['engineering_only'] and summary.is_file():
            pressure = read(summary)
            if pressure['valid_tokens'] != last['valid_tokens'] or pressure['training_s'] != last['elapsed_s']:
                raise ValueError(f'Changed pressure summary at {summary}')
            report['engineering_recovery'] = {arm: {key: info['recovery'][key] for key in
                    ('save_s', 'restore_s', 'replay_s', 'verified_groups')} for arm, info in pressure['arms'].items()}
        result.append(report)
        models[(last['engineering_only'], last['model'])].extend(events)
    combined = []
    for (engineering, model), events in sorted(models.items()):
        seeds = [item for item in result if item['model'] == model and item['engineering_only'] == engineering]
        if len({item['seed'] for item in seeds}) != len(seeds):
            raise ValueError('Duplicate seed across different run roots, summarize each run separately')
        item = throughput(events)
        remaining = [seed['estimated_remaining_training_s'] for seed in seeds]
        item.update(model=model, engineering_only=engineering, observed_seeds=len(seeds),
                    all_three_seeds=len(seeds) == 3,
                    valid_tokens_per_allocated_card_s=ratio(item['valid_tokens'], 8*item['wall_s']),
                    estimated_remaining_training_s=max(remaining) if len(seeds) == 3 and None not in remaining else None,
                    projected_64_step_critical_path_s=max(seed['scenario_64_steps_s'] for seed in seeds))
        combined.append(item)
    return dict(files_seen=len(files), excluded_by_window=out_of_window, by_seed=result, by_model=combined)


def probe_result(folder):
    # Read immutable probe summaries, without touching any gradient archive.
    ref = folder/'reference.json'
    if ref.exists():
        value = read(ref)
        identity = value['identity']
        runtime = value
        seconds = runtime['forward_s'] + runtime['backward_s']
        kind = 'incremental_reference'
        gradient_hash = value['gradient_sha256']
        error = None
        reference_hash = hashlib.sha256(ref.read_bytes()).hexdigest()
    else:
        value = read(folder/'summary.json')
        identity = value['metadata']['identity']
        runtime = value['runtime']
        seconds = runtime['elapsed_s']
        kind = 'candidate'
        forward, loss, gradient = (read(folder/f'{name}.json') for name in ('forward', 'loss', 'gradient'))
        error = value['delta']['rel_l2']
        if (not forward['exact_probability'] or forward['q_sha256'] != identity['q_sha256']
                or not loss['exact_loss'] or not gradient['within_tolerance'] or not 0 <= error <= .015625
                or gradient['timing'] != runtime or gradient['delta'] != value['delta']
                or not math.isclose(seconds, runtime['forward_s']+runtime['loss_s']+runtime['backward_s'])):
            raise ValueError(f'Invalid engineering comparison in {folder}')
        gradient_hash = gradient['gradient_sha256']
        reference_hash = value['metadata']['reference_sha256']
    if not number(seconds, positive=True) or identity['batch'] != 2 or identity['length'] != 1024:
        raise ValueError(f'Invalid full-length engineering clock in {folder}')
    capture = read(folder/'capture.json') if (folder/'capture.json').is_file() else {}
    return dict(folder=str(folder), kind=kind, identity=identity, reference_sha256=reference_hash,
                gradient_sha256=gradient_hash, relative_l2=error, elapsed_s=seconds,
                forward_s=runtime['forward_s'], backward_s=runtime['backward_s'], loss_s=runtime.get('loss_s'),
                allocated_peak_bytes=runtime['peak_bytes'], capture_s=capture.get('seconds'),
                capture_in_forward_s=capture.get('seconds_inside_forward'),
                width_two_positions_per_s=1024/seconds, fixed_length_lane_tokens_per_s=2048/seconds)


def summarize_probes(paths):
    rows = [probe_result(path) for path in paths]
    for row in rows:
        matched = [item for item in rows if item['identity'] == row['identity']
                   and item['reference_sha256'] == row['reference_sha256']]
        baseline = next((item for item in matched if item['kind'] == 'incremental_reference'), None)
        row['speedup_vs_matching_reference'] = baseline['elapsed_s']/row['elapsed_s'] if baseline else None
        first = next((item for item in matched if item['kind'] == 'candidate'), None)
        if first and row['kind'] == 'candidate':
            row['first_candidate'] = first['folder']
            row['speedup_vs_first_candidate'] = first['elapsed_s']/row['elapsed_s']
            row['same_gradient_as_first_candidate'] = first['gradient_sha256'] == row['gradient_sha256']
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monitor', type=Path, nargs='+', default=[])
    parser.add_argument('--updates', type=Path, nargs='+', default=[])
    parser.add_argument('--probe', type=Path, nargs='+', default=[])
    parser.add_argument('--start', type=stamp)
    parser.add_argument('--end', type=stamp)
    parser.add_argument('--cadence', type=float, default=30.)
    parser.add_argument('--recent', type=int, default=8)
    parser.add_argument('--output', type=Path, help='New output file, defaults to stdout')
    args = parser.parse_args()
    if not (args.monitor or args.updates or args.probe):
        parser.error('Provide --monitor, --updates or --probe')
    if args.recent < 1 or (args.start is not None and args.end is not None and args.end <= args.start):
        parser.error('Expected a positive history length and increasing timestamps')
    report = dict(schema='exp002-v06-device-summary-v1',
                  assumptions=dict(monitor='Physical IDs per host. Integrate adjacent valid observations up to 1.5 cadences.',
                    throughput='Unique committed behavior tokens over the wall span of complete steps. A/B counted once.',
                    forecast='Recent mean inter-commit intervals, longest concurrent seed per model. Excludes future diagnostics.',
                    probe='Fixed 2x1024 smoke. No EOS throughput or wall-time alignment inferred from probe file timestamps.'))
    if args.monitor:
        logs = monitor_logs(args.monitor)
        report['monitor'] = monitor_window(logs, args.start, args.end, args.cadence)
    if args.updates:
        report['training'] = summarize_updates(args.updates, args.start, args.end, args.recent)
        if args.monitor:
            for model in report['training']['by_model']:
                left = stamp(model['first_update_start_utc'])
                right = stamp(model['last_update_end_utc'])
                # Includes inter-step waits and checkpoint I/O, just like the wall throughput.
                model['allocation_during_update_span'] = monitor_window(logs, left, right, args.cadence)
    if args.probe:
        report['engineering'] = summarize_probes(args.probe)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf8') as stream:
            stream.write(payload)
    else:
        print(payload, end='')


if __name__ == '__main__':
    main()
