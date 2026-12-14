r"""Offline three-seed wall clocks and four-card telemetry on v1.1 author_smoke.

    python -B code/engineering_summary.py --train engineering/gsc11-continuous \
        --gram engineering/gsc11-probe --eval engineering/gsc11-eval \
        --devices engineering --fixed 4 --output engineering/measured
    python -B code/engineering_summary.py --devices engineering --start 1797226000 \
        --end 1797226600 --output engineering/monitor-window

Use an explicit --fixed in hours for already spent engineering allocation plus
remaining startup, gates, recovery, and analysis. Each training step includes
its own write. Monitor-only windows accept Unix seconds or offset-aware ISO.
The script only reads timing, storage and resource fields for the decision.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys

from runtime11 import MODEL, SEEDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT.parent / 'v0.6/engineering'))
import budget
from summarize_devices import metric_series, stamp


ZONE = timezone(timedelta(hours=8))
LABELS = ('initial', 'A2', 'B2')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local(seconds):
    return datetime.fromtimestamp(float(seconds), ZONE).isoformat(timespec='milliseconds')


def seconds(value):
    ts = stamp(value) if 'T' in str(value) else float(value)
    require(math.isfinite(ts) and ts > 0, 'Expected positive Unix seconds or offset-aware ISO time')
    return ts


def load(path, hashes):
    raw = path.read_bytes()
    hashes[path.as_posix()] = hashlib.sha256(raw).hexdigest()
    try:
        return json.loads(raw, parse_float=Decimal)
    except json.JSONDecodeError as exc:
        raise ValueError(f'{path}: {exc}') from exc


def number(row, key, path, *, zero=False):
    value = row.get(key)
    require(type(value) in (int, Decimal) and math.isfinite(value) and (value > 0 or (zero and value == 0)),
            f'{path}: invalid or missing {key}')
    return Decimal(value)


def interval(seed, start, end, **fields):
    require(start < end, f'{seed}: reversed or empty interval {start} to {end}')
    return dict(seed=seed, started=start, ended=end, seconds=end-start, **fields)


def concurrent(stage, index, rows):
    require([item['seed'] for item in rows] == list(SEEDS), f'{stage} {index}: seed mismatch')
    starts = [item['started'] for item in rows]
    ends = [item['ended'] for item in rows]
    wall = max(ends)-min(starts)
    record = dict(stage=stage, index=index, started=min(starts), ended=max(ends),
                  start_bjt=local(min(starts)), end_bjt=local(max(ends)), wall_s=wall,
                  common_s=max(0, min(ends)-max(starts)), start_spread_s=max(starts)-min(starts),
                  finish_spread_s=max(ends)-min(ends), max_seed_s=max(item['seconds'] for item in rows))
    if all('valid_tokens' in row for row in rows):
        record['valid_tokens'] = sum(row['valid_tokens'] for row in rows)
        record['tokens_per_s'] = record['valid_tokens']/wall
    if stage == 'step':
        # Overlapped writes are already inside this measured compute-to-save span.
        record['compute_span_s'] = max(item['compute_end'] for item in rows) - min(starts)
        record['write_tail_s'] = wall - record['compute_span_s']
        record['max_save_s'] = max(item['save_s'] for item in rows)
    if stage == 'detailed':
        # HT2 calls are interleaved with the eight responses. Remove their measured
        # duration from EACH seed before computing the latest no-repeat finish.
        base = max(item['ended']-item['repeat_s'] for item in rows)-min(starts)
        require(0 < base < wall, f'Detailed {index}: invalid repeat duration')
        record.update(base_s=base, extra_repeat_s=wall-base,
                      max_seed_repeat_s=max(item['repeat_s'] for item in rows))
    return record


def training(root, hashes):
    steps = [[], []]
    setup = []
    for seed in SEEDS:
        path = root / str(seed) / 'result_2.json'
        result = load(path, hashes)
        require(result['seed'] == seed and result['steps'] == 2 and result['resumed_from'] == 0
                and len(result['updates']) == 2, f'{path}: expected two continuous steps from zero')
        setup.append(dict(seed=seed, startup_s=number(result, 'startup_s', path, zero=True)))
        last = 0
        for step, row in enumerate(result['updates'], 1):
            require(row['seed'] == seed and row['step'] == step and row['model'] == MODEL
                    and row['prompt_groups'] == 8 and row['responses'] == 64,
                    f'{path}: unexpected seed, step, model or group size')
            start = number(row, 'compute_start', path)
            computed = number(row, 'compute_end', path)
            end = number(row, 'save_end', path)
            save = number(row, 'save_s', path)
            require(last <= start < computed < end and end-computed+Decimal('0.001') >= save
                    and abs(computed-start-number(row, 'compute_s', path)) <= Decimal('0.001'),
                    f'{path}: inconsistent update clocks at step {step}')
            obs = interval(seed, start, end, compute_end=computed, compute_s=computed-start,
                           save_s=save, valid_tokens=number(row, 'valid_tokens', path),
                           peak_bytes=row.get('peak_bytes'))
            checkpoint = path.parent / f'checkpoints/step_{step:02d}.json'
            if checkpoint.exists():
                entry = load(checkpoint, hashes)
                require(entry['step'] == step and entry['save_end'] == end,
                        f'{checkpoint}: different training receipt')
                obs['checkpoint_bytes'] = sum(number(entry['arms'][arm], 'bytes', checkpoint) for arm in 'AB')
            steps[step-1].append(obs)
            last = end
    return steps, setup


def gram(root, hashes):
    groups = [[] for _ in range(8)]
    initial = [[], []]
    for seed in SEEDS:
        last = 0
        for index, rows in enumerate(groups):
            path = root / str(seed) / f'timing_{index}.json'
            row = load(path, hashes)
            detail = index < 2
            require(row['index'] == index and row['detailed'] is detail, f'{path}: wrong diagnostic type')
            start = number(row, 'started', path)
            end = number(row, 'ended', path)
            repeat = number(row, 'repeat_s', path, zero=True)
            sample = number(row, 'sample_s', path)
            reduction = number(row, 'gram_s', path)
            tokens = number(row, 'valid_tokens', path)
            require(last <= start and (repeat > 0) == detail and sample+reduction+repeat <= end-start
                    and 8 <= tokens <= 8192, f'{path}: inconsistent diagnostic clocks or token count')
            rows.append(interval(seed, start, end, sample_s=sample, repeat_s=repeat,
                                 gram_s=reduction, valid_tokens=tokens))
            last = end
            if detail:
                before = number(row, 'initial_start', path)
                last = number(row, 'initial_end', path)
                require(before >= end, f'{path}: initial replay overlaps its original trace')
                initial[index].append(interval(seed, before, last, valid_tokens=tokens))
    return groups, initial


def evaluation(paths, hashes):
    require(1 <= len(paths) <= 3, 'Provide one to three self-evaluation directories')
    groups = {}
    for root in paths:
        files = sorted(root.glob('*/eval_*.json'))
        require(files, f'{root}: missing self-evaluation measurements')
        for path in files:
            row = load(path, hashes)
            seed, label = row['seed'], row['label']
            require(seed in SEEDS and label in LABELS and path == root / str(seed) / f'eval_{label}.json'
                    and row['count'] == 32, f'{path}: expected a 32-question self-evaluation')
            if 'seconds' in row:
                require(len(row['seconds']) == 32 and all(math.isfinite(s) and s > 0 for s in row['seconds']),
                        f'{path}: missing per-question clocks')
            seeds = groups.setdefault(label, {})
            require(seed not in seeds, f'{path}: duplicate self-evaluation for {seed} {label}')
            seeds[seed] = interval(seed, number(row, 'started', path), number(row, 'ended', path), count=32)
    for label, seeds in groups.items():
        require(set(seeds) == set(SEEDS), f'{label}: missing self-evaluation for {set(SEEDS)-seeds.keys()}')
    return {label: [groups[label][seed] for seed in SEEDS] for label in LABELS if label in groups}


def timings(args, hashes):
    steps, setup = training(args.train, hashes)
    groups, initial = gram(args.gram, hashes)
    evaluations = evaluation(args.eval, hashes)
    rounds, traces = [], []

    def collect(stage, index, items):
        rounds.append(concurrent(stage, index, items))
        traces.extend(dict(stage=stage, index=index, **row) for row in items)

    for i, items in enumerate(steps, 1):
        collect('step', i, items)
    for i, items in enumerate(groups):
        collect('detailed' if i < 2 else 'ordinary', i, items)
        if i < 2:
            collect('initial_replay', i, initial[i])
    for label, items in evaluations.items():
        collect('eval32', label, items)

    def average(stage, field='wall_s'):
        return mean(row[field] for row in rounds if row['stage'] == stage)

    # Both candidates include sixteen A32 and eight initial detailed measurements.
    updated = average('detailed', 'base_s')
    replay = average('initial_replay')
    inputs = dict(step=average('step'), group=average('ordinary'), detailed=(2*updated+replay)/3,
                  repeat=average('detailed', 'extra_repeat_s'), evaluation=2*average('eval32'), fixed=args.fixed)
    plans = list(budget.scenarios(**inputs))
    stage_clocks = {}
    for stage in ('step', 'detailed', 'initial_replay', 'ordinary', 'eval32'):
        spans = [r['wall_s'] for r in rounds if r['stage'] == stage]
        stage_clocks[stage] = dict(count=len(spans), mean_s=mean(spans), min_s=min(spans), max_s=max(spans))
    storage = [item['checkpoint_bytes'] for item in traces if 'checkpoint_bytes' in item]
    require(len(storage) in (0, 6), 'Partial checkpoint size receipts')
    report = dict(budget_inputs=inputs, selection=plans[0]['selection'], budget=plans,
                  setup=setup, stage_clocks=stage_clocks,
                  projected_32_step_checkpoint_bytes=sum(storage)*16 if storage else None,
                  updated_detail_s=updated, initial_detail_s=replay, evaluation_points=list(evaluations),
                  extrapolated_points=[key for key in LABELS if key not in evaluations],
                  assumptions=['Three-seed wall spans include step writes. Fixed hours exclude those writes.',
                               'A32 and initial detail use 16:8 weights. HT2 incremental time estimates the '
                               'change in latest end after subtracting each seed HT2 duration.',
                               'The 64-question cost is twice the mean of the measured 32-question points.',
                               'W25 and W30 use the v1.1 blended detailed cost for historical context only.'],
                  rounds=rounds, seed_clocks=traces)
    return report


def cards_from_smi(text):
    cards = {}
    pending = None
    for line in text.splitlines():
        columns = [s.strip() for s in line.split('|')]
        if len(columns) < 5:
            continue
        name, bus, data = columns[1:4]
        if re.fullmatch(r'\d+\s+910B2', name):
            card = int(name.split()[0])
            require(pending is None and card not in cards, 'Repeated or incomplete NPU entry')
            pending = card
            # The first row contains watts. AI Core is the first column in the PCI row.
            watts = data.split()[0]
            power = None if watts == 'N/A' else float(watts)
            require(power is None or 0 <= power < math.inf, f'NPU {card}: invalid power')
        elif re.fullmatch(r'[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d+', bus):
            require(pending is not None, 'Unexpected PCI row')
            core = data.split()[0]
            util = None if core == 'N/A' else float(core)
            hbm = re.search(r'(\d+)\s*/\s*(\d+)$', data)
            require(util is None or 0 <= util <= 100, f'NPU {pending}: invalid AI Core')
            require(hbm and 0 <= int(hbm[1]) <= int(hbm[2]) and int(hbm[2]) > 0,
                    f'NPU {pending}: invalid HBM')
            cards[pending] = dict(ai_core_percent=util, power_w=power, hbm_mb=int(hbm[1]),
                                  capacity_mb=int(hbm[2]), zero_core=None if util is None else int(util == 0))
            pending = None
    require(len(cards) == 4 and pending is None, f'Expected four complete 910B2 rows, got {sorted(cards)}')
    return cards


def monitor(paths, hashes):
    samples, issues, capacity = {}, [], {}
    duplicates = 0
    for root in paths:
        files = sorted(root.glob('device*.jsonl')) if root.is_dir() else [root]
        require(files, f'{root}: missing device*.jsonl')
        for path in files:
            raw = path.read_bytes()
            hashes[path.as_posix()] = hashlib.sha256(raw).hexdigest()
            for line_number, line in enumerate(raw.splitlines(), 1):
                if not line.strip():
                    continue
                where = f'{path}:{line_number}'
                row = json.loads(line)
                ts = seconds(row['at'])
                rc = row.get('rc', row.get('code'))
                try:
                    require(rc == 0, f'npu-smi exited {rc}')
                    cards = cards_from_smi(row.get('npu', row.get('devices', '')))
                except (ValueError, IndexError) as exc:
                    issues.append(dict(source=where, at=ts, error=str(exc)))
                    cards = {}
                if cards:
                    current = {key: data['capacity_mb'] for key, data in cards.items()}
                    require(not capacity or capacity == current, f'{where}: changed allocation or HBM capacity')
                    capacity = current
                if ts in samples:
                    require(cards == samples[ts], f'{where}: conflicting measurements at {ts}')
                    duplicates += 1
                samples[ts] = cards
    require(capacity and len(samples) >= 2, 'No usable four-card monitor series')
    return sorted(samples.items()), capacity, issues, duplicates


def resources(args, hashes, rounds):
    samples, capacity, issues, duplicates = monitor(args.devices, hashes)
    gaps = [b[0]-a[0] for a, b in zip(samples, samples[1:])]
    cadence = args.cadence if args.cadence is not None else median(gaps)
    require(math.isfinite(cadence) and cadence > 0, 'Invalid monitor cadence')
    start = args.start or samples[0][0]
    end = args.end or samples[-1][0]
    require(start < end, 'Monitor interval must have positive duration')
    windows = [('window', 'all', start, end)]
    for stage in ('step', 'diagnostics', 'eval32'):
        kinds = ('ordinary', 'detailed', 'initial_replay') if stage == 'diagnostics' else (stage,)
        selected = [r for r in rounds if r['stage'] in kinds]
        if selected:
            lo = min(r['started'] for r in selected)
            hi = max(r['ended'] for r in selected)
            windows.append((stage, 'all', float(lo), float(hi)))
    windows.extend((r['stage'], r['index'], float(r['started']), float(r['ended'])) for r in rounds)
    rows = []
    for stage, index, a, b in windows:
        for card in sorted(capacity):
            def measure(field):
                values = [(t, data.get(card, {}).get(field)) for t, data in samples]
                return metric_series(values, field, a, b, 1.5*cadence)

            core, zero = measure('ai_core_percent'), measure('zero_core')
            power, hbm = measure('power_w'), measure('hbm_mb')
            idle = zero['time_weighted_mean']
            rows.append(dict(stage=stage, index=index, device=card, start_bjt=local(a), end_bjt=local(b),
                             span_s=b-a, samples=core['samples'], core_coverage=core['time_coverage'],
                             core_mean_pct=core['time_weighted_mean'], core_peak_pct=core['sampled_peak'],
                             idle_s=None if idle is None else idle*zero['covered_s'], idle_fraction=idle,
                             power_coverage=power['time_coverage'], mean_w=power['time_weighted_mean'],
                             peak_w=power['sampled_peak'], energy_wh=power['observed_energy_wh'],
                             hbm_coverage=hbm['time_coverage'], hbm_mean_mb=hbm['time_weighted_mean'],
                             hbm_peak_mb=hbm['sampled_peak'], capacity_mb=capacity[card]))
    require(any(row['core_coverage'] for row in rows[:4]), 'No AI Core coverage in selected window')
    return dict(started=start, ended=end, wall_h=(end-start)/3600, window_card_h=4*(end-start)/3600,
                observed_start=samples[0][0], observed_end=samples[-1][0],
                sample_count=len(samples), duplicates=duplicates, invalid_samples=issues, cadence_s=cadence,
                max_gap_s=max(gaps), long_gaps=sum(g > 1.5*cadence for g in gaps),
                method='Physical IDs. Linear trapezoid integration of adjacent valid samples at most 1.5 '
                       'cadences apart. Idle is time-weighted AI Core == 0 on covered intervals. '
                       'Peaks are sampled. Window filters apply only to the overall row.',
                device_windows=rows)


def figure(rows):
    values = [r for r in rows if r['index'] == 'all']
    height = 133 + len(values)*36
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{height}" '
           f'viewBox="0 0 980 {height}" font-family="sans-serif" fill="#18344a" font-size="13">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="24" y="29" font-size="19" font-weight="bold">EXP-002 v1.1 · Four-card engineering windows</text>',
           '<text x="24" y="51">AI Core averages and zero-use shares use covered time. HBM is sampled peak per card.</text>']
    columns = ((24, 'Window'), (143, 'NPU'), (198, 'AI Core mean'), (465, 'Idle'), (540, 'Coverage'),
               (631, 'Mean W'), (722, 'HBM peak / capacity (MB)'))
    for x, label in columns:
        svg.append(f'<text x="{x}" y="83" font-weight="bold">{label}</text>')
    for i, row in enumerate(values):
        y = 112 + 36*i
        if i % 4 == 0:
            svg.append(f'<path d="M24 {y-21}H954" stroke="#afc2c8"/>')
        util, peak, cap = row['core_mean_pct'], row['hbm_peak_mb'], row['capacity_mb']
        if util is not None:
            svg.append(f'<rect x="198" y="{y-10}" width="{util*1.9:.1f}" height="11" fill="#197d88"/>')
        readings = ((24, row['stage']), (143, row['device']), (394, '—' if util is None else f'{util:.1f}%'),
                    (465, '—' if row['idle_fraction'] is None else f"{row['idle_fraction']:.1%}"),
                    (540, f"{row['core_coverage']:.1%}"),
                    (631, '—' if row['mean_w'] is None else f"{row['mean_w']:.1f}"),
                    (722, '—' if peak is None else f'{peak:,} / {cap:,}'))
        for x, text in readings:
            svg.append(f'<text x="{x}" y="{y}">{text}</text>')
    return '\n'.join(svg + ['</svg>\n'])


def write_table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(args):
    hashes = {}
    timed = any(value is not None for value in (args.train, args.gram, args.eval, args.fixed))
    if timed:
        require(args.train and args.gram and args.eval and args.fixed,
                'Budget calculation requires --train, --gram, --eval and --fixed')
    result = timings(args, hashes) if timed else {}
    monitor_summary = resources(args, hashes, result.get('rounds', []))
    devices = monitor_summary['device_windows']
    result.update(engineering_only=True, input_sha256=hashes, resources=monitor_summary)
    payload = json.dumps(result, default=float, allow_nan=False, ensure_ascii=False, indent=2)+'\n'
    image = figure(devices)
    output = args.output
    files = ['device_windows.csv', 'figures/device_usage.svg', 'engineering_timing.json']
    if timed:
        files.extend(['budget_measured.csv', 'rounds.csv', 'seed_clocks.csv'])
    for name in files:
        require(not (output/name).exists(), f'Existing result {output/name}')
    output.mkdir(parents=True, exist_ok=True)
    if timed:
        write_table(output/'budget_measured.csv', result['budget'])
        write_table(output/'rounds.csv', result['rounds'])
        write_table(output/'seed_clocks.csv', result['seed_clocks'])
    write_table(output/'device_windows.csv', devices)
    (output/'figures').mkdir(exist_ok=True)
    with (output/'figures/device_usage.svg').open('x', encoding='utf-8') as stream:
        stream.write(image)
    with (output/'engineering_timing.json').open('x', encoding='utf-8') as stream:
        stream.write(payload)
    return dict(output=str(output), selection=result.get('selection'), inputs=result.get('budget_inputs'),
                invalid_samples=len(monitor_summary['invalid_samples']), long_gaps=monitor_summary['long_gaps'],
                unobserved=[(r['stage'], r['index'], r['device']) for r in devices if not r['core_coverage']])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', type=Path)
    parser.add_argument('--gram', type=Path)
    parser.add_argument('--eval', type=Path, action='extend', nargs='+')
    parser.add_argument('--devices', type=Path, action='extend', nargs='+', required=True)
    parser.add_argument('--fixed', type=budget.positive_number, help='Total fixed hours excluding per-step writes')
    parser.add_argument('--start', type=seconds)
    parser.add_argument('--end', type=seconds)
    parser.add_argument('--cadence', type=float, help='Nominal monitor seconds, defaults to median sample interval')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args), default=float, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
