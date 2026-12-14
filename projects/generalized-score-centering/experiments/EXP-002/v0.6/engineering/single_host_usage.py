"""Four-card author_smoke usage and matched dual-host step comparison.

    python -B engineering/single_host_usage.py logs/single_host_EXAMPLE.tar.gz

Reads the indexed archive and the original acceleration_e.tar.gz in memory.
Summaries cover the supervisor interval when plan and completion records exist,
otherwise the observed sample range. Card-hours are allocated cards times wall
span, independent of AI Core readings. The three-seed main span runs from the
first step start to the last step end. The common overlap is reported separately.
Only a verified tr01 with all three complete paired updates permits a speedup.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import tarfile

from summarize_devices import load_monitor, stamp, summarize_monitor
from verify_single_host import (SEEDS, SMALL, checked_dict, paired_reference,
                                read_archive, require, training)


PAIRED = Path(__file__).resolve().parents[1]/'logs/acceleration_e.tar.gz'
DUAL_PIN = 'a60b2877c0be8a81a4e16c034437b5ac38155a76ee89deb74e8310d7525164e7'
DUAL = 'paired/paired06-tri-01'
ZONE = timezone(timedelta(hours=8))
CADENCE = 8.


def local(seconds):
    return datetime.fromtimestamp(seconds, ZONE).isoformat(timespec='milliseconds')


class MonitorMember:
    def __init__(self, name, raw):
        self.name, self.raw = name, raw

    def open(self, mode):
        require(mode == 'rb', 'Read-only monitor')
        return io.BytesIO(self.raw)

    def __str__(self):
        return self.name


def load(path, expected):
    sha, index, files = read_archive(path, expected)
    monitors = {}
    # The receipt verifier intentionally excludes failed attempts. Retain their
    # indexed timings separately so their resource cost remains visible.
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = member.name
            if not (name.endswith('/smi.jsonl') or (name.startswith('failed') and name.endswith('.json'))):
                continue
            raw = archive.extractfile(member).read()
            require(hashlib.sha256(raw).hexdigest() == index[name]['sha256'], 'Archive changed between reads')
            if name.endswith('.jsonl'):
                stage = name.rsplit('/', 1)[0]
                monitors[stage] = load_monitor(MonitorMember(name, raw))
            else:
                files[name] = json.loads(raw, object_pairs_hook=checked_dict)
    require(monitors and len({log['host'] for log in monitors.values()}) == 1, 'Expected one monitor host')
    return sha, index, files, monitors


def metric(items, seconds):
    covered = sum(item['covered_s'] for item in items)
    area = sum(item['covered_s']*item['time_weighted_mean'] for item in items if item['covered_s'])
    peaks = [item['sampled_peak'] for item in items if item['samples']]
    return dict(coverage_pct=round(100*covered/seconds, 4),
                weighted_mean=round(area/covered, 4) if covered else None, sampled_peak=max(peaks, default=None))


def usage(monitor, start, finish):
    require(start < finish, 'Empty monitoring window')
    series = summarize_monitor(monitor, start, finish, CADENCE)
    devices = series['physical_devices']
    require(len(devices) == 4, 'Expected the four physical 910B2 devices')
    seconds = finish-start
    result = dict(start=local(start), finish=local(finish), span_s=round(seconds, 6),
                  allocated_card_h=round(4*seconds/3600, 6), samples=series['samples_in_window'],
                  errors=series['errors'], max_sample_gap_s=series['max_gap_s'], long_gaps=series['long_gaps'],
                  median_sample_gap_s=series['median_gap_s'], raw_rows_checked=series['checked_raw_samples'],
                  physical_cards={})
    # summarize_devices.monitor_window uses an eight-card denominator. Aggregate
    # its per-card series against the four-card allocation in this experiment.
    for key in ('ai_core_percent', 'hbm_mb'):
        result[key] = metric([card[key] for card in devices.values()], 4*seconds)
        for device, values in devices.items():
            fields = result['physical_cards'].setdefault(device, {})
            fields[key] = metric([values[key]], seconds)
    return result


def main_span(events, cards):
    starts, ends, clocks = [], [], {}
    for seed, event in events.items():
        finish = stamp(event['finished'])
        require(event['seed'] == seed and event['model'] == SMALL and event['elapsed_s'] > 0,
                'Wrong model, seed or training interval')
        starts.append(finish-event['elapsed_s'])
        ends.append(finish)
        clocks[seed] = round(event['elapsed_s'], 6)
    span = max(ends)-min(starts)
    common = max(0., min(ends)-max(starts))
    return min(starts), max(ends), dict(start=local(min(starts)), finish=local(max(ends)),
                                        span_s=round(span, 6), per_seed_s=clocks,
                                        common_overlap_s=round(common, 6), allocated_cards=cards,
                                        allocated_card_h=round(cards*span/3600, 6))


def stage_usage(stage, monitor, files, index, paired):
    prefix = stage+'/'
    kind = stage.rsplit('/', 1)[-1]
    plan = files.get(prefix+'plan.json')
    completed = files.get(prefix+'completed.json')
    failures = [value for name, value in files.items() if name.startswith(prefix) and name.endswith('/failure.json')]
    failed = any(part.startswith('failed') for part in stage.split('/')) or bool(failures)
    start, finish = monitor['samples'][0][0], monitor['samples'][-1][0]
    boundaries = 'first_to_last_monitor_sample'
    if plan:
        require(plan['host'] == monitor['host'] and plan['engineering_only'], 'Unexpected host or plan')
        start = stamp(plan['started'])
        boundaries = 'plan_to_last_monitor_sample'
        if completed:
            require(set(completed['codes']) == {j[0] for j in plan['jobs']}
                    and all(code == 0 for code in completed['codes'].values()), 'Incomplete child exits')
            finish = stamp(completed['finished'])
            boundaries = 'plan_to_completion'
        elif prefix+'failure.json' in files and 'finished' in files[prefix+'failure.json']:
            finish = stamp(files[prefix+'failure.json']['finished'])
            boundaries = 'plan_to_failure'
    result = dict(boundaries=boundaries, worker_failure=failed, supervisor_completed=bool(completed),
                  stage_usage=usage(monitor, start, finish))
    if failures:
        result['failure_messages'] = [r.get('error') for r in failures]
    if kind not in ('pre01', 'pre02', 'tr01', 'failed-tr01'):
        return result
    events = {}
    verified = []
    mismatches = {}
    for seed in SEEDS:
        base = f'{prefix}{seed}/'
        subset = {n[len(base):]: row for n, row in files.items() if n.startswith(base)}
        if not failed and 'summary.json' in subset:
            hashes = {k: index[base+k]['sha256'] for k in subset}
            info = training(f'{kind}/{seed}', subset, hashes)
            depth = 1 if kind == 'pre01' else 2
            groups = 8 if kind == 'tr01' else 3
            require(info['model'] == SMALL and info['seed'] == seed and info['prefetch'] == depth
                    and info['groups'] == groups and info['steps'] == int(kind == 'tr01'),
                    'Changed training identity, prefetch depth, or SGD workload')
            try:
                paired_reference(subset, paired, groups)
                if kind == 'tr01':
                    # Scalar or BF16 equality alone cannot establish an identical FP32 update.
                    reference = paired[f'{DUAL}/cases/{SMALL}/{seed}/engineering_summary.json']
                    for arm in ('A', 'B'):
                        for key in ('master_sha256', 'bf16_sha256'):
                            require(subset['restored.json'][key][arm] == reference['arms'][arm]['recovery'][key],
                                    f'Changed {arm} {key}')
            except ValueError as error:
                mismatches[seed] = str(error)
            else:
                verified.append(seed)
            # pre01 and pre02 report three-group training intervals in summary.update
            # without publishing a training journal or taking an optimizer step.
            events[seed] = subset['summary.json']['update']
        elif 'logs/update_01.json' in subset:
            events[seed] = subset['logs/update_01.json']
    result['observed_seed_clocks_s'] = {seed: event['elapsed_s'] for seed, event in events.items()}
    result['matched_reference_seeds'] = verified
    result['reference_mismatches'] = mismatches
    if set(events) == set(SEEDS):
        first, last, main = main_span(events, 4)
        require(start <= first < last <= finish, 'Step outside the recorded interval')
        main['prefetch'] = 1 if kind == 'pre01' else 2
        main['updates_per_seed'] = int(kind == 'tr01')
        main['groups_per_seed'] = 8 if kind == 'tr01' else 3
        # A completed SGD journal can precede a later recovery or replay failure.
        # Retain this resource clock separately from fully verified comparisons.
        key = 'observed_main' if failed else 'main'
        result[key] = main
        result[key+'_usage'] = usage(monitor, first, last)
    return result


def report(path, expected=None, paired_path=PAIRED):
    sha, index, files, monitors = load(path, expected)
    _, _, paired = read_archive(paired_path, DUAL_PIN)
    dual = {seed: paired[f'{DUAL}/cases/{SMALL}/{seed}/logs/update_01.json'] for seed in SEEDS}
    left, right, baseline = main_span(dual, 8)
    result = dict(archive=path.name, sha256=sha, engineering_only=True, indexed_members=len(index),
                  scope='author_smoke, four physical cards, HBM in npu-smi MB per card',
                  cadence_s=CADENCE, max_integrated_gap_s=1.5*CADENCE,
                  dual_host_step=baseline, stages={}, matched_step_comparison=None)
    for stage, monitor in monitors.items():
        item = stage_usage(stage, monitor, files, index, paired)
        result['stages'][stage] = item
        if (stage.rsplit('/', 1)[-1] == 'tr01' and 'main' in item and not item['worker_failure']
                and item['supervisor_completed'] and item['matched_reference_seeds'] == list(SEEDS)):
            require(result['matched_step_comparison'] is None, 'More than one matched tr01 in archive')
            seconds = item['main']['span_s']
            ratio = 4*seconds/(8*(right-left))
            result['matched_step_comparison'] = dict(stage=stage, matched_groups=24, matched_responses=192,
                single_over_dual_wall=round(seconds/(right-left), 6), single_over_dual_card_h=round(ratio, 6),
                saved_card_h=round((8*(right-left)-4*seconds)/3600, 6), saved_card_pct=round((1-ratio)*100, 4))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--sha256', help='Optional SHA-256 pin for the engineering archive')
    parser.add_argument('--paired', type=Path, default=PAIRED, help='Pinned original acceleration_e.tar.gz')
    args = parser.parse_args()
    print(json.dumps(report(args.archive, args.sha256, args.paired), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
