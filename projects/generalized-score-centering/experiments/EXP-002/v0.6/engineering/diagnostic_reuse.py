"""Reproduce the exact-reuse screen from archived engineering and confirmation data.

Run ``python -B engineering/diagnostic_reuse.py``. Reads no training/test inputs.
Observed counts are conditional on archived token IDs. The protocol counts are
for one uninterrupted run, with all responses at least eight tokens long.
"""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import tarfile

from decision_budget import scope, SEEDS, GROUP_SIZE, LOCAL_SITES, SEGMENTS
from forecast_v06 import SNAPSHOT, SHA


PROBES = SNAPSHOT.with_name('acceleration_b.tar.gz')
PROBES_SHA = '6d37ed1915b22afd599432a09813e7a2ff5c122a7eacc903c08494ca09e5b319'
MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
CONDITIONS = (('shared0', 'A16', 'B16', 'A64', 'B64'), ('shared0', 'A64'))


def planned(node):
    groups, ht = ((32, 8), (16, 4))[node]
    checkpoints = CONDITIONS[node]
    counts = scope(('AB', 'A')[node], checkpoints, groups, ht)
    unique = SEEDS * groups
    replayed = unique * len(checkpoints)
    sites = counts['local_responses'] * LOCAL_SITES
    shared_sites = SEEDS * ht * GROUP_SIZE * LOCAL_SITES
    # fast_diagnostics always computes the local VJP and can reuse exact zero
    # or equal directions. Number of directions varies with observed weights.
    return dict(labels=list(checkpoints), frozen_groups=unique, generated_groups=replayed,
                extra_frozen_group_draws=replayed-unique, pairs=replayed*4,
                pairs_with_sites=counts['local_responses']//2,
                sequence_gradients=counts['full_sequence_gradients'],
                sequence_vjps=counts['full_sequence_gradients'] * SEGMENTS,
                baseline_local_vjps=sites*6, local_sites=sites,
                local_vjps_if_q_p0_exact_and_replay_exact_with_drift=shared_sites*2+(sites-shared_sites)*3,
                # This is a bound before probability rounding and token checks.
                max_shared_sequence_hits=unique*GROUP_SIZE*SEGMENTS)


def archive_records(path, checksum, accept):
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f'Changed archive {path.name}')
    records = {}
    with tarfile.open(path, 'r|gz') as source:
        for member in source:
            if accept(member.name):
                if not member.isfile() or member.name in records:
                    raise ValueError(f'Unexpected archive entry {member.name}')
                records[member.name] = json.load(source.extractfile(member))
    return records


def duplicate_screen(records, node):
    """Count candidate keys, including a deliberately weaker single-lane key.

    Even keys that match require identical full q, exact tiling, weights and
    output adjoints. Omission of those guards can only increase this count.
    """
    complete = Counter()
    single = Counter()
    paired = Counter()
    for index in range(32):
        pair = '0_1' if index < 16 else '2_3'
        path = f'exp002-v06-2x4-run001-g03/node_{node}/reward/pair_{pair}/group_{index:02d}.json'
        row = records[path]
        if (row['index'], row['model'], row['batch']) != (index, MODELS[node], 2):
            raise ValueError('Changed validation layout')
        prompt = tuple(row['prompt'])
        actions = [tuple(r['tokens']) for r in row['outcomes']]
        if len(actions) != GROUP_SIZE or any(not SEGMENTS <= len(a) <= 1024 for a in actions):
            raise ValueError('Unexpected validation lengths')
        for offset in range(0, GROUP_SIZE, 2):
            lanes = actions[offset:offset+2]
            longest = max(map(len, lanes))
            boundaries = [j*longest//SEGMENTS for j in range(1, SEGMENTS+1)]
            for lane, tokens in enumerate(lanes):
                complete[prompt, tokens] += 1
                for j in range(SEGMENTS):
                    start = j*len(tokens)//SEGMENTS
                    end = (j+1)*len(tokens)//SEGMENTS
                    last = next(i for i, value in enumerate(boundaries) if value >= end)
                    key = prompt, start, end, tokens[:end]
                    single[key] += 1
                    both = tuple(sequence[:end-1] for sequence in lanes)
                    paired[key, lane, both, tuple(boundaries[:last+1])] += 1
    return {name: dict(seen=counts.total(), unique=len(counts), repeat_candidates=counts.total()-len(counts))
            for name, counts in [('response', complete), ('individual_segments', single),
                                 ('paired_segments', paired)]}


def engineering(records, node):
    folder = f'probes/gsc14-vjp-{node}-32-01/'
    measurements = records[folder+'candidate.json']
    evidence = records[folder+'comparison.json']
    if not evidence['within_tolerance'] or not evidence['repeated_exact']:
        raise ValueError('Unverified full-parameter evidence')
    rows = []
    for lane in range(2):
        source = measurements['records'][lane]
        if source['response_tokens'] != 32:
            raise ValueError('Unexpected short probe')
        names = [f'{kind}_{lane}' for kind in ('raw', 'centered')]
        vectors = [evidence['vectors'][name] for name in names]
        if any(v['delta']['tensors'] != 310 or not v['within_tolerance'] for v in vectors):
            raise ValueError('Incomplete vector evidence')
        times = [measurements['timings'][name]['seconds'] for name in names]
        if any(not 0 < value < math.inf for value in times):
            raise ValueError('Invalid timing')
        equal = {kind: vectors[0][kind+'_sha256'] == vectors[1][kind+'_sha256']
                 for kind in ('candidate', 'reference')}
        rows.append(dict(lane=lane, raw_s=times[0], centered_s=times[1], exact_match=equal,
                         energy_delta=source['paired_energy_delta']))
    summary = records[f'vectors/engineering-14-eight-{node}-01/summary.json']
    if (summary['inputs']['model'] != MODELS[node] or summary['max_q_error'] != 0
            or summary['replayed'] != 8 or set(summary['arms']) != set(('AB', 'A')[node])):
        raise ValueError('Unexpected eight-group results')
    projected = {arm: values['projected'] for arm, values in summary['arms'].items()}
    return dict(tokens=32, calls=4, segments=4*SEGMENTS, by_lane=rows,
                sequence_s=math.fsum(r['raw_s']+r['centered_s'] for r in rows),
                distributions_s=measurements['timings']['distributions']['seconds'],
                replay_s=measurements['timings']['replay']['seconds'],
                conditional_one_site_s=measurements['timings']['conditional']['seconds'],
                repeated_local_vjp_exact=evidence['repeated_exact'],
                post_update_bf16=projected, post_update_duplicate_states=len(projected)-len(set(projected.values())))


def report():
    validation = archive_records(SNAPSHOT, SHA,
                                 lambda name: '/reward/pair_' in name and '/group_' in name and name.endswith('.json'))
    probes = archive_records(PROBES, PROBES_SHA, lambda name: (
        name.startswith('probes/gsc14-vjp-') and name.endswith(('/candidate.json', '/comparison.json'))
        or name.startswith('vectors/engineering-14-eight-') and name.endswith('/summary.json')))
    result = dict(archives={SNAPSHOT.name: SHA, PROBES.name: PROBES_SHA}, models={})
    for node, name in enumerate(MODELS):
        result['models'][name] = dict(planned=planned(node), confirmed=duplicate_screen(validation, node),
                                      smoke=engineering(probes, node))
    return result


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
