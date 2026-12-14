"""Read-only CPU audit of one isolated author_smoke embedding coordinate.

    python -B engineering/verify_lookup_probe.py NEW.tar.gz --prefix lookup01

The archive contains summaries, actual tied gradients, ordered BF16 edges, and
row digests for the isolated native and strict replays. Full row bytes, original
upstream tensors and q matrices stay on the accelerator host. The local scalar
counterfactual fixes the observed whole-model norm and all other segment values.
It cannot establish an execution order for a past NPU job or certify recovery.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from verify_single_host import CONTROL_PIN, SEEDS, SMALL, digest, read_archive, require, tracing, valid


PAIRED = Path(__file__).resolve().parents[1]/'logs/acceleration_e.tar.gz'
SEED = SEEDS[0]
BASE = f'paired/paired06-tri-01/cases/{SMALL}/{SEED}'
RECEIPTS = f'paired/paired06-tri-01/receipts/{SEED}'
POSITION = [481, 666]
SHARDS = ((3, 2), (7, 0), (4, 5), (6, 1))
PARAMETER = 'model.embed_tokens.weight'


def bits(value):
    require(type(value) in (float, int) and math.isfinite(value), 'Invalid observed scalar')
    word = struct.pack('>f', value)
    require(struct.unpack('>f', word)[0] == value, 'Expected exact float32 value')
    return word.hex()


def bf16(value):
    word = bits(value)
    require(word.endswith('0000'), 'Expected exactly representable BF16 input')
    return word[:4]


def history(path):
    _, entries, paired = read_archive(path, CONTROL_PIN)
    update = paired[BASE+'/logs/update_01.json']
    summary = paired[BASE+'/engineering_summary.json']
    require(summary['update_sha256'] == entries[BASE+'/logs/update_01.json']['sha256']
            and summary['engineering_only'] and summary['split'] == 'author_smoke'
            and update['seed'] == SEED and update['model'] == SMALL and update['mixed_groups'] == 8,
            'Expected the original eight mixed groups')
    groups = []
    inputs = paired[RECEIPTS+'/A/inputs.json']['common']['inputs']
    for pos in range(8):
        key = f'group_{pos:03d}.json'
        name = BASE+'/logs/'+key
        trace = paired[name]
        receipt = paired[f'{RECEIPTS}/A/{key}']
        require(receipt['trace'] == entries[name]['sha256'] == update['groups_sha256'][pos]
                and trace['position'] == pos and trace['width'] == 2 and len(set(trace['rewards'])) == 2,
                'Historical group hash changed')
        tracing(trace, SEED+3*pos, 'training', trace['semantic_id'], receipt['parts'])
        for arm in ('A', 'B'):
            base = f'{RECEIPTS}/{arm}/'
            require(paired[base+'inputs.json']['common']['inputs'] == inputs and paired[base+key] == receipt
                    and paired[base+f'replayed_{pos:02d}.json'] == receipt
                    and paired[base+'journal_01.json'] == summary['update_sha256'], 'A/B replay or journal changed')
        groups.append((trace, receipt))
    require(sum(g['valid_tokens'] for g, _ in groups) == update['valid_tokens'] == update['arms']['B']['valid_tokens']
            and digest([g['q_sha256'] for g, _ in groups]) == update['q_sha256'], 'Historical q or count mismatch')
    return groups, inputs, update, summary


def checkpoint(entry, summary, step):
    old, new = entry['reference'], entry['candidate']
    ref = summary['arms']['B']['recovery']
    require(entry['seed'] == SEED and entry['arm'] == 'B' and entry['count'] == 596049920
            and old['cpu_restore_verified'] and new['cpu_restore_verified']
            and all(old[key] == ref[key] for key in ('master_sha256', 'bf16_sha256', 'checkpoint_sha256'))
            and old['update_sha256'] == summary['update_sha256'] and old['index_sha256'] == summary['checkpoint_index_sha256'],
            'Unmatched checkpoint reference')
    require(entry['sgd_equal'] and old['step'] == new['step'] == step and entry['optimizer_equal']
            and old['optimizer'] == new['optimizer'] and old['bf16_sha256'] == new['bf16_sha256'] == ref['bf16_sha256']
            and entry['bf16_equal'] and not entry['fp32_equal'] and not entry['exact']
            and valid(new['master_sha256']) and old['master_sha256'] != new['master_sha256'],
            'Expected one FP32 divergence with unchanged BF16 projection, optimizer and SGD scalars')
    optimizer, = old['optimizer']['param_groups']
    require(not old['optimizer']['state'] and optimizer['lr'] == .01 and optimizer['weight_decay'] == 0
            and optimizer['momentum'] == 0 and optimizer['foreach'] is False, 'Unexpected SGD configuration')
    diff = entry['differences'][PARAMETER]
    point, = diff['entries']
    before, after = point['old'], point['new']
    ulp = abs(int(bits(before), 16)-int(bits(after), 16))
    require(len(entry['differences']) == entry['changed'] == diff['count'] == 1 and point['pos'] == POSITION
            and point['abs'] == diff['abs_max'] == diff['l2'] == abs(before-after)
            and point['ulp'] == diff['max_ulp'] == ulp == 1, 'Unexpected FP32 mismatch coordinate or ULP')
    return dict(old=before, new=after, old_bits=bits(before), new_bits=bits(after), ulp=ulp,
                old_master=old['master_sha256'], new_master=new['master_sha256'], bf16_equal=True, fp32_equal=False)


def shards(prefix, entries, data, groups, inputs):
    observed = {}
    expected = {f'{prefix}/{i}/summary.json' for i in range(len(SHARDS))}
    require(expected <= data.keys(), f'Incomplete lookup shard summaries: {sorted(expected-data.keys())}')
    initial, code = set(), set()
    for shard, positions in enumerate(SHARDS):
        directory = f'{prefix}/{shard}/'
        config, summary = data[directory+'input.json'], data[directory+'summary.json']
        command = config['command']
        require(config['engineering_only'] and config['inputs'] == inputs and config['model'] == SMALL
                and config['seed'] == SEED and config['arm'] == 'B' and [config['row'], config['column']] == POSITION
                and config['groups'] == list(positions) == summary['groups'] and summary['engineering_only']
                and summary['shard'] == shard and command[command.index('--shard')+1] == str(shard),
                'Changed probe shard configuration')
        expected = {'input.json'} | {f'group_{n:03d}.json' for n in positions}
        require(summary['files'] == {name: entries[directory+name]['sha256'] for name in expected}
                and not any(k.startswith(directory) and k.endswith('/failure.json') for k in entries),
                'Incomplete or failed lookup shard')
        initial.add(config['initial'])
        code.add(config['sha256'])
        for pos in positions:
            record = data[directory+f'group_{pos:03d}.json']
            trace, receipt = groups[pos]
            require(record['position'] == pos and record['hashes'] == receipt
                    and record['q_sha256'] == trace['q_sha256'] and record['tokens'] == trace['valid_tokens']
                    and len(record['pairs']) == 4, 'Changed probe rollout or q receipts')
            observed[pos] = record
    require(len(initial) == len(code) == 1 and valid(next(iter(code))) and set(observed) == set(range(8)),
            'Incomplete shard coverage or inconsistent initial weights')
    weight = initial.pop()
    bf16(weight)
    return observed, weight, code.pop()


def replay_summary(probe, actual):
    original = probe['original_sha256']
    require(all(valid(probe[k]) for k in ('ids_sha256', 'upstream_sha256', 'original_sha256'))
            and probe['count'] == len(probe['inputs']) >= 2, 'Missing repeated-ID VJP inputs')
    for x in probe['inputs']:
        bf16(x)
    scalar = bf16(actual)
    row_values = {original: scalar}
    values = {scalar: actual}
    results = {}
    for name, count in [('native', 12), ('strict', 3)]:
        item = probe[name]
        rows, observed = item['row_sha256'], item['values']
        require(len(rows) == len(observed) == count and all(map(valid, rows))
                and item['bitwise_variants'] == len(set(rows)), 'Missing repeated rows or bad variant count')
        columns = []
        for row, value in zip(rows, observed, strict=True):
            code = bf16(value)
            require(row_values.setdefault(row, code) == code, 'Same row digest with different coordinate')
            values[code] = value
            columns.append(code)
        results[name] = dict(row_patterns=len(set(rows)), coordinate_patterns=len(set(columns)),
                             row_matches_original=rows.count(original), coordinate_matches_original=columns.count(scalar),
                             coordinate_counts=dict(Counter(columns)), max_abs_vs_original=max(abs(x-actual) for x in observed))
    return results, values, len(row_values)


def lookup_ids(trace, lane, name, length):
    # The prefix uses lookup_0. Following tiles consume token[t-1], exactly as
    # block_replay.teacher_logits. Masked tails after EOS are absent from JSON.
    index = int(name.split('_')[1])
    if index == 0:
        return trace['prompt']*2, 0
    require(1 <= index <= 8, 'Unexpected lookup tile')
    start, stop = max((index-1)*length//8, 1)-1, index*length//8-1
    ids = []
    for outcome in trace['outcomes'][2*lane:2*lane+2]:
        ids.extend(outcome['tokens'][start:stop])
    return ids, 2*(stop-start)-len(ids)


def edge_sum(torch, values):
    require(values, 'Missing tied edge')
    tensor = torch.tensor(list(values.values()), dtype=torch.bfloat16, device='cpu')
    total = tensor[0].clone()
    for value in tensor[1:]:
        total.add_(value)
    return total.item()


def count_variants(counter, stats):
    draws = sum(stats['coordinate_counts'].values())
    counter['draws'] += draws
    counter['edges_with_row_difference'] += int(stats['row_matches_original'] < draws)
    counter['edges_with_coordinate_difference'] += int(stats['coordinate_matches_original'] < draws)
    counter['row_multivariant_edges'] += int(stats['row_patterns'] > 1)
    counter['coordinate_multivariant_edges'] += int(stats['coordinate_patterns'] > 1)
    counter['row_differences_from_original'] += draws - stats['row_matches_original']
    counter['coordinate_differences_from_original'] += draws - stats['coordinate_matches_original']
    counter['max_abs_vs_original'] = max(counter['max_abs_vs_original'], stats['max_abs_vs_original'])


def inspect_segments(torch, observed, groups):
    statistics = {'native': Counter(), 'strict': Counter()}
    totals = Counter()
    gradients, alternatives, lookup_cases = [], [], []
    for pos in range(8):
        trace, receipt = groups[pos]
        for pair, record in enumerate(observed[pos]['pairs']):
            require(pair == record['pair'] and record['lengths'] == receipt['parts'][pair]['lengths']
                    and len(record['segments']) == 8, 'Changed pair or segment count')
            length = max(record['lengths'])
            seen_inputs = {}
            for i, part in enumerate(record['segments']):
                require([part['start'], part['stop']] == [i*length//8, (i+1)*length//8], 'Changed time interval')
                edges = part['edge_values']
                require(any(k.startswith('head_') for k in edges) and any(k.startswith('lookup_') for k in edges)
                        and all(re.fullmatch(r'(head|lookup)_\d+', k) for k in edges), 'Missing tied edge')
                for x in edges.values():
                    bf16(x)
                actual, rebuilt = bf16(part['actual']), bf16(part['rebuilt'])
                cpu = bf16(edge_sum(torch, edges))
                totals['edge_order_sum_matches_actual'] += int(rebuilt == actual)
                totals['cpu_matches_ordered_sum'] += int(cpu == rebuilt)
                totals['cpu_matches_actual'] += int(cpu == actual)
                require(set(part['probes']) <= edges.keys(), 'Missing lookup edge for probe')
                for name in edges:
                    if not name.startswith('lookup_'):
                        continue
                    ids, missing = lookup_ids(trace, pair, name, length)
                    found = ids.count(POSITION[0])
                    require(found < 2 or name in part['probes'], 'Repeated active ID omitted from probe')
                    if name not in part['probes']:
                        continue
                    probe = part['probes'][name]
                    require(found <= probe['count'] <= found+missing, 'Impossible repeated-ID count')
                    identity = (probe['ids_sha256'], probe['count'])
                    require(seen_inputs.setdefault(name, identity) == identity, 'Lookup IDs differ across segments')
                    if not missing:
                        raw = struct.pack(f'<{len(ids)}q', *ids)
                        require(hashlib.sha256(raw).hexdigest() == identity[0], 'Reconstructed lookup IDs differ')
                        totals['ids_rehashed'] += 1
                    else:
                        totals['ids_with_unarchived_masked_tail'] += 1
                    stats, values, variants = replay_summary(probe, edges[name])
                    totals['probed_edges'] += 1
                    totals['row_variants_including_actual'] += int(variants > 1)
                    totals['coordinate_variants_including_actual'] += int(len(values) > 1)
                    for mode in statistics:
                        count_variants(statistics[mode], stats[mode])
                    location = dict(group=pos, pair=pair, segment=i, lookup=name)
                    if variants > 1:
                        lookup_cases.append(dict(**location, original_sha256=probe['original_sha256'],
                                                 observed=edges[name], **stats))
                    if len(values) > 1:
                        alternatives.append((len(gradients), location, part, values, cpu == actual == rebuilt))
                gradients.append(part['actual'])
    require(len(gradients) == 256 and totals['probed_edges'] > 0, 'No complete repeated lookup observations')
    return dict(segments=len(gradients), checks=dict(totals), replays=statistics,
                varying_row_cases=lookup_cases), gradients, alternatives


def coordinate_update(torch, initial, values, step):
    # Keep the slab width and exact in-place operations of the original FP32
    # optimizer. Each vector lane carries this one coordinate, in isolation.
    accumulated = torch.tensor(values[0], dtype=torch.float32, device='cpu')
    for part in torch.tensor(values[1:], dtype=torch.bfloat16, device='cpu'):
        accumulated.add_(part)
    normalized = accumulated.clone().div_(step['valid_tokens'])
    norm = torch.tensor(step['norm'], dtype=torch.float32, device='cpu')
    coefficient = torch.clamp(1.0/(norm+1e-6), max=1.0)
    grad = normalized.clone().mul_(coefficient)
    master = torch.full((1024,), initial, dtype=torch.float32, device='cpu')
    master.add_(grad.expand_as(master).contiguous(), alpha=-.01)
    value = master[POSITION[1]].item()
    return dict(accumulated=accumulated.item(), normalized=normalized.item(), clip_coefficient=coefficient.item(),
                clipped=grad.item(), fp32=value, fp32_bits=bits(value))


def counterfactual(torch, gradients, alternatives, initial, step, point):
    result = dict(scope='Single observed lookup replacement. All other segment values and the measured full norm fixed.',
                  observed_norm=step['norm'], valid_tokens=step['valid_tokens'], learning_rate=.01,
                  initial=initial, original=coordinate_update(torch, initial, gradients, step), tested=[], skipped=[])
    target = {point['old_bits'], point['new_bits']}
    for offset, location, part, values, consistent in alternatives:
        if not consistent:
            result['skipped'].append(dict(**location, reason='Ordered BF16 sum does not reproduce the original segment'))
            continue
        name = location['lookup']
        for code, value in values.items():
            if code == bf16(part['edge_values'][name]):
                continue
            changed = dict(part['edge_values'])
            changed[name] = value
            trial = gradients.copy()
            trial[offset] = edge_sum(torch, changed)
            output = coordinate_update(torch, initial, trial, step)
            result['tested'].append(dict(**location, original_edge=part['edge_values'][name], replacement=value,
                observed_modes=[mode for mode in ('native', 'strict') if code in
                                {bf16(x) for x in part['probes'][name][mode]['values']}],
                original_segment=gradients[offset], replaced_segment=trial[offset], result=output,
                reproduces_adjacent_pair={result['original']['fp32_bits'], output['fp32_bits']} == target))
    result['single_switch_matches'] = sum(x['reproduces_adjacent_pair'] for x in result['tested'])
    return result


def verify(path, prefix='lookup01', expected=None, paired_path=PAIRED):
    import torch
    require(re.fullmatch('[a-zA-Z0-9_-]+', prefix), 'Expected a stage name')
    sha, entries, data = read_archive(path, expected)
    groups, inputs, update, summary = history(paired_path)
    step = update['arms']['B']
    name = f'compare01/{SEED}-B.json'
    require(name in data, 'Missing independent CPU comparison of both checkpoint masters')
    if 'compare01/summary.json' in data:
        require(data['compare01/summary.json']['files'][name.split('/')[1]] == entries[name]['sha256'],
                'Changed checkpoint comparison receipt')
    point = checkpoint(data[name], summary, step)
    observed, initial, code = shards(prefix, entries, data, groups, inputs)
    audit, gradients, alternatives = inspect_segments(torch, observed, groups)
    return dict(archive=path.name, sha256=sha, indexed_members=len(entries), prefix=prefix,
                probe_sha256=code, paired_sha256=CONTROL_PIN, engineering_only=True, seed=SEED, arm='B',
                parameter=PARAMETER, coordinate=POSITION, q_sha256=update['q_sha256'],
                checked_groups=len(groups), checked_pairs=sum(len(r['parts']) for _, r in groups),
                checkpoint=point, **audit,
                local_counterfactual=counterfactual(torch, gradients, alternatives, initial, step, point),
                cpu_torch=str(torch.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--prefix', default='lookup01')
    parser.add_argument('--paired', type=Path, default=PAIRED)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    result = verify(args.archive, args.prefix, args.sha256, args.paired)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
