"""TASK-033. Reproduce EXP-002 v1.1 question selection from local archives.

    python -B check_split.py          # validate and print the summary
    python -B check_split.py --check  # compare with the committed summary

Hashes cover ordered semantic IDs encoded as compact UTF-8 JSON arrays.
Intervals use zero-based indices and exclude the upper endpoint.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import tarfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'v0.5/data_manifest.json'
DATASET = 'v0.5/logs/dataset.tar.gz'
RG = 'v0.4/verified_posttrained.tar.gz'
PINS = {
    MANIFEST: '19a39d9b7d1a2c403a5adb0ace5bc8208ba6c57078f840d627c883f024516fc8',
    DATASET: '1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0',
}
SEEDS = (2026121401, 2026121402, 2026121403)
KEY_VERSION = 'v1.0'
TIERS = {'large': (32, 64), 'standard': (24, 48)}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def ids_from(data):
    for line in data.splitlines():
        row = json.loads(line)
        key = digest([sorted(row['numbers']), row['target']])
        if key != row['semantic_id']:
            raise ValueError('Semantic ID mismatch')
        yield key


def describe(ids):
    return dict(count=len(ids), ids_sha256=digest(ids))


def check_source():
    for name, expected in PINS.items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f'Source digest mismatch for {name}')
    manifest = json.loads((ROOT / MANIFEST).read_bytes())
    if file_hash(ROOT / RG) != manifest['rg_archive_sha256']:
        raise ValueError('Reasoning Gym archive digest mismatch')
    with tarfile.open(ROOT / RG) as archive:
        rg = b''.join(archive.extractfile(f'data/{part}.jsonl').read()
                      for part in ('train', 'validation', 'test'))
    known = set(ids_from(rg))
    if sha256(rg).hexdigest() != manifest['rg']['sha256'] or len(known) != 22000:
        raise ValueError('Reasoning Gym source mismatch')

    splits = {}
    with tarfile.open(ROOT / DATASET) as archive:
        raw = archive.extractfile('author_original.jsonl').read()
        counts = Counter(ids_from(raw))
        repeated = {key: count for key, count in counts.items() if count > 1}
        if (sha256(raw).hexdigest() != manifest['author']['sha256']
                or repeated != manifest['author']['repeated_ids']
                or sorted(known.intersection(counts)) != manifest['overlap']):
            raise ValueError('Original author corpus or duplicate count changed')
        seen = set()
        for name, expected in manifest['splits'].items():
            data = archive.extractfile(f'{name}.jsonl').read()
            ids = list(ids_from(data))
            if dict(**describe(ids), sha256=sha256(data).hexdigest()) != expected:
                raise ValueError(f'Split pin mismatch for {name}')
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError(f'Repeated semantic ID in {name}')
            seen.update(ids)
            splits[name] = ids

    # Reconstruct the author partition after excluding the full RG corpus.
    ordered = sorted(set(counts) - known, key=lambda sid: sha256(f'2026121101:split:{sid}'.encode()).digest())
    author_order = ('screen', 'ablate', 'reward', 'smoke', 'test', 'train')
    if ordered != [sid for name in author_order for sid in splits['author_' + name]]:
        raise ValueError('The de-duplicated author partition order changed')
    sources = dict(sha256={**PINS, RG: manifest['rg_archive_sha256']},
                   generator_commit=manifest['generator']['commit'], splits_checked=len(splits),
                   author_original=sum(counts.values()), duplicate_rows=sum(counts.values()) - len(counts),
                   excluded_rg_overlap=len(known.intersection(counts)), author_partitioned=len(ordered),
                   author_train=manifest['splits']['author_train'], author_test=manifest['splits']['author_test'])
    return splits['author_train'], splits['author_test'], sources


def check_history(train, test):
    """Look for literal semantic IDs in the direct members of v0.6 log archives."""
    logs = ROOT / 'v0.6/logs'
    checksums = {}
    test_ids = {sid.encode() for sid in test}
    train_ids = set(train)
    stopped_groups = 0
    hex_digest = re.compile(rb'[0-9a-f]{64}')
    for path in sorted(logs.glob('*.tar.gz')):
        checksums[path.name] = file_hash(path)
        with tarfile.open(path, 'r|gz') as archive:
            for member in archive:
                if not member.isfile():
                    continue
                data = archive.extractfile(member).read()
                if test_ids.intersection(hex_digest.findall(data)):
                    raise ValueError(f'Review prior author_test ID in {path.name}/{member.name}')
                if path.name == 'formal_stopped_20261214.tar.gz' and '/logs/group_' in member.name:
                    if json.loads(data)['semantic_id'] not in train_ids:
                        raise ValueError('Prior formal group outside author_train')
                    stopped_groups += 1
    if stopped_groups != 107:
        raise ValueError('Missing prior formal group records')
    return dict(v06_archives=len(checksums), archive_index_sha256=digest(checksums),
                direct_member_test_id_matches=0, stopped_group_records_in_train=stopped_groups)


def select(train, test):
    schedules = {}
    for seed in SEEDS:
        schedules[seed] = sorted(train, key=lambda sid: digest([KEY_VERSION, seed, 'schedule', sid]))[:256]
    training = {seed: set(ids) for seed, ids in schedules.items()}
    overlap = {f'{a}_{b}': len(training[a] & training[b]) for a, b in combinations(SEEDS, 2)}
    if any(len(ids) != 256 or ids.intersection(test) for ids in training.values()):
        raise ValueError('Training schedule count or test overlap')

    def interval(start, stop):
        return dict(interval=[start, stop], **describe(test[start:stop]))

    shared = dict(v06_isolated=interval(0, 96), eval_initial_A32_B32=interval(384, 416),
                  unused=interval(416, 448), future=interval(448, 1000))
    tiers = {}
    for tier, (n_fit, n_hold) in TIERS.items():
        used = set()
        details = {}
        for index, seed in enumerate(SEEDS):
            first = 96 + 96 * index
            fit = test[first:first + n_fit]
            hold = test[first + 32:first + 32 + n_hold]
            if used.intersection(fit + hold) or first + 32 + n_hold > 384:
                raise ValueError('Overlapping test blocks')
            used.update(fit + hold)
            details[str(seed)] = dict(calibration=interval(first, first + n_fit),
                                      holdout=interval(first + 32, first + 32 + n_hold),
                                      detailed_A32=describe(fit[:8] + hold[:8]),
                                      detailed_initial=describe(fit[:4] + hold[:4]),
                                      repeat_ht2=describe(fit[:2] + hold[:2]))
        if len(used) != len(SEEDS) * (n_fit + n_hold) or used.intersection(test[:96] + test[384:]):
            raise ValueError('Invalid diagnostic partition')
        tiers[tier] = dict(calibration=len(SEEDS) * n_fit, holdout=len(SEEDS) * n_hold, seeds=details)
    return dict(key_version=KEY_VERSION, training={str(s): describe(ids) for s, ids in schedules.items()},
                pair_overlap=overlap, triple_overlap=len(set.intersection(*training.values())),
                unique_training=len(set.union(*training.values())), shared=shared, tiers=tiers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    train, test, sources = check_source()
    summary = dict(sources=sources, history=check_history(train, test), **select(train, test))
    if args.check:
        expected = Path(__file__).with_name('split_summary.json')
        if summary != json.loads(expected.read_bytes()):
            raise ValueError('Selection differs from split_summary.json')
        print('PASS', digest(summary))
    else:
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
