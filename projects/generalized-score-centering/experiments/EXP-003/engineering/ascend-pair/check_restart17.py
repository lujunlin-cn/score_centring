"""Offline verification of the six17a, uninterrupted and restarted run receipts."""
import argparse
import json
from pathlib import Path
import sys

from check_task17 import HERE, positive, require, sha, valid_hash
from launch import sources
from restart_six17 import MANIFEST_SHA, SOURCE, SOURCE_SHA


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return sha(raw.encode())


def groups(folder, step, seed):
    traces = []
    for i in range(8*(step-1), 8*step):
        trace = read(folder/f'group_{i}.json')
        require(trace['step'] == step and trace['position'] == i, 'Misordered step or group')
        keys = [int(digest(['v1.0', seed, 'train', trace['semantic_id'], j])[:16], 16) & ((1 << 63) - 1)
                for j in range(0, 8, 2)]
        streams = trace['rng']['streams']
        require(trace['seeds'] == keys == [s['seed'] for s in streams], 'Incorrect RNG stream keys')
        outcomes = trace['outcomes']
        rewards = [t['reward'] for t in outcomes]
        require(len(outcomes) == 8 and trace['rewards'] == rewards and set(rewards) <= {0, 1}
                and trace['advantages'] == [2*(r-sum(rewards)/8) for r in rewards], 'Bad rewards or advantages')
        lengths = [len(t['tokens']) for t in outcomes]
        require(all(digest(t['tokens']) == t['token_sha256'] and valid_hash(t['q_sha256']) for t in outcomes)
                and trace['valid_tokens'] == sum(lengths)
                and digest([t['q_sha256'] for t in outcomes]) == trace['q_sha256'], 'Damaged trajectory')
        for lane, (rng, part) in enumerate(zip(streams, trace['normalization'], strict=True)):
            active = lengths[2*lane:2*lane+2]
            require(part['lengths'] == active and valid_hash(part['effective_sha256'])
                    and valid_hash(part['raw_sha256']), 'Different probability row evidence')
            require(rng['device'] == 'npu:0' and rng['start'] != rng['end']
                    and rng['draws'] == 16*((max(active)+15)//16), 'Different generator behavior')
        traces.append(trace)
    return traces


def verify_step(folder, index, traces):
    updates = read(folder/f'updates_{index}.json')
    for trace, timing in zip(traces, updates['timing'], strict=True):
        for arm in 'AB':
            obs = timing['arms'][arm]
            require(obs['trace_sha256'] == digest(trace) and obs['position'] == trace['position'],
                    'Broken learner handoff')
    sign = read(folder/f'step_{index}.json')
    stats = updates['stats']
    require(sign['trace_sha256'] == digest(traces) and sign['stats'] == stats
            and sign['rng_sha256'] == digest([t['rng'] for t in traces])
            and sign['normalization_sha256'] == digest([t['normalization'] for t in traces])
            and stats['q_sha256'] == digest([t['q_sha256'] for t in traces])
            and stats['correct'] == sum(sum(t['rewards']) for t in traces)
            and stats['valid_tokens'] == sum(t['valid_tokens'] for t in traces)
            and stats['mixed_groups'] == sum(len(set(t['rewards'])) == 2 for t in traces) > 0,
            'Incomplete step signature')
    for arm in 'AB':
        branch = updates['updates'][arm]
        update = branch['update']
        require(branch['arm'] == arm and valid_hash(branch['grad_sha256'])
                and update['valid_tokens'] == stats['valid_tokens']
                and positive(update['norm']) and positive(update['delta_l2'])
                and all(valid_hash(update['state'][key]) for key in
                        ('master_sha256', 'bf16_sha256', 'optimizer_sha256'))
                and sign['arms'][arm] == dict(grad_sha256=branch['grad_sha256'], update=update),
                'Incomplete per-arm update')
    return sign


def verify(root):
    base = root.parent/SOURCE
    require(sha((base/'result.json').read_bytes()) == SOURCE_SHA
            and sha((base/'run_manifest.json').read_bytes()) == MANIFEST_SHA, 'Wrong original run')
    meta = read(root/'run_manifest.json')
    actual = {name: sha(body.encode()) for name, body in sources('restart_six17').items()}
    require(meta['scripts'] == actual and meta['source'] == 'author_smoke' and meta['steps'] == 2
            and meta['source_result_sha256'] == SOURCE_SHA and meta['source_manifest_sha256'] == MANIFEST_SHA,
            'Different release, source or schedule')
    checks = []
    result = read(root/'result.json')
    for slot, (old, row) in enumerate(zip(read(base/'result.json')['pairs'], result['pairs'], strict=True)):
        seed = old['seed']
        continuous = root/f'continuous_{slot}'
        restarted = root/f'restarted_{slot}'
        start = groups(base.parent/old['run'], 1, seed)
        require(start == groups(continuous, 1, seed), 'First step behavior disagrees with six17a')
        first = verify_step(continuous, 1, start)
        ends = digest([[s['end'] for s in t['rng']['streams']] for t in start])
        require(first['stats'] == old['stats'], 'First step statistics changed')
        for mode, folder in [('continuous', continuous), ('restarted', restarted)]:
            ready = read(folder/'ready.json')
            require(ready['mode'] == mode and ready['seal'] == old['restore']['seal']
                    and ready['seed'] == seed and ready['pair'] == old['pair'], 'Wrong pair or restore seal')
            for arm in 'AB':
                branch = old['updates'][arm]
                require(first['arms'][arm] == dict(grad_sha256=branch['grad_sha256'], update=branch['update']),
                        'Different first SGD')
                loaded = ready['learners'][arm]
                original = dict(state=branch['update']['state'], rng_ends_sha256=ends)
                require(loaded['arm'] == arm and loaded['restored'] == (original if mode == 'restarted' else None),
                        'Incorrect optimizer, master, projection, RNG or worker role')
        following = groups(continuous, 2, seed)
        require(following == groups(restarted, 2, seed) and len({t['semantic_id'] for t in start+following}) == 16,
                'Reused first-step key or changed second-step behavior')
        second = verify_step(continuous, 2, following)
        require(second == verify_step(restarted, 2, following) == row['step_2']
                and row['seed'] == seed and row['pair'] == old['pair'] and row['source_run'] == old['run']
                and row['checkpoint_seal'] == old['restore']['seal'], 'Second step mismatch')
        checks.append(dict(seed=seed, pair=row['pair'], step_2_sha256=digest(second), **second['stats']))
    return dict(verified_pairs=checks, source=SOURCE, run=root.name, timing=result['wall_s'],
                scope='Local trace and state receipts. The remote workers loaded the sealed first-step tensors.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'runs/20261216/restart17a')
    try:
        print(json.dumps(verify(parser.parse_args().evidence), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        sys.exit(f'Restart evidence failed: {error}')
