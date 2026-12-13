"""Read-only comparison of the interrupted g03 workspace against confirmation B.

No NPU imports or writes. This inventory cannot emit an experiment gate decision.
Pass the archived snapshot and, on the server, the original workspace directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

SNAPSHOT_SHA = 'a4551615ff82980df97c40963b22ac79844353b899daee517b4f938d0071d1f0'
GATE = 'exp002-v06-2x4-run001-g03'
MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')


def checksum(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def frozen_inputs(snapshot, node, workspace):
    prefix = f'{GATE}/node_{node}/'
    members = [item for item in snapshot if item.isfile() and item.name.startswith(prefix)]
    entries = {item.name.removeprefix(prefix): snapshot.extractfile(item).read() for item in members}
    state = json.loads(entries['run_manifest.json'])
    if state['model'] != MODELS[node] or state['stage'] != 'recovery' or 'reward' not in state['passed']:
        raise ValueError('Missing original confirmation')
    fixed = {name for name in entries if name.startswith('reward/')}
    if workspace is not None:
        current = {f.relative_to(workspace).as_posix() for f in (workspace/'reward').rglob('*') if f.is_file()}
        # The sampler opens these two zero-byte flock handles. Snapshot B carries the payloads.
        for pair in ('pair_0_1', 'pair_2_3'):
            lock = f'reward/{pair}/.overlap.lock'
            path = workspace/lock
            if lock in current and not path.is_symlink() and path.stat().st_size == 0:
                current.remove(lock)
        if current != fixed:
            raise ValueError(f'Changed confirmation file set on node {node}')
        for name in sorted(fixed | {'inheritance.json'}):
            if (workspace/name).read_bytes() != entries[name]:
                raise ValueError(f'Changed evidence on node {node} at {name}')
    counts = []
    for index in range(32):
        shard = 'pair_0_1' if index < 16 else 'pair_2_3'
        item = json.loads(entries[f'reward/{shard}/group_{index:02d}.json'])
        if (item['model'], item['batch'], item['index'], len(item['outcomes'])) != (MODELS[node], 2, index, 8):
            raise ValueError('Unexpected confirmation layout')
        if index < 8:
            counts.append(sum(len(answer['tokens']) for answer in item['outcomes']))
    return state, counts, len(fixed)


def inventory(snapshot, node, root=None):
    folder = root/f'node_{node}' if root else None
    state, counts, files = frozen_inputs(snapshot, node, folder)
    report = dict(model=MODELS[node], frozen_reward_files=files, responses=256,
                  replay_groups=list(range(8)), replay_tokens=counts, denominator=sum(counts))
    if folder is None:
        return report
    current = json.loads((folder/'run_manifest.json').read_bytes())
    for key, value in state.items():
        if key not in ('passed', 'status') and current.get(key) != value:
            raise ValueError(f'Unexpected g03 manifest change on node {node} at {key}')
    if current['passed'] not in (state['passed'], state['passed'] + ['recovery']):
        raise ValueError('Changed stage history')
    job, = state['jobs']['recovery']
    path = folder/job['folder']
    report.update(manifest_status=current['status'], manifest_sha256=checksum(folder/'run_manifest.json'),
                  recovery_files={p.name: p.stat().st_size for p in sorted(path.glob('*')) if p.is_file()},
                  checkpoint_index_present=(folder/'checkpoint_manifest.json').is_file(),
                  peer_error_present=(folder/'confirmation_error.json').is_file(),
                  summary_present=(path/'summary.json').is_file(), error_present='error' in current)
    log = folder/'logs'/f"recovery_{job['key']}.log"
    timings = []
    if log.is_file():
        report['log_sha256'] = checksum(log)
        for line in log.read_bytes().splitlines():
            if line.startswith(b'RECOVERY_TIMING '):
                try:
                    timings.append(json.loads(line.split(b' ', 1)[1]))
                except json.JSONDecodeError:
                    report['broken_timing_line'] = True
    report['last_recorded_timing'] = timings[-1] if timings else None
    if report['summary_present']:
        info = json.loads((path/'summary.json').read_bytes())
        expected_arms = {'A', 'B'} if node == 0 else {'A'}
        if (info['model'] != MODELS[node] or info['groups'] != report['replay_groups']
                or info['token_counts'] != counts or set(info['arms']) != expected_arms
                or info['replayed_after_restore'] != 8):
            raise ValueError('Recovery summary differs from original replay block')
        for arm, item in info['arms'].items():
            if checksum(path/f'{arm}.pt') != item['sha256'] or item['step']['valid_tokens'] != sum(counts):
                raise ValueError(f'Checkpoint or denominator mismatch for {MODELS[node]} {arm}')
        report['summary_sha256'] = checksum(path/'summary.json')
    return report


def inspect(snapshot_path, workspace=None):
    if checksum(snapshot_path) != SNAPSHOT_SHA:
        raise ValueError('Confirmation B archive changed')
    if workspace is not None and workspace.name != GATE:
        raise ValueError('Expected the original g03 directory')
    with tarfile.open(snapshot_path) as snapshot:
        nodes = [inventory(snapshot, i, workspace) for i in range(len(MODELS))]
    return dict(snapshot_sha256=SNAPSHOT_SHA, scope='inventory_only',
                workspace=str(workspace) if workspace else None, nodes=nodes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--workspace', type=Path, help='Read the original node directories on shared storage')
    options = parser.parse_args()
    print(json.dumps(inspect(options.snapshot, options.workspace), indent=2, allow_nan=False))
