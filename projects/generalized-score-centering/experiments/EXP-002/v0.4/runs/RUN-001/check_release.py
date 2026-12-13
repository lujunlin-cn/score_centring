"""Install a Git export once and compare it with the two gate manifests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


commit, archive_sha, release_sha, gate_id = sys.argv[1:]
root = Path('/root/work/hajimi2026/releases')
folder = root / ('gsc04-' + commit[:7])
archive = folder.with_suffix('.tar.gz')
if sha256(archive) != archive_sha:
    raise ValueError('Unexpected deployment archive')
if not folder.exists():
    folder.mkdir()
    with tarfile.open(archive) as bundle:
        bundle.extractall(folder, filter='data')
release = folder / 'release.json'
if sha256(release) != release_sha:
    raise ValueError('Unexpected release manifest')
manifest = json.loads(release.read_bytes())
if manifest['commit'] != commit:
    raise ValueError('Mismatched commit')
for filename, expected in manifest['files'].items():
    if sha256(folder / filename) != expected:
        raise ValueError(filename)
for filename in ('launch_experiment.sh', 'launch_2x4_preflight.sh'):
    subprocess.run(['bash', '-n', folder / filename], check=True)
print('DEPLOYED', folder, commit, len(manifest['files']), flush=True)
sys.path.insert(0, str(folder / 'code'))
from run_experiment import GATED_FILES, WORK, CORPUS, MODELS, check_short, read, source_files, verify_matrix

if source_files() != manifest['files']:
    raise ValueError('Unexpected source tree')
os.chdir(CORPUS)
gate = WORK / 'workspaces' / ('exp002-v04-2x4-' + gate_id)
print('PARITY', len(verify_matrix(gate / 'parity/merged')))
for i, name in enumerate(MODELS):
    node = gate / f'node_{i}'
    state = read(node / 'run_manifest.json')
    changed = [f for f in GATED_FILES if state['code']['code/'+f] != manifest['files']['code/'+f]]
    print(name, state['stage'], state['status'], 'changed gate files', changed, flush=True)
    if changed:
        raise ValueError('Requires fresh preflight')
    check_short(gate, node / 'gradient/pair_0_1', name, i)
    print(name, 'verified three- and eight-token gradients', flush=True)
