"""Read shared EXP-002 manifests via hx exec --file progress.py -- run001-g02."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

workspace = Path('/root/work/filestorage/ckpt/exp002-v04/workspaces')
root = workspace / ('exp002-v04-2x4-' + sys.argv[1])
print(datetime.now(timezone.utc).isoformat(), root.name)
merged = root / 'parity/merged/summary.json'
if merged.exists():
    data = json.loads(merged.read_text())
    print(len(data), {k: max(r[k] for r in data) for k in ('max_abs', 'max_row_error', 'max_tv', 'max_kl')})
for node in sorted(root.glob('node_*')):
    manifest = json.loads((node / 'run_manifest.json').read_text())
    stage = manifest['stage']
    print(node.name, stage, manifest['status'], manifest.get('error'), manifest['passed'])
    for path in sorted(node.glob(f'logs/{stage}*.log')):
        lines = path.read_text(errors='replace').splitlines()
        if stage == 'parity':
            records = [json.loads(line[5:]) for line in lines if line.startswith('PASS ')]
            print(path.name, [(r['batch'], r['length']) for r in records])
        if stage == 'gradient':
            for line in lines:
                if line.startswith(('SHORT ', 'REPLAY ', 'FORWARD ', 'LONG ', 'OOM ')):
                    print(line[:230])
        if manifest['status'] == 'BLOCKED' or stage in ('reward', 'recovery'):
            print(path.name, '\n'.join(lines[-5:])[-550:])
    counts = Counter()
    mixed = 0
    for file in node.glob('reward/*/group_[0-9][0-9].json'):
        group = json.loads(file.read_text())
        counts.update(o['reason'] for o in group['outcomes'])
        mixed += len({o['reward'] for o in group['outcomes']}) > 1
    if counts:
        print('groups', sum(counts.values())//8, 'mixed', mixed, dict(counts))
if (root / 'run_manifest.json').exists():
    print(json.loads((root / 'run_manifest.json').read_text())['status'])
