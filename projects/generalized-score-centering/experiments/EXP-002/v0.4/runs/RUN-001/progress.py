"""Read shared EXP-002 manifests via hx exec --file progress.py -- run001-g02."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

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
    print('HEARTBEAT', node.name, round(time.time()-(node/'heartbeat').stat().st_mtime, 1), 's ago')
    for result in sorted(node.glob('gradient/pair_*/summary.json')):
        model = json.loads(result.read_text())['models'][manifest['model']]
        for arm, item in model['long'].items():
            print('VERIFIED', manifest['model'], arm, model['batch'], item['norm'],
                  item['learner_peak_bytes'], round(item['elapsed_s'], 1))
    for path in sorted(node.glob(f'logs/{stage}*.log')):
        lines = path.read_text(errors='replace').splitlines()
        if stage == 'parity':
            records = [json.loads(line[5:]) for line in lines if line.startswith('PASS ')]
            print(path.name, [(r['batch'], r['length']) for r in records])
        if stage == 'gradient':
            events = [line for line in lines if line.startswith(('SHORT ', 'REPLAY ', 'FORWARD ', 'LONG ', 'OOM '))]
            if events:
                print('LATEST', events[-1][:120])
            print('FULL', [p.name for p in sorted(node.glob('gradient/*/*_long.json'))])
        if manifest['status'] == 'BLOCKED' or stage in ('reward', 'recovery'):
            print(path.name, '\n'.join(lines[-5:])[-420:] if manifest['status']=='BLOCKED' else ''.join(lines[-1:])[-100:])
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
run_id = sys.argv[1] + '-formal'
for file in sorted((workspace.parent / 'supervision' / run_id).glob('node_*/*jsonl')):
    event = json.loads(file.read_text().splitlines()[-1])
    print('SUPERVISOR', event['node'], event['pid'], event['stage'], event.get('observed'), event.get('reason'))
    log = file.parent / 'execution.log'
    if log.is_file():
        print('LATEST', log.read_text(errors='replace')[-350:])
formal = workspace.parent / 'runs' / run_id
for case in sorted(formal.glob('Qwen3-*/*')):
    print('CASE', case.parent.name, case.name, len(list(case.glob('logs/update_*.json'))),
          len(list(case.glob('logs/group_*.json'))), len(list(case.glob('verification/*/summary.json'))),
          (case / 'outcome.json').exists())
