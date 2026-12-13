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
    for phase, sources in [('first', [node/'reward', workspace/(sys.argv[1]+'-complete')/node.name]),
                           ('format', [workspace/(sys.argv[1]+'-format')/node.name])]:
        groups = {}
        for folder in sources:
            for file in folder.glob('pair_*/group_[0-9][0-9].json'):
                group = json.loads(file.read_text())
                if group['index'] in groups:
                    raise ValueError('Duplicate group')
                groups[group['index']] = group
        for folder in sources:
            for file in folder.glob('pair_*/group_*_before_backward.json'):
                group = json.loads(file.read_text())
                if group['index'] not in groups:
                    print('BACKWARD',phase, file.parent.name, group['index'], [len(o['tokens']) for o in group['outcomes']])
        if groups:
            outcomes = [o for g in groups.values() for o in g['outcomes']]
            mixed = sum(len({o['reward'] for o in g['outcomes']}) > 1 for g in groups.values())
            longest = max(groups.values(), key=lambda g:g['elapsed_s'])
            print(manifest['model'], phase, 'groups', len(groups), 'mixed', mixed, dict(Counter(o['reason'] for o in outcomes)),
                  'tokens', sum(len(o['tokens']) for o in outcomes),'truncated',sum(o['truncated'] for o in outcomes),
                  'slowest',longest['index'],round(longest['elapsed_s'],1),'gradients', [i for i,g in groups.items() if g['gradients']])
        if phase == 'format':
            folder = sources[0]
            for log in sorted(folder.glob('pair_*.log')):
                lines = log.read_text(errors='replace').splitlines()
                print('PAIR', node.name, log.name, lines[-1][-120:] if lines else 'starting')
            if (folder/'summary.json').exists():
                print('FINISHED', node.name, json.loads((folder/'summary.json').read_text())['passed'])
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
worker = workspace / 'flat-1a70ac3-worker.log'
if worker.exists() and '--probes' in sys.argv:
    lines = worker.read_text(errors='replace').splitlines()
    for line in lines:
        if line.startswith('{"model"'):
            sample = json.loads(line)
            print('FLAT_WORKER', sample['length'], sample['flat'], sample['relative'],
                  sample['peak'], round(sample['seconds'], 2))
    if lines and not lines[-1].startswith('{"model"'):
        print('WORKER', lines[-1][-140:])
