"""Read-only check of on-volume Qwen3 files and bounded profiler summaries."""
import csv
from hashlib import sha1, sha256
import json
import math
from pathlib import Path
import shutil
import sys
import time

from safetensors import safe_open

ROOT = Path('/root/work/hajimi2026/gsc-opt2-20261215')
PINS = Path(__file__).with_name('qwen3_14b_pins.json')
WEIGHTS = Path('/root/work/filestorage/models/Qwen3-14B')


def inventory():
    source = json.loads(PINS.read_bytes())
    files = {}
    for name, expected in source['files'].items():
        path = WEIGHTS / name
        if not path.exists():
            files[name] = dict(error='absent')
            continue
        size = path.stat().st_size
        checksum = sha256()
        blob = sha1(f'blob {size}\0'.encode())
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024**2), b''):
                checksum.update(block)
                if not expected.get('sha256'):
                    blob.update(block)
        valid = (checksum.hexdigest() == expected['sha256'] if expected.get('sha256')
                 else blob.hexdigest() == expected['git_blob'])
        files[name] = dict(sha256=checksum.hexdigest(), bytes=size, ok=valid and expected['size'] == size)
        print(name, files[name], flush=True)
    index = json.loads((WEIGHTS / 'model.safetensors.index.json').read_bytes())
    mapping = {}
    elements = 0
    for file in sorted(WEIGHTS.glob('*.safetensors')):
        with safe_open(file, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                x = handle.get_slice(key)
                if key in mapping or x.get_dtype() != 'BF16':
                    raise ValueError(key)
                elements += math.prod(x.get_shape())
                mapping[key] = file.name
    valid = (elements == 14_768_307_200 and len(mapping) == 443 and index['weight_map'] == mapping
             and index['metadata']['total_size'] == 2*elements and all(f.get('ok') for f in files.values()))
    return dict(verified=valid, revision=source['revision'], files=files, elements=elements, tensors=len(mapping),
                free_bytes=shutil.disk_usage(WEIGHTS).free)


def profile_summary(folder):
    def table(name):
        with (folder / name).open(newline='', encoding='utf-8-sig') as f:
            yield from csv.DictReader(f)
    steps = list(table('step_trace_time.csv'))
    kernels = sorted(table('op_statistic.csv'), key=lambda x: -float(x['Total Time(us)']))
    apis = sorted(table('api_statistic.csv'), key=lambda x: -float(x['Time(us)']))
    return dict(steps=steps, operators=kernels, api=apis[:20])


def training_costs():
    rows = []
    root = Path('/root/work/filestorage/ckpt/exp002-v11/RUN-002/seeds')
    for file in sorted(root.glob('*/checkpoints/step_*.json')):
        data = json.loads(file.read_bytes())
        if not (file.parent / data['directory'] / 'sealed.json').exists():
            continue
        u = data['update']
        groups = u['timings']
        rows.append(dict(seed=u['seed'], step=u['step'], valid_tokens=u['valid_tokens'], mixed=u['mixed_groups'],
                         wall=u['compute_s']+data['save_s'], sgd=u['sgd_s'], save=data['save_s'],
                         wait=sum(t['wait_s'] for t in groups), draw=sum(t['sample_s'] for t in groups),
                         arm_a=sum(t['backward_s'].get('A',0) for t in groups),
                         arm_b=sum(t['backward_s'].get('B',0) for t in groups),
                         slow_arm=sum(max(t['backward_s'].values(),default=0) for t in groups)))
    return rows


if __name__ == '__main__':
    dest = ROOT / sys.argv[1]
    dest.mkdir(exist_ok=False)
    profile = next((ROOT / 'baseline01/profile').glob('*/ASCEND_PROFILER_OUTPUT'))
    for name, result in [('costs', training_costs()), ('baseline', profile_summary(profile))]:
        (dest / f'{name}.json').write_text(json.dumps(result, indent=2))
    print('COSTS_AND_PROFILE_READY', flush=True)
    begin = time.time()
    report = inventory()
    report.update(elapsed_s=time.time()-begin)
    (dest / 'model.json').write_text(json.dumps(report, indent=2))
    print('INVENTORY', report['verified'], report['elements'], report['free_bytes'], flush=True)
    if not report['verified']:
        raise ValueError('Model inventory mismatch')
