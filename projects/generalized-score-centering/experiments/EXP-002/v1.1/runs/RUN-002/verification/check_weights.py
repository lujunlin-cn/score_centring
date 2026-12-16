"""Reconstruct RUN-002 parameter and optimizer receipts from the Windows checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import platform

import safetensors
from safetensors.torch import load_file
import torch


INVENTORY = Path(__file__).resolve().parent / 'archive' / 'hashes.json'
PIN = '73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508'
SEEDS = (2026121401, 2026121402, 2026121403)
BLOCK = 2 ** 20


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(obj):
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def read_index(path, run, files):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == files[path.relative_to(run).as_posix()]['sha256'], path)
    return json.loads(data)


def update_hash(hasher, x):
    hasher.update(memoryview(x.view(torch.uint8).numpy()).cast('B'))


def inspect_tensors(master, previous, initial):
    fp32 = hashlib.sha256()
    bf16 = hashlib.sha256()
    changed = 0
    squares = []
    for name, current in master.items():
        before = previous[name]
        require(current.is_contiguous() and current.dtype == torch.float32
                and current.shape == before.shape, name)
        fp32.update(name.encode())
        bf16.update(name.encode())
        if initial is not None:
            initial.update(name.encode())
            update_hash(initial, before)
        # Bound the working set even for the tied input and output matrix.
        for x, y in zip(current.view(-1).split(BLOCK), before.view(-1).split(BLOCK), strict=True):
            update_hash(fp32, x)
            projected = x.bfloat16()
            update_hash(bf16, projected)
            changed += torch.count_nonzero(projected != y.bfloat16()).item()
            squares.append((x.double() - y.double()).square_().sum().item())
    return fp32.hexdigest(), bf16.hexdigest(), changed, math.sqrt(math.fsum(squares))


def inspect_arm(run, files, seed, arm, original):
    case = run / 'seeds' / str(seed)
    folder = case / 'checkpoints'
    identity = read_index(case / 'training_identity.json', run, files)['identity']
    policies = read_index(case / 'policies.json', run, files)['data']
    require(policies['execution'] == digest(identity) and policies['seed'] == seed, case)
    parent = digest([identity, seed])
    previous = original
    rows = []
    initial = hashlib.sha256()
    for step in range(1, 33):
        index = read_index(folder / f'step_{step:02d}.json', run, files)
        require(index['previous'] == parent and index['step'] == step
                and index['update_sha256'] == digest(index['update']), (seed, step))
        linked = index['arms'][arm]
        status = index['update']['arms'][arm]
        path = folder / index['directory'] / (arm + '.pt')
        entry = files[path.relative_to(run).as_posix()]
        require(path.stat().st_size == linked['bytes'] == entry['size']
                and linked['sha256'] == entry['sha256'], path)
        data = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
        metadata = dict(identity=policies['execution'], seed=seed, arm=arm, step=step,
                        previous=parent, update_sha256=index['update_sha256'])
        require(data['metadata'] == metadata, path)
        master = data['master']
        require(len(master) == 310 and set(master) == set(original), path)
        if step > 1:
            require(list(previous) == list(master), path)
        optimizer = data['optimizer']
        group, = optimizer['param_groups']
        require(optimizer['state'] == {} and group['params'] == list(range(len(master)))
                and group['lr'] == 0.01 and group['weight_decay'] == group['momentum'] == 0, path)
        fp, bf, count, norm = inspect_tensors(master, previous, initial if step == 1 else None)
        state = dict(master_sha256=fp, bf16_sha256=bf, optimizer_sha256=digest(optimizer))
        require(state == linked['state'] == status['state'], path)
        require(initial.hexdigest() == policies['initial'], (path, 'initial'))
        require(count == status['bf16_changes'] and count > 0, (path, count, status['bf16_changes']))
        reported = status['delta_l2']
        require(0 < norm < math.inf and 0 < reported < math.inf, (path, norm))
        if step == 32:
            require(bf == policies[arm + '32'], (path, 'policy binding'))
        rows.append(dict(step=step, file_sha256=entry['sha256'], state=state,
                         bf16_changes=count, distance_fp64=norm, distance_reported=reported,
                         relative_gap=abs(reported - norm) / norm))
        if step == 1 or step % 4 == 0:
            print(f'{seed} {arm} step {step:02d} state matched, BF16 changes {count}', flush=True)
        previous = master
        parent = digest(index)
    return dict(seed=seed, arm=arm, initial=initial.hexdigest(), final=bf, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), args.output)
    raw = INVENTORY.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, INVENTORY)
    files = {item['path'].removeprefix('RUN-002/'): item for item in json.loads(raw)['files']
             if item['path'].startswith('RUN-002/')}
    torch.set_num_threads(1)
    with args.weights.open('rb') as stream:
        weights_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    for seed in SEEDS:
        policies = read_index(args.run / 'seeds' / str(seed) / 'policies.json', args.run, files)
        require(policies['data']['weights'] == weights_hash, args.weights)
    original = load_file(str(args.weights), device='cpu')
    head = original.pop('lm_head.weight')
    require(torch.equal(head, original['model.embed_tokens.weight']), 'Tied embedding mismatch')
    require(all(x.dtype == torch.bfloat16 for x in original.values()), 'Expected BF16 input weights')
    arms = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in SEEDS:
            futures = [pool.submit(inspect_arm, args.run, files, seed, arm, original) for arm in 'AB']
            arms.extend(future.result() for future in futures)
    rows = [row for arm in arms for row in arm['rows']]
    require(len({r['state']['master_sha256'] for r in rows}) == 192, 'Repeated master state')
    require({r['file_sha256'] for r in rows} == {v['sha256'] for k, v in files.items()
                                                if k.endswith('.pt')}, 'Checkpoint coverage')
    summary = dict(status='COMPLETE', inventory_sha256=PIN, model_sha256=weights_hash,
                   torch=torch.__version__, safetensors=safetensors.__version__,
                   python=platform.python_version(), device='cpu', checked=len(rows),
                   tensors=len(original), parameters=sum(x.numel() for x in original.values()),
                   min_bf16_changes=min(r['bf16_changes'] for r in rows),
                   max_bf16_changes=max(r['bf16_changes'] for r in rows),
                   max_relative_gap=max(r['relative_gap'] for r in rows))
    with args.output.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(dict(summary=summary, arms=arms), stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
