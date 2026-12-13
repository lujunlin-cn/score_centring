"""Run one independent no-update cell per logical NPU with a joint stage barrier."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
import traceback

from interfaces import (INTERFACES, LEGACY, MODELS, ROOT, SOURCES, advantages, decode, digest,
                        draw_seed, encode, messages, record, rows, sha)
from build_data import validate_model

STORE = Path('/root/work/filestorage')
DATASET = STORE / 'datasets/exp002-countdown-v0.5'
WORK = STORE / 'ckpt/exp002-v05/RUN-001'
CELLS = dict(smoke=list('ABCD'), screen=list('ABCD'), ablate=['P0', 'P1', 'P2', 'P3'])


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_release():
    release = read(ROOT / 'release.json')
    for filename, expected in release['sha256'].items():
        if sha(ROOT.parent / filename) != expected:
            raise ValueError(f'Changed release file {filename}')
    return release


def inputs(dataset, cell, stage):
    split = f'{SOURCES[cell]}_{stage}'
    meta = read(ROOT / 'data_manifest.json')['splits'][split]
    path = dataset / f'{split}.jsonl'
    if sha(path) != meta['sha256']:
        raise ValueError(f'Changed {path}')
    records = rows(path)
    if (len(records) != (1 if stage == 'smoke' else 32)
            or digest(encode([r['semantic_id'] for r in records])) != meta['ids_sha256']):
        raise ValueError('Incorrect sample')
    batch = [messages(cell, r) for r in records]
    if stage in ('screen', 'ablate'):
        expected = read(ROOT / 'prompt_manifest.json')['cells'][cell]['messages_sha256']
        if digest(encode(batch)) != expected:
            raise ValueError('Prompt mismatch')
    return [dict(row, interface=INTERFACES[cell]) for row in records], batch


def render(tok, batch):
    prompts = tok.apply_chat_template(batch, tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False, return_dict=False)
    if len(prompts) != len(batch) or any(not 0 < len(p) <= 512 for p in prompts):
        raise ValueError('Prompt length or count invalid')
    return prompts


def draw(model, prompt, seed, smoke):
    import hashlib
    import numpy as np
    from policy import sample, torch
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    prev = torch.tensor([prompt] * 8, device=device)
    cache = None
    lanes = [[] for _ in range(8)]
    hashes = [hashlib.sha256() for _ in lanes]
    maximum = 0.
    block = 8 if smoke else 16
    with torch.no_grad():
        for _ in range(1 if smoke else 1024 // block):
            steps, probs = [], []
            for _ in range(block):
                prev, q, cache = sample(model, prev, cache, rng)
                steps.append(prev)
                probs.append(q)
            tokens = torch.cat(steps, dim=1).cpu().numpy()
            weights = torch.stack(probs, dim=1).cpu().numpy()
            if weights.shape != (8, block, 151936) or weights.dtype != np.float32:
                raise ValueError('Wrong sampling distribution')
            errors = np.abs(weights.sum(axis=-1, dtype=np.float64)-1)
            selected = np.take_along_axis(weights, tokens[..., None], axis=-1)
            if not (weights.min() >= 0 and errors.max() <= 2e-6 and selected.min() > 0):
                raise ValueError('Invalid probability input')
            maximum = max(maximum, float(errors.max()))
            for lane, seq in enumerate(lanes):
                if seq and seq[-1] == 151645:
                    continue
                part = tokens[lane].tolist()
                if 151645 in part:
                    part = part[:part.index(151645)+1]
                seq.extend(part)
                hashes[lane].update(memoryview(weights[lane, :len(part)]).cast('B'))
            if all(seq[-1] == 151645 for seq in lanes):
                break
    return lanes, [h.hexdigest() for h in hashes], maximum


def cell_run(stage, node, slot, out):
    release = verify_release()
    cell = CELLS[stage][slot]
    folder = out / cell
    folder.mkdir()
    questions, batch = inputs(DATASET, cell, stage)
    from policy import load, torch
    from transformers import AutoTokenizer
    name = MODELS[node]
    model = load(name, 0, learner=False)
    if torch.npu.device_count() != 1 or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Unexpected NPU or enabled training')
    tok = AutoTokenizer.from_pretrained(STORE / 'models' / name, local_files_only=True)
    if tok.eos_token_id != 151645:
        raise ValueError('Invalid EOS')
    valid = set(tok.get_vocab().values())
    prompts = render(tok, batch)
    meta = dict(model=name, cell=cell, stage=stage, git=release['commit'], slot=slot,
                template_sha256=digest(tok.chat_template.encode()), prompts_sha256=digest(encode(prompts)),
                messages_sha256=digest(encode(batch)), started=now(), updates=0)
    record(folder / 'start.json', meta)
    for index, (row, prompt) in enumerate(zip(questions, prompts, strict=True)):
        started = time.monotonic()
        seed = draw_seed(stage, row['semantic_id'])
        ids, hashes, error = draw(model, prompt, seed, stage == 'smoke')
        group = dict(index=index, model=name, stage=stage, cell=cell, question=row, prompt=prompt, seed=seed,
                     row_error=error, q_sha256=digest(encode(hashes)), batch=8)
        if stage == 'smoke':
            other = draw(model, prompt, seed, True)
            if other != (ids, hashes, error):
                raise ValueError('Smoke replay mismatch')
            group.update(first_tokens=ids, replay=True, q_hashes=hashes)
        else:
            outcomes = [dict(decode(tok, valid, seq, row), q_sha256=qhash)
                        for seq, qhash in zip(ids, hashes, strict=True)]
            rewards = [x['reward'] for x in outcomes]
            group.update(outcomes=outcomes, rewards=rewards, advantages=advantages(rewards))
        group.update(seconds=time.monotonic()-started, peak_bytes=torch.npu.max_memory_allocated(0))
        record(folder / f'group_{index:02}.json', group)
        print(now(), name, cell, index, 'lengths', list(map(len, ids)), 'seconds', group['seconds'], flush=True)
    meta.update(finished=now(), groups=len(questions), groups_sha256=[sha(p) for p in sorted(folder.glob('group_*.json'))])
    record(folder / 'done.json', meta)


def parent(stage, node, out):
    release = verify_release()
    out.mkdir(parents=True)
    info = subprocess.check_output(['npu-smi', 'info'], text=True)
    (out / 'devices.log').write_text(info)
    if info.count('910B2') != 4 or os.getenv('ASCEND_RT_VISIBLE_DEVICES') not in (None, '0,1,2,3'):
        raise RuntimeError('Expected four local 910B2')
    pins = read(LEGACY / 'model_pins.json')
    name = MODELS[node]
    weights = validate_model(pins[node])
    if Path(weights['path']).name != name:
        raise ValueError('Wrong model')
    data = out / 'data'
    data.mkdir()
    record(data / 'weights.json', {name: weights})
    versions = {p: importlib.metadata.version(p) for p in ('torch', 'torch-npu', 'transformers', 'numpy', 'tokenizers')}
    env = dict(started=now(), stage=stage, model=name, node=node, host=socket.gethostname(),
               git=release['commit'], release_sha256=sha(ROOT / 'release.json'), python=platform.python_version(),
               platform=platform.platform(), versions=versions, visible=os.getenv('ASCEND_VISIBLE_DEVICES'),
               argv=sys.argv, updates=0)
    if stage != 'smoke':
        freeze = read(ROOT / f'{stage}_freeze.json')
        if (freeze['commit'] != release['commit'] or freeze['release_sha256'] != env['release_sha256']
                or freeze['stage'] != stage or freeze['audit_sha256'] != sha(ROOT / 'implementation_audit.md')
                or freeze['hosts'][node] != {k: env[k] for k in freeze['hosts'][node]}):
            raise ValueError('Execution freeze mismatch')
    record(out / 'environment.json', env)
    processes = {}
    try:
        for slot, cell in enumerate(CELLS[stage]):
            args = [sys.executable, '-Bu', str(Path(__file__).resolve()), stage, str(node), '--slot', str(slot)]
            with (out / f'{cell}.log').open('x') as log:
                processes[cell] = subprocess.Popen(args, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(slot)))
        while processes:
            if (out.parent / f'failed_{1-node}.json').exists():
                raise RuntimeError('Peer failed')
            for cell, child in list(processes.items()):
                status = child.poll()
                if status is None:
                    continue
                if status != 0 or not (out / cell / 'done.json').is_file():
                    raise RuntimeError(f'Failed cell {cell}, exit {status}')
                del processes[cell]
            if processes:
                time.sleep(2)
        record(out / 'done.json', dict(finished=now(), cells=CELLS[stage], updates=0))
        print(now(), stage, name, 'COLLECTED', flush=True)
    finally:
        for child in processes.values():
            if child.poll() is None:
                child.terminate()
        for child in processes.values():
            child.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=CELLS)
    parser.add_argument('node', type=int, choices=(0, 1))
    parser.add_argument('--slot', type=int, choices=range(4))
    args = parser.parse_args()
    output = WORK / args.stage / f'node_{args.node}'
    if args.slot is not None:
        cell_run(args.stage, args.node, args.slot, output)
    else:
        try:
            parent(args.stage, args.node, output)
        except BaseException:
            failure = output.parent / f'failed_{args.node}.json'
            if not failure.exists():
                record(failure, dict(time=now(), error=traceback.format_exc()))
            raise
