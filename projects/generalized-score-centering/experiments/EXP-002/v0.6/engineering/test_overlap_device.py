"""Guarded g02 device smoke. Only the frozen width-2, length-8 pressure prefix is used."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time

CODE = Path('/root/work/hajimi2026/releases/gsc06-formal-2210709/code')
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')
WIDTH = 2
LENGTH = 8


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def available(node, pair):
    state = read(GATE / f'node_{node}/run_manifest.json')
    if (state['host'] != socket.gethostname() or state['run_id'] != GATE.name
            or state['status'] != 'RUNNING' or 'parity' not in state['passed']):
        return False
    if state['stage'] == 'recovery':
        return pair == '2,3'
    if state['stage'] != 'gradient' or (pair == '0,1' and 'gradient' not in state['passed']):
        return False
    return not any((GATE / 'node_0/gradient/pair_0_1').glob('*_B_long.json'))


def watch(node, pair):
    while True:
        time.sleep(1)
        try:
            if not available(node, pair):
                print('RELEASE_SPARE_PAIR', node, pair, flush=True)
                os._exit(3)
        except Exception as error:
            print('GUARD_ERROR', repr(error), flush=True)
            os._exit(4)


def tensor_sha(tensor):
    raw = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(raw).cast('B')).hexdigest()


def smoke_inputs(name):
    from build_data import rows, sha
    from policy import DATA
    from verify_inputs import MANIFESTS
    # The general verify_matrix helper traverses every split. Verify just the smoke input here.
    for path in (DATA / 'weights.json', DATA / f'{name}.json'):
        if sha(path) != MANIFESTS[path.name]:
            raise ValueError(f'Changed manifest {path}')
    file = DATA / f'{name}_smoke.jsonl'
    if sha(file) != read(DATA / f'{name}.json')['splits']['smoke']['sha256']:
        raise ValueError('Changed smoke prompt')
    prompt, = rows(file)
    parity = read(GATE / 'parity/merged' / f'{name}_{WIDTH}.json')
    if parity['prompt'] != prompt:
        raise ValueError('Pressure prompt differs from parity')
    return prompt, parity['ids'][:LENGTH], parity['short_q'][str(LENGTH)]


def draw(sampler, prompt, seed, expected_ids, expected_q):
    from policy import sample, torch
    if torch.npu.current_device() != 0:
        raise RuntimeError('Sampler lost its device context')
    with torch.no_grad():
        rng = torch.Generator(device='npu:0').manual_seed(seed)
        inputs = torch.tensor([prompt] * WIDTH, device='npu:0')
        past = None
        tokens, weights = [], []
        for _ in range(LENGTH):
            inputs, q, past = sample(sampler, inputs, past, rng)
            tokens.append(inputs)
            weights.append(q)
        ids, q = torch.stack(tokens).cpu(), torch.stack(weights).cpu()
    if (torch.npu.current_device() != 0 or ids.squeeze(-1).tolist() != expected_ids
            or q.dtype != torch.float32 or tensor_sha(q) != expected_q):
        raise RuntimeError('Changed sampling device, tokens or multinomial probabilities')
    return ids, q


def gradients(learner, name, prompt, parts, started=None):
    from kv_replay import accumulate_prefix
    from overlap_reward import check_gradients
    from policy import torch
    rewards = [1, 0, 0, 0, 0, 1, 0, 0]
    hashes, intervals = {}, {}

    def capture(model, prefix, batches, labels, arm, grads):
        if torch.npu.current_device() != 1:
            raise RuntimeError('Wrong learner device')
        begin = time.monotonic()
        if started is not None:
            started.set()
        accumulate_prefix(model, prefix, batches, labels, arm, grads)
        torch.npu.synchronize(1)
        intervals[arm] = (begin, time.monotonic())
        if torch.npu.current_device() != 1:
            raise RuntimeError('Learner lost its device context')
        hashes[arm] = {key: tensor_sha(g) for key, g in grads.items()}
        print('GRADIENT', 'serial' if started is None else 'overlap', arm, len(grads),
              hashlib.sha256(json.dumps(hashes[arm], sort_keys=True).encode()).hexdigest(), flush=True)

    norms = check_gradients(learner, prompt, parts, rewards, name, capture)
    return hashes, norms, intervals


def compare(learner, name, prompt, parts, sample_again):
    from policy import torch
    reference, serial_norms, serial = gradients(learner, name, prompt, parts)
    torch.npu.set_device(0)
    started = threading.Event()
    sampling = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='learner') as pool:
        future = pool.submit(gradients, learner, name, prompt, parts, started)
        while not started.wait(.1):
            if future.done():
                future.result()
                raise RuntimeError('No learner work submitted')
        while not future.done():
            begin = time.monotonic()
            sample_again()
            sampling.append((begin, time.monotonic()))
        actual, norms, concurrent = future.result()
    if reference != actual or serial_norms != norms:
        for arm, tensors in reference.items():
            for key, checksum in tensors.items():
                if actual.get(arm, {}).get(key) != checksum:
                    raise ValueError(f'Gradient changed for {arm} {key}')
        raise ValueError('Gradient keys or norms changed')
    for arm, (begin, end) in concurrent.items():
        count = sum(t0 < end and t1 > begin for t0, t1 in sampling)
        if not count:
            raise RuntimeError(f'No overlapping sampler and learner work for {arm}')
        print('PAIRED', arm, json.dumps(dict(serial_s=serial[arm][1]-serial[arm][0],
              concurrent_s=end-begin, overlapping_draws=count, norm=norms[arm],
              tensors_compared=len(actual[arm]))), flush=True)
    return len(sampling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-index', type=int, choices=(0, 1), required=True)
    parser.add_argument('--pair', choices=('0,1', '2,3'), required=True)
    args = parser.parse_args()
    node = int('worker' in socket.gethostname())
    if not available(node, args.pair):
        raise SystemExit('Selected pair is unavailable during this g02 stage')
    threading.Thread(target=watch, args=(node, args.pair), daemon=True).start()
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=args.pair, EXP002_PAIR=args.pair,
                      OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(CODE))
    os.chdir(GATE / f'node_{node}')
    from build_data import sha
    from policy import MODELS, load, seed_for, torch
    name = MODELS[args.model_index]
    prompt, expected_ids, expected_q = smoke_inputs(name)
    seed = seed_for(2026121102, 'parity', name, WIDTH)
    local = Path(__file__).resolve().parent
    sources = {f: sha(local / f) for f in ('test_overlap_device.py', 'overlap_reward.py', 'kv_replay.py')}
    print('INPUT', json.dumps(dict(host=socket.gethostname(), pair=args.pair, model=name,
          width=WIDTH, length=LENGTH, seed=seed, tokens=expected_ids, q_sha256=expected_q,
          sources=sources)), flush=True)
    sampler, learner = load(name, 0), load(name, 1)
    torch.npu.synchronize(1)
    torch.npu.set_device(0)

    def sample_again():
        return draw(sampler, prompt, seed, expected_ids, expected_q)

    ids, q = sample_again()
    parts = [(ids, q, [LENGTH, length]) for length in (3, 6, 1, 8)]
    draws = compare(learner, name, prompt, parts, sample_again)
    if not available(node, args.pair):
        raise SystemExit('Device pair reclaimed by g02')
    print('MATCH', name, args.pair, 'verified_overlap_draws', draws, 'peak_bytes',
          [torch.npu.max_memory_allocated(i) for i in (0, 1)], flush=True)


if __name__ == '__main__':
    main()
