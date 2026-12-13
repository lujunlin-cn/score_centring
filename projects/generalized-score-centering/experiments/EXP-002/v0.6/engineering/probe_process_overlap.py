"""Compare the serial gate with graph sampling and an independent learner process.

Each host may run either model, on an available pair. Use only the fixed g02
8-step stress prefix and the synthetic masks from the threaded probe.
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time

from parallel_sampling import CODE, GATE, NODE, STORE, TRACE_SHA, WIDTH

LENGTH = 8
LENGTHS = [[8, 3], [8, 6], [8, 1], [8, 8]]
REWARDS = [1, 0, 0, 0, 0, 1, 0, 0]


def available(pair):
    state = json.loads((GATE / f'node_{NODE}/run_manifest.json').read_text())
    if (state['host'] != socket.gethostname() or state['run_id'] != GATE.name
            or state['status'] != 'RUNNING' or 'parity' not in state['passed']):
        return False
    if state['stage'] == 'recovery':
        return pair == '2,3'
    if state['stage'] != 'gradient' or (pair == '0,1' and 'gradient' not in state['passed']):
        return False
    return not any((GATE / 'node_0/gradient/pair_0_1').glob('*_B_long.json'))


def watch(pair):
    while True:
        try:
            if not available(pair):
                print('RELEASE_SPARE_PAIR', pair, flush=True)
                os._exit(3)
        except Exception as error:
            print('GUARD_ERROR', repr(error), flush=True)
            os._exit(4)
        time.sleep(.5)


def smoke(name):
    from build_data import rows, sha
    from policy import DATA, MODELS
    from verify_inputs import MANIFESTS
    tokenized = DATA / f'{name}.json'
    for path in (tokenized, DATA / 'weights.json'):
        if sha(path) != MANIFESTS[path.name]:
            raise ValueError('Unexpected inputs')
    prompt_file = DATA / f'{name}_smoke.jsonl'
    if sha(prompt_file) != json.loads(tokenized.read_text())['splits']['smoke']['sha256']:
        raise ValueError('Changed pressure prompt')
    prompt, = rows(prompt_file)
    path = GATE / 'parity/merged' / f'{name}_2.json'
    if sha(path) != TRACE_SHA[MODELS.index(name)]:
        raise ValueError('Changed parity archive')
    trace = json.loads(path.read_text())
    if prompt != trace['prompt']:
        raise ValueError('Pressure trajectory does not match input')
    return prompt, trace['ids'][:LENGTH], trace['short_q'][str(LENGTH)]


def validate(ids, q, expected_ids, expected_q):
    from overlap_reward import tensor_sha
    from policy import VOCAB, torch
    if (ids.device.type != 'cpu' or q.device.type != 'cpu' or ids.dtype != torch.long
            or q.dtype != torch.float32 or q.shape != (LENGTH, WIDTH, VOCAB)
            or ids.shape != (LENGTH, WIDTH, 1) or ids.squeeze(-1).tolist() != expected_ids
            or tensor_sha(q) != expected_q):
        raise ValueError('Changed pressure tokens or q')


def evaluate(group, parts, output):
    from kv_replay import accumulate_prefix
    from overlap_reward import check_gradients, tensor_sha
    from policy import load, torch
    from reward_gate import accumulate_group
    name = group['model']
    prompt, expected_ids, expected_q = smoke(name)
    if (group['prompt'] != prompt or group['rewards'] != REWARDS or group['q_sha256'] != expected_q
            or [item[2] for item in parts] != LENGTHS or group['mode'] not in ('serial', 'overlap')):
        raise ValueError('Unexpected engineering inputs')
    for ids, q, _ in parts:
        validate(ids, q, expected_ids, expected_q)
    learner = load(name, 1, learner=True)
    intervals, hashes, sizes = {}, {}, {}
    compute = accumulate_group if group['mode'] == 'serial' else accumulate_prefix

    def measure(model, prefix, batches, labels, arm, grads):
        begin = time.monotonic()
        compute(model, prefix, batches, labels, arm, grads)
        torch.npu.synchronize(1)
        intervals[arm] = [begin, time.monotonic()]
        hashes[arm] = {key: tensor_sha(g) for key, g in grads.items()}
        sizes[arm] = {key: value.numel() for key, value in grads.items()}
        if torch.npu.current_device() != 1:
            raise ValueError('Learner device changed')
        digest = hashlib.sha256(json.dumps(hashes[arm], sort_keys=True).encode()).hexdigest()
        print('GRADIENT', group['mode'], arm, len(grads), digest, flush=True)

    norms = check_gradients(learner, prompt, parts, REWARDS, name, measure)
    return dict(norms=norms, peak_bytes=torch.npu.max_memory_allocated(1), hashes=hashes,
                sizes=sizes, intervals=intervals, mode=group['mode'], pid=os.getpid())


def run(name, pair, output):
    from build_data import record, sha
    from graph_sampling import _bind
    from overlap_reward import GuardedSampler, ProcessWitness
    from policy import load, sample, seed_for, torch
    prompt, expected_ids, expected_q = smoke(name)
    seed = seed_for(2026121102, 'parity', name, WIDTH)
    folder = Path(__file__).resolve().parent
    sources = {filename: sha(folder / filename) for filename in
               ('parallel_sampling.py', 'graph_sampling.py', 'probe_process_overlap.py',
                'overlap_reward.py', 'kv_replay.py')}
    group = dict(model=name, index=0, prompt=prompt, rewards=REWARDS, q_sha256=expected_q)
    record(output / 'input.json', dict(group=group, pair=pair, lengths=LENGTHS, seed=seed, sources=sources,
           tokens=expected_ids, host=socket.gethostname(), sampler_pid=os.getpid()))
    print('INPUT', name, pair, expected_q, flush=True)
    sampler = load(name, 0, learner=False)

    @torch.no_grad()
    def draw(model):
        rng = torch.Generator(device='npu:0').manual_seed(seed)
        inputs = torch.tensor([prompt] * WIDTH, device='npu:0')
        tokens, probabilities = [], []
        past = None
        for _ in range(LENGTH):
            inputs, q, past = sample(model, inputs, past, rng)
            tokens.append(inputs)
            probabilities.append(q)
        ids, q = torch.stack(tokens).cpu(), torch.stack(probabilities).cpu()
        validate(ids, q, expected_ids, expected_q)
        return ids, q

    ids, q = draw(sampler)
    parts = [(ids, q, lengths) for lengths in LENGTHS]
    with closing(ProcessWitness(output, Path(__file__))) as reference:
        serial = reference.start(dict(group, mode='serial'), parts, lambda norms: None).result()
    session = _bind(sampler, WIDTH)
    with session.activate() as model:
        ids, q = draw(model)
    parts = [(ids, q, lengths) for lengths in LENGTHS]
    draws = []
    with closing(ProcessWitness(output, Path(__file__))) as process:
        process.start(dict(group, mode='overlap'), parts, lambda norms: None)
        while not process.done():
            begin = time.monotonic()
            with session.activate() as model:
                draw(GuardedSampler(model, process))
            draws.append((begin, time.monotonic()))
        overlap = process.result()
    if not available(pair):
        raise RuntimeError('Pair reclaimed')
    if {serial['mode'], overlap['mode']} != {'serial', 'overlap'} or serial['sizes'] != overlap['sizes']:
        raise RuntimeError('Unexpected mode or parameter shapes')
    summary = {}
    for arm, (start, end) in overlap['intervals'].items():
        count = sum(begin < end and finish > start for begin, finish in draws)
        differences = [key for key, digest in serial['hashes'][arm].items() if overlap['hashes'][arm][key] != digest]
        summary[arm] = dict(serial_s=serial['intervals'][arm][1]-serial['intervals'][arm][0], overlap_s=end-start,
                            overlapping_draws=count, gradient_checks=len(serial['hashes'][arm]),
                            changed_tensors=differences, serial_norm=serial['norms'][arm],
                            overlap_norm=overlap['norms'][arm])
        print('PAIRED', arm, count, len(differences), serial['norms'][arm], overlap['norms'][arm], flush=True)
    record(output / 'comparison.json', dict(results=summary, draws=draws, sampler_peak=torch.npu.max_memory_allocated(0)))
    if (serial['norms'] != overlap['norms'] or serial['hashes'] != overlap['hashes']
            or any(not info['overlapping_draws'] or info['gradient_checks'] != 310 for info in summary.values())):
        raise ValueError('Changed gradients or missing overlap')
    print('MATCH', name, pair, len(draws), output, flush=True)


def main():
    sys.path.insert(0, str(CODE))
    if sys.argv[1:2] == ['--learner']:
        from overlap_reward import learner_main
        learner_main(sys.argv[2:], evaluate)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-index', type=int, choices=(0, 1), required=True)
    parser.add_argument('--pair', choices=('0,1', '2,3'), required=True)
    parser.add_argument('--tag', default='a')
    args = parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,40}', args.tag) or not available(args.pair):
        raise SystemExit('Invalid label or pair outside the spare window')
    threading.Thread(target=watch, args=(args.pair,), daemon=True).start()
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=args.pair, EXP002_PAIR=args.pair, OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(GATE / f'node_{NODE}')
    from policy import MODELS
    output = STORE / f'engineering-process-{args.tag}' / f'node_{NODE}' / f'pair_{args.pair[0]}_model_{args.model_index}'
    output.mkdir(parents=True)
    run(MODELS[args.model_index], args.pair, output)


if __name__ == '__main__':
    main()
