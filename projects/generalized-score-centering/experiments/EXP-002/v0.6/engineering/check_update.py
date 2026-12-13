"""Use the isolated smoke trajectory to compare optimizer, restore and repeated diagnostic VJPs."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from unittest.mock import patch

PAIR = os.environ.get('GSC_PROBE_PAIR', '2,3')
if PAIR not in ('0,1', '2,3'):
    raise ValueError('Unknown physical pair')
os.environ.update(ASCEND_RT_VISIBLE_DEVICES=PAIR, EXP002_PAIR=PAIR, OMP_NUM_THREADS='4',
                  OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
BASE = Path('/root/work/hajimi2026/releases')
CODE = BASE / 'gsc06-formal-2210709/code'
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')
NODE = int('worker' in socket.gethostname())
sys.path.insert(0, str(CODE))
from build_data import record, sha
from gradient_gate import sample_case
from policy import load, MODELS, torch
from verify_inputs import verify_matrix
from recovery_gate import TrialLearner, tensor_digest
from reward_gate import accumulate_group, arms
import diagnostics
from training import take_step
from kv_replay import prefix_replay, accumulate_prefix


def available(state):
    if state['host'] != socket.gethostname() or state['status'] != 'RUNNING':
        return False
    if state['stage'] == 'recovery':
        return PAIR == '2,3'
    if state['stage'] != 'gradient':
        return False
    if PAIR == '0,1' and 'gradient' not in state['passed']:
        return False
    return not any((GATE / 'node_0/gradient/pair_0_1').glob('*_B_long.json'))


def check_spare_pair():
    while True:
        try:
            record = json.loads((GATE / f'node_{NODE}/run_manifest.json').read_text())
            if not available(record):
                print('RELEASE_SPARE_PAIR', flush=True)
                os._exit(3)
        except Exception:
            os._exit(4)
        time.sleep(1)


def short_group(ids, q, width):
    # Two mixed groups in an eight-group synthetic batch. All lengths count in the denominator.
    lengths = [3, 8, 4, 6, 1, 7, 5, 2]
    parts = []
    for offset in range(0, 8, width):
        parts.append((ids.cpu(), q.cpu(), lengths[offset:offset+width]))
    return parts, [sum(lengths)]*8


def trial(name, arm, folder, prompt, parts, counts, mode):
    trainer = TrialLearner(load(name, 1))
    compute = accumulate_group if mode == 'g02' else accumulate_prefix
    grads = {}
    rewards = [[0, 1, 0, 0, 0, 1, 0, 0], [0, 0, 1, 1, 1, 0, 1, 0]]
    for values in rewards:
        compute(trainer.model, prompt, parts, values, arm, grads)
    result = dict(grad=tensor_digest(grads), step=take_step(trainer, grads, counts, 2))
    del grads
    result.update(master=tensor_digest(trainer.master), bf16=tensor_digest(dict(trainer.model.named_parameters())))
    result['empty'] = take_step(trainer, {}, counts, 0)
    if result['master'] != tensor_digest(trainer.master):
        raise ValueError('Unexpected zero step')
    path = folder / f'{arm}_{mode}.pt'
    metadata = dict(model=name, arm=arm, trial='engineering', steps=2)
    digest = trainer.save(path, metadata)
    optimizer = trainer.optimizer.state_dict()
    del trainer
    gc.collect()
    torch.npu.empty_cache()
    restored = TrialLearner(load(name, 1))
    restored.restore(path, digest, metadata)
    if (result['master'] != tensor_digest(restored.master) or optimizer != restored.optimizer.state_dict()
            or result['bf16'] != tensor_digest(dict(restored.model.named_parameters()))):
        raise ValueError('Standalone recovery mismatch')
    record(folder / f'{arm}_{mode}.json', dict(result=result, checkpoint_sha256=digest))
    print('STEP', arm, mode, json.dumps(result), flush=True)
    return result, restored


def diagnostic(current, initial, prompt, part, shared, replay, output):
    trace = dict(prompt=prompt, rewards=[1,0,0,0,1,0,1,0])
    selected = [diagnostics.positions(length, 171+i) for i,length in enumerate(part[2])]
    totals = [torch.zeros_like(p, dtype=torch.float32) for p in current.parameters()]
    sums = [torch.zeros_like(p) for p in totals]
    torch.npu.reset_peak_memory_stats(1)
    started = time.monotonic()
    with patch.object(diagnostics,'replay',replay):
        values, arrays = diagnostics.measure_part(current, initial, trace, part, 0, selected, totals, sums, shared)
    torch.npu.synchronize(1)
    elapsed = time.monotonic()-started
    peak = torch.npu.max_memory_allocated(1)
    result = dict(values=values, arrays={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()},
                  sums=tensor_digest(dict(enumerate_tensors(sums))),totals=tensor_digest(dict(enumerate_tensors(totals))))
    record(output, dict(result=result, elapsed_s=elapsed, peak_bytes=peak))
    print('DIAGNOSTIC',output.name,elapsed,peak,result['sums'],flush=True)
    return result


def enumerate_tensors(values):
    return ((str(i),v) for i,v in enumerate(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('width',type=int,choices=(1,2))
    parser.add_argument('tag',choices=('a','b','c'))
    parser.add_argument('--model-index', type=int, default=NODE, choices=(0, 1))
    args = parser.parse_args()
    state = json.loads((GATE/f'node_{NODE}/run_manifest.json').read_text())
    if not available(state):
        raise RuntimeError('Spare pair required')
    print('HOST', socket.gethostname(), 'PAIR', PAIR, flush=True)
    threading.Thread(target=check_spare_pair,daemon=True).start()
    os.chdir(GATE / f'node_{NODE}')
    folder = GATE.parents[1] / f'engineering-sgd-{args.model_index}-{args.width}-{args.tag}'
    folder.mkdir()
    name = MODELS[args.model_index]
    source = GATE / 'parity/merged'
    matrix = verify_matrix(source)
    sampler = load(name,0)
    prompt, ids, q, checksum = sample_case(sampler, name, args.width, 8, matrix, source)
    print('INPUT',name,args.width,checksum,sha(Path(__file__).with_name('kv_replay.py')),flush=True)
    prompt = prompt[0].tolist()
    parts, counts = short_group(ids, q, args.width)
    del sampler, ids, q
    initial = load(name,1,learner=False)
    for arm in arms(name):
        base, model = trial(name,arm,folder,prompt,parts,counts,'g02')
        del model
        candidate, restored = trial(name,arm,folder,prompt,parts,counts,'prefix')
        if candidate != base:
            raise ValueError('Optimizer or gradient output differs')
        if arm == 'A':
            for shared in (True,False):
                current = load(name, 1) if shared else restored.model
                reports = []
                for mode, replay in [('g02',diagnostics.replay),('prefix',prefix_replay)]:
                    reports.append(diagnostic(current,initial,prompt,parts[0],shared,replay,
                                              folder / f'diagnostic_{shared}_{mode}.json'))
                if reports[0] != reports[1]:
                    raise ValueError('Changed repeated VJP results')
                del current
        del restored
    print('MATCH',name,args.width,'masked gradients, update, recovery and diagnostics',flush=True)


if __name__ == '__main__':
    main()
