"""Compare nested and flat checkpoint arguments using the frozen trajectory."""
import os
from pathlib import Path
import sys
import time

os.environ.update(ASCEND_RT_VISIBLE_DEVICES='2,3', EXP002_PAIR='2,3', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, '/root/work/hajimi2026/releases/gsc04-8fb620f/code')
from build_data import CORPUS
from gradient_gate import inspect, sample_case, verify_matrix
import objective
from policy import MODELS, load, torch

os.chdir(CORPUS)
folder = Path('/root/work/filestorage/ckpt/exp002-v04/workspaces/exp002-v04-2x4-run001-g02/parity/merged')
matrix = verify_matrix(folder)
base_checkpoint = objective.checkpoint


def flat_checkpoint(fn, start, stop, kv, splits, **options):
    def call(*tensors):
        return fn(start, stop, tuple(zip(tensors[::2], tensors[1::2], strict=True)), splits)
    return base_checkpoint(call, *(tensor for pair in kv for tensor in pair), **options)


name = MODELS[0]
sampler, learner = load(name, 0), load(name, 1)
batch = 8
for length in map(int, sys.argv[1:]):
    prompt, ids, q, checksum = sample_case(sampler, name, batch, length, matrix, folder)
    factors = torch.tensor([[1., -1.] * 4] * len(ids), device='npu:1')
    saved = None
    for mode in (['original', 'flat'] if length <= 128 else ['flat']):
        objective.checkpoint = flat_checkpoint if mode == 'flat' else base_checkpoint
        torch.npu.reset_peak_memory_stats(1)
        start = time.monotonic()
        terms = objective.replay(learner, prompt, ids, q, factors, 'A')
        print(mode, length, checksum, 'forward', float(torch.stack(terms).sum()),
              torch.npu.memory_allocated(1), torch.npu.max_memory_allocated(1), time.monotonic()-start, flush=True)
        grads = {}
        objective.backward_fp32(learner, terms, grads)
        stats = inspect(learner, grads, saved)
        print(mode, length, 'backward', stats['norm'], stats.get('rel_l2'),
              torch.npu.max_memory_allocated(1), time.monotonic()-start, flush=True)
        if mode == 'original':
            saved = {k: v.cpu() for k, v in grads.items()}
        elif saved is not None and stats['rel_l2'] != 0:
            raise ValueError('Checkpoint layout changed gradients')
        del grads, terms
    del prompt, ids, q, factors, saved
