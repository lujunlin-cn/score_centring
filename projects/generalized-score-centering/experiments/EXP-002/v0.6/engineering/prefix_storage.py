"""Timing probe restricted to the g02 engineering prompt and spare NPU pair."""
import gc
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time

os.environ.update(ASCEND_RT_VISIBLE_DEVICES='2,3', EXP002_PAIR='2,3', OMP_NUM_THREADS='4',
                  OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
CODE = Path('/root/work/hajimi2026/releases/gsc06-e4bcb3f3/code')
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')
NODE = int('worker' in socket.gethostname())
sys.path.insert(0, str(CODE))


def guard():
    state = json.loads((GATE / f'node_{NODE}/run_manifest.json').read_text())
    latest = GATE / 'node_0/gradient/pair_0_1'
    if (state['status'] != 'RUNNING' or state['stage'] != 'gradient' or
            state['host'] != socket.gethostname() or any(latest.glob('*_B_long.json'))):
        print('RELEASE_SPARE_PAIR', flush=True)
        os._exit(3)


def watch():
    while True:
        time.sleep(1)
        try:
            guard()
        except Exception:
            os._exit(4)


if __name__ == '__main__':
    guard()
    threading.Thread(target=watch, daemon=True).start()
    os.chdir(GATE / f'node_{NODE}')

from gradient_gate import inspect, sample_case
from objective import backward_fp32, replay
from policy import load, MODELS, torch
from verify_inputs import verify_matrix


class PrefixStorage:
    """Keep the last expanded KV per layer and reconstruct earlier BMM operands as exact prefixes."""
    def __init__(self, config, prompt, length):
        self.batch, self.prompt = prompt.shape
        self.heads = config.num_attention_heads
        self.dim = config.head_dim
        self.slots = 2 * config.num_hidden_layers
        self.history = [None] * self.slots
        self.expected = self.slots * (length - 1)
        self.count = 0
        self.errors = []

    def pack(self, tensor):
        value = tensor.detach()
        if value.ndim != 4 or value.dtype != torch.bfloat16 or value.shape[:2] != (self.batch, self.heads):
            return value
        step, slot = divmod(self.count, self.slots)
        extent = self.prompt + step + 1
        if slot % 2 == 0:
            value = value.transpose(-1, -2)
        if value.shape[-2:] != (extent, self.dim) or not value.is_contiguous():
            return tensor.detach()
        previous = self.history[slot]
        if previous is not None:
            self.errors.append((value[:, :, :-1] != previous).any())
        self.history[slot] = value
        self.count += 1
        return slot, extent

    def unpack(self, handle):
        if isinstance(handle, torch.Tensor):
            return handle
        slot, extent = handle
        value = self.history[slot][:, :, :extent].contiguous()
        return value if slot % 2 else value.transpose(-1, -2)

    def verify(self):
        if self.count != self.expected or (self.errors and torch.stack(self.errors).any().item()):
            raise ValueError(f'KV prefix mismatch or unexpected layout {self.count} / {self.expected}')


def measure(model, inputs, arm, reference=None):
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize(1)
    torch.npu.reset_peak_memory_stats(1)
    start = time.monotonic()
    if reference is None:
        terms = replay(model, *inputs, arm)
    else:
        storage = PrefixStorage(model.config, inputs[0], len(inputs[1]))
        with torch.autograd.graph.saved_tensors_hooks(storage.pack, storage.unpack):
            terms = replay(model, *inputs, arm, blocks=())
        storage.verify()
    loss = torch.stack(terms).detach().cpu()
    forward = time.monotonic()
    grads = {}
    backward_fp32(model, terms, grads)
    torch.npu.synchronize(1)
    done = time.monotonic()
    peak = torch.npu.max_memory_allocated(1)
    stats = inspect(model, grads, reference[1] if reference is not None else None)
    record = dict(mode='g02' if reference is None else 'prefix_storage', arm=arm, length=len(terms),
                  forward_s=forward-start, backward_s=done-forward, elapsed_s=done-start,
                  peak_bytes=peak, norm=stats['norm'], tensors=stats['tensors'], elements=stats['elements'])
    if reference is not None:
        record.update(identical_losses=torch.equal(loss, reference[0]), rel_l2=stats['rel_l2'],
                      prefix_count=storage.count, max_abs=max(row[3] for row in stats['data'].values()))
    print('MEASURE', json.dumps(record, allow_nan=False), flush=True)
    if reference is None:
        return loss, {name: tensor.cpu() for name, tensor in grads.items()}
    if not record['identical_losses'] or record['max_abs'] != 0:
        raise RuntimeError('Loss or gradient changed')


def main():
    name = MODELS[NODE]
    folder = GATE / 'parity/merged'
    matrix = verify_matrix(folder)
    sampler, learner = load(name, 0), load(name, 1)
    for length in (8, 32, 128):
        prompt, ids, q, checksum = sample_case(sampler, name, 4, length, matrix, folder)
        factors = torch.tensor([[1., -1.] * 2] * length, device='npu:1')
        print('INPUT', name, length, checksum, flush=True)
        for arm in ('A', 'B') if NODE == 0 and length <= 32 else ('A',):
            inputs = prompt, ids, q, factors
            reference = measure(learner, inputs, arm)
            measure(learner, inputs, arm, reference)
            del reference
        del inputs, prompt, ids, q


if __name__ == '__main__':
    main()
