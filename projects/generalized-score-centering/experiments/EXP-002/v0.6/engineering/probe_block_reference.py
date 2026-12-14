"""Capture the reviewed g03 author_smoke VJP on one NPU for paired tiling tests.

Run A and B in separate processes with separate outputs on node 0. Node 1 is A only.
The payload contains all FP32 parameter gradients. Only detached q is replayed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time


G03 = Path('/root/work/hajimi2026/releases/gsc06-g03-61f7c82')
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')
CANDIDATE = '6bd9d2acfa8612e2847c326ab11405473e885ea26e36716073209ecfd6ec714f'
WIDTH = 2
LENGTH = 1024


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(device, arm):
    manifest = G03 / 'candidate.json'
    if checksum(manifest) != CANDIDATE:
        raise ValueError('Unexpected g03 release')
    for file, pin in json.loads(manifest.read_bytes())['files'].items():
        if checksum(G03 / file) != pin:
            raise ValueError(f'Changed g03 file {file}')
    node = int('worker' in socket.gethostname())
    if node and arm != 'A':
        raise ValueError('1.7B A only')
    if os.environ.get('EXP002_PAIR'):
        raise ValueError('Expected a single-device process outside the recovery job')
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(GATE / f'node_{node}')
    sys.path.insert(0, str(G03 / 'code'))
    return node


def smoke(node, arm):
    from build_data import rows
    from parallel_sampling import PARITY_SHA, TRACE_SHA
    from policy import DATA, MODELS, load, seed_for, torch
    from verify_inputs import MANIFESTS

    name = MODELS[node]
    parity = GATE / 'parity/merged'
    archive = parity / f'{name}_{WIDTH}.json'
    summary = parity / 'summary.json'
    if checksum(archive) != TRACE_SHA[node] or checksum(summary) != PARITY_SHA:
        raise ValueError('Changed g02 parity trace')
    for file in ('data_manifest.json', 'weights.json', f'{name}.json'):
        if checksum(DATA / file) != MANIFESTS[file]:
            raise ValueError(f'Changed {file}')
    split = json.loads((DATA / 'data_manifest.json').read_bytes())['splits']['smoke']
    tokenized = json.loads((DATA / f'{name}.json').read_bytes())['splits']['smoke']
    prompt_file = DATA / f'{name}_smoke.jsonl'
    if split['source'] != 'author_smoke' or checksum(prompt_file) != tokenized['sha256']:
        raise ValueError('Smoke prompt changed')
    prompt, = rows(prompt_file)
    trace = json.loads(archive.read_bytes())
    row, = [r for r in json.loads(summary.read_bytes())
            if (r['model'], r['batch'], r['length']) == (name, WIDTH, LENGTH)]
    seed = seed_for(2026121102, 'parity', name, WIDTH)
    if trace['prompt'] != prompt or len(trace['ids']) != LENGTH or row['seed'] != seed:
        raise ValueError('Prompt, length or seed mismatch')
    identity = dict(model=name, arm=arm, batch=WIDTH, length=LENGTH, seed=seed,
                    parity_sha256=TRACE_SHA[node], q_sha256=row['q_sha256'],
                    candidate_sha256=CANDIDATE, lanes=[1., -1.])
    model = load(name, 0, learner=True)
    device = next(model.parameters()).device
    if torch.npu.device_count() != 1 or model.training:
        raise ValueError('Expected one visible device and eval mode')
    inputs = torch.tensor([prompt] * WIDTH, device=device)
    tokens = torch.tensor(trace['ids'], device=device).unsqueeze(-1)
    factors = torch.tensor([identity['lanes']] * LENGTH, device=device, dtype=torch.float32)
    return identity, model, inputs, tokens, factors


def q_hash(weights):
    return hashlib.sha256(memoryview(weights.detach().contiguous().cpu().numpy()).cast('B')).hexdigest()


def behavior(model, identity, prompt, tokens):
    """Generate untouched full-vocabulary q using the original frozen sampler."""
    from policy import VOCAB, sample, torch
    with torch.no_grad():
        generator = torch.Generator(device=prompt.device).manual_seed(identity['seed'])
        token, past = prompt, None
        outputs, weights = [], []
        for _ in range(len(tokens)):
            token, q, past = sample(model, token, past, generator)
            outputs.append(token)
            weights.append(q)
        probabilities = torch.stack(weights)
        if (not torch.equal(torch.stack(outputs), tokens) or probabilities.dtype != torch.float32
                or probabilities.shape != (LENGTH, WIDTH, VOCAB)
                or q_hash(probabilities) != identity['q_sha256']):
            raise ValueError('Token or full FP32 q mismatch')
        return probabilities


def capture(output, node, device, arm):
    from build_data import record
    from gradient_gate import inspect
    from kv_replay import prefix_replay
    from objective import backward_fp32
    from policy import torch
    from recovery_gate import tensor_digest

    identity, model, prompt, tokens, factors = smoke(node, arm)
    required = sum(4 * parameter.numel() for parameter in model.parameters())
    if shutil.disk_usage(output).free < required + 2**27:
        raise RuntimeError('Insufficient space for reference gradients')
    record(output / 'input.json', dict(identity=identity, host=socket.gethostname(), device=device,
                                      probe_sha256=checksum(Path(__file__)), command=sys.argv))
    print('INPUT', identity, flush=True)
    started = time.monotonic()
    q = behavior(model, identity, prompt, tokens)
    replay_s = time.monotonic() - started
    print('Q_MATCH', arm, replay_s, flush=True)
    torch.npu.empty_cache()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    started = time.monotonic()
    terms = prefix_replay(model, prompt, tokens, q, factors, arm)
    torch.npu.synchronize()
    forward_s = time.monotonic() - started
    losses = torch.stack(terms).detach().cpu()
    if not torch.isfinite(losses).all() or losses.shape != (LENGTH,):
        raise RuntimeError('Invalid losses')
    print('FORWARD', arm, losses.sum().item(), forward_s, flush=True)
    grads = {}
    started = time.monotonic()
    backward_fp32(model, terms, grads)
    torch.npu.synchronize()
    backward_s = time.monotonic() - started
    peak = torch.npu.max_memory_allocated(0)
    stats = inspect(model, grads)
    host = {key: tensor.detach().cpu() for key, tensor in grads.items()}
    if any(tensor.dtype != torch.float32 for tensor in host.values()):
        raise ValueError('Expected FP32 gradients')
    digest = tensor_digest(host)
    print('GRADIENT', arm, stats['norm'], digest, backward_s, peak, flush=True)
    pending = output / 'gradients.pt.pending'
    with pending.open('xb') as stream:
        torch.save(host, stream)
        stream.flush()
        os.fsync(stream.fileno())
    archive = output / 'gradients.pt'
    pending.rename(archive)
    result = dict(identity=identity, per_token=losses.tolist(), gradient_sha256=digest, stats=stats,
                  replay_s=replay_s, forward_s=forward_s, backward_s=backward_s,
                  peak_bytes=peak, archive_sha256=checksum(archive))
    record(output / 'reference.json', result)
    print('REFERENCE_READY', output, result['archive_sha256'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, args.arm)
    output.mkdir()
    capture(output, node, args.device, args.arm)


if __name__ == '__main__':
    main()
