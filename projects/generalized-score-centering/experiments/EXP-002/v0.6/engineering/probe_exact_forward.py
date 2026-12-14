"""Localize the first activation mismatch on the archived g02 author_smoke trace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from contextlib import ExitStack


BASE = Path('/root/work/hajimi2026')
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')


def capture(model, prompt, ids, block, probabilities):
    import torch
    traces = {}

    def append(key, tensor):
        traces.setdefault(key, []).append(tensor.detach())

    def tap(key):
        def store(module, inputs, output):
            if key.endswith('rotary_emb'):
                append('cos', output[0])
                append('sin', output[1])
                return
            if key.endswith(('o_proj', 'down_proj', 'input_layernorm', 'post_attention_layernorm')):
                append(key + '.input', inputs[0])
            append(key, output)
        return store

    device = torch.npu if prompt.device.type == 'npu' else None
    if device:
        device.synchronize()
    started = time.monotonic()
    prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    past = prefill.past_key_values
    logits = [prefill.logits[:, -1].float()]
    with ExitStack() as hooks:
        for key, module in model.named_modules():
            if key.endswith(('norm', '_proj', 'act_fn', 'rotary_emb', 'embed_tokens', 'lm_head')):
                hooks.callback(module.register_forward_hook(tap(key)).remove)
        for start in range(0, ids.shape[0]-1, block):
            inputs = ids[start:min(start+block, ids.shape[0]-1)].T.contiguous()
            result = model(input_ids=inputs, use_cache=True, past_key_values=past)
            past = result.past_key_values
            logits.extend(result.logits.transpose(0, 1).contiguous().float().unbind(0))
    if device:
        device.synchronize()
    duration = time.monotonic() - started
    q = torch.stack([probabilities(row) for row in logits]).cpu().numpy()
    if q.shape[:2] != tuple(ids.shape):
        raise ValueError('Wrong number of probability rows')
    return duration, q, {k: torch.cat(parts, dim=1) for k, parts in traces.items()}


def compare(baseline, candidate):
    import torch
    if tuple(baseline) != tuple(candidate):
        raise RuntimeError('Trace order changed')
    counts = []
    for name, tensor in baseline.items():
        value = candidate[name]
        if tensor.shape != value.shape or tensor.dtype != value.dtype:
            raise RuntimeError(f'Layout changed for {name}')
        counts.append((tensor != value).flatten(2).sum((0, 2)))
    if not counts:
        raise RuntimeError('No matching operators')
    output = []
    for key, count in zip(baseline, torch.stack(counts).cpu().numpy(), strict=True):
        if count.any():
            # q[0] came from prefill. The first replay input produces q[1].
            first = int(count.nonzero()[0][0])
            entry = dict(name=key, q_index=first+1, count=int(count.sum()))
            if len(output) < 12:
                ref = baseline[key][:, first].float().cpu()
                value = candidate[key][:, first].float().cpu()
                coord = tuple((ref != value).nonzero()[0].tolist())
                entry.update(index=coord, reference=ref[coord].item(), candidate=value[coord].item(),
                             max_error=(ref-value).abs().max().item())
            output.append(entry)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--code', type=Path, default=BASE/'releases/gsc06-formal-2210709/code')
    parser.add_argument('--gate', type=Path, default=GATE)
    parser.add_argument('--node', type=int, default=1, choices=(0, 1))
    parser.add_argument('--device', type=int, default=2, choices=(2, 3))
    parser.add_argument('--width', type=int, default=2, choices=(1, 2, 4, 8))
    parser.add_argument('--length', type=int, default=128, choices=(32, 128))
    parser.add_argument('--blocks', nargs='+', type=int, default=[32, 2])
    args = parser.parse_args()
    if min(args.blocks) < 1 or len(set(args.blocks)) != len(args.blocks):
        parser.error('Unique positive block sizes required')
    if os.environ.get('EXP002_PAIR'):
        parser.error('Run as an isolated engineering process')
    output = args.output.resolve()
    output.mkdir()
    sys.path.insert(0, str(args.code.resolve()))
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    gate = args.gate.resolve()
    os.chdir(gate / f'node_{args.node}')
    from build_data import record, sha
    from policy import MODELS, load, probabilities, torch
    from verify_inputs import verify_matrix
    name = MODELS[args.node]
    parity = gate/'parity/merged'
    row, = [r for r in verify_matrix(parity) if (r['model'], r['batch'], r['length']) == (name, args.width, args.length)]
    source = parity / f'{name}_{args.width}.json'
    data = json.loads(source.read_text())
    model = load(name, 0, learner=False)
    prompt = torch.tensor([data['prompt']]*args.width, device='npu:0')
    ids = torch.tensor(data['ids'][:args.length], device=prompt.device)
    print('INPUT', name, args.width, args.length, list(prompt.shape), flush=True)
    with torch.no_grad():
        elapsed, reference, traces = capture(model, prompt, ids, 1, probabilities)
        digest = hashlib.sha256(memoryview(reference).cast('B')).hexdigest()
        metadata = dict(host=socket.gethostname(), model=name, width=args.width, length=args.length,
                        device=args.device, seconds=elapsed, q_sha256=digest, expected=row['q_sha256'],
                        input_sha256=sha(source), script_sha256=sha(Path(__file__)), command=sys.argv,
                        operators=list(traces))
        record(output/'reference.json', metadata)
        print('REFERENCE', elapsed, len(traces), digest, flush=True)
        if digest != row['q_sha256']:
            raise RuntimeError('Instrumented reference q changed')
        for block in args.blocks:
            elapsed, measured, candidate = capture(model, prompt, ids, block, probabilities)
            mismatches = compare(traces, candidate)
            per_token = abs(reference - measured).max(axis=(1, 2))
            digest = hashlib.sha256(memoryview(measured).cast('B')).hexdigest()
            entry = dict(block=block, seconds=elapsed, q_sha256=digest, exact=digest==row['q_sha256'],
                         max_probability_error=float(per_token.max()), per_token=per_token.tolist(),
                         mismatches=mismatches)
            record(output/f'block_{block}.json', entry)
            print('BLOCK', block, elapsed, entry['max_probability_error'], len(mismatches),
                  json.dumps(mismatches[:8]), flush=True)
            del candidate, measured


if __name__ == '__main__':
    main()
