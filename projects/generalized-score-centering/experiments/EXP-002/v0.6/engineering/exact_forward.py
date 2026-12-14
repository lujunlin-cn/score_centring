"""Search decode-only layouts against the frozen eager author_smoke trace.

Wrap a learner forward in ``with decode_layout(model, preset)``. The initial
prompt must use no past_key_values. Every decode invocation must supply the
cache as a keyword argument. No sampler or global Torch settings are changed.
"""
import argparse
from contextlib import contextmanager, ExitStack
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time


# Linear op, maximum number of matrix rows, RMSNorm method and whether to
# include query/key norms. The reference batch is two on the archived trace.
PRESETS = {
    'down16': ('down', 16, None, False),
    'down8': ('down', 8, None, False),
    'mean': (None, 0, 'mean', False),
    'rows': (None, 0, 'rows', False),
    'down16_mean': ('down', 16, 'mean', False),
    'down8_mean': ('down', 8, 'mean', False),
    'down8_rows': ('down', 8, 'rows', False),
    'down8_token': ('down', 8, 'token', False),
    'down8_allnorm': ('down', 8, 'token', True),
    'all8_mean': ('all', 8, 'mean', False),
    'all8_token': ('all', 8, 'token', True),
    'all2_token': ('all', 2, 'token', True),
}


def tiled_linear(forward, max_rows, x):
    import torch
    width = max_rows // x.shape[0]
    if width < 1:
        raise ValueError('The linear row limit must accommodate a whole batch')
    if x.shape[1] <= width:
        return forward(x)
    return torch.cat([forward(chunk.contiguous()) for chunk in x.split(width, dim=1)], dim=1)


def tiled_norm(module, forward, method, x):
    import torch
    if x.shape[1] == 1:
        return forward(x)
    if method == 'token':
        return torch.cat([forward(row.contiguous()) for row in x.split(1, dim=1)], dim=1)
    # Keep the original FP32 pow, rsqrt and rounding before the weight multiply.
    values = x.float()
    squared = values.pow(2)
    if method == 'mean':
        # Keep each reduction operand [batch, 1, K] contiguous. Use time-major
        # storage to avoid copying each time slice independently.
        rows = squared.transpose(0, 1).contiguous()
        variance = torch.cat([row.unsqueeze(1).mean(-1, keepdim=True) for row in rows.unbind(0)], dim=1)
    elif method == 'rows':
        variance = squared.view(-1, x.shape[-1]).mean(-1, keepdim=True).view(*x.shape[:-1], 1)
    else:
        raise ValueError(method)
    scaled = values * torch.rsqrt(variance + module.variance_epsilon)
    return module.weight * scaled.to(x.dtype)


def _restore(module, original):
    if original is None:
        del module.forward
    else:
        module.forward = original


@contextmanager
def decode_layout(model, preset):
    """Temporarily tile selected operators on cached decode passes of one model."""
    if model.training:
        raise ValueError('Requires eval mode')
    projection, max_rows, norm_method, include_qk = PRESETS[preset]
    decoding = False

    def start(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None

    with ExitStack() as stack:
        handle = model.register_forward_pre_hook(start, with_kwargs=True)
        stack.callback(handle.remove)
        for name, module in model.named_modules():
            old = module.forward
            if ((projection == 'down' and name.endswith('.down_proj')) or
                    (projection == 'all' and name.endswith(('_proj', 'lm_head')))):
                modified = partial(tiled_linear, old, max_rows)
            elif norm_method and (name.endswith(('layernorm', '.norm')) or
                                  (include_qk and name.endswith(('q_norm', 'k_norm')))):
                modified = partial(tiled_norm, module, old, norm_method)
            else:
                continue

            def apply(x, original=old, replacement=modified):
                return replacement(x) if decoding else original(x)

            stack.callback(_restore, module, module.__dict__.get('forward'))
            module.forward = apply
        yield


def full_digest(model, prompt, ids, block, probabilities, align):
    import torch
    spans = [(1, len(ids))]
    if align:
        from objective import time_intervals
        spans = time_intervals(len(ids))
    torch.npu.synchronize()
    start = time.monotonic()
    prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    past = prefill.past_key_values
    logits = [prefill.logits[:, -1].float()]
    for left, right in spans:
        for begin in range(max(1, left), right, block):
            inputs = ids[begin-1:min(begin+block, right)-1].T.contiguous()
            result = model(input_ids=inputs, use_cache=True, past_key_values=past)
            past = result.past_key_values
            logits.extend(result.logits.transpose(0, 1).contiguous().float().unbind(0))
    torch.npu.synchronize()
    elapsed = time.monotonic() - start
    if len(logits) != len(ids):
        raise RuntimeError('Missing decode outputs')
    checksum = hashlib.sha256()
    for begin in range(0, len(logits), 64):
        chunk = torch.stack([probabilities(row) for row in logits[begin:begin+64]])
        checksum.update(memoryview(chunk.cpu().numpy()).cast('B'))
    return elapsed, checksum.hexdigest()


def main():
    from probe_exact_forward import BASE, GATE, capture, compare
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--code', type=Path, default=BASE/'releases/gsc06-formal-2210709/code')
    parser.add_argument('--gate', type=Path, default=GATE)
    parser.add_argument('--node', type=int, default=1, choices=(0, 1))
    parser.add_argument('--device', type=int, default=2, choices=(2, 3))
    parser.add_argument('--width', type=int, default=2, choices=(1, 2, 4, 8))
    parser.add_argument('--length', type=int, default=128, choices=(32, 128))
    parser.add_argument('--blocks', nargs='+', type=int, default=[32])
    parser.add_argument('--presets', nargs='+', choices=PRESETS,
                        default=['down16', 'down8', 'down8_mean', 'down16_mean', 'down8_rows',
                                 'down8_token', 'down8_allnorm', 'all8_mean', 'all8_token'])
    parser.add_argument('--full', action='store_true', help='Check 1024 for exact short runs')
    parser.add_argument('--align', action='store_true', help='Align 1024 run to the eight VJPs')
    parser.add_argument('--first', action='store_true', help='End on first exact candidate')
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
    hashes = {r['length']: r['q_sha256'] for r in verify_matrix(parity)
              if (r['model'], r['batch']) == (name, args.width)}
    source = parity / f'{name}_{args.width}.json'
    data = json.loads(source.read_text())
    model = load(name, 0, learner=False)
    prompt = torch.tensor([data['prompt']]*args.width, device='npu:0')
    ids = torch.tensor(data['ids'], device=prompt.device)
    print('INPUT', name, args.width, args.length, list(prompt.shape), flush=True)
    with torch.no_grad():
        elapsed, reference, traces = capture(model, prompt, ids[:args.length], 1, probabilities)
        digest = hashlib.sha256(memoryview(reference).cast('B')).hexdigest()
        metadata = dict(host=socket.gethostname(), model=name, width=args.width, length=args.length,
                        device=args.device, seconds=elapsed, q_sha256=digest, expected=hashes,
                        input_sha256=sha(source), script_sha256=sha(Path(__file__)), command=sys.argv,
                        trace_sha256=sha(Path(__file__).with_name('probe_exact_forward.py')))
        record(output/'reference.json', metadata)
        print('REFERENCE', elapsed, len(traces), digest, flush=True)
        if digest != hashes[args.length]:
            raise RuntimeError('Instrumented reference q changed')
        for block in args.blocks:
            for preset in args.presets:
                with decode_layout(model, preset):
                    elapsed, measured, candidate = capture(model, prompt, ids[:args.length], block, probabilities)
                    mismatches = compare(traces, candidate)
                    del candidate
                    per_token = abs(reference - measured).max(axis=(1, 2))
                    digest = hashlib.sha256(memoryview(measured).cast('B')).hexdigest()
                    exact = digest == hashes[args.length] and not mismatches
                    entry = dict(block=block, preset=preset, seconds=elapsed, q_sha256=digest, exact=exact,
                                 max_probability_error=float(per_token.max()), per_token=per_token.tolist(),
                                 mismatches=mismatches)
                    record(output/f'{preset}_{block}.json', entry)
                    print('TEST', block, preset, elapsed, entry['max_probability_error'], len(mismatches),
                          exact, json.dumps(mismatches[:2]), flush=True)
                    if exact and args.full:
                        elapsed, digest = full_digest(model, prompt, ids, block, probabilities, args.align)
                        exact = digest == hashes[1024]
                        record(output/f'{preset}_{block}_full.json',
                               dict(preset=preset, block=block, q_sha256=digest, seconds=elapsed,
                                    align=args.align, exact=exact, length=1024))
                        print('FULL', block, preset, elapsed, exact, digest, flush=True)
                    if exact and args.first:
                        return


if __name__ == '__main__':
    main()
