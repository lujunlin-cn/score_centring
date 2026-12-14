"""Test shorter tails, merged VJPs and exact variance alternatives on author_smoke.

Use alongside fast_layout.py, exact_forward.py, probe_block_reference.py,
block_replay.py and probe_block_grad.py. No training or new sampling is performed.
"""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import socket
import sys
import time

from probe_block_reference import GATE, LENGTH, WIDTH, bind, checksum, q_hash, smoke


def scan_reductions(model, prompt, tokens, output):
    """Compare FP32 means bit-for-bit on real RMSNorm inputs, before BF16 rounding."""
    import torch
    from build_data import record
    from exact_forward import decode_layout, full_digest
    from fast_layout import _variance
    from policy import probabilities

    inputs = []

    def save(_module, args):
        inputs.append(args[0].detach())

    with torch.no_grad(), ExitStack() as stack:
        for name, module in model.named_modules():
            if name.endswith(('layernorm', '.norm')):
                stack.callback(module.register_forward_pre_hook(save).remove)
        with decode_layout(model, 'down8_mean'):
            elapsed, digest = full_digest(model, prompt, tokens[:128, :, 0], 32, probabilities, False)
        reference = prefix_hashes(model, prompt, tokens, [128], known_only=True)
        if digest != reference[128]:
            raise ValueError('down8_mean calibration q changed')
        print('CALIBRATION', elapsed, digest, flush=True)

    hidden = torch.cat(inputs, dim=1).float().square()
    candidates = ['native', 'sum', 'tile_2', 'tile_4', 'tile_8']
    for kind in ('inner', 'outer', 'fold'):
        candidates.extend(f'{kind}_{k}' for k in (2, 4, 8, 16, 32, 64, 128, 256, 512))
    survivors = set(candidates)
    settings = {}
    # Start at a common tile. Use many rows from different layers to rule out
    # accidental agreement and recheck all survivors at the smaller tail shapes.
    for width in (32, 2, 7, 15, 31, 64, 127, 128, 512):
        if not survivors:
            break
        group_count = min(max(1, 1024 // width), hidden.shape[1] // width)
        rows = [part.contiguous() for part in hidden[:, :group_count*width].split(width, dim=1)]
        ref = torch.cat([_variance(part, 'token') for part in rows], dim=1)
        results = {}
        for name in sorted(survivors):
            result = torch.cat([_variance(part, name) for part in rows], dim=1)
            changes = int((ref.view(torch.int32) != result.view(torch.int32)).sum())
            results[name] = changes
            if changes:
                survivors.remove(name)
        settings[width] = dict(operands=ref.numel(), mismatches=results)
        print('MEAN', width, ref.numel(), sorted(survivors), flush=True)
    record(output/'variance.json', dict(reference='token', calibration_sha256=digest,
                                       comparisons=settings, exact=sorted(survivors)))
    return sorted(survivors)


def prefix_hashes(model, prompt, tokens, lengths, *, known_only=False):
    import torch
    from policy import MODELS, incremental, probabilities
    table = json.loads((GATE / 'parity/merged/summary.json').read_bytes())
    node = int('worker' in socket.gethostname())
    known = {r['length']: r['q_sha256'] for r in table
             if r['model'] == MODELS[node] and r['batch'] == WIDTH}
    missing = set(lengths) - set(known)
    if missing and known_only:
        raise ValueError('Requested unknown calibration length')
    # Only generate missing reference prefixes, reusing the locked tokens in the
    # original incremental policy. Verify the next published prefix as an anchor.
    if missing:
        finish = min(t for t in known if t >= max(missing))
        with torch.no_grad():
            rows = []
            past = None
            for pos in range(finish):
                inputs = prompt if pos == 0 else tokens[pos-1]
                logits, past = incremental(model, inputs, past)
                rows.append(probabilities(logits))
            q = torch.stack(rows)
            if q_hash(q) != known[finish]:
                raise RuntimeError('Reference prefix disagrees with published g02 digest')
            for length in missing:
                known[length] = q_hash(q[:length])
    return known


def benchmark(model, prompt, tokens, factors, config, hashes, reference, output):
    import torch
    from block_replay import teacher_logits, loss_terms
    from build_data import record
    from fast_layout import fast_layout
    from objective import backward_fp32
    from policy import probabilities
    from probe_block_grad import distances
    from recovery_gate import tensor_digest
    mode, batch_down, block, length, align = config
    key = f'{mode}_{int(batch_down)}_{block}_{length}_{int(align)}'
    current = tokens[:length]
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    start = time.monotonic()
    with fast_layout(model, mean=mode, batch_down=batch_down):
        chunks = teacher_logits(model, prompt, current, block, align=align)
    torch.npu.synchronize()
    elapsed = time.monotonic() - start
    with torch.no_grad():
        q = torch.stack([probabilities(z) for _, rows in chunks for z in rows.unbind()])
        digest = q_hash(q)
    item = dict(mode=mode, batch_down=batch_down, block=block, length=length, aligned=align,
                forward_s=elapsed, q_sha256=digest, expected=hashes[length], exact=digest==hashes[length],
                tiles=[len(values) for _, values in chunks], forward_bytes=torch.npu.max_memory_allocated(0))
    record(output/f'{key}_forward.json', item)
    print('FORWARD', key, elapsed, item['exact'], item['forward_bytes'], flush=True)
    if not item['exact']:
        return False
    if length == LENGTH and reference is not None:
        report, baseline = reference
        terms = loss_terms(chunks, current, None, factors, 'A')
        if not torch.equal(torch.stack(terms).detach().cpu(), torch.tensor(report['per_token'])):
            raise ValueError('Lost per-token loss equality')
        del q, chunks
        grads = {}
        torch.npu.synchronize()
        start = time.monotonic()
        backward_fp32(model, terms, grads)
        torch.npu.synchronize()
        duration = time.monotonic() - start
        peak = torch.npu.max_memory_allocated(0)
        host = {k: v.detach().cpu() for k, v in grads.items()}
        delta, details = distances(baseline, host)
        eligible = delta['rel_l2'] <= 0.015625
        record(output/f'{key}_gradient.json', dict(backward_s=duration, peak_bytes=peak,
               gradient_sha256=tensor_digest(host), delta=delta, within_tolerance=eligible,
               reference_sha256=report['gradient_sha256'], by_tensor=details))
        print('GRADIENT', key, duration, peak, delta, eligible, flush=True)
        return eligible
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--reference', type=Path, help='A-arm full FP32 gradients from probe_block_reference')
    parser.add_argument('--blocks', type=int, nargs='+', default=[32])
    parser.add_argument('--lengths', type=int, nargs='+', default=[128, 512, 1024])
    parser.add_argument('--unaligned', action='store_true')
    parser.add_argument('--mean-only', action='store_true', help='Keep the original down8 weight VJP')
    parser.add_argument('--scan', action='store_true', help='Also benchmark all bit-exact FP32 variance candidates')
    args = parser.parse_args()
    for lengths in (args.blocks, args.lengths):
        if min(lengths) < 1 or max(lengths) > LENGTH or len(set(lengths)) != len(lengths):
            parser.error('Lengths and block sizes must be unique and within 1..1024')
    if max(args.blocks) > 128 and not args.unaligned:
        parser.error('For tiles >128 use --unaligned. The aligned 8-VJP spans cap tiles at 128.')
    folder = args.reference.resolve() if args.reference else None
    output = args.output.resolve()
    output.mkdir()
    node = bind(args.device, 'A')
    import torch
    from build_data import record
    from probe_block_grad import reference
    identity, model, prompt, tokens, factors = smoke(node, 'A')
    files = ['fast_layout', 'exact_forward', 'probe_block_reference', 'probe_block_grad', 'block_replay']
    paths = [Path(__file__), *(Path(__file__).with_name(f'{file}.py') for file in files)]
    record(output/'input.json', dict(command=sys.argv, host=socket.gethostname(), identity=identity,
                                     files={p.name: checksum(p) for p in paths}))
    baseline = reference(folder, identity, model) if folder else None
    hashes = prefix_hashes(model, prompt, tokens, args.lengths)
    methods = ['token']
    if args.scan:
        methods.extend(scan_reductions(model, prompt, tokens, output))
    print('METHODS', methods, flush=True)
    for mode in methods:
        for block in args.blocks:
            for length in args.lengths:
                config = mode, not args.mean_only, block, length, not args.unaligned
                if not benchmark(model, prompt, tokens, factors, config, hashes, baseline, output):
                    print('REJECT_LAYOUT', mode, block, length, flush=True)
                    break


if __name__ == '__main__':
    main()
