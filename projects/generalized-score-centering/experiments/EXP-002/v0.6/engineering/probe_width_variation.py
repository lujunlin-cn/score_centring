"""Author-smoke only. Compare g03 and 128/32 tiled full-parameter VJPs on one NPU.

    python3 -Bu probe_width_variation.py NEW_FOLDER --device 2 --index 0 --length 512

The selected pair gets the g02 +1/-1 pressure-test factors and the actual
EOS mask. All eight rewards and advantages are recorded separately. Every loss
uses the original eight time intervals. There is no optimizer or update.
"""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import CANDIDATE, G03, WIDTH, bind, checksum, q_hash

SEEDS = (2026121102, 2026121103, 2026121104)
LIMIT = 0.015625
BLOCKS = (128, 32)
VARIANTS = {'128': 128, 'seven_all': 128, '32': 32}
ARMS = ('A', 'B')
CHUNK = 1 << 20


def read(path):
    return json.loads(path.read_bytes())


def schedule(length, block):
    from block_replay import tiles
    from objective import time_intervals
    spans = list(tiles(length, block, align=True))
    return dict(block=block, intervals=time_intervals(length), spans=spans,
                actual_max=max((end-start for start, end in spans), default=0))


def archive_path(index):
    return G03.parents[1]/'gsc14-shared-0-01'/f'reference_{SEEDS[index]}.json'


def lengths_table():
    rows = []
    for index, seed in enumerate(SEEDS):
        path = archive_path(index)
        trace = read(path)['trace']
        if len(trace['pairs']) != 4 or len(trace['outcomes']) != 8:
            raise ValueError('Incomplete archived prompt group')
        pin = checksum(path)
        for pair, item in enumerate(trace['pairs']):
            lengths = [len(trace['outcomes'][2*pair+lane]['tokens']) for lane in range(WIDTH)]
            if (lengths != item['lengths'] or min(lengths) < 1 or max(lengths) > 1024
                    or item['steps'] != 16*((max(lengths)+15)//16)):
                raise ValueError('Inconsistent archived lengths')
            rows.append(dict(seed=seed, index=index, pair=pair, lengths=lengths, archive_sha256=pin))
    return rows


def longest(rows, index=None):
    # Ties prefer more active tokens, then the earliest frozen seed and pair.
    return max((row for row in rows if index is None or row['index'] == index),
               key=lambda r: (max(r['lengths']), sum(r['lengths']), -r['index'], -r['pair']))


def select(parts, limit, pair=0):
    import torch
    if len(parts) != 4 or pair not in range(4) or not 1 <= limit <= 1024:
        raise ValueError('Expected four complete pairs and a valid prefix limit')
    ids, q, lengths = parts[pair]
    if (len(lengths) != WIDTH or len(ids) != max(lengths) or min(lengths) < 1 or len(ids) > 1024
            or ids.shape != (len(ids), WIDTH, 1) or ids.dtype != torch.long or q.requires_grad
            or q.ndim != 3 or q.shape[:2] != ids.shape[:2] or q.dtype != torch.float32):
        raise ValueError('Malformed frozen sampler pair')
    steps = min(len(ids), limit)
    mask = torch.arange(steps)[:, None] < torch.tensor(lengths)
    factors = mask * torch.tensor([1., -1.], dtype=torch.float32)
    return ids[:steps].clone(), q[:steps].clone(), factors


def chunks(*vectors):
    """Bound host scratch memory while retaining every parameter coordinate."""
    import torch
    if not vectors[0] or any(list(v) != list(vectors[0]) for v in vectors):
        raise ValueError('Incomplete or reordered full-parameter vectors')
    for name in vectors[0]:
        tensors = [vector[name] for vector in vectors]
        if any(t.dtype != torch.float32 or t.device.type != 'cpu' or t.shape != tensors[0].shape for t in tensors):
            raise ValueError(f'Changed gradient type, device or shape at {name}')
        for begin in range(0, tensors[0].numel(), CHUNK):
            yield name, [t.reshape(-1)[begin:begin+CHUNK].double() for t in tensors]


def dot(x, y):
    return x.dot(y).item()


def cosine(product, xnorm, ynorm):
    if not xnorm or not ynorm:
        return None
    return max(-1., min(1., product / (xnorm*ynorm)))


def metrics(rows):
    # Compute the small error and A-B contrast directly, avoiding cancellation in Gram differences.
    xx, yy, xy, dd, xd = [math.fsum(column) for column in zip(*rows, strict=True)]
    if not all(math.isfinite(x) for x in (xx, yy, xy, dd, xd)):
        raise ValueError('Nonfinite gradient or error')
    left, right, error = math.sqrt(xx), math.sqrt(yy), math.sqrt(dd)
    return dict(reference_l2=left, candidate_l2=right, delta_l2=error,
                rel_l2=error/left if left else None, scale=right/left if left else None,
                cosine=cosine(xy, left, right), error_reference_cosine=cosine(xd, left, error),
                signed_parallel_fraction=xd/xx if left else None,
                orthogonal_fraction=math.sqrt(max(0., dd/xx-(xd/xx)**2)) if left else None)


def comparison(reference, candidate):
    """Exact full-vector A and B comparisons and the signed A-minus-B contrast."""
    rows = {key: [] for key in (*ARMS, 'A_minus_B')}
    cross = []
    elements = 0
    details = {}
    for name, (a, b, u, v) in chunks(reference['A'], reference['B'], candidate['A'], candidate['B']):
        elements += a.numel()
        errors = []
        for key, x, y in (('A', a, u), ('B', b, v), ('A_minus_B', a-b, u-v)):
            d = y-x
            entry = (dot(x, x), dot(y, y), dot(x, y), dot(d, d), dot(x, d))
            rows[key].append(entry)
            details.setdefault(name, {}).setdefault(key, []).append(entry)
            errors.append(d)
        cross.append(dot(errors[0], errors[1]))
    report = {key: metrics(values) for key, values in rows.items()}
    for arm in ARMS:
        item = report[arm]
        if not item['reference_l2'] or not item['candidate_l2']:
            raise ValueError(f'Zero gradient at {arm}')
        item['within_original_limit'] = item['rel_l2'] <= LIMIT
    a_error, b_error = (report[arm]['delta_l2'] for arm in ARMS)
    report.update(tensors=len(details), elements=elements,
                  error_cosine_A_B=cosine(math.fsum(cross), a_error, b_error),
                  differential_error_over_A=report['A_minus_B']['delta_l2']/report['A']['reference_l2'],
                  reference_difference_over_A=report['A_minus_B']['reference_l2']/report['A']['reference_l2'])
    per_tensor = {name: {key: metrics(values) for key, values in stats.items()} for name, stats in details.items()}
    return report, per_tensor


def compare_errors(previous, current, reference):
    """Direction of the errors induced by different tilings of the very same input."""
    result = {}
    for arm in ARMS:
        moments = []
        for _, (a, b, x) in chunks(previous[arm], current[arm], reference[arm]):
            u, v, diff = a-x, b-x, b-a
            moments.append((dot(u, u), dot(v, v), dot(u, v), dot(diff, diff)))
        uu, vv, uv, dd = [math.fsum(column) for column in zip(*moments, strict=True)]
        result[arm] = dict(error_cosine=cosine(uv, math.sqrt(uu), math.sqrt(vv)),
                           gradient_distance=math.sqrt(dd))
    return result


def sample(output, index, limit, pair):
    from transformers import AutoTokenizer
    from build_data import record, rows
    from fused_rollout import generate
    from policy import DATA, MODELS, load, seed_for, torch
    from probe_fused_rollout import evidence
    from verify_inputs import MANIFESTS
    name = MODELS[0]
    for file in ('data_manifest.json', 'weights.json', f'{name}.json'):
        if checksum(DATA/file) != MANIFESTS[file]:
            raise ValueError(f'Unexpected input manifest {file}')
    smoke = read(DATA/'data_manifest.json')['splits']['smoke']
    encoded = read(DATA/f'{name}.json')['splits']['smoke']
    source, prompts = DATA/'smoke.jsonl', DATA/f'{name}_smoke.jsonl'
    if (smoke['source'] != 'author_smoke' or checksum(source) != smoke['sha256']
            or checksum(prompts) != encoded['sha256']):
        raise ValueError('Changed smoke split or prompt')
    row, = rows(source)
    prompt, = rows(prompts)
    seed = SEEDS[index]
    archive = archive_path(index)
    expected = read(archive)['trace']
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[name]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    model = load(name, 0, learner=False)
    if torch.npu.device_count() != 1 or tokenizer.eos_token_id != 151645:
        raise ValueError('Single-NPU Qwen3 sampler required')
    result = generate(model, tokenizer, valid, prompt, row, WIDTH, seed=seed, purpose='training')
    observed = evidence(result)
    record(output/'trace.json', observed)
    seeds = [seed_for(seed, 'training', row['semantic_id'], offset) for offset in range(0, 8, WIDTH)]
    if observed != expected or observed['seeds'] != seeds:
        raise RuntimeError('Changed shared-0-01 token, q, EOS, reward or advantage')
    tokens, q, factors = select(result[1], limit, pair)
    identity = dict(seed=seed, model=name, prompt=prompt, semantic_id=row['semantic_id'], pair=pair,
                    engineering_factors=[1., -1.], mask='through first EOS inclusive',
                    source_sha256=smoke['sha256'], prompt_sha256=encoded['sha256'],
                    archive_sha256=checksum(archive), tokens_sha256=q_hash(tokens), q_sha256=q_hash(q),
                    factors_sha256=q_hash(factors), requested_limit=limit, length=len(tokens),
                    original_lengths=result[1][pair][2], valid_lengths=factors.abs().sum(0).int().tolist())
    return identity, tokens, q, factors


def check_q(chunks_t, q):
    import torch
    from policy import probabilities
    position = 0
    with torch.no_grad():
        for start, scores in chunks_t:
            if start != position:
                raise ValueError('Non-contiguous teacher logits')
            actual = torch.stack([probabilities(row) for row in scores.unbind()]).cpu()
            expected = q[start:start+len(scores)].cpu()
            if not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
                raise RuntimeError(f'Changed q at {start}, max_abs={(actual-expected).abs().max().item()}')
            position += len(scores)
        if position != len(q):
            raise ValueError('Incomplete full-vocabulary comparison')


@contextmanager
def layout(model, variant):
    import wide_replay
    from input_shapes import PROJECTIONS
    from probe_triton_projection import SEVEN
    with ExitStack() as stack:
        if variant == 'seven_all':
            stack.enter_context(patch.object(wide_replay, 'ORDERED', SEVEN))
            stack.enter_context(patch.object(wide_replay, 'INPUT_TILES', {key: 4 for key in PROJECTIONS}))
        stack.enter_context(wide_replay.wide_replay(model, large=False, cap='all', cap_width=32))
        yield VARIANTS[variant]


def losses(model, prompt, tokens, q, factors, arm, variant):
    from block_replay import loss_terms, teacher_logits
    from kv_replay import prefix_replay
    if variant is None:
        import objective
        incremental = objective.incremental
        rows = []

        def observe(*args):
            logits, past = incremental(*args)
            rows.append(logits.detach())
            return logits, past

        with patch.object(objective, 'incremental', observe):
            terms = prefix_replay(model, prompt, tokens, q, factors, arm)
        check_q(((i, logits.unsqueeze(0)) for i, logits in enumerate(rows)), q)
        return terms
    with layout(model, variant) as block:
        pieces = teacher_logits(model, prompt, tokens, block, align=True)
    check_q(pieces, q)
    return loss_terms(pieces, tokens, q, factors, arm, vectorized=arm == 'A')


def gradient(output, model, inputs, arm, variant, expected):
    from build_data import record
    from gradient_gate import inspect
    from objective import backward_fp32
    from policy import torch
    from recovery_gate import tensor_digest
    label = f'{variant or "g03"}_{arm}'
    model.zero_grad(set_to_none=True)
    torch.npu.empty_cache()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    started = time.monotonic()
    terms = losses(model, *inputs, arm, variant)
    values = torch.stack(terms).detach().cpu()
    if not torch.isfinite(values).all() or (expected is not None and not torch.equal(expected, values)):
        raise RuntimeError(f'Nonfinite or changed per-token loss at {label}')
    forward = time.monotonic()-started
    print('FORWARD', label, forward, 'token_loss_sum', float(values.sum()), flush=True)
    started = time.monotonic()
    grads = {}
    backward_fp32(model, terms, grads)
    torch.npu.synchronize()
    backward = time.monotonic()-started
    stats = inspect(model, grads)
    host = {k: value.detach().cpu() for k, value in grads.items()}
    meta = dict(gradients=tensor_digest(host), stats=stats, token_loss=values.tolist(), q_exact=True,
                forward_with_q_check_s=forward, backward_s=backward, peak_bytes=torch.npu.max_memory_allocated(0))
    record(output/f'{label}.json', meta)
    print('GRADIENT', label, stats['norm'], meta['gradients'], backward, flush=True)
    return host, values


def run(output, args):
    import torch
    import torch_npu
    from build_data import record
    from policy import load
    from probe_triton_projection import SEVEN, warmup
    from input_shapes import PROJECTIONS
    metadata = dict(engineering_only=True, training_updates=0, model='Qwen3-0.6B', seed=SEEDS[args.index],
                    index=args.index, pair=args.pair, host=socket.gethostname(), device=args.device, length_limit=args.length,
                    g03=CANDIDATE, variants=VARIANTS, forward_cap='all', cap_width=32, rel_l2_limit=LIMIT,
                    seven_all=dict(order=SEVEN, dx_widths={key: 4 for key in PROJECTIONS}),
                    command=sys.argv, started=datetime.now(timezone.utc).isoformat(),
                    files={p.name: checksum(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))})
    record(output/'input.json', metadata)
    record(output/'lengths.json', dict(longest=args.longest, rows=args.table))
    identity, tokens, q, factors = sample(output, args.index, args.length, args.pair)
    chosen, = [r for r in args.table if (r['index'], r['pair']) == (args.index, args.pair)]
    if chosen['archive_sha256'] != identity['archive_sha256'] or chosen['lengths'] != identity['original_lengths']:
        raise RuntimeError('Archived lengths changed after selection')
    schedules = [schedule(len(tokens), block) for block in BLOCKS]
    same = schedules[0]['spans'] == schedules[1]['spans']
    record(output/'selection.json', dict(**identity, schedules=schedules, same_schedule=same))
    print('SELECTED', identity['seed'], len(tokens), [item['actual_max'] for item in schedules], same, flush=True)
    gc.collect()
    torch.npu.empty_cache()
    model = load(identity['model'], 0, learner=True)
    device = next(model.parameters()).device
    prompt = torch.tensor([identity['prompt']]*WIDTH, device=device)
    inputs = prompt, tokens.to(device), q.to(device), factors.to(device)
    expected = {}
    reference = {}
    for arm in ARMS:
        reference[arm], expected[arm] = gradient(output, model, inputs, arm, None, None)
    warmup_s = warmup(dict(bm=32, bn=64, pack=1, cores=48, rounding='carry'))
    reports = {}
    wide = None
    alignment = {}
    for variant in VARIANTS:
        candidate = {}
        for arm in ARMS:
            candidate[arm], _ = gradient(output, model, inputs, arm, variant, expected[arm])
        report, by_tensor = comparison(reference, candidate)
        reports[variant] = report
        record(output/f'delta_{variant}.json', dict(report=report, by_tensor=by_tensor))
        print('WIDTH_COMPARISON', variant, json.dumps(report, allow_nan=False), flush=True)
        if variant == '128':
            wide = candidate
        else:
            alignment[variant] = compare_errors(wide, candidate, reference)
            record(output/f'alignment_128_{variant}.json', alignment[variant])
        del candidate
    summary = dict(engineering_only=True, training_updates=0, seed=identity['seed'], length=len(tokens),
                   schedules=schedules, same_schedule=same, warmup_s=warmup_s, original_limit=LIMIT,
                   comparisons=reports, cross_width=alignment['32'], seven_all_vs_128=alignment['seven_all'],
                   index=args.index, pair=args.pair, finished=datetime.now(timezone.utc).isoformat(),
                   files={p.name: checksum(p) for p in sorted(output.iterdir()) if p.is_file()})
    record(output/'summary.json', summary)
    print('WIDTH_ALIGNMENT', json.dumps(alignment, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--device', type=int, choices=range(4))
    parser.add_argument('--index', type=int, choices=range(3))
    parser.add_argument('--list-lengths', action='store_true', help='Read archive lengths only, without NPU startup')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--pair', type=int, choices=range(4), help='Fixed width-two pair within the group')
    selection.add_argument('--longest', action='store_true', help='Longest pair across all or the selected seed')
    parser.add_argument('--length', type=int, choices=(128, 256, 512, 1024), default=128)
    args = parser.parse_args()
    if not args.list_lengths and (args.output is None or args.device is None or (args.index is None and not args.longest)):
        parser.error('Require output, --device and either --index or --longest')
    args.table = lengths_table()
    chosen = longest(args.table, args.index)
    if args.list_lengths:
        print(json.dumps(dict(rows=args.table, longest=chosen)))
        return
    if args.longest:
        args.index, args.pair = chosen['index'], chosen['pair']
    elif args.pair is None:
        args.pair = 0
    print('ARCHIVED_SELECTION', args.index, args.pair, SEEDS[args.index], flush=True)
    output = args.output.resolve()
    node = bind(args.device, 'B')
    if node != 0:
        parser.error('Requires Qwen3-0.6B on the primary host')
    output.mkdir()
    try:
        run(output, args)
    except BaseException as error:
        with (output/'failure.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(error=repr(error), time=datetime.now(timezone.utc).isoformat()), stream)
        raise


if __name__ == '__main__':
    main()
