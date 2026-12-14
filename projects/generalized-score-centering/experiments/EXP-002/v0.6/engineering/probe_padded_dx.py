"""Compare the current Learner with bucketed dX replay on one real author_smoke group.

python3 -Bu probe_padded_dx.py NEW_OUTPUT --device 2 --repeats 2
python3 -Bu probe_padded_dx.py NEW_OUTPUT --device 3 --buckets 16 32 64 --max-padding 0

The test reuses the same four width-two EOS-aware microbatches and group
advantages for every comparison. No parameter update or formal input is used.
"""
import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import socket
from statistics import median
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum


def draw(model, node, seed, output):
    from build_data import record, rows
    from fused_rollout import generate
    from policy import DATA, MODELS, torch
    from probe_fused_rollout import evidence
    from transformers import AutoTokenizer
    from verify_inputs import MANIFESTS
    name = MODELS[node]
    for file in ('weights.json', 'data_manifest.json', f'{name}.json'):
        if checksum(DATA/file) != MANIFESTS[file]:
            raise RuntimeError(f'Changed input manifest {file}')
    info = json.loads((DATA/'weights.json').read_bytes())[name]
    original = json.loads((DATA/'data_manifest.json').read_bytes())['splits']['smoke']
    rendered = json.loads((DATA/f'{name}.json').read_bytes())['splits']['smoke']
    source = DATA/'smoke.jsonl'
    tokenized = DATA/f'{name}_smoke.jsonl'
    if (original['source'] != 'author_smoke' or original['sha256'] != checksum(source)
            or rendered['sha256'] != checksum(tokenized)):
        raise RuntimeError('Changed smoke split or tokenized prompt')
    row, = rows(source)
    prompt, = rows(tokenized)
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    if tokenizer.eos_token_id != 151645 or model.training:
        raise RuntimeError('Unexpected EOS or model mode')
    torch.npu.synchronize()
    start = time.monotonic()
    result = generate(model, tokenizer, valid, prompt, row, 2, seed=seed, purpose='training')
    torch.npu.synchronize()
    elapsed = time.monotonic()-start
    observed = evidence(result)
    rewards = [item['reward'] for item in observed['outcomes']]
    lengths = [pair['lengths'] for pair in observed['pairs']]
    tokens = sum(map(sum, lengths))
    record(output/'behavior.json', dict(source='author_smoke', semantic_id=row['semantic_id'],
           source_sha256=original['sha256'], prompt_sha256=rendered['sha256'], prompt=prompt,
           seed=seed, elapsed_s=elapsed, valid_tokens=tokens, valid_tokens_per_s=tokens/elapsed,
           includes_sampler_capture=True, **observed))
    print('DX_BEHAVIOR', lengths, rewards, tokens, elapsed, flush=True)
    if len(set(rewards)) != 2:
        raise RuntimeError('No mixed reward on the preselected engineering group')
    return prompt, result[1], rewards, tokens


@contextmanager
def candidate(model, large, bank, norms):
    """Keep the accelerated_learner replay, changing only its input-gradient executor."""
    import accelerated_learner as learner
    from graph_dx import graph_dx
    if large:
        def graphs(owner, device):
            if owner is not model or device != bank.device:
                raise RuntimeError('Wrong learner for bucketed dX')
            return norms, bank
        with patch.object(learner, '_graphs', graphs):
            yield
    else:
        def projections(owner, *, order, dx_widths, vjp):
            if (owner is not model or set(order) != set(learner.ORDERED)
                    or dx_widths != dict.fromkeys(learner.PROJECTIONS, 4)):
                raise RuntimeError('Changed 0.6B projection plan')
            return graph_dx(owner, bank, order=order, vjp=vjp)
        with patch.object(learner, 'projection_shapes', projections):
            yield


def capture(model, node, args, output):
    import accelerated_learner as learner
    from build_data import record
    from graph_norms import learner_graph_stream
    from padded_dx import PaddedDx
    from policy import torch
    device = next(model.parameters()).device
    torch.npu.synchronize()
    before = torch.npu.memory_allocated(0)
    started = time.monotonic()
    norms, base = learner._graphs(model, device) if node else (None, None)
    torch.npu.synchronize()
    ref_s = time.monotonic()-started
    reference = torch.npu.memory_allocated(0)
    reuse = base if base is not None and base.tile in args.buckets else None
    started = time.monotonic()
    with learner_graph_stream():
        bank = PaddedDx(model, buckets=tuple(args.buckets), max_padding=args.max_padding, reuse=reuse)
    bank.stream = torch.npu.current_stream(device.index)
    torch.npu.synchronize()
    capture_s = time.monotonic()-started
    current = torch.npu.memory_allocated(0)
    result = dict(reference_capture_s=ref_s, reference_graph_bytes=reference-before,
                  additional_capture_s=capture_s, additional_graph_bytes=current-reference,
                  total_allocated_bytes=current, buckets=args.buckets, reused_tile=reuse.tile if reuse else None,
                  graphs=len(bank.graphs)*len(bank.buckets), max_padding=args.max_padding)
    print('DX_CAPTURES', result, flush=True)
    record(output/'capture.json', result)
    return norms, base, bank, result


def measure(model, group, arm, bank, *, verify=False):
    import accelerated_learner as learner
    from gradient_gate import inspect
    from policy import probabilities, torch
    from recovery_gate import tensor_digest
    prompt, parts, rewards, valid = group
    if bank is not None:
        bank.calls = dict.fromkeys(bank.calls, 0)
    reference = learner.teacher_logits
    checks = []

    def checked(*args, **kwargs):
        rows = reference(*args, **kwargs)
        ids, q, lengths = parts[len(checks)]
        with torch.no_grad():
            for start, values in rows:
                actual = torch.stack([probabilities(logits) for logits in values.unbind()]).cpu()
                expected = q[start:start+len(values)]
                if not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
                    raise RuntimeError(f'Changed full q at pair {len(checks)}, block {start}')
        checks.append(len(ids))
        return rows

    gradients = {}
    gc.collect()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    started = time.monotonic()
    if verify:
        with patch.object(learner, 'teacher_logits', checked):
            learner.accumulate_group(model, prompt, parts, rewards, arm, gradients)
        if checks != [len(ids) for ids, _, _ in parts]:
            raise RuntimeError('Incomplete paired q check')
    else:
        learner.accumulate_group(model, prompt, parts, rewards, arm, gradients)
    torch.npu.synchronize()
    elapsed = time.monotonic()-started
    peak = torch.npu.max_memory_allocated(0)
    stats = inspect(model, gradients)
    fingerprint = tensor_digest(gradients)
    return dict(elapsed_s=elapsed, valid_tokens=valid, valid_tokens_per_s=valid/elapsed,
                peak_bytes=peak, norm=stats['norm'], gradient_sha256=fingerprint, checked_q_pairs=len(checks),
                calls=dict(bank.calls) if bank is not None else {})


def run(args, node, output):
    from contextlib import nullcontext
    import accelerated_learner as learner
    from build_data import record
    from policy import MODELS, load, torch
    model = load(MODELS[node], 0, learner=True)
    if torch.npu.device_count() != 1 or model.training or learner.TILE != 128:
        raise RuntimeError('Expected the tested single-card 128-position learner')
    files = [Path(__file__), *(Path(__file__).with_name(name+'.py') for name in (
        'padded_dx', 'graph_dx', 'graph_norms', 'accelerated_learner', 'block_replay', 'exact_forward',
        'input_shapes', 'ordered_attention', 'triton_weight', 'triton_weight_kernel', 'triton_projection',
        'wide_replay', 'triton_kv', 'triton_kv_kernel', 'probe_block_reference', 'probe_fused_rollout',
        'parallel_sampling', 'fused_behavior', 'fused_rollout'))]
    record(output/'controls.json', dict(host=socket.gethostname(), command=sys.argv, model=MODELS[node],
           device=args.device, arm=args.arm, seed=args.seed, plan=learner.plan(), engineering_only=True,
           files={path.name: checksum(path) for path in files}))
    group = draw(model, node, args.seed, output)
    norms, base, bank, capture_cost = capture(model, node, args, output)
    runs = {'baseline': [], 'candidate': []}
    fingerprint = None
    # Warm up and compare q before timing. Alternate the subsequent launch order
    # so the graph path cannot systematically benefit from running second.
    for trial in range(args.repeats+1):
        modes = ('baseline', 'candidate') if trial % 2 == 0 else ('candidate', 'baseline')
        for mode in modes:
            controls = candidate(model, bool(node), bank, norms) if mode == 'candidate' else nullcontext()
            with controls:
                result = measure(model, group, args.arm, bank if mode == 'candidate' else base, verify=trial == 0)
            if fingerprint is None:
                fingerprint = result['gradient_sha256']
            result['matches_baseline'] = result['gradient_sha256'] == fingerprint
            record(output/f'{mode}_{trial}.json', result)
            print('DX_GROUP', trial, mode, result, flush=True)
            if not result['matches_baseline']:
                raise RuntimeError('Full FP32 group gradient changed after graph substitution')
            if mode == 'candidate' and not result['calls']['replays']:
                raise RuntimeError('No graph-eligible dX in this engineering group')
            if trial:
                runs[mode].append(result)
    times = {mode: median(item['elapsed_s'] for item in values) for mode, values in runs.items()}
    saved = times['baseline'] - times['candidate']
    summary = dict(engineering_only=True, valid_tokens=group[-1], median_s=times, repeats=args.repeats,
                   valid_tokens_per_s={key: group[-1]/seconds for key, seconds in times.items()},
                   speedup=times['baseline']/times['candidate'], gradient_sha256=fingerprint,
                   amortization_groups=capture_cost['additional_capture_s']/saved if saved > 0 else None,
                   timing_scope='learner group with q validation, mask, H2D, graph I/O, all VJPs and FP32 accumulation',
                   excluded='sampler, capture, warmups, full-q parity audit, gradient fingerprint and optimizer',
                   runs=runs)
    record(output/'summary.json', summary)
    print('DX_PAIRED', times, summary['speedup'], summary['valid_tokens_per_s'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--seed', type=int, choices=(2026121102, 2026121103, 2026121104), default=2026121102)
    parser.add_argument('--buckets', nargs='+', type=int, choices=(16, 32, 64, 128), default=[16, 32, 64, 128])
    parser.add_argument('--max-padding', type=int, choices=range(0, 65, 4), default=4)
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    if sorted(set(args.buckets)) != args.buckets:
        parser.error('Expected distinct buckets in increasing order')
    output = args.output.resolve()
    node = bind(args.device, args.arm)
    output.mkdir()
    try:
        run(args, node, output)
    except BaseException as exc:
        with (output/'failure.json').open('x') as stream:
            json.dump(dict(error=repr(exc)), stream)
        raise


if __name__ == '__main__':
    main()
