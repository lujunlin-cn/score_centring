"""Isolated EXP-002 v0.6 evaluation overlap test against release 6837ca7.

    python -Bu probe_evaluation_overlap.py NEW_DIR --release /.../gsc06-formal-6837ca7 --devices 0 1 --checkpoint

Use only author_smoke. Time one real unequal-length diagnostic pair and one
or more evaluation groups. Compare serial learner evaluation with concurrent
replica evaluation, retaining full q hashes and the original eight VJPs. This
measures scheduling feasibility on two devices. It does not run a seed case.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter


COMMIT = '6837ca77b7792b6eb24f238f2621007942bcf6eb'
SEEDS = (2026121102, 2026121103, 2026121104)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write('\n')


def release_code(release):
    manifest = read(release/'release.json')
    if (manifest['commit'] != COMMIT or 'code/probe_adapted_diagnostics.py' not in manifest['files']
            or 'code/parallel_diagnostics.py' not in manifest['files']):
        raise ValueError('Expected the reviewed two-device package at 6837ca7')
    for name, expected in manifest['files'].items():
        if file_hash(release/name) != expected:
            raise RuntimeError(f'Changed release member {name}')
    return release/'code'


@dataclass(frozen=True)
class Timed:
    value: object
    begin: float
    end: float

    @property
    def seconds(self):
        return self.end-self.begin


def timed(call):
    begin = perf_counter()
    result = call()
    return Timed(result, begin, perf_counter())


def overlap(diagnose, evaluate, *, concurrent):
    """Run one item on each lane. Only the caller publishes either result."""
    started = perf_counter()
    if concurrent:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(timed, evaluate)
            diagnostic = timed(diagnose)
            evaluations = future.result()
    else:
        diagnostic = timed(diagnose)
        evaluations = timed(evaluate)
    ended = perf_counter()
    common = max(0., min(diagnostic.end, evaluations.end)-max(diagnostic.begin, evaluations.begin))
    times = dict(diagnostic_s=diagnostic.seconds, evaluation_s=evaluations.seconds, overlap_s=common,
                 wall_s=ended-started, end_wait_s=max(0., evaluations.end-diagnostic.end))
    return dict(diagnostic=diagnostic.value, evaluations=evaluations.value, timing=times)


def compare(serial, concurrent):
    baseline, observed = serial['diagnostic'], concurrent['diagnostic']
    if baseline.keys() != observed.keys():
        raise RuntimeError('Diagnostic output schema changed')
    for field in baseline:
        if json.dumps(baseline[field], allow_nan=False) != json.dumps(observed[field], allow_nan=False):
            raise RuntimeError(f'Changed diagnostic evidence {field}')
    if serial['evaluations'] != concurrent['evaluations']:
        raise RuntimeError('Changed evaluation token, q, reward, order or mask')
    return dict(exact=True, speedup=serial['timing']['wall_s']/concurrent['timing']['wall_s'],
                elapsed_saved_s=serial['timing']['wall_s']-concurrent['timing']['wall_s'])


def copy_weights(source, target):
    """One checkpoint transfer. Copy BF16 weights without aliasing the sampler."""
    import torch
    from recovery_gate import tensor_digest
    left = dict(source.named_parameters())
    right = dict(target.named_parameters())
    if (not left or left.keys() != right.keys() or source is target or source.training or target.training
            or any(v.requires_grad for v in right.values())):
        raise ValueError('Expected a separate, frozen evaluation replica')
    with torch.no_grad():
        for key, original in left.items():
            replica = right[key]
            if (replica.shape != original.shape or replica.dtype != original.dtype
                    or (replica.device == original.device and replica.data_ptr() == original.data_ptr())):
                raise ValueError('Changed replica layout or aliased parameter')
            replica.copy_(original.detach().cpu())
    pin = tensor_digest(left)
    if tensor_digest(right) != pin:
        raise RuntimeError('Evaluation policy differs after copy')
    return pin


def evaluation(model, tokenizer, valid, question, prompt, seeds):
    """Each pair's host probabilities are released immediately after verification."""
    import torch
    from fused_rollout import _Session
    from paired_training import group_hashes
    from parallel_diagnostics import fused_group
    device = next(model.parameters()).device
    if device.type == 'npu':
        torch.npu.set_device(device.index)
    state = _Session.parameters(model)
    records = []
    for seed in seeds:
        trace, parts = fused_group(model, tokenizer, valid, question, prompt, 2, seed, 'evaluation')
        hashes = group_hashes(trace, parts)
        records.append(dict(seed=seed, trace=trace, hashes=hashes))
        del parts
        if _Session.parameters(model) != state:
            raise RuntimeError('Evaluation weights changed during diagnostic')
    return records


def diagnostic(model, initial, trace, part, sites, shared):
    import torch
    import diagnostics
    import parallel_diagnostics
    from probe_adapted_diagnostics import measure, validate
    device = next(model.parameters()).device
    if device.type == 'npu':
        torch.npu.set_device(device.index)

    def synchronize():
        if device.type == 'npu':
            torch.npu.synchronize(device.index)

    if any(sites):
        records, arrays, stats = measure(model, initial, trace, part, sites, shared=shared, synchronize=synchronize)
        validate(records, arrays, sites, part, shared)
        del stats['stage_times']
    else:
        totals = [torch.zeros_like(p, dtype=torch.float32) for p in model.parameters()]
        with parallel_diagnostics.kernels():
            records, arrays = diagnostics.measure_part(model, initial, trace, part, 0, sites, totals, None, shared)
        if arrays or len(records) != 2 or any(r['response_tokens'] != length or r['full_energy'] <= 0
                                              for r, length in zip(records, part[2], strict=True)):
            raise RuntimeError('Missing complete no-site trajectory')
        stats = dict(sum_energy=diagnostics.inner(totals, totals))
    synchronize()
    vectors = {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in sorted(arrays.items())}
    return dict(trajectories=records, probability_hashes=vectors, gradients=stats)


def pressure_inputs(node, output, sampler, name):
    import torch
    from transformers import AutoTokenizer
    from build_data import rows
    from parallel_sampling import GATE, PARITY_SHA, TRACE_SHA
    from policy import DATA, seed_for
    from probe_adapted_diagnostics import behavior, prepare_trace
    from verify_inputs import MANIFESTS
    for filename in ('data_manifest.json', 'weights.json', name+'.json'):
        if file_hash(DATA/filename) != MANIFESTS[filename]:
            raise ValueError('Changed model, tokenizer or data manifest')
    source = read(DATA/'data_manifest.json')['splits']['smoke']
    rendered = read(DATA/f'{name}.json')['splits']['smoke']
    question_file = DATA/'smoke.jsonl'
    prompt_file = DATA/f'{name}_smoke.jsonl'
    if (source['source'] != 'author_smoke' or file_hash(question_file) != source['sha256']
            or file_hash(prompt_file) != rendered['sha256']):
        raise ValueError('Invalid pressure prompt or split')
    question, = rows(question_file)
    prompt, = rows(prompt_file)
    parity = GATE/'parity'/'merged'
    path = parity/f'{name}_2.json'
    if file_hash(path) != TRACE_SHA[node] or file_hash(parity/'summary.json') != PARITY_SHA:
        raise RuntimeError('Changed g02 hashes')
    archive = read(path)
    row, = [r for r in read(parity/'summary.json') if (r['batch'], r['model'], r['length']) == (2, name, 1024)]
    seed = seed_for(SEEDS[0], 'parity', name, 2)
    if archive['prompt'] != prompt or row['seed'] != seed:
        raise RuntimeError('Unexpected engineering prompt or seed')
    identity = dict(model=name, seed=seed, q_sha256=row['q_sha256'], parity_sha256=TRACE_SHA[node])
    device = next(sampler.parameters()).device
    tokens = torch.tensor(archive['ids'], device=device).unsqueeze(-1)
    inputs = torch.tensor([prompt]*2, device=device)
    part, origin = behavior(output, node, identity, sampler, inputs, tokens, question)
    trace, sites = prepare_trace(name, question, inputs, part, origin)
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[name]['path'], local_files_only=True)
    return question, tokenizer, trace, part, sites


def run(output, node, args):
    import torch
    from parallel_sampling import GATE
    from policy import MODELS, load
    from probe_adapted_diagnostics import checkpoint_path, restore_engineering
    from recovery_gate import tensor_digest
    os.chdir(GATE/f'node_{node}')
    name = MODELS[node]
    sampler = load(name, 0, learner=False)
    learner = load(name, 1, learner=True)
    initial = load(name, 1, learner=False)
    question, tokenizer, trace, part, sites = pressure_inputs(node, output, sampler, name)
    valid = set(tokenizer.get_vocab().values())
    if args.no_sites:
        sites = [[], []]
    save(output/'trace.json', dict(**trace, sites=sites))
    initial_pin = tensor_digest(dict(initial.named_parameters()))
    if initial_pin != tensor_digest(dict(sampler.named_parameters())):
        raise RuntimeError('Initial and behavior weights differ')
    checkpoint = None
    if args.checkpoint:
        checkpoint = restore_engineering(learner, checkpoint_path(node), name, trace)
    replica_load = timed(lambda: load(name, 0, learner=False))
    replica = replica_load.value
    copied = timed(lambda: copy_weights(learner, replica))
    if copied.value != (checkpoint['projected'] if checkpoint else initial_pin):
        raise RuntimeError('Unpinned evaluation weights')
    seeds = SEEDS[:args.evaluations]

    def evaluate(model):
        return evaluation(model, tokenizer, valid, question, trace['prompt'], seeds)

    def measure():
        return diagnostic(learner, initial, trace, part, sites, not args.checkpoint)

    # Capture both static evaluation graphs before simultaneous launches. Keep
    # every engineering request on the same RNG substreams as the timed calls.
    reference = timed(lambda: evaluate(learner))
    replica_warmup = timed(lambda: evaluate(replica))
    if reference.value != replica_warmup.value:
        raise RuntimeError('Evaluation replica differs on first capture')
    # Capture the learner and both independent width-two replay graphs before
    # comparing orders. This uses the first eight positions of the same pair.
    import accelerated_learner
    import paired_distributions
    torch.npu.set_device(1)
    ids, q, _ = part
    prefix = torch.tensor([trace['prompt']]*2, device='npu:1')
    short = ids[:8].to('npu:1')
    behavior = q[:8].to('npu:1')
    warmup = accelerated_learner.replay(learner, prefix, short, behavior, None, 'B', trace=True)
    paired_distributions.distributions(initial, learner, prefix, short, behavior, warmup,
                                      [] if args.no_sites else [(7, 0)], not args.checkpoint)
    del warmup, behavior, short
    torch.npu.synchronize(1)
    meta = dict(engineering_only=True, training_updates=0, model=name, released_commit=COMMIT,
                script_sha256=file_hash(Path(__file__).resolve()), release_sha256=file_hash(args.release/'release.json'),
                seeds=seeds, devices=args.devices, host=socket.gethostname(), checkpoint=checkpoint,
                shared=not args.checkpoint, with_sites=not args.no_sites, initial_sha256=initial_pin,
                evaluated_sha256=copied.value, replica_load_s=replica_load.seconds, replica_copy_and_check_s=copied.seconds,
                learner_eval_warmup_s=reference.seconds, replica_eval_warmup_s=replica_warmup.seconds, command=sys.argv)
    save(output/'input.json', meta)
    comparisons = []
    for trial in range(args.repeats):
        results = {}
        for mode in (('serial', 'concurrent') if trial%2 == 0 else ('concurrent', 'serial')):
            for device in (0, 1):
                torch.npu.reset_peak_memory_stats(device)
            model = learner if mode == 'serial' else replica
            result = overlap(measure, lambda: evaluate(model), concurrent=mode == 'concurrent')
            result['peak_gib'] = [torch.npu.max_memory_allocated(d)/(1 << 30) for d in (0, 1)]
            save(output/f'{trial}_{mode}.json', result)
            if result['evaluations'] != reference.value:
                raise RuntimeError('Evaluation trace differs from the original learner')
            results[mode] = result
            print('EVALUATION_LANE', trial, mode, result['timing'], result['peak_gib'], flush=True)
        comparison = compare(results['serial'], results['concurrent'])
        comparisons.append(comparison)
        print('SCHEDULE_COMPARISON', comparison, flush=True)
    for model, pin in ((replica, copied.value), (learner, copied.value), (sampler, initial_pin), (initial, initial_pin)):
        if tensor_digest(dict(model.named_parameters())) != pin:
            raise RuntimeError('Policy changed during overlap probe')
    save(output/'summary.json', dict(**meta, comparisons=comparisons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--devices', nargs=2, type=int, choices=range(4), required=True)
    parser.add_argument('--checkpoint', action='store_true')
    parser.add_argument('--no-sites', action='store_true')
    parser.add_argument('--evaluations', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if len(set(args.devices)) != 2 or os.environ.get('EXP002_PAIR'):
        parser.error('Expected an isolated two-device engineering process')
    output = args.output.resolve()
    args.release = args.release.resolve()
    sys.path.insert(0, str(release_code(args.release)))
    pair = ','.join(map(str, args.devices))
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair, OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    output.mkdir()
    try:
        run(output, int('worker' in socket.gethostname()), args)
    except BaseException as error:
        save(output/'failure.json', dict(error=repr(error)))
        raise


if __name__ == '__main__':
    main()
