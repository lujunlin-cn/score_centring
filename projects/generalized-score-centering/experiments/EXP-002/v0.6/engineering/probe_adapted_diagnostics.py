"""One isolated author_smoke pair through the current full-parameter diagnostics.

    python3 -Bu probe_adapted_diagnostics.py NEW_OUTPUT --device 2

On the main host the probe uses 0.6B and on its worker it uses 1.7B. For a
separate fixed post-update run, pass --checkpoint. Only the pinned engineering
probe_eight_groups directory for this model may supply a checkpoint.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import CANDIDATE, G03, GATE, WIDTH, bind, checksum, q_hash, smoke

SEEDS = (2026121102, 2026121103, 2026121104)
EOS = 151645


def read(path):
    return json.loads(path.read_bytes())


def lengths(ids):
    """The first EOS belongs to the response. The other lane may continue."""
    if ids.ndim != 2 or ids.shape[1] != WIDTH or not 1 <= len(ids) <= 1024:
        raise ValueError('Expected a width-two response')
    result = []
    for tokens in ids.T.tolist():
        if EOS in tokens:
            result.append(tokens.index(EOS)+1)
        elif len(tokens) == 1024:
            result.append(len(tokens))
        else:
            raise ValueError('Missing EOS before the response limit')
    return result


def archived_pair(node, sid):
    """Choose by lengths alone when the pinned parity pair has equal lengths."""
    from policy import seed_for
    candidates = []
    for seed in SEEDS:
        path = G03.parents[1]/f'gsc14-shared-{node}-01'/f'reference_{seed}.json'
        trace = read(path)['trace']
        expected = [seed_for(seed, 'training', sid, offset) for offset in range(0, 8, WIDTH)]
        if trace['seeds'] != expected or len(trace['pairs']) != 4 or len(trace['outcomes']) != 8:
            raise ValueError('Unrecognized shared-sampler engineering evidence')
        for index, entry in enumerate(trace['pairs']):
            sizes = [len(trace['outcomes'][2*index+lane]['tokens']) for lane in range(WIDTH)]
            if sizes != entry['lengths'] or max(sizes) > 1024:
                raise ValueError('Archived lengths differ from token counts')
            if min(sizes) >= 8 and sizes[0] != sizes[1]:
                candidates.append(dict(seed=seed, offset=index*2, sample_seed=expected[index],
                                       archive=checksum(path), **entry))
    if not candidates:
        raise ValueError('No real unequal-length pair in the pinned engineering groups')
    return max(candidates, key=lambda item: (max(item['lengths']), min(item['lengths'])))


def behavior(output, node, identity, initial, prompt, expected, question):
    """Verify every g02 FP32 q byte before taking a single EOS-trimmed pair."""
    import torch
    from build_data import record
    from parallel_sampling import check_reference, hashes, replay
    from policy import VOCAB
    name = identity['model']
    directory = GATE/'parity/merged'
    trace = read(directory/f'{name}_2.json')
    expected_hashes = {int(k): v for k, v in trace['short_q'].items()}
    for row in read(directory/'summary.json'):
        if (row['model'], row['batch']) == (name, WIDTH):
            expected_hashes[row['length']] = row['q_sha256']
    if set(expected_hashes) != {3, 8, 32, 128, 512, 1024} or expected_hashes[1024] != identity['q_sha256']:
        raise RuntimeError('Incomplete pinned parity evidence')
    with torch.no_grad():
        ids, q = replay(initial, prompt, identity['seed'], 1024)
    digests = hashes(ids, q)
    if q.shape != (1024, WIDTH, VOCAB) or q.requires_grad:
        raise ValueError('Expected the full detached vocabulary for the engineering pair')
    check_reference(ids, digests, expected[:, :, 0].cpu().tolist(), expected_hashes)
    sizes = lengths(ids)
    record(output/'parity.json', dict(tokens_sha256=q_hash(ids), q_sha256=digests, lengths=sizes,
                                      reference=identity['parity_sha256'], exact=True))
    print('G02_VERIFIED', name, digests[1024], sizes, flush=True)
    origin = dict(seed=SEEDS[0], offset=0, sample_seed=identity['seed'], source='g02_parity')
    if min(sizes) < 8 or sizes[0] == sizes[1]:
        del ids, q
        origin = archived_pair(node, question['semantic_id'])
        origin['source'] = 'shared_sampler'
        with torch.no_grad():
            ids, q = replay(initial, prompt, origin['sample_seed'], max(origin['lengths']))
        sizes = lengths(ids)
        if (sizes != origin['lengths'] or q_hash(ids) != origin['token_sha256']
                or q_hash(q) != origin['q_sha256']):
            raise RuntimeError('Archived smoke pair did not reproduce')
    return (ids[:max(sizes)].unsqueeze(-1), q[:max(sizes)], sizes), origin


def prepare_trace(name, question, prompt, part, origin):
    from transformers import AutoTokenizer
    from diagnostics import positions
    from policy import DATA, seed_for
    from reward_gate import decode_outcome
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[name]['path'], local_files_only=True)
    if tokenizer.eos_token_id != EOS:
        raise RuntimeError('Unexpected EOS token')
    valid = set(tokenizer.get_vocab().values())
    ids, q, sizes = part
    outcomes, sites = [], []
    for lane, length in enumerate(sizes):
        tokens = ids[:length, lane, 0].tolist()
        outcome = decode_outcome(tokenizer, valid, tokens, question)
        outcome['q_sha256'] = q_hash(q[:length, lane])
        outcomes.append(outcome)
        seed = seed_for(origin['seed'], 'positions', question['semantic_id'], origin['offset']+lane)
        sites.append(positions(length, seed))
    return dict(prompt=prompt[0].cpu().tolist(), semantic_id=question['semantic_id'], origin=origin,
                outcomes=outcomes, rewards=[row['reward'] for row in outcomes], lengths=sizes,
                q_sha256=q_hash(q), tokens_sha256=q_hash(ids)), sites


def checkpoint_path(node, requested=None):
    """Only the original engineering workspace assigned to this model is eligible."""
    if node not in (0, 1):
        raise ValueError('Unknown engineering node')
    expected = GATE.parent/f'engineering-14-eight-{node}-01'
    if requested is not None and Path(requested) != expected:
        raise ValueError('Checkpoint directory does not match the frozen engineering workspace')
    if not expected.is_absolute() or expected.resolve() != expected:
        raise ValueError('Engineering checkpoint path must resolve to its original workspace')
    return expected


def validate_step(step, counts):
    """update_A.json stores TrialLearner.step statistics. A.pt stores the step ordinal."""
    if (not isinstance(step, dict) or not isinstance(counts, list) or len(counts) != 8
            or any(type(count) is not int or not 8 <= count <= 8192 for count in counts)
            or type(step.get('valid_tokens')) is not int or step['valid_tokens'] != sum(counts)
            or type(step.get('bf16_changes')) is not int or step['bf16_changes'] < 0
            or any(type(step.get(k)) not in (float, int) or not 0 < step[k] < math.inf
                   for k in ('norm', 'delta_l2'))):
        raise ValueError('Invalid engineering SGD update statistics')


def engineering_checkpoint(folder, name, trace):
    """Require the completed one-step author_smoke experiment and its recovery witness."""
    from policy import MODELS
    if name not in MODELS:
        raise ValueError('Requires matching author_smoke engineering inputs')
    folder = checkpoint_path(MODELS.index(name), folder)
    files = ['input.json', 'summary.json', 'update_A.json', 'A.pt', *(f'group_{i}.json' for i in range(8))]
    if any((folder/file).resolve() != folder/file for file in files):
        raise ValueError('Unexpected engineering checkpoint file target')
    inputs = read(folder/'input.json')
    if (inputs.get('engineering_only') is not True or inputs.get('model') != name
            or inputs.get('question') != trace['semantic_id'] or inputs.get('prompt') != trace['prompt']
            or inputs.get('g03') != CANDIDATE or inputs.get('groups') != 8 or inputs.get('group_size') != 8
            or inputs.get('purpose') != 'training'
            or inputs.get('batch') != 2 or inputs.get('seeds') != list(range(SEEDS[0], SEEDS[0]+8))):
        raise ValueError('Requires matching author_smoke engineering inputs')
    summary = read(folder/'summary.json')
    entry = read(folder/'update_A.json')
    traces = [checksum(folder/f'group_{i}.json') for i in range(8)]
    counts = []
    for index in range(8):
        outcomes = read(folder/f'group_{index}.json')['outcomes']
        if len(outcomes) != 8 or any(not 1 <= len(item['tokens']) <= 1024 for item in outcomes):
            raise ValueError('Incomplete eight-group recovery trace')
        counts.append(sum(len(item['tokens']) for item in outcomes))
    validate_step(entry.get('step'), counts)
    if (summary['inputs'] != inputs or summary['hashes'] != traces or summary['replayed'] != 8
            or summary['max_q_error'] != 0 or not summary['verified_q'] or summary['arms']['A'] != entry
            or summary['counts'] != counts or not 0 < entry['restore_check_s'] < math.inf
            or (folder/'failure.json').exists()):
        raise ValueError('Incomplete or changed engineering SGD recovery evidence')
    metadata = dict(arm='A', traces=traces, source=checksum(folder/'input.json'), step=1)
    return entry, metadata


def restore_engineering(model, folder, name, trace):
    from recovery_gate import TrialLearner, tensor_digest
    entry, metadata = engineering_checkpoint(folder, name, trace)
    learner = TrialLearner(model)
    learner.restore(folder/'A.pt', entry['checkpoint_sha256'], metadata)
    if (tensor_digest(learner.master) != entry['master']
            or tensor_digest(dict(model.named_parameters())) != entry['projected']):
        raise RuntimeError('Restored learner differs from the engineering checkpoint')
    return dict(checkpoint_sha256=entry['checkpoint_sha256'], projected=entry['projected'],
                summary_sha256=checksum(folder/'summary.json'), arm='A', step=1, update=entry['step'])


def measure(model, initial, trace, part, selected, *, shared, synchronize):
    """Instrument the production calculation without retaining gradients between calls."""
    import torch
    import accelerated_learner
    import diagnostics
    from parallel_diagnostics import kernels
    from objective import time_intervals
    parameters = tuple(model.parameters())
    if any(not p.requires_grad for p in parameters) or any(p.requires_grad for p in initial.parameters()):
        raise ValueError('Expected full learner and detached reference')
    totals = [torch.zeros_like(p, dtype=torch.float32) for p in parameters]
    sums = [torch.zeros_like(t) for t in totals]
    clocks = []
    sequence = []

    def timed(key, fn):
        def call(*args, **kwargs):
            synchronize()
            start = time.monotonic()
            value = fn(*args, **kwargs)
            synchronize()
            elapsed = time.monotonic()-start
            clocks.append(dict(stage=key, seconds=elapsed))
            print('DIAGNOSTIC_STAGE', key, len(clocks), round(elapsed, 4), flush=True)
            return value
        return call

    original = diagnostics.sequence_gradient

    def full(scores, params):
        index = len(sequence)
        lane, kind = divmod(index, 2)
        if lane >= WIDTH or len(scores) != part[2][lane] or tuple(map(id, params)) != tuple(map(id, parameters)):
            raise ValueError('Unexpected sequence or parameter order')
        calls = 0
        grad = torch.autograd.grad

        def count(*args, **kwargs):
            nonlocal calls
            if len(args) > 1 and args[1] is params:
                calls += 1
            return grad(*args, **kwargs)

        with patch.object(torch.autograd, 'grad', count):
            result = original(scores, params)
        if (calls != 8 or len(result) != len(params)
                or any(g.shape != p.shape or g.dtype != torch.float32 for g, p in zip(result, params, strict=True))):
            raise RuntimeError('Missing full-parameter FP32 sequence VJP or interval')
        sequence.append(dict(lane=lane, score=('raw', 'centered')[kind], length=len(scores),
                             intervals=time_intervals(len(scores)), gradient_calls=calls))
        return result

    with kernels(), ExitStack() as stack:
        if diagnostics.replay is not accelerated_learner.replay:
            raise RuntimeError('The adapted learner was not selected')
        for key in ('replay', 'distributions', 'sequence_gradient', 'local_point'):
            fn = full if key == 'sequence_gradient' else getattr(diagnostics, key)
            stack.enter_context(patch.object(diagnostics, key, timed(key, fn)))
        records, vectors = diagnostics.measure_part(model, initial, trace, part, 0, selected, totals, sums, shared)
    if len(sequence) != 4 or sum(row['stage'] == 'local_point' for row in clocks) != 8:
        raise RuntimeError('Incomplete sequence or HT coverage')
    stats = dict(tensors=len(parameters), elements=sum(p.numel() for p in parameters), sequence=sequence,
                 stage_times=clocks, sum_energy=diagnostics.inner(totals, totals),
                 reward_sum_energy=diagnostics.inner(sums, sums))
    return records, vectors, stats


def validate(records, vectors, selected, part, shared):
    import numpy as np
    from policy import ATOL
    _, q, sizes = part
    if len(records) != WIDTH or len(selected) != WIDTH or len(vectors) != 32 or sizes[0] == sizes[1] or min(sizes) < 8:
        raise ValueError('Expected two distinct response lengths, four sites per lane and four vectors per site')
    peak = 0.
    for lane, (record, points) in enumerate(zip(records, selected, strict=True)):
        if (record['response_tokens'] != sizes[lane] or len(points) != 4
                or [(p['position'], p['ht_weight']) for p in record['positions']] != points
                or sum(weight for _, weight in points) != sizes[lane]
                or not all(0 < record[k] < math.inf for k in ('full_energy', 'raw_full_energy', 'local_energy_ht'))
                or not 0 <= record['max_numerical_error'] <= ATOL or (shared and record['policy_change'] != 0)):
            raise ValueError('Invalid HT, sequence energy or initial probability evidence')
        local = math.fsum(p['local_energy']*p['ht_weight'] for p in record['positions'])
        if local != record['local_energy_ht'] or record['cross_energy_ht'] != record['full_energy']-local:
            raise ValueError('HT local or cross-token energy mismatch')
        for t, _ in points:
            expected = q[t, lane].numpy()
            weight, p0, p, repeat = (vectors[f'{lane}_{t}_{kind}'] for kind in ('q', 'p0', 'p', 'repeat'))
            for v in (weight, p0, p, repeat):
                if (v.dtype != np.float32 or v.shape != expected.shape or not np.isfinite(v).all()
                        or v.min() < 0 or abs(v.sum(dtype=np.float64)-1.) > ATOL):
                    raise ValueError('Invalid full-vocabulary site distribution')
            if (not np.array_equal(weight, expected) or np.max(np.abs(weight-p0)) > ATOL
                    or (shared and not np.array_equal(p0, p))):
                raise ValueError('Inconsistent sampled or initial distribution')
            peak = max(peak, float(np.max(np.abs(p-repeat))))
    if peak > ATOL:
        raise RuntimeError('Independent learner replay exceeds the original tolerance')
    return peak


def active_training():
    """The deployed implementation takes precedence over bind()'s archived g03 caller."""
    import inspect
    import training
    actual = Path(training.__file__).resolve()
    if (actual != Path(__file__).resolve().with_name('training.py')
            or 'sample_group' not in inspect.signature(training.rollout).parameters):
        raise RuntimeError('Deploy the current training.py with explicit sampling injection next to the probe')
    return dict(path=str(actual), sha256=checksum(actual), rollout=str(inspect.signature(training.rollout)))


def run(output, args, node):
    implementation = active_training()
    import torch
    import numpy as np
    import diagnostics
    from build_data import record, rows
    from policy import DATA, load
    from recovery_gate import tensor_digest
    from parallel_diagnostics import parallel_plan
    started = time.monotonic()
    identity, model, prompt, expected, _ = smoke(node, 'A')
    name = identity['model']
    source = DATA/'smoke.jsonl'
    split = read(DATA/'data_manifest.json')['splits']['smoke']
    if split['source'] != 'author_smoke' or checksum(source) != split['sha256']:
        raise ValueError('Changed engineering question')
    question, = rows(source)
    metadata = dict(engineering_only=True, training_updates=0, model=name, node=node, host=socket.gethostname(),
                    device=args.device, command=sys.argv, parity=identity, smoke_sha256=split['sha256'],
                    diagnostics=parallel_plan(), started=datetime.now(timezone.utc).isoformat(),
                    files={p.name: checksum(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))},
                    training=implementation, diagnostic_source=checksum(Path(diagnostics.__file__)))
    record(output/'input.json', metadata)
    initial = load(name, 0, learner=False)
    begin = time.monotonic()
    part, origin = behavior(output, node, identity, initial, prompt, expected, question)
    trace, selected = prepare_trace(name, question, prompt, part, origin)
    record(output/'trace.json', dict(**trace, sites=selected))
    sampled = time.monotonic()-begin
    shared = args.checkpoint is None
    checkpoint = None if shared else restore_engineering(model, args.checkpoint, name, trace)
    weights = tensor_digest(dict(model.named_parameters()))
    if shared and weights != tensor_digest(dict(initial.named_parameters())):
        raise ValueError('Different shared initialization')
    print('PAIR_READY', name, part[2], selected, 'shared', shared, flush=True)
    torch.npu.empty_cache()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    begin = time.monotonic()
    records, vectors, metrics = measure(model, initial, trace, part, selected,
                                        shared=shared, synchronize=torch.npu.synchronize)
    torch.npu.synchronize()
    seconds = time.monotonic()-begin
    peak = torch.npu.max_memory_allocated(0)
    reserved = torch.npu.max_memory_reserved(0)
    if tensor_digest(dict(model.named_parameters())) != weights:
        raise RuntimeError('The fixed learner changed during diagnostics')
    error = validate(records, vectors, selected, part, shared)
    with (output/'positions.npz').open('xb') as handle:
        np.savez_compressed(handle, **vectors)
    record(output/'gradients.json', dict(**metrics, trajectories=records))
    points = [p for row in records for p in row['positions']]
    summary = dict(engineering_only=True, training_updates=0, model=name, shared=shared, checkpoint=checkpoint,
                   fixed_weights=weights, lengths=part[2], parity_and_sampling_s=sampled, measurement_s=seconds,
                   total_s=time.monotonic()-started, peak_bytes=peak, peak_gib=peak/(1 << 30),
                   peak_reserved_gib=reserved/(1 << 30), replay_max_abs=error,
                   sequence_calls=len(metrics['sequence']), intervals=sum(s['gradient_calls'] for s in metrics['sequence']),
                   tim=diagnostics.signal_summary(points),
                   files={p.name: checksum(p) for p in sorted(output.iterdir()) if p.is_file()})
    record(output/'summary.json', summary)
    print('ADAPTED_DIAGNOSTICS', json.dumps(summary, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--checkpoint', nargs='?', const='auto', help='Use the pinned eight-group checkpoint')
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, 'A')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.checkpoint is not None:
        args.checkpoint = checkpoint_path(node, None if args.checkpoint == 'auto' else args.checkpoint)
    output.mkdir()
    try:
        run(output, args, node)
    except BaseException as exc:
        with (output/'failure.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(error=repr(exc), time=datetime.now(timezone.utc).isoformat()), stream)
        raise


if __name__ == '__main__':
    main()
