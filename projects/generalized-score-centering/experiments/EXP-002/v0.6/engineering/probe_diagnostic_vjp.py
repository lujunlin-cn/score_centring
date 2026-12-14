"""Full-parameter diagnostic comparison on the archived author_smoke parity trace.

Use the original measure_part for both paths. The four sequence VJPs and one
local VJP are compared elementwise on the host. Inputs extend to the selected
stress-test length as in g02, including positions after any EOS. No grading,
parameter updates, or training/confirmation/diagnostic questions are used.
"""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import math
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import GATE, bind, checksum, smoke
from probe_block_grad import distances


TOLERANCE = 0.015625
SEQUENCES = ('raw_0', 'centered_0', 'raw_1', 'centered_1')


def host_vector(named, values, *, sequence):
    import torch
    result = {}
    for (name, param), value in zip(named, values, strict=True):
        dtype = torch.float32 if sequence else param.dtype
        if value is None or value.shape != param.shape or value.dtype != dtype or value.device != param.device:
            raise ValueError(f'Missing parameter or invalid VJP layout at {name}')
        if name in result or not param.requires_grad:
            raise ValueError(f'Duplicate or frozen learner parameter {name}')
        result[name] = value.detach().cpu().float()
    if not result:
        raise ValueError('Empty VJP')
    return result


def array_hash(array):
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


class Comparison:
    def __init__(self, model, directory):
        self.named = tuple(model.named_parameters())
        self.elements = sum(p.numel() for _, p in self.named)
        self.directory = directory
        self.saved = {}
        self.results = {}

    def compare(self, key, expected, actual):
        from build_data import record
        from recovery_gate import tensor_digest
        delta, details = distances(expected, actual)
        if delta['elements'] != self.elements or delta['tensors'] != len(self.named):
            raise RuntimeError('Incomplete VJP comparison')
        entry = dict(delta=delta, reference_sha256=tensor_digest(expected), candidate_sha256=tensor_digest(actual),
                     within_tolerance=delta['rel_l2'] <= TOLERANCE)
        record(self.directory/f'{key}.json', dict(**entry, by_tensor=details))
        self.results[key] = entry
        print('COMPARE', key, delta['rel_l2'], delta['max_abs'], delta['bit_changes'],
              entry['within_tolerance'], flush=True)

    def receive(self, key, values, candidate):
        host = host_vector(self.named, values, sequence=key in SEQUENCES)
        if candidate:
            self.compare(key, self.saved.pop(key), host)
        else:
            if key in self.saved:
                raise ValueError(f'Duplicate VJP {key}')
            self.saved[key] = host
        return host

    def finish(self):
        expected = {*SEQUENCES, 'local', 'reference_repeat', 'candidate_repeat'}
        if self.saved or set(self.results) != expected:
            raise RuntimeError(f'Incomplete full-vector evidence {sorted(self.results)}')
        return all(value['within_tolerance'] for value in self.results.values())


def compare_records(baseline, candidate):
    if len(baseline) != 2 or len(candidate) != 2:
        raise RuntimeError('Expected two complete response records')
    varying = {'raw_full_energy', 'full_energy', 'paired_energy_delta', 'positions', 'local_energy_ht',
               'cross_energy_ht', 'cross_over_local'}
    for a, b in zip(baseline, candidate, strict=True):
        if set(a) != set(b) or any(a[k] != b[k] for k in a if k not in varying):
            raise RuntimeError('Response metrics or coverage changed at fixed weights')
    left, = baseline[0]['positions']
    right, = candidate[0]['positions']
    if set(left) != set(right):
        raise RuntimeError('Conditional metric set changed')
    exact = {'position', 'ht_weight', 'weight_sum', 'raw_logit_norm', 'centered_logit_norm',
             'numerical_logit_norm', 'policy_logit_norm', 'replay_logit_norm'}
    delta = {}
    for key, x in left.items():
        y = right[key]
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f'Nonfinite conditional statistic {key}')
        if key in exact and x != y:
            raise RuntimeError(f'Changed probability statistic at {key}')
        delta[key] = dict(reference=x, candidate=y, abs_error=abs(y-x),
                          relative_error=abs((y-x)/x) if x else None)
    return delta


def measure(model, initial, prompt, ids, q, position, comparison, candidate):
    import torch
    import diagnostics as diag
    import fast_diagnostics as fast
    from accelerated_learner import replay as accelerated
    from build_data import record
    from kv_replay import prefix_replay
    from policy import probabilities

    label = 'candidate' if candidate else 'reference'
    device = next(model.parameters()).device
    has_npu = device.type == 'npu'
    timings = {}
    raw_sequence = diag.sequence_gradient
    local_module = fast if candidate else diag
    inner = local_module.inner
    point = local_module.local_point
    distribution = local_module.distributions
    replay = accelerated if candidate else prefix_replay
    seen = []
    captured = {}

    def timed(key, fn, *args, **kwargs):
        if key in timings:
            raise RuntimeError(f'Duplicate timing {key}')
        if has_npu:
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(device.index)
        start = time.monotonic()
        result = fn(*args, **kwargs)
        if has_npu:
            torch.npu.synchronize()
        elapsed = time.monotonic()-start
        peak = torch.npu.max_memory_allocated(device.index) if has_npu else None
        timings[key] = dict(seconds=elapsed, peak_bytes=peak)
        print(label, key, elapsed, peak, flush=True)
        return result

    def trace_replay(*args, **kwargs):
        outputs = timed('replay', replay, *args, **kwargs)
        with torch.no_grad():
            actual = torch.stack([probabilities(z) for _, z in outputs]).cpu()
            if not torch.equal(actual.view(torch.int32), q.view(torch.int32)):
                raise ValueError('Replayed q disagrees with actual sampler rows')
            captured['scores'] = torch.stack([score for score, _ in outputs]).cpu().tolist()
        return outputs

    def compare_sequence(scores, params):
        key = SEQUENCES[len(seen)]
        if len(scores) != len(ids):
            raise ValueError('Incomplete per-token sequence objective')
        vector = timed(key, raw_sequence, scores, params)
        seen.append(key)
        comparison.receive(key, vector, candidate)
        return vector

    def compare_site(logits, weights, p0, p, params, step, weight, scalar, repeat):
        if (step, weight) != position or 'site' in captured:
            raise ValueError('Unexpected or duplicate HT site')

        def capture_inner(a, b):
            # Both local_point implementations first take <local,local>.
            if 'site' not in captured:
                if a is not b:
                    raise RuntimeError('Missing local score VJP')
                captured['site'] = a
            return inner(a, b)

        with patch.object(local_module, 'inner', capture_inner):
            result = timed('conditional', point, logits, weights, p0, p, params, step, weight, scalar, repeat)
        local = comparison.receive('local', captured.pop('site'), candidate)
        captured['site'] = True
        repeated = timed('repeat', torch.autograd.grad, scalar, params, retain_graph=True)
        comparison.compare(label+'_repeat', local, host_vector(comparison.named, repeated, sequence=False))
        return result

    # Only the engineering HT point on lane 0 is used. No illustrative reward
    # or reward-weighted sum is introduced into this ungraded stress trace.
    trace = dict(prompt=prompt, rewards=[None, None])
    part = (ids, q, [len(ids), len(ids)])
    totals = [torch.zeros_like(param, dtype=torch.float32) for _, param in comparison.named]
    start = time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(patch.object(diag, 'replay', trace_replay))
        stack.enter_context(patch.object(diag, 'distributions',
                                         lambda *a: timed('distributions', distribution, *a)))
        stack.enter_context(patch.object(diag, 'sequence_gradient', compare_sequence))
        stack.enter_context(patch.object(diag, 'local_point', compare_site))
        records, arrays = diag.measure_part(model, initial, trace, part, 0, [[position], []], totals, None, True)
    if seen != list(SEQUENCES) or captured.get('site') is not True:
        raise RuntimeError('Diagnostic did not visit each sequence and the HT point')
    expected = {f'0_{position[0]}_{k}' for k in ('q', 'p0', 'p', 'repeat')}
    if set(arrays) != expected:
        raise RuntimeError('Missing conditional probabilities')
    result = dict(records=records, array_sha256={key: array_hash(value) for key, value in arrays.items()},
                  centered_scores=captured['scores'], timings=timings, wall_s=time.monotonic()-start,
                  measured_s=math.fsum(v['seconds'] for v in timings.values()),
                  peak_bytes=max(v['peak_bytes'] for v in timings.values()) if has_npu else None)
    record(comparison.directory/f'{label}.json', result)
    return result


def paired(model, initial, prompt, ids, q, position, output):
    import torch
    from build_data import record
    comparison = Comparison(model, output)
    baseline = measure(model, initial, prompt, ids, q, position, comparison, False)
    gc.collect()
    if ids.device.type == 'npu' or next(model.parameters()).device.type == 'npu':
        torch.npu.empty_cache()
    candidate = measure(model, initial, prompt, ids, q, position, comparison, True)
    if baseline['array_sha256'] != candidate['array_sha256'] or baseline['centered_scores'] != candidate['centered_scores']:
        raise ValueError('Changed centered score or HT probabilities')
    conditional = compare_records(baseline['records'], candidate['records'])
    within = comparison.finish()
    result = dict(engineering_only=True, conditional=conditional, vectors=comparison.results,
                  relative_l2_limit=TOLERANCE, within_tolerance=within,
                  speedup=baseline['measured_s']/candidate['measured_s'],
                  repeated_exact=all(comparison.results[f'{k}_repeat']['delta']['bit_changes'] == 0
                                     for k in ('reference', 'candidate')))
    record(output/'comparison.json', result)
    print('PAIRED_VJP', within, result['repeated_exact'], result['speedup'], flush=True)
    if not within:
        raise RuntimeError('Full parameter VJP disagreement exceeds 0.015625')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--length', type=int, default=32, choices=(3, 8, 32, 128, 512, 1024))
    parser.add_argument('--device', type=int, required=True, choices=(2, 3))
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, 'A')
    output.mkdir()
    import torch
    import accelerated_learner
    import fast_diagnostics
    import diagnostics
    from build_data import record, rows
    from parallel_sampling import hashes, replay
    from policy import DATA, load, seed_for

    identity, model, prompt, tokens, _ = smoke(node, 'A')
    name = identity['model']
    parity = GATE / 'parity/merged'
    if args.length < 32:
        digest = json.loads((parity/f'{name}_2.json').read_bytes())['short_q'][str(args.length)]
    else:
        digest, = [row['q_sha256'] for row in json.loads((parity/'summary.json').read_bytes())
                   if (row['model'], row['batch'], row['length']) == (name, 2, args.length)]
    questions = DATA/'smoke.jsonl'
    if checksum(questions) != json.loads((DATA/'data_manifest.json').read_bytes())['splits']['smoke']['sha256']:
        raise ValueError('Changed author_smoke source')
    question, = rows(questions)
    position_seed = seed_for(2026121102, 'positions', question['semantic_id'], 0)
    position = diagnostics.positions(args.length, position_seed)[-1]
    modules = ('probe_block_reference', 'probe_block_grad', 'diagnostics', 'fast_diagnostics', 'accelerated_learner',
               'block_replay', 'exact_forward', 'gradient_variants', 'ordered_attention', 'input_shapes',
               'kv_replay', 'parallel_sampling', 'graph_sampling', 'objective', 'policy', 'triton_projection')
    files = [Path(__file__), *(Path(sys.modules[key].__file__) for key in modules if key in sys.modules)]
    if node == 0:
        files.extend(Path(accelerated_learner.__file__).with_name(name)
                     for name in ('triton_weight.py', 'triton_weight_kernel.py'))
    record(output/'input.json', dict(engineering_only=True, host=socket.gethostname(), device=args.device,
           model=name, source=identity, length=args.length, q_sha256=digest, position_seed=position_seed,
           position=position, command=sys.argv, code={p.name: checksum(p) for p in files},
           parameters=sum(p.numel() for p in model.parameters()), tensors=len(tuple(model.parameters()))))
    initial = load(name, 0, learner=False)
    with torch.no_grad():
        ids, q = replay(initial, prompt, identity['seed'], args.length)
    if not torch.equal(ids, tokens[:args.length, :, 0].cpu()) or hashes(ids, q)[args.length] != digest:
        raise ValueError('Changed multinomial draw or full FP32 q')
    print('INPUT_VERIFIED', name, args.length, position, digest, flush=True)
    paired(model, initial, prompt[0].cpu().tolist(), ids.unsqueeze(-1), q, position, output)


if __name__ == '__main__':
    main()
