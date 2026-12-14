"""Single-host EXP-002 engineering controls for cached diagnostics and overlapped evaluation.

Deploy this file beside probe_evaluation_overlap.py. Run once per seed with a
fresh output path and device pairs 0 1, 0 2, 0 3 for seeds 2026121102..104.

    python -Bu single_diagnostics.py NEW_DIR --model 1.7B --seed 2026121102 --devices 0 1
    python -Bu single_diagnostics.py OTHER_DIR --model 0.6B --seed 2026121102 --devices 0 1

The command only replays one author_smoke microbatch from a verified engineering
SGD checkpoint. The training entry can call evaluate() for complete conditions.
"""
import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path
import socket
import sys
from threading import Event, Lock
from time import perf_counter
from unittest.mock import patch

import probe_evaluation_overlap as probe

RELEASE = Path('/root/work/hajimi2026/releases/gsc06-formal-0fef241')
RELEASE_SHA256 = 'f024f531e570400b9e8fd19ee4a45be27d79a9676ff00128b8a9ee15105c12eb'


@contextmanager
def evaluation_lane(learner, replica, tokenizer, valid, seed, questions, prompts):
    """Overlap one immutable evaluation snapshot with the normal diagnostic loop.

    Enter inside parallel_diagnostics.prefetch. Keep a single decode in flight on
    device 0 per seed. The learner (device 1) continues its full VJPs. The host
    keeps only the small evaluation traces, releasing each group's q immediately.
    """
    from fused_rollout import _Session
    import parallel_diagnostics as parallel
    if len(questions) != len(prompts) or not questions:
        raise ValueError('Incomplete ordered evaluation set')
    probe.copy_weights(learner, replica)
    generate = parallel.fused_group
    signature = _Session.parameters(learner)
    copy_signature = _Session.parameters(replica)
    device_lock = Lock()
    cancelled = Event()
    diagnostic_idle = Event()
    cursor = 0

    def evaluate_all():
        traces = []
        for question, prompt in zip(questions, prompts, strict=True):
            if cancelled.is_set():
                raise CancelledError()
            record, = probe.evaluation(replica, tokenizer, valid, question, prompt, [seed])
            traces.append(record['trace'])
        if _Session.parameters(replica) != copy_signature:
            raise RuntimeError('Evaluation snapshot changed between groups')
        return traces

    def draw(model, tok, allowed, row, prompt, width, base, purpose):
        nonlocal cursor
        args = model, tok, allowed, row, prompt, width, base, purpose
        if purpose == 'diagnostic':
            # One ordered prefetch worker. Stop the replica from reacquiring the
            # device while a diagnostic is queued, including the very first one.
            diagnostic_idle.clear()
            try:
                with device_lock:
                    if cancelled.is_set():
                        raise CancelledError()
                    if future.done():
                        future.result()
                    return generate(*args)
            except BaseException:
                cancelled.set()
                raise
            finally:
                diagnostic_idle.set()
        if model is replica and purpose == 'evaluation':
            diagnostic_idle.wait()
            with device_lock:
                if cancelled.is_set():
                    raise CancelledError()
                return generate(*args)
        # parallel.prefetch validated completion of the diagnostic order and
        # the evaluation policy before forwarding this learner request.
        if (purpose != 'evaluation' or model is not learner or _Session.parameters(model) != signature
                or tok is not tokenizer or allowed is not valid or width != 2 or base != seed
                or cursor >= len(questions) or (row, prompt) != (questions[cursor], prompts[cursor])):
            raise RuntimeError('Mismatched evaluation request or policy')
        diagnostic_idle.set()
        trace = future.result()[cursor]
        cursor += 1
        # diagnostics.condition consumes only the trace and immediately drops parts.
        return trace, []

    with patch.object(parallel, 'fused_group', draw), ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(evaluate_all)
        try:
            yield
            if cursor != len(questions):
                raise RuntimeError('Incomplete evaluation schedule')
            future.result()
        finally:
            # Signal before the executor joins. An in-flight decode can finish,
            # but a secondary worker error must never mask the foreground failure.
            cancelled.set()
            diagnostic_idle.set()
            future.cancel()


def load_replica(name, learner):
    import torch
    from policy import load
    device = next(learner.parameters()).device
    try:
        return load(name, 0, learner=False)
    finally:
        if device.type == 'npu':
            torch.npu.set_device(device.index)


def evaluate(case, sampler, tokenizer, valid, config, checkpoints, *, overlap=None):
    """Run the original condition writer with one bounded cache per seed and initial model."""
    import diagnostics
    from frozen_logits import FrozenLogits
    import parallel_diagnostics as parallel
    from policy import MODELS
    if config['model'] not in MODELS or config['width'] != 2:
        raise ValueError('Expected a width-two Qwen3 condition')
    if overlap is None:
        overlap = config['model'] == MODELS[1]
    original = diagnostics.condition
    cache = replica = None

    def condition(folder, label, model, initial, behavior, tok, allowed, cfg, test, prompts):
        nonlocal cache, replica
        arguments = (folder, label, model, initial, behavior, tok, allowed, cfg, test, prompts)
        if (folder/'verification'/label/'summary.json').exists():
            return original(*arguments)
        if cfg['model'] == MODELS[0]:
            if cache is None:
                cache = FrozenLogits(initial)
            cache.check(initial)
        with parallel.kernels(cache=cache), parallel.prefetch(behavior, tok, allowed, cfg, test, prompts):
            if overlap:
                if replica is None:
                    replica = load_replica(cfg['model'], model)
                with evaluation_lane(model, replica, tok, allowed, cfg['seed'], test[:64], prompts[:64]):
                    result = original(*arguments)
            else:
                result = original(*arguments)
        if cache is not None:
            print('SINGLE_DIAGNOSTICS', label, cache.hits, cache.misses, cache.size, flush=True)
        return result

    with patch.object(diagnostics, 'condition', condition):
        return diagnostics.evaluate(case, sampler, tokenizer, valid, config, checkpoints)


def select_pair(pairs):
    """Use the shortest complete unequal-length pair, breaking ties by position."""
    candidates = [(max(lengths), i) for i, (_, _, lengths) in enumerate(pairs)
                  if len(lengths) == 2 and min(lengths) >= 8 and lengths[0] != lengths[1]]
    if len(pairs) != 4 or not candidates:
        raise ValueError('Expected four smoke pairs including one with distinct lengths')
    return min(candidates)[1]


def smoke_pair(name, seed, folder, sampler):
    import torch
    from build_data import rows, sha
    from fused_rollout import generate
    from policy import DATA
    from probe_adapted_diagnostics import prepare_trace
    from probe_fused_rollout import evidence
    from transformers import AutoTokenizer
    from verify_inputs import MANIFESTS
    for file in ('weights.json', 'data_manifest.json', name+'.json'):
        if sha(DATA/file) != MANIFESTS[file]:
            raise RuntimeError('Changed engineering input manifest')
    question_file, prompt_file = DATA/'smoke.jsonl', DATA/f'{name}_smoke.jsonl'
    smoke = probe.read(DATA/'data_manifest.json')['splits']['smoke']
    rendered = probe.read(DATA/(name+'.json'))['splits']['smoke']
    if (smoke['source'] != 'author_smoke' or sha(question_file) != smoke['sha256']
            or sha(prompt_file) != rendered['sha256']):
        raise RuntimeError('Changed engineering question or prompt')
    question, = rows(question_file)
    prompt, = rows(prompt_file)
    tokenizer = AutoTokenizer.from_pretrained(probe.read(DATA/'weights.json')[name]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    index = probe.SEEDS.index(seed)
    result = generate(sampler, tokenizer, valid, prompt, question, 2, seed=seed, purpose='training')
    if evidence(result) != probe.read(folder/f'group_{index}.json'):
        raise RuntimeError('Changed smoke tokens, q, rewards or advantages')
    selected = select_pair(result[1])
    part = result[1][selected]
    origin = dict(seed=seed, offset=selected*2, sample_seed=result[2][selected], source='author_smoke')
    inputs = torch.tensor([prompt]*2)
    trace, sites = prepare_trace(name, question, inputs, part, origin)
    return question, tokenizer, valid, trace, part, sites


def restore(model, folder, name, trace, arm):
    from probe_adapted_diagnostics import engineering_checkpoint, restore_engineering, validate_step
    from recovery_gate import TrialLearner, tensor_digest
    if arm == 'A':
        return restore_engineering(model, folder, name, trace)
    if arm != 'B' or name != 'Qwen3-0.6B':
        raise ValueError('Unexpected engineering arm')
    _, metadata = engineering_checkpoint(folder, name, trace)
    summary = probe.read(folder/'summary.json')
    entry = probe.read(folder/'update_B.json')
    validate_step(entry['step'], summary['counts'])
    if (entry != summary['arms']['B'] or entry['restore_check_s'] <= 0 or (folder/'B.pt').is_symlink()
            or (folder/'update_B.json').is_symlink()):
        raise RuntimeError('Incomplete B checkpoint witness')
    learner = TrialLearner(model)
    learner.restore(folder/'B.pt', entry['checkpoint_sha256'], dict(metadata, arm='B'))
    if (tensor_digest(learner.master) != entry['master']
            or tensor_digest(dict(model.named_parameters())) != entry['projected']):
        raise RuntimeError('Changed B master or projected parameters')
    return dict(arm=arm, step=1, checkpoint_sha256=entry['checkpoint_sha256'], projected=entry['projected'],
                summary_sha256=probe.file_hash(folder/'summary.json'), update=entry['step'])


def measure(model, initial, trace, part, sites, cache):
    """Keep the existing VJP coverage and FP32 q checks in the reference probe."""
    import parallel_diagnostics as parallel
    with patch.object(parallel, 'kernels', partial(parallel.kernels, cache=cache)):
        return probe.diagnostic(model, initial, trace, part, sites, False)


def warmup(learner, initial, trace, part):
    import accelerated_learner
    import paired_distributions
    import torch
    torch.npu.set_device(1)
    prefix = torch.tensor([trace['prompt']]*2, device='npu:1')
    ids, q = part[0][:8].to('npu:1'), part[1][:8].to('npu:1')
    outputs = accelerated_learner.replay(learner, prefix, ids, q, None, 'B', trace=True)
    paired_distributions.distributions(initial, learner, prefix, ids, q, outputs, [(7, 0)], False)
    torch.npu.synchronize(1)


def run(output, args):
    import torch
    from frozen_logits import FrozenLogits
    from parallel_sampling import GATE
    from policy import MODELS, load
    from probe_adapted_diagnostics import checkpoint_path
    from recovery_gate import tensor_digest
    started = perf_counter()
    node = ('0.6B', '1.7B').index(args.model)
    name = MODELS[node]
    folder = checkpoint_path(node)
    os.chdir(GATE/f'node_{node}')
    sampler = load(name, 0, learner=False)
    question, tokenizer, valid, trace, part, sites = smoke_pair(name, args.seed, folder, sampler)
    probe.save(output/'trace.json', dict(**trace, sites=sites))
    learner = load(name, 1)
    initial = load(name, 1, learner=False)
    pin = tensor_digest(dict(initial.named_parameters()))
    if pin != tensor_digest(dict(sampler.named_parameters())):
        raise ValueError('Changed initial model')
    cache = FrozenLogits(initial)
    overlap = node == 1
    meta = dict(engineering_only=True, model=name, seed=args.seed, host=socket.gethostname(),
                devices=args.devices, split='author_smoke', initial=pin, training_updates=0,
                release_sha256=RELEASE_SHA256, command=sys.argv, lengths=part[2],
                script_sha256=probe.file_hash(Path(__file__).resolve()),
                overlap_sha256=probe.file_hash(Path(probe.__file__)),
                comparison='evaluation_overlap' if overlap else 'cross_arm_cache')
    probe.save(output/'input.json', meta)
    print('PAIR_READY', name, args.seed, part[2], flush=True)
    comparisons = []
    for arm in (('A',) if overlap else ('A', 'B')):
        checkpoint = restore(learner, folder, name, trace, arm)
        probe.save(output/f'checkpoint_{arm}.json', checkpoint)
        warmup(learner, initial, trace, part)

        def eval_group(model):
            return probe.evaluation(model, tokenizer, valid, question, trace['prompt'], [args.seed])

        if overlap:
            loaded = probe.timed(lambda: load_replica(name, learner))
            replica = loaded.value
            copied = probe.timed(lambda: probe.copy_weights(learner, replica))
            if copied.value != checkpoint['projected']:
                raise RuntimeError('Wrong evaluation weights')
            reference = probe.timed(lambda: eval_group(learner))
            warm = probe.timed(lambda: eval_group(replica))
            torch.npu.set_device(1)
            if reference.value != warm.value:
                raise RuntimeError('Replica evaluation mismatch on capture')
            meta.update(replica_load_s=loaded.seconds, replica_copy_and_check_s=copied.seconds,
                        learner_eval_warmup_s=reference.seconds, replica_eval_warmup_s=warm.seconds)
        for trial in range(args.repeats):
            results = {}
            for mode in (('reference', 'candidate') if trial%2 == 0 else ('candidate', 'reference')):
                candidate = mode == 'candidate'
                active_cache = cache if candidate and not overlap else None
                for device in (0, 1):
                    torch.npu.reset_peak_memory_stats(device)

                def diagnostic():
                    return measure(learner, initial, trace, part, sites, active_cache)

                if overlap:
                    model = replica if candidate else learner
                    result = probe.overlap(diagnostic, lambda: eval_group(model), concurrent=candidate)
                    if result['evaluations'] != reference.value:
                        raise RuntimeError('Changed evaluation trace at fixed policy')
                else:
                    elapsed = probe.timed(diagnostic)
                    result = dict(diagnostic=elapsed.value, evaluations=[], timing=dict(wall_s=elapsed.seconds))
                peaks = [torch.npu.max_memory_allocated(index) for index in (0, 1)]
                result.update(peak_bytes=peaks, cache_hits=cache.hits, cache_misses=cache.misses,
                              cache_bytes=cache.size)
                probe.save(output/f'{arm}_{trial}_{mode}.json', result)
                results[mode] = result
                print('DIAGNOSTIC_MODE', arm, trial, mode, result['timing'], peaks, flush=True)
            baseline, candidate = results['reference'], results['candidate']
            comparison = probe.compare(baseline, candidate)
            if overlap and candidate['timing']['overlap_s'] <= 0:
                raise RuntimeError('Concurrent work did not overlap')
            comparison.update(arm=arm, trial=trial, baseline_s=baseline['timing']['wall_s'],
                              candidate_s=candidate['timing']['wall_s'], cache_hits=cache.hits,
                              cache_misses=cache.misses, cache_bytes=cache.size)
            comparisons.append(comparison)
            print('SINGLE_COMPARISON', comparison, flush=True)
        if tensor_digest(dict(learner.named_parameters())) != checkpoint['projected']:
            raise RuntimeError('Changed learner during diagnostic')
        if overlap and tensor_digest(dict(replica.named_parameters())) != checkpoint['projected']:
            raise RuntimeError('Changed evaluation replica')
    if not overlap and (cache.misses != 1 or cache.hits != 2*args.repeats-1 or not cache.size):
        raise RuntimeError('Expected one cold build and reuse across A and B')
    if any(tensor_digest(dict(model.named_parameters())) != pin for model in (sampler, initial)):
        raise RuntimeError('Changed initial policy or sampler')
    probe.save(output/'summary.json', dict(**meta, comparisons=comparisons, elapsed_s=perf_counter()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', required=True, choices=('0.6B', '1.7B'))
    parser.add_argument('--seed', required=True, type=int, choices=probe.SEEDS)
    parser.add_argument('--devices', nargs=2, type=int, choices=range(4), required=True)
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--release', type=Path, default=RELEASE)
    args = parser.parse_args()
    pair = ','.join(map(str, args.devices))
    if len(set(args.devices)) != 2 or os.environ.get('EXP002_PAIR', pair) != pair:
        parser.error('Expected one distinct sampler and learner device')
    output = args.output.resolve()
    release = args.release.resolve()
    if probe.file_hash(release/'release.json') != RELEASE_SHA256:
        raise ValueError('Expected frozen release 0fef241')
    for member, pin in probe.read(release/'release.json')['files'].items():
        if probe.file_hash(release/member) != pin:
            raise RuntimeError(f'Changed release file {member}')
    sys.path.insert(0, str(release/'code'))
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair, OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    output.mkdir()
    try:
        run(output, args)
    except BaseException as error:
        probe.save(output/'failure.json', dict(error=repr(error)))
        raise


if __name__ == '__main__':
    main()
