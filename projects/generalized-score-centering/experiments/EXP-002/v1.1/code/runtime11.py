"""Single-host v1.1 immutable receipts and ordered, full-vocabulary behavior."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


MODEL = 'Qwen3-0.6B'
SEEDS = (2026121401, 2026121402, 2026121403)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def publish(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Receipt mismatch {path}')
        return
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.pending')
    with temp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temp, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f'Conflicting receipt {path}')
    temp.unlink()
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_time():
    deadline = float(os.environ.get('GSC_DEADLINE', 'inf'))
    if time.time() >= deadline:
        raise TimeoutError('Wall clock limit')


def dual():
    return os.environ.get('GSC_LAYOUT') == 'six'


def pair_for(slot):
    if slot not in (0, 1, 2):
        raise ValueError('Invalid seed slot')
    layout = os.environ.get('GSC_LAYOUT', 'four')
    if layout not in ('four', 'six'):
        raise ValueError('Unknown NPU layout')
    return f'{2*slot},{2*slot+1}' if dual() else f'0,{slot+1}'


def budget_event(case, phase, completed, total):
    check_time()
    if 'GSC_ATTEMPT' not in os.environ:
        return
    if not 0 <= completed <= total or total <= 0:
        raise ValueError('Bad stage progress')
    now = time.time()
    deadline = float(os.environ['GSC_DEADLINE'])
    event = dict(seed=Path(case).name, phase=phase, completed=completed, total=total,
                 at=now, remaining_s=deadline-now)
    if 'GSC_TIMINGS' in os.environ:
        cost = json.loads(os.environ['GSC_TIMINGS'])
        per_unit = dict(train=cost['step'], cal=cost['group'], hold=cost['group'],
                        initial=cost['detailed'], eval=cost['evaluation']/64)
        estimate = (total-completed) * per_unit[phase]
        if phase in ('hold', 'cal'):
            estimate += max(0,8-completed)*(cost['detailed']-cost['group']) + max(0,2-completed)*cost['repeat']
        event['phase_estimate_s'] = estimate
    path = Path(os.environ['GSC_ATTEMPT']) / f'budget_{event["seed"]}.jsonl'
    with path.open('a') as stream:
        print(json.dumps(event), file=stream)


def release_sampler(model):
    # Captured graphs must be destroyed with the owning NPU context current.
    import gc
    import torch
    if next(model.parameters()).device.type != 'npu':
        return
    import fused_rollout
    import graph_sampling
    with torch.npu.device(next(model.parameters()).device.index):
        torch.npu.synchronize()
        for module in (fused_rollout, graph_sampling):
            with module._creation:
                module._sessions.pop(model, None)
        gc.collect()


def draw(sampler, tokenizer, valid, row, prompt, seed, purpose):
    import linked_sampling
    from policy import seed_for
    from probe_paired_step import scoped
    from training import rollout
    import torch
    check_time()
    if seed not in SEEDS or purpose not in ('train', 'probe', 'eval'):
        raise ValueError('Unexpected RNG key')
    def versioned(*args):
        return seed_for('v1.0', *args)
    states = []

    class GeneratorTap:
        # Private stream_four bindings retain the actual native NPU Generator objects.
        def Generator(self, **kwargs):
            g = torch.Generator(**kwargs)
            states.append({'generator': g, 'draws': 0})
            return g

        def multinomial(self, q, *, num_samples, generator):
            for item in states:
                if item['generator'] is generator:
                    if item['draws'] == 0:
                        item['start'] = generator.get_state().cpu().numpy().tobytes().hex()
                    item['draws'] += 1
                    return torch.multinomial(q, num_samples=num_samples, generator=generator)
            raise ValueError('Use of unregistered generator')

        def __getattr__(self, name):
            return getattr(torch, name)

    tap = GeneratorTap()
    first_token = scoped(linked_sampling.sample, torch=tap)
    streaming = scoped(linked_sampling.stream_four, torch=tap, sample=first_token)
    generate = scoped(linked_sampling.generate, seed_for=versioned, stream_four=streaming)
    stats = {}
    def sample(*args, **kwargs):
        return generate(*args, mode='verl', statistics=stats, **kwargs)
    trace, parts = rollout(sampler, tokenizer, valid, row, prompt, 2, seed, purpose, sample_group=sample)
    if not stats.get('verl_offload') or len(parts) != 4 or len(trace['outcomes']) != 8:
        raise RuntimeError('Unexpected behavior path')
    proof = []
    for index, (ids, raw, lengths) in enumerate(parts):
        if raw.requires_grad or raw.device.type != 'cpu' or raw.dtype != torch.float32:
            raise ValueError('Detached FP32 CPU rows required')
        source = raw.clone()
        for lane, length in enumerate(lengths):
            original = source[:length, lane].contiguous().numpy()
            if hashlib.sha256(memoryview(original).cast('B')).hexdigest() != trace['outcomes'][2*index+lane]['q_sha256']:
                raise ValueError('Original sampler evidence mismatch')
        if purpose in ('probe', 'train'):
            raw.raw_rows = source
        errors, residuals = [], []
        for block in raw.split(16):
            reference = block.double()
            totals = reference.sum(-1, keepdim=True)
            reference.div_(totals)
            block.copy_(reference)
            errors.extend((totals.squeeze(-1)-1).tolist())
            residuals.extend((reference-block).abs().amax(-1).tolist())
        if not max(abs(x) for pair in errors for x in pair) <= 2e-6:
            raise ValueError('Invalid multinomial row sum')
        proof.append(dict(lengths=lengths, shape=list(source.shape), normalization_error=errors,
                          rounding_error=residuals,
                          raw_sha256=hashlib.sha256(memoryview(source.numpy()).cast('B')).hexdigest(),
                          effective_sha256=hashlib.sha256(memoryview(raw.numpy()).cast('B')).hexdigest()))
    trace['normalization'] = proof
    for item, seed_key, part in zip(states, trace['seeds'], proof, strict=True):
        generator = item.pop('generator')
        if generator.initial_seed() != seed_key or item['draws'] != 16*((max(part['lengths']) + 15)//16):
            raise ValueError('Random stream changed')
        item.update(device=str(generator.device), seed=seed_key,
                    end=generator.get_state().cpu().numpy().tobytes().hex())
    trace['rng'] = dict(torch=str(torch.__version__), streams=states)
    return trace, parts
