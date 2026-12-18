"""Single-arm storage and offline checks of Qwen3-1.7B engineering updates."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import re

from checkpoints import Checkpoints, digest, read, regular
from policy_storage import Policy


SMOKE_ID = 'c298e763907d74b338ff2052e76187485454529a6274454c3971f7d9f3283296'
SEEDS = (2026121401, 2026121402, 2026121403)
PAIRS = ('0,1', '2,3', '4,5')
HASH = re.compile('[a-f0-9]{64}')


class ArmPolicy(Policy):
    @property
    def pair_bytes(self):
        # EXP-003's write_budget uses this property and also reserves metadata space.
        return 4 * self.parameters

    def identity(self):
        return dict(super().identity(), schema='exp002-arm17-v1', arms=['A'])


def single_layout(folder, policy):
    from learner_state import layout_rank
    path = folder / 'A_000.pt'
    regular(path)
    tensors = layout_rank(path, 'A', 0)
    if sum(math.prod(shape) for shape in tensors.values()) != policy.parameters:
        raise ValueError('Incomplete A parameter layout')
    # The same one-shard, tied-weight layout is independently computed by EXP-003.
    return digest([list(tensors.items())])


class ArmStore(Checkpoints):
    """Use the existing atomic history, retention policy and save/load routines."""

    def __init__(self, root, policy):
        if not isinstance(policy, ArmPolicy) or policy.ranks != 1 or policy.model != '1.7B':
            raise ValueError('Expected one Qwen3-1.7B A shard')
        super().__init__(root, policy)
        self.case = self.root / 'seeds' / str(policy.seed)
        self.steps = self.case / 'steps'
        self.shards = ['A_000.pt']

    @contextmanager
    def stage(self, step, trace):
        from probe_paired_step import scoped
        if set(trace['updates']) != {'A'}:
            raise ValueError('Expected only arm A')
        # The original transaction hardcodes its two-arm layout checker. Bind
        # one private copy to single_layout, leaving the original globals intact.
        transaction = scoped(Checkpoints.stage.__wrapped__, shard_layout=single_layout)
        with contextmanager(transaction)(self, step, trace) as folder:
            yield folder


def store_for(root, identity, slot):
    policy = ArmPolicy.for_model('1.7B', identity['run_id'], SEEDS[slot],
                                 digest(identity), milestones=(2,))
    return ArmStore(root / 'restarted', policy)


def trace_digest(value):
    """Use runtime11's exact UTF-8 representation, including generated Unicode."""
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return sha256(data.encode('utf-8')).hexdigest()


def zero_gradient_digest(master):
    """Hash the implicit zero FP32 gradient in tensor_digest order, one block at a time."""
    chunk = bytes(1 << 20)
    result = sha256()
    for name, tensor in master.items():
        result.update(name.encode())
        blocks, tail = divmod(4 * tensor.numel(), len(chunk))
        for _ in range(blocks):
            result.update(chunk)
        result.update(chunk[:tail])
    return result.hexdigest()


def audit_group(trace, seed, position, prompt_sha256):
    sid = digest([SMOKE_ID, 'smoke', position])
    seeds = [int(digest(['v1.0', seed, 'train', sid, j])[:16], 16) & ((1 << 63) - 1)
             for j in range(0, 8, 2)]
    if (trace['step'] != 1 + position // 8 or trace['position'] != position
            or trace['semantic_id'] != sid or digest(trace['prompt']) != prompt_sha256
            or trace['seeds'] != seeds or trace['width'] != 2 or not 0 <= trace['row_error'] <= 2e-6):
        raise ValueError('Changed engineering task, stream or probability')
    outcomes = trace['outcomes']
    rewards = [item['reward'] for item in outcomes]
    lengths = [len(item['tokens']) for item in outcomes]
    if (len(outcomes) != 8 or trace['rewards'] != rewards or not set(rewards) <= {0, 1}
            or trace['advantages'] != [2 * (r - sum(rewards) / 8) for r in rewards]
            or trace['valid_tokens'] != sum(lengths)
            or trace['q_sha256'] != digest([item['q_sha256'] for item in outcomes])):
        raise ValueError('Invalid engineering rewards, advantages or token denominator')
    for item in outcomes:
        tokens = item['tokens']
        if (not 1 <= len(tokens) <= 1024 or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
                or 151645 in tokens[:-1] or (len(tokens) < 1024 and tokens[-1] != 151645)
                or item['token_sha256'] != digest(tokens) or not HASH.fullmatch(item['q_sha256'])):
            raise ValueError('Inconsistent EOS, vocabulary or token/probability receipt')
    streams = trace['rng']['streams']
    for index, (key, stream, part) in enumerate(zip(seeds, streams, trace['normalization'], strict=True)):
        active = lengths[2 * index:2 * index + 2]
        if (stream['seed'] != key or stream['device'] != 'npu:0' or stream['start'] == stream['end']
                or stream['draws'] != 16 * ((max(active) + 15) // 16)
                or part['lengths'] != active or part['shape'] != [max(active), 2, 151936]
                or not HASH.fullmatch(part['effective_sha256']) or not HASH.fullmatch(part['raw_sha256'])):
            raise ValueError('Changed generator state or probability evidence')
        errors = part['normalization_error']
        if len(errors) != max(active) or any(len(row) != 2 or not all(abs(e) <= 2e-6 for e in row)
                                            for row in errors):
            raise ValueError('Invalid raw probability row')


def audit_step(record, seed, step, prompt_sha256, streak):
    """Recompute all group statistics and the comparable, untimed step signature."""
    groups = record['groups']
    if (record['step'] != step or record['seed'] != seed or len(groups) != 8
            or set(record['updates']) != {'A'} or len(record['timing']) != 8):
        raise ValueError('Incomplete or misplaced step')
    for i, (trace, timing) in enumerate(zip(groups, record['timing'], strict=True)):
        position = 8 * (step - 1) + i
        audit_group(trace, seed, position, prompt_sha256)
        if timing['position'] != position or timing['trace_sha256'] != trace_digest(trace):
            raise ValueError('Learner consumed a different group')
    mixed = sum(len(set(t['rewards'])) > 1 for t in groups)
    correct = sum(sum(t['rewards']) for t in groups)
    collapsed = sum(len({o['token_sha256'] for o in t['outcomes']}) == 1 for t in groups)
    stats = dict(correct=correct, mixed_groups=mixed, empty_streak=0 if mixed else streak + 1,
                 valid_tokens=sum(t['valid_tokens'] for t in groups), positive_rate=correct / 64,
                 collapse_rate=collapsed / 8, q_sha256=digest([t['q_sha256'] for t in groups]))
    branch = record['updates']['A']
    update = branch['update']
    if (stats != record['stats'] or stats['empty_streak'] >= 4 or branch['arm'] != 'A'
            or not HASH.fullmatch(branch['grad_sha256']) or update['valid_tokens'] != stats['valid_tokens']
            or any(not HASH.fullmatch(update['state'][k])
                   for k in ('master_sha256', 'bf16_sha256', 'optimizer_sha256'))):
        raise ValueError('Invalid update statistics, gradient or state')
    norm = update['norm']
    clip = min(1., 1. / (norm + 1e-6))
    if (update['clipped'] != (clip < 1.) or update['post_clip_norm'] != norm * clip
            or any(not 0 <= update[k] < math.inf or bool(update[k]) != bool(mixed)
                   for k in ('norm', 'delta_l2'))):
        raise ValueError('Invalid clipping, gradient norm or parameter change')
    if not mixed and (update['bf16_changes'] or update['state'] != branch['zero_before']):
        raise ValueError('Zero advantages changed state')
    return dict(trace_sha256=trace_digest(groups), rng_sha256=trace_digest([t['rng'] for t in groups]),
                normalization_sha256=trace_digest([t['normalization'] for t in groups]), stats=stats,
                grad_sha256=branch['grad_sha256'], update=update)


def recovery_evidence(record, seal):
    return dict(seal=seal, state=record['updates']['A']['update']['state'],
                replayed_groups=len(record['groups']), trace_sha256=trace_digest(record['groups']),
                rng_ends_sha256=digest([[s['end'] for s in group['rng']['streams']]
                                        for group in record['groups']]))


def verified_pair(root, identity, slot, continuous_attempt, previous):
    """Read both actual checkpoints and compare independent continuous VJPs."""
    seed = SEEDS[slot]
    store = store_for(root, identity, slot)
    history = store._history(repair=False)
    if len(history) != 2:
        raise ValueError('Both restarted steps must be sealed')
    control = root / 'logs' / continuous_attempt / f'pair_{slot}'
    signatures, checkpoints, differences = [], [], []
    streak = 0
    previous_state = None
    control_process = None
    processes = []
    stream_keys = set()
    for step, manifest in enumerate(history, 1):
        folder = store._check_weights(manifest)
        record = read(folder / 'trace.json')
        other = read(control / f'step_{step}.json')
        if (record['recovery'] != previous_state or other['recovery'] is not None
                or record['phase'] != ('first' if step == 1 else 'resume')
                or other['phase'] != 'continuous' or other['attempt'] != continuous_attempt):
            raise ValueError('Invalid replay, restoration or control provenance')
        if control_process is None:
            control_process = other['process']
        if other['process'] != control_process or record['process'] in [control_process, *processes]:
            raise ValueError('Expected a fresh restart and an uninterrupted two-step control')
        processes.append(record['process'])
        signature = audit_step(record, seed, step, identity['prompt_sha256'], streak)
        if audit_step(other, seed, step, identity['prompt_sha256'], streak) != signature:
            raise ValueError(f'Continuous/restarted disagreement at {seed} step {step}')
        for group in record['groups']:
            stream_keys.update(group['seeds'])
        streak = signature['stats']['empty_streak']
        old = previous['steps'][str(seed)][step - 1]
        differences.append([k for k, value in old.items() if value != signature[k]])
        previous_state = recovery_evidence(record, digest(manifest))
        signatures.append(signature)
        checkpoints.append(dict(step=step, file=manifest['files'][1], seal=digest(manifest),
                                trace_sha256=manifest['files'][0]['sha256'], attempt=record['attempt']))
    if len(stream_keys) != 64 or not any(s['stats']['mixed_groups'] for s in signatures):
        raise ValueError('Engineering gate needs unique streams and a genuine nonzero update')
    return dict(seed=seed, logical_pair=PAIRS[slot], steps=signatures, checkpoints=checkpoints,
                processes=[*processes, control_process], previous_differences=differences)
