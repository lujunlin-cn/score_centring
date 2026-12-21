"""Paired FP32 checkpoint policy for the two proposed EXP-003 model sizes."""
from dataclasses import asdict, dataclass
import math
import re


GB = 10**9
PARAMETERS = {'1.7B': 1_720_574_976, '14B': 14_768_307_200}
# Planning defaults, not a scientific schedule. The terminal step is always pinned.
MILESTONES = {'1.7B': (16, 32, 64), '14B': (16, 32)}
RANKS_PER_ARM = {'1.7B': 1, '14B': 6}


@dataclass(frozen=True)
class Policy:
    model: str
    run_id: str
    seed: int
    execution_sha256: str
    milestones: tuple[int, ...]
    ranks: int
    parameters: int
    reserve_bytes: int = 100 * GB

    def __post_init__(self):
        # Match the Windows archive's device-name exclusions at run creation.
        if (self.model not in PARAMETERS or not isinstance(self.run_id, str)
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', self.run_id)
                or re.fullmatch(r'CON|PRN|AUX|NUL|COM\d|LPT\d', self.run_id, re.I)):
            raise ValueError('Invalid model or run ID')
        if not isinstance(self.execution_sha256, str) or not re.fullmatch('[a-f0-9]{64}', self.execution_sha256):
            raise ValueError('Expected the SHA-256 of the execution configuration')
        if (not self.milestones or any(type(s) is not int or not 0 < s < 1_000_000 for s in self.milestones)
                or tuple(sorted(set(self.milestones))) != self.milestones):
            raise ValueError('Milestones must be positive and strictly increasing')
        if (type(self.seed) is not int or self.seed < 0 or type(self.ranks) is not int
                or not 1 <= self.ranks <= 999 or type(self.reserve_bytes) is not int or self.reserve_bytes < 0
                or type(self.parameters) is not int or self.parameters < self.ranks):
            raise ValueError('Invalid seed, rank count, parameter count or disk reserve')
        if self.parameters != PARAMETERS[self.model] and not self.run_id.startswith('smoke-'):
            raise ValueError('Small fixtures require a smoke- run ID')

    @classmethod
    def for_model(cls, model, run_id, seed, execution_sha256, *, milestones=None, ranks=None):
        if model not in PARAMETERS:
            raise ValueError('Unknown checkpoint model')
        return cls(model, run_id, seed, execution_sha256,
                   MILESTONES[model] if milestones is None else tuple(milestones),
                   RANKS_PER_ARM[model] if ranks is None else ranks, PARAMETERS[model])

    @property
    def pair_bytes(self):
        return 8 * self.parameters

    @property
    def write_budget(self):
        # Two FP32 masters plus serialization, RNG, metadata and receipts.
        return self.pair_bytes + max(64 * 2**20, self.pair_bytes // 100)

    def identity(self):
        return {**asdict(self), 'milestones': list(self.milestones), 'schema': 1}


def disk_plan(model, free_gb, *, archive_between_seeds=True, milestones=None, ranks=None):
    """Budget three seeds in decimal GB, including an in-flight pair per active seed."""
    if type(free_gb) not in (float, int) or not math.isfinite(free_gb) or free_gb < 0:
        raise ValueError('Free GB must be finite and nonnegative')
    if type(archive_between_seeds) is not bool:
        raise ValueError('Expected an explicit offload setting')
    policy = Policy.for_model(model, 'plan', 0, '0' * 64, milestones=milestones, ranks=ranks)
    terminal = policy.milestones[-1]
    # At step s the writer needs s, s-1, s-2 and each pinned step before s-2.
    # This count is monotone, so the last write also covers adjacent milestones.
    peak = min(3, terminal) + sum(step < terminal - 2 for step in policy.milestones)
    if model == '1.7B':
        pairs = 3 * peak
    else:
        # Before closing a seed the final two steps and all milestones are live.
        live = len(policy.milestones) + int(terminal > 1 and terminal - 1 not in policy.milestones)
        pairs = peak + 2 * (1 if archive_between_seeds else live)
    weight_bytes = policy.parameters * 2
    other_bytes = 80 * GB
    planned = pairs * policy.write_budget + weight_bytes + other_bytes
    required = planned + policy.reserve_bytes
    return dict(model=model, ranks_per_arm=policy.ranks, milestones=list(policy.milestones),
                schedule='concurrent' if model == '1.7B' else 'sequential',
                pair_gb=round(policy.pair_bytes / GB, 3), peak_pairs=pairs,
                peak_weights_gb=round(policy.pair_bytes * pairs / GB, 3),
                windows_weights_gb=round(3 * len(policy.milestones) * policy.pair_bytes / GB, 3),
                planned_gb=round(planned / GB, 3), reserve_gb=policy.reserve_bytes / GB,
                min_free_gb=required / GB, min_free_bytes=required, available_gb=free_gb,
                fits=required / GB <= free_gb)
