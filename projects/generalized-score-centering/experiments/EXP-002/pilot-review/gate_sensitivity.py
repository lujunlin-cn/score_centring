"""Re-evaluate proposed pilot gates from audited screening groups only (Python 3.11)."""
import csv
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path


SCREEN = Path(__file__).resolve().parents[1] / 'v0.5' / 'logs' / 'screen_groups.csv'
SCREEN_SHA256 = '480956f166e48c2d29f226fb091671bbc3a10e773882264f15173879b87df986'
MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
GROUPS = 32
WIDTH = 8
MIN_RIGHT = 13
MIN_MIXED = 7
BATCH_GROUPS = 8
STEPS = 64


def paired_counts():
    data = SCREEN.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != SCREEN_SHA256:
        raise ValueError('Check audited screening CSV and its line endings')
    groups = {model: {} for model in MODELS}
    for row in csv.DictReader(data.decode('utf-8-sig').splitlines()):
        if row['cell'] != 'D':
            continue
        key = (row['semantic_id'], row['seed'])
        counts = groups[row['model']]
        k = int(row['correct'])
        if key in counts or not 0 <= k <= WIDTH or int(row['mixed']) != (0 < k < WIDTH):
            raise ValueError('Invalid D group')
        counts[key] = k
    small, large = groups.values()
    if len(small) != GROUPS or small.keys() != large.keys():
        raise ValueError('D questions and random seeds must match between models')
    return [(small[key], large[key]) for key in small]


def confirmation_frequencies(pairs):
    """Exact distribution for 32 paired draws with replacement. Cap at the gates."""
    multiplicities = Counter(pairs)
    states = Counter({(0, 0, 0, 0): 1})
    for _ in range(GROUPS):
        new = Counter()
        for (a, b, ma, mb), ways in states.items():
            for (ka, kb), frequency in multiplicities.items():
                state = (min(a + ka, MIN_RIGHT), min(b + kb, MIN_RIGHT),
                         min(ma + (0 < ka < WIDTH), MIN_MIXED),
                         min(mb + (0 < kb < WIDTH), MIN_MIXED))
                new[state] += ways * frequency
        states = new
    total = len(pairs) ** GROUPS
    if sum(states.values()) != total:
        raise ArithmeticError('Lost resampling mass')
    hits = Counter()
    for (a, b, ma, mb), ways in states.items():
        small = (a, ma) == (MIN_RIGHT, MIN_MIXED)
        large = (b, mb) == (MIN_RIGHT, MIN_MIXED)
        hits[MODELS[0]] += ways * small
        hits[MODELS[1]] += ways * large
        hits['both'] += ways * (small and large)
        hits['both_correct_only'] += ways * (a == b == MIN_RIGHT)
        hits['both_mixed_only'] += ways * (ma == mb == MIN_MIXED)
    return {key: value / total for key, value in hits.items()}


def run_risk(empty, steps, consecutive):
    """Track integer path weights by the trailing count before a stop."""
    hit, total = empty.numerator, empty.denominator
    alive = [1] + [0] * (consecutive - 1)
    for _ in range(steps):
        alive = [sum(alive) * (total - hit)] + [weight * hit for weight in alive[:-1]]
    return 1 - Fraction(sum(alive), total ** steps)


def step_scenario(mixed):
    empty = (1 - mixed) ** BATCH_GROUPS
    once = run_risk(empty, STEPS, 1)
    four = run_risk(empty, STEPS, 4)
    return dict(mixed=float(mixed), mixed_groups_per_step=float(BATCH_GROUPS * mixed),
                no_advantage_per_step=float(empty), at_least_one_in_64=float(once),
                any_in_three_independent_seeds=float(1 - (1 - once) ** 3),
                four_consecutive_in_64=float(four))


def model_summary(counts, half):
    wrong = Fraction(counts.count(0), GROUPS)
    perfect = Fraction(counts.count(WIDTH), GROUPS)
    mixed = 1 - wrong - perfect
    constant_half = wrong ** half + perfect ** half
    return dict(correct=sum(counts), mixed_groups=int(GROUPS * mixed),
                histogram=dict(sorted(Counter(counts).items())),
                sum_advantage_squared=sum(4 * k * (WIDTH - k) / WIDTH for k in counts),
                any_all_wrong_in_64=float(run_risk(wrong ** BATCH_GROUPS, STEPS, 1)),
                schedule=step_scenario(mixed), groups_per_half=half,
                constant_rewards_in_either_half=float(1 - (1 - constant_half) ** 2))


def main():
    pairs = paired_counts()
    report = {
        'input_sha256_lf': SCREEN_SHA256,
        'design': 'D screen only. Paired empirical resampling and iid group scenarios, not forecasts.',
        'paired_resampling_pass_fractions': confirmation_frequencies(pairs),
        'models': {model: model_summary([pair[i] for pair in pairs], half)
                   for i, (model, half) in enumerate(zip(MODELS, (4, 2), strict=True))},
        'mixed_rate_scenarios': [step_scenario(Fraction(n, GROUPS)) for n in (MIN_MIXED, 9, 21)],
    }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
