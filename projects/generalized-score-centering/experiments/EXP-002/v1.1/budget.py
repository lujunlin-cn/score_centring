"""TASK-033. Offline four-NPU planning for EXP-002 v1.1. Examples confer no launch approval.

    python -B budget.py
    python -B budget.py --step 1324.782 --group 300 --detailed 700 --repeat 287.5 --evaluation 1600

Use elapsed seconds for three concurrent seeds. Include all sampling, replay, Gram,
H5 accumulation and drain costs in the corresponding measurements. The mixed-rate
columns describe independent prompt counts only. Selection uses elapsed time alone.
"""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import math
import sys


WINDOW_H = Decimal('30')
RESERVE_H = Decimal('1.5')
FIXED_H = Decimal('4')
MARGIN = Decimal('0.10')
STEPS = 32
# Per seed: calibration, holdout, A32 detailed subset, extra detailed,
# repeated HT draws, number of self-evaluation points, prompts per point.
PLANS = {
    'large': (32, 64, 16, 8, 4, 3, 32),
    'standard': (24, 48, 16, 8, 4, 3, 32),
    'W25': (24, 48, 16, 16, 4, 3, 64),
    'W30': (32, 64, 24, 24, 8, 4, 64),
}
CANDIDATES = ('large', 'standard')


def count_probability(fit, held, rate):
    """All three seeds have at least four mixed fit and eight mixed held-out groups."""
    def tail(n, minimum):
        return math.fsum(math.comb(n, k) * rate**k * (1 - rate)**(n - k)
                         for k in range(minimum, n + 1))

    return (tail(fit, 4) * tail(held, 8))**3


def scenarios(step, group, detailed, repeat, evaluation, fixed=FIXED_H):
    rows = []
    for name, (fit, held, main, extra, draws, points, questions) in PLANS.items():
        # Keep recovery slack when expanding. Give the core design the full allocation.
        reserve = RESERVE_H if name == 'large' else Decimal(0)
        cap = WINDOW_H - reserve
        ordinary = fit + held - main
        rich = main + extra
        eval64 = Decimal(points * questions) / 64
        rest = ordinary * group + rich * detailed + draws * repeat + eval64 * evaluation
        hours = fixed + (1 + MARGIN) * (STEPS * step + rest) / 3600
        limit = ((cap - fixed) * 3600 / (1 + MARGIN) - rest) / STEPS
        rows.append(dict(
            plan=name, candidate=name in CANDIDATES, fit_per_seed=fit, hold_per_seed=held,
            ordinary=ordinary, detailed=rich, repeat_ht=draws, eval64=eval64,
            step_s=step, ordinary_s=group, detailed_s=detailed, repeat_ht_s=repeat,
            eval64_s=evaluation, diagnostic_eval_s=rest, window_h=WINDOW_H,
            reserve_h=reserve, fixed_h=fixed, margin=MARGIN, cap_h=cap,
            step_limit_s=round(limit, 6), total_h=round(hours, 6), card_hours=round(4 * hours, 6),
            fits_cap=hours <= cap, slack_h=round(WINDOW_H - hours, 6),
            p_all_counts_030=round(count_probability(fit, held, .30), 6),
            p_all_counts_35_of_88=round(count_probability(fit, held, 35 / 88), 6),
        ))
    selected = next((r['plan'] for r in rows if r['candidate'] and r['fits_cap']), 'BLOCKED')
    for row in rows:
        yield dict(row, selection=selected)


def positive_number(text):
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError('Expected a number') from exc
    if not value.is_finite() or value <= 0:
        raise argparse.ArgumentTypeError('Expected a finite positive number')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--step', type=positive_number, help='wall seconds for a paired eight-group training step')
    parser.add_argument('--group', type=positive_number, default='300', help='ordinary full-Gram prompt seconds')
    parser.add_argument('--detailed', type=positive_number, default='700', help='total seconds per detailed prompt')
    parser.add_argument('--repeat', type=positive_number, default='287.5', help='extra seconds per HT repeat')
    parser.add_argument('--evaluation', type=positive_number, default='1600', help='seconds per 64 self-evaluation prompts')
    parser.add_argument('--fixed', type=positive_number, default=FIXED_H,
                        help='total measured or estimated hours for setup, checkpoints and analysis')
    options = vars(parser.parse_args())
    step = options.pop('step')
    steps = [step] if step is not None else [Decimal(s) for s in ('980', '1324.782', '1582.70')]
    rows = [row for step in steps for row in scenarios(step, **options)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
