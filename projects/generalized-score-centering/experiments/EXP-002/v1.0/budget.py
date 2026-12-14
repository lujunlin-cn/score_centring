"""Recalculate planning scenarios only. All seconds are wall times for three concurrent seeds."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
# nominal window, number of fit, hold, main detailed, other detailed, extra position sets, 64-query eval equivalents
DESIGNS = [(20, 16, 32, 8, 8, 0, 1.5), (25, 24, 48, 16, 16, 4, 3), (30, 32, 64, 24, 24, 8, 4)]


def scenarios(step=980., group=240., detailed=560., repeat=230., evaluation=1200.,
              fixed=4., margin=0.10, window=None):
    times = (step, group, detailed, repeat, evaluation, fixed)
    if not all(math.isfinite(t) and t > 0 for t in times) or not 0 <= margin < 1:
        raise ValueError('Require positive finite timings and a margin in [0,1)')
    if window is not None and not 20 <= window <= 30:
        raise ValueError('Window must be 20 to 30 hours')
    for nominal, fit, held, main, other, extra, labels in DESIGNS:
        light = fit + held - main
        rich = main + other
        rest = light*group + rich*detailed + extra*repeat + labels*evaluation
        hours = fixed + (1 + margin)*(32*step + rest)/3600
        h = nominal if window is None else window
        limit = ((h-fixed)*3600/(1+margin) - rest) / 32
        yield dict(plan='W'+str(nominal), window_h=h, fit_per_seed=fit, test_per_seed=held,
                   light=light, rich=rich, repeated_ht=extra, eval64=labels, step_s=step,
                   diagnostic_eval_h=round(rest/3600, 3), total_h=round(hours, 3),
                   card_hours=round(hours*4, 2), step_limit_s=round(limit, 2), fits=hours <= h)


def historical():
    """Proxy: charge sum of learner clocks plus twice the larger SGD instead of the old host maximum."""
    import statistics as st
    import tarfile
    import hashlib
    import importlib.util
    old = ROOT.parent / 'v0.6'
    entry = old / 'engineering/estimate_dec14.py'
    spec = importlib.util.spec_from_file_location('dec14', entry)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    cal = lib.concurrent_report()['calibration'][0]
    name = 'logs/formal_stopped_20261214.tar.gz'
    pin = json.loads((old/'run_manifest.json').read_bytes())['files'][name]
    if hashlib.sha256((old/name).read_bytes()).hexdigest() != pin:
        raise ValueError('Changed stop bundle')
    groups = []
    with tarfile.open(old/name) as tf:
        names = set(tf.getnames())
        for key in sorted(names):
            if key.startswith('formal/') and '/logs/group_' in key:
                r = json.load(tf.extractfile(key))
                if key.split('/group_')[0]+f"/update_{r['step']:02d}.json" in names:
                    groups.append(lib.group(r))
    if len(groups) != 88:
        raise ValueError('Expected all 88 committed groups')
    for sample, rows in [('v06_stop', groups), ('v06_confirmation', cal['groups']),
                         ('all_mixed', [dict(r, mixed=True) for r in cal['groups']])]:
        for fraction in (0, .5, 1):
            clocks = []
            for clock in cal['clocks']:
                learner = [a+b for a,b in zip(*clock['arm_learner_s'].values(), strict=True)]
                new = dict(clock, learner_s=learner, sgd_s=clock['sgd_s']*2)
                clocks.append(lib.concurrent_step(new, rows, fraction)[0])
            print(sample, 'length_fraction', fraction, 'slowest_seed_s', round(max(clocks), 2))
    for state in ('initial', 'trained'):
        c = cal[state]
        ex = .5 + .5*st.mean(r['extent'] for r in cal['groups'])/4/max(c['lengths'])
        tk = .5 + .5*st.mean(r['tokens'] for r in cal['groups'])/4/sum(c['lengths'])
        light = 4*(c['other_s']+ex*(c['replay']+.5*c['distributions'])+.5*tk*c['sequence_gradient'])
        rich = 4*(c['other_s']+ex*(c['replay']+c['distributions'])+tk*(c['sequence_gradient']+c['local_point']))
        extra = 4*(.5*ex*c['distributions']+tk*c['local_point'])
        print(state, 'light/rich/repeated_ht second proxies', *(round(x, 1) for x in (light, rich, extra)))


def signal_sensitivity():
    """Conditional design calculation for the three disjoint prompt blocks, not statistical power."""
    def tail(n, threshold, rate):
        return math.fsum(math.comb(n, i)*rate**i*(1-rate)**(n-i) for i in range(threshold, n+1))

    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('mixed_rate_scenario', 'plan', 'p_all_test_counts', 'p_all_fit_and_test_counts'))
    for label, rate in [('7/32', 7/32), ('30%', .3), ('35/88', 35/88), ('19/32', 19/32)]:
        for hours, fit, test, *_ in DESIGNS:
            success = tail(test, 8, rate)**3
            writer.writerow((label, 'W'+str(hours), round(success, 6), round(success*tail(fit, 4, rate)**3, 6)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in dict(step=980, group=240, detailed=560, repeat=230,
                             evaluation=1200, fixed=4, margin=.1, window=None).items():
        parser.add_argument('--'+key, type=float, default=default)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--history', action='store_true')
    mode.add_argument('--signal', action='store_true')
    options = vars(parser.parse_args())
    if options.pop('signal'):
        signal_sensitivity()
    elif options.pop('history'):
        historical()
    else:
        rows = list(scenarios(**options))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
