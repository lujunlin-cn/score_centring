"""Plot the confirmed reward mix directly from the two host-generated CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
NAMES = ('Qwen3-0.6B', 'Qwen3-1.7B')
COLORS = ('#155e86', '#00675a')
INK = '#142f42'


def records():
    with (ROOT/'confirmation_results.csv').open(encoding='utf8') as file:
        groups = list(csv.DictReader(file))
    with (ROOT/'metrics.csv').open(encoding='utf8') as file:
        metrics = list(csv.DictReader(file))
    results = []
    for name in NAMES:
        rows = [r for r in groups if r['model'] == name]
        if [int(row['index']) for row in rows] != list(range(32)) or any(r['committed'] != '1' for r in rows):
            raise ValueError('Incomplete confirmation')
        data = {r['metric']: r for r in metrics if r['model'] == name}
        if data['reward_gate']['status'] != 'PASS':
            raise ValueError('Missing published gate')
        counts = [int(r['correct']) for r in rows]
        if not all(0 <= k <= 8 and int(row['mixed']) == int(0 < k < 8) for k, row in zip(counts, rows)):
            raise ValueError('Invalid mixed group')
        for key in ('correct', 'mixed'):
            if sum(int(r[key]) for r in rows) != int(data[key]['value']):
                raise ValueError('CSV files disagree')
        results.append((counts, data))
    if [r['semantic_id'] for r in groups if r['model'] == NAMES[0]] != [
            r['semantic_id'] for r in groups if r['model'] == NAMES[1]]:
        raise ValueError('Question pairing changed')
    return results


def draw(destination):
    results = records()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': INK, 'xtick.color': INK, 'ytick.color': INK})
    fig = plt.figure(figsize=(11.6, 5.8), facecolor='white')
    fig.text(.065, .916, 'Both models cleared the independent reward gate', fontsize=18, weight='bold')
    fig.text(.065, .855, 'EXP-002 v0.6    /    Countdown D    /    32 held-out prompts per model, 8 responses per prompt',
             color='#465f70', fontsize=11)
    for i, (key, denom, title) in enumerate((('correct', 256, 'Correct responses'), ('mixed', 32, 'Mixed-reward groups'))):
        ax = fig.add_axes([.185, .565-i*.315, .38, .187])
        ax.set_title(title, loc='left', fontsize=11, weight='bold', pad=9)
        limit = int(results[0][1][key]['criterion'].removeprefix('>='))
        ax.axvline(limit/denom, color='#9b4316', ls=(0, (3, 2)), lw=1.4)
        ax.text(.99, 1.12, f'Gate {limit}/{denom}', ha='right', transform=ax.transAxes, color='#9b4316')
        for j, (_, data) in enumerate(results):
            count = int(data[key]['value'])
            p = count/denom
            low, high = [float(data[f'{key}_rate_bootstrap_ci95_{end}']['value']) for end in ('low', 'high')]
            ax.errorbar(p, 1-j, xerr=[[p-low], [high-p]], fmt='o' if j == 0 else 's', color=COLORS[j],
                        capsize=4, elinewidth=2.5, ms=7, zorder=3)
            ax.text(-.035, 1-j, f'{NAMES[j][6:]}    {count}/{denom}', ha='right', va='center', weight='bold', color=COLORS[j])
            ax.text(.994, 1-j, f'{p:.1%}', ha='right', va='center', color=COLORS[j], weight='bold')
        ax.set(xlim=(0,1), ylim=(-.5,1.5), yticks=[], xticks=[0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='x', color='#e1e9ec', zorder=-1)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    ax = fig.add_axes([.64, .25, .32, .502])
    ax.set_title('Prompts by number correct', loc='left', fontsize=11, weight='bold', pad=9)
    ax.axvspan(.5, 7.5, color='#e8f2f3', zorder=-2)
    ax.text(4, 14.4, 'Mixed rewards', ha='center', va='center', fontsize=10)
    for j, (counts, _) in enumerate(results):
        values = [counts.count(k) for k in range(9)]
        bars = ax.bar([k+(j-.5)*.39 for k in range(9)], values, width=.37, color=COLORS[j],
                      edgecolor='white', lw=.5, hatch='///' if j else None, label=NAMES[j][6:])
        ax.bar_label(bars, labels=[str(v) if v else '' for v in values], padding=2, fontsize=9)
    ax.set(xlim=(-.55, 8.55), ylim=(0,16), xticks=range(9), yticks=[0,4,8,12,16], xlabel='Correct responses out of 8')
    ax.tick_params(length=0, pad=6)
    ax.grid(axis='y', color='#dce5e8', zorder=-1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc='upper right', bbox_to_anchor=(1.01,.855))
    fig.text(.065, .091, 'Intervals show the 2.5th and 97.5th percentiles of 1,000 prompt-group resamples. Dashed lines mark count thresholds.',
             fontsize=9.5, color='#435968')
    fig.text(.065, .048, 'Prompts with 1 to 7 correct responses provide nonzero group-centered advantages. All responses precede SGD.',
             fontsize=9.5, color='#435968')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as out:
        fig.savefig(out, format='png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'figures/confirmation.png')
    draw(parser.parse_args().output)
