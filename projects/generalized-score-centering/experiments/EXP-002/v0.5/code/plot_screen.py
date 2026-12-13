"""Display screening evidence in the original question order and bootstrap units."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
COLORS = ['#245B96', '#AE4A20']
DARK = '#12263C'


def load(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def chart():
    groups = load('logs/screen_groups.csv')
    results = load('screening_results.csv')
    metrics = load('metrics.csv')
    if len(groups) != 256 or len(results) != 8:
        raise ValueError('Incomplete screen')
    plt.rcParams.update({'text.color': DARK, 'axes.labelcolor': DARK, 'xtick.color': DARK,
                         'ytick.color': DARK, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False, 'axes.spines.bottom': False})
    figure = plt.figure(figsize=(13.5, 8.1))
    figure.subplots_adjust(left=.145, right=.96, top=.816, bottom=.11)
    grid = figure.add_gridspec(2, 2, height_ratios=[1.22, 1], hspace=.68, wspace=.32)
    figure.text(.035, .947, 'Countdown  /  reward screening', fontsize=20, weight='bold')
    figure.text(.035, .904, 'EXP-002 v0.5     •     32 questions per cell     •     8 responses per question     •     2,048 responses in total', fontsize=11)
    colors = ['#EAEFF4','#A5DDD3','#77C8BE','#4FB2AA','#2F9B96','#1B827D','#126F70','#075358','#A45019']
    rows = [(model, c) for model in MODELS for c in 'ABCD']
    values = np.array([[int(g['correct']) for g in groups if (g['model'], g['cell']) == key] for key in rows])
    upper = grid[0, :].subgridspec(1, 2, width_ratios=[4.5, 1.05], wspace=.02)
    heat = figure.add_subplot(upper[0])
    heat.set_title('Correct responses per question', loc='left', weight='bold', pad=10)
    heat.imshow(values, aspect='auto', vmin=-.5, vmax=8.5, cmap=ListedColormap(colors))
    for i, j in zip(*np.nonzero(values)):
        value = values[i, j]
        heat.text(j, i, str(value), color='white' if value > 4 else DARK, ha='center', va='center', fontsize=9)
    heat.set_xticks(range(32), range(1, 33), fontsize=8)
    heat.set_yticks(range(8), [f'{name[6:]}    {cell}' for name, cell in rows])
    heat.set_xticks(np.arange(-.5, 32, 1), minor=True)
    heat.set_yticks(np.arange(-.5, 8, 1), minor=True)
    heat.tick_params(which='both', length=0)
    heat.grid(which='minor', color='white', linewidth=1.2)
    heat.axhline(3.5, color='white', linewidth=4)
    heat.set_xlabel('Question index within source   •   A/B share Reasoning Gym questions, C/D share author questions', labelpad=8)
    counts = figure.add_subplot(upper[1])
    counts.set(xlim=(0, 1), ylim=(7.5, -.5))
    counts.axis('off')
    for col, label in [(.24, 'Hits / 256'), (.76, 'Mixed / 32')]:
        counts.text(col, -.94, label, ha='center', weight='bold')
    for i, key in enumerate(rows):
        r = next(item for item in results if (item['model'], item['cell']) == key)
        for col, label, gate in [(.24, 'correct', 13), (.76, 'mixed', 7)]:
            n = int(r[label])
            counts.text(col, i, str(n), ha='center', va='center', color='#146C5C' if n >= gate else '#973F1A', weight='bold')
    counts.text(.24, 8.2, '≥ 13', ha='center')
    counts.text(.76, 8.2, '≥ 7', ha='center')
    for ix, (key, label) in enumerate([('accuracy', 'Accuracy'), ('mixed', 'Mixed-group rate')]):
        ax = figure.add_subplot(grid[1, ix])
        ax.set_title(label+'  /  percentage-point change', loc='left', fontsize=12, weight='bold', pad=12)
        ax.axvline(0, color='#708998', linewidth=1, linestyle='--')
        ax.grid(axis='x', color='#EDF1F4')
        ax.set_axisbelow(True)
        ax.set_yticks([2, 1, 0], ['Dataset', 'Prompt', 'Interaction'])
        ax.tick_params(length=0, pad=7)
        for j, model in enumerate(MODELS):
            for y, term in enumerate(['interaction', 'prompt', 'dataset']):
                r = next(x for x in metrics if x['model']==model and x['term']==term and x['metric']==key)
                lo, val, hi = [100 * float(r[k]) for k in ('low', 'estimate', 'high')]
                pos = y + (.13 if j == 0 else -.13)
                ax.plot([lo, hi], [pos, pos], linewidth=2, color=COLORS[j], solid_capstyle='round')
                ax.scatter(val, pos, color=COLORS[j], marker='o' if j == 0 else 's', s=38, zorder=4,
                           label=model if y == 0 else None)
        ax.set_ylim(-.45, 2.5)
        ax.margins(x=.09)
        if ix == 0:
            ax.legend(loc='upper left', bbox_to_anchor=(-.04,-.17), ncols=2, frameon=False)
    figure.text(.57, .04, '95% percentile intervals · 1,000 prompt-group resamples', fontsize=10)
    folder = ROOT / 'figures'
    folder.mkdir(exist_ok=True)
    with (folder / 'screen.png').open('xb') as output:
        figure.savefig(output, format='png', dpi=165, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    chart()
