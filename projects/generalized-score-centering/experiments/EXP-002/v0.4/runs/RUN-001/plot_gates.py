"""Show the counts needed for the decision, alongside the distribution over prompts."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def plot(folder):
    summaries = json.loads((folder/'reward_summary.json').read_bytes())
    with (folder/'groups.csv').open(encoding='utf-8', newline='') as stream:
        groups = list(csv.DictReader(stream))
    hits = []
    labels = []
    for item in summaries:
        model, phase = item['model'], item['phase']
        label = 'First' if phase == 'first' else 'Retry'
        labels.append(f"{model.removeprefix('Qwen3-')}   {label}")
        selected = [row for row in groups if row['model'] == model and row['phase'] == phase]
        if [int(row['group']) for row in selected] != list(range(32)):
            raise ValueError('Missing or unordered groups')
        hits.append([int(row['correct']) for row in selected])
    matrix = np.array(hits)
    mixed = ((matrix > 0) & (matrix < 8)).sum(axis=1)
    if list(mixed) != [row['mixed'] for row in summaries] or list(matrix.sum(axis=1)) != [r['correct'] for r in summaries]:
        raise ValueError('Counts and summary disagree')
    fig = plt.figure(figsize=(11.4, 5.0), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1.4, 1], hspace=.21, wspace=.07)
    fig.suptitle('Qwen3   /   Countdown reward gate', fontsize=16, fontweight='bold', color='#172b40')
    for col, (values, limit, title) in enumerate([(matrix.sum(axis=1), 13, 'Correct responses per 256'),
                                                (mixed, 7, 'Mixed groups per 32')]):
        ax = fig.add_subplot(grid[0, col])
        bars = ax.barh(range(len(labels)), values, height=.56,
                       color=['#4b6f9c' if row['phase']=='first' else '#18796c' for row in summaries])
        ax.bar_label(bars, padding=5, weight='bold', color='#172b40')
        ax.axvline(limit, color='#b94729', linestyle='--', linewidth=1.4)
        ax.set_title(f'{title}   (minimum {limit})', fontsize=11, loc='left', pad=10)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max(max(values)+2, limit+1))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=7))
        ax.grid(axis='x', color='#e8edf1')
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    ax = fig.add_subplot(grid[1, :])
    ax.set_title('Correct responses per prompt group   /   8 draws each, blank = 0', loc='left', fontsize=11, pad=10)
    palette = ListedColormap(['#e7edf1', '#91d6ca', '#61bba8', '#46a692', '#2a8e80',
                              '#16766b', '#125e57', '#104a46', '#0a3936'])
    ax.pcolormesh(matrix, cmap=palette, vmin=-.5, vmax=8.5, edgecolors='white', linewidth=1)
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j+.5, i+.5, str(matrix[i,j]), ha='center', va='center', weight='bold',
                color='white' if matrix[i,j] > 3 else '#172b40')
    ax.set_yticks(np.arange(len(labels))+.5, labels)
    ax.set_xticks(np.arange(32)+.5, range(32), fontsize=9)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    (folder/'figures').mkdir(exist_ok=True)
    with (folder/'figures/reward_gate.png').open('xb') as stream:
        fig.savefig(stream, dpi=150, format='png')
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
