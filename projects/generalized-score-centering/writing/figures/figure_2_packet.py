"""Figure 2. A worked example of conditional count pooling and joint encoding."""

import argparse
from fractions import Fraction
from pathlib import Path
from random import Random

from compose_figure_1_sampling_ticket import (
    MUTED, NAVY, N_DRAWS, OPERATORS, ROOT, cutout, label, validate_labels,
)
from figure_1_redraws import AMBER, BLUE, ICE, STYLE, quantities
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Polygon


WIDTH, HEIGHT = 486, 92
ORANGE = "#DD6C0B"


def example():
    """Fix the two illustrated repeats, then extend the example with 22 redraws."""
    settings = quantities()
    probabilities = [Fraction(settings["conditional_repeat_probabilities"][op]) for op in OPERATORS]
    repeats = [settings["original_repeat"], settings["example_redraw_repeat"]]
    remaining = settings["extra_redraws"] + 1 - len(repeats)
    repeats.extend(Random(0).choices(OPERATORS, weights=probabilities, k=remaining))
    initial = [1 + int(op == repeats[0]) for op in OPERATORS]
    pooled = [len(repeats) + repeats.count(op) for op in OPERATORS]
    if sum(initial) != N_DRAWS or sum(pooled) != N_DRAWS * len(repeats):
        raise ValueError("The illustration requires one excess count per histogram.")
    return probabilities, repeats, initial, pooled


def block(ax, x, y, width, height, face, edge="none", thickness=.65):
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0,rounding_size=1.7",
        linewidth=thickness, edgecolor=edge, facecolor=face,
    ))


def counts(ax, tr, probabilities, repeats, initial, pooled):
    label(ax, 25, 10, "$r$", 11, NAVY)
    label(ax, 53, 10, tr("Original $K$", "原始 $K$"), 8.7, BLUE, bold=True)
    label(ax, 163, 10, tr("23 conditional redraws", "23 次条件重抽"), 9.2, NAVY, bold=True)
    label(ax, 288, 10, tr("Total $L$", "合计 $L$"), 9, AMBER, bold=True)

    columns = [75 + 8 * i for i in range(len(repeats) - 1)]
    for x in columns:
        block(ax, x, 54, 6.9, 68, "#EFF5FB", "#B7CFE6", .35)
    block(ax, 53, 54, 17, 69, "white", BLUE, .9)
    for row, op in enumerate(OPERATORS):
        y = 26 + 14 * row
        label(ax, 6, y + (2 if op == "*" else 0), op, 11.5, NAVY, bold=True)
        label(ax, 25, y, str(probabilities[row]), 9.2, NAVY)
        double = initial[row] == 2
        block(ax, 53, y, 13, 12, AMBER if double else ICE)
        label(ax, 53, y, str(initial[row]), 9.5, "white" if double else BLUE, bold=True)
        for x, repeat in zip(columns, repeats[1:], strict=True):
            hit = repeat == op
            ax.add_patch(Circle((x, y), 3.0 if hit else 1.28,
                                fc=ORANGE if hit else "#A5C4E0",
                                ec=AMBER if hit else "none", lw=.4))
        label(ax, 278, y, f"{len(repeats)} + {repeats.count(op)} =", 8.8, MUTED)
        label(ax, 305, y, str(pooled[row]), 10, AMBER, bold=True)


def packet(ax, tr, initial, pooled):
    label(ax, 349, 10, tr("Encode $(K,L)$", "联合编码 $(K,L)$"), 8.8, NAVY, bold=True)
    ax.add_patch(Polygon([(316, 21), (332, 42), (332, 66), (316, 87)],
                         fc="#E1ECF7", lw=0))
    cutout(ax, "ticket", 329, 37, 40)
    label(ax, 349, 54, "12 B", 9.7, NAVY, bold=True)
    label(ax, 437, 10, tr("Decoded weight of +", "解码后的加号权重"), 9, NAVY, bold=True)
    plus = OPERATORS.index("+")
    for y, vector, symbol, count, color, fill in (
        (35, initial, "Z", "K", BLUE, "#E8F2FB"),
        (73, pooled, "C", "L", AMBER, "#FFF1E1"),
    ):
        ax.add_patch(FancyArrowPatch((371, 54), (388, y), arrowstyle="-|>",
                                     mutation_scale=8, color=color, lw=1))
        block(ax, 437, y, 92, 31, fill)
        total = sum(vector)
        formula = "$" + rf"{symbol}_+=\frac{{{count}_+}}{{{total}}}=\frac{{{vector[plus]}}}{{{total}}}$"
        label(ax, 437, y, formula, 12.2, color)


def render(directory, data, zh):
    def tr(en, cn):
        return cn if zh else en

    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=288, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    counts(ax, tr, *data)
    packet(ax, tr, data[2], data[3])
    validate_labels(fig)
    stem = directory / ("figure_2_packet_zh" if zh else "figure_2_packet")
    title = tr("One packet, two estimates", "一张票，两种估计")
    fig.savefig(stem.with_suffix(".pdf"), dpi=432, metadata={"Title": title, "CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=432, metadata={"Title": title})
    svg = stem.with_suffix(".svg")
    fig.savefig(svg, dpi=432, metadata={"Title": title, "Date": None})
    svg.write_bytes(b"\n".join(row.rstrip() for row in svg.read_bytes().splitlines()) + b"\n")
    plt.close(fig)


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    data = example()
    with plt.rc_context({**STYLE, "svg.hashsalt": "score-centering-packet"}):
        for zh in (False, True):
            render(directory, data, zh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    build(parser.parse_args().out_dir)
