"""Figure 2. Pool conditional counts and plot exact fixed lengths for joint recovery."""

import argparse
import sys
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from random import Random

from compose_figure_1_sampling_ticket import (
    EXP, MUTED, NAVY, N_DRAWS, N_REDRAWS, OPERATORS, ROOT, cutout, label, validate_labels,
)
from figure_1_redraws import AMBER, BLACK, BLUE, ICE, STYLE, quantities
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(EXP / "v1.4" / "code"))
from packet_codec import capacity, decode_packet, encode_packet


WIDTH, HEIGHT = 486, 112  # points at full text width
VOCAB = 151_936
BITS = 96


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


def verified_counts():
    """The wire encoder takes K and L-K, while the paper shows K and L."""
    probabilities, repeats, original, total = example()
    extra = [l_count - k_count for l_count, k_count in zip(total, original, strict=True)]
    if len(repeats) != N_REDRAWS + 1 or sum(extra) != N_DRAWS * N_REDRAWS:
        raise ValueError("Check original versus conditional histogram counts")
    # Stand-in IDs in display order. The rank changes with IDs, not the recovered counts.
    support = tuple(range(len(OPERATORS)))
    packet = encode_packet(support, original, extra, vocab=VOCAB, copies=N_REDRAWS)
    restored = decode_packet(packet, vocab=VOCAB, copies=N_REDRAWS)
    if len(packet) * 8 != BITS or restored != (support, tuple(original), tuple(extra)):
        raise ValueError("The illustration must round-trip through the experiment codec")
    return probabilities, original, extra, total


def panel_title(ax, x, letter, title):
    label(ax, x, 8, letter, 12, BLACK, bold=True, align="left")
    label(ax, x + 14, 8, title, 10.1, BLACK, bold=True, align="left")


def arrow(ax, start, end, color):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                 linewidth=1, color=color, shrinkA=0, shrinkB=0))


def pooling(ax, tr, counts):
    probabilities, original, extra, total = counts
    panel_title(ax, 2, "a", tr("Pool counts after repeated draws", "重复抽样后合并计数"))
    label(ax, 3, 26, tr("Tokens", "命中集合"), 8.5, MUTED, align="left")
    label(ax, 3, 42, tr("Repeat prob.", "重复概率"), 8.1, MUTED, align="left")
    label(ax, 58, 26, "$S$", 10, NAVY)
    label(ax, 58, 42, "$r$", 10, NAVY)
    centers = [77 + 17 * i for i in range(len(OPERATORS))]
    for x, token, prob in zip(centers, OPERATORS, probabilities, strict=True):
        block(ax, x, 26, 15, 14, "#F3F6F9", "#A9BCCB")
        label(ax, x, 26 + (2 if token == "*" else 0), token, 11.6, BLACK, bold=True)
        label(ax, x, 42, str(prob), 8.6, MUTED)

    plus = OPERATORS.index("+")
    rows = (
        (59, tr("First six draws", "原始六抽"), original, BLUE, ICE),
        (79, tr("Extra redraws", "额外重抽"), extra, MUTED, "#F0F3F6"),
        (99, tr("Combined count", "合并计数"), total, AMBER, "#FFEBD6"),
    )
    for y, name, values, color, tint in rows:
        encoded = y != 79
        label(ax, 3, y, name, 8.3, color, align="left", bold=encoded)
        for i, (x, count) in enumerate(zip(centers, values, strict=True)):
            highlight = i == plus and encoded
            block(ax, x, y, 15, 17, color if highlight else tint)
            label(ax, x, y, str(count), 9.5, "white" if highlight else color, bold=encoded)

    label(ax, 191, 26, tr("Fixed message", "固定消息"), 8.6, NAVY, bold=True)
    cutout(ax, "ticket", 170, 61.5, 42)
    label(ax, 191, 79, tr("96 bits", "96 位"), 10, NAVY, bold=True)
    label(ax, 264, 26, tr("Weight of +", "加号权重"), 8.6, NAVY, bold=True)
    for y, dy, values, color, title in (
        (59, -9, original, BLUE, tr("Original", "原始")),
        (99, 9, total, AMBER, tr("Combined", "合并")),
    ):
        arrow(ax, (155, y), (168, 79 + dy), color)
        arrow(ax, (214, 79 + dy), (226, y), color)
        denominator = sum(values)
        label(ax, 264, y - 10, title, 7.9, color, bold=True, align="left")
        formula = rf"\frac{{{values[plus]}}}{{{denominator}}}"
        label(ax, 264, y + 5, "$" + formula + "$", 11.5, color, align="left")


def minimum_bits(redraws):
    states = capacity(vocab=VOCAB, draws=N_DRAWS, copies=redraws)
    # Exact ceil(log2(states)), including counts that are powers of two.
    return (states - 1).bit_length()


def boundary(fig, ax, tr):
    panel_title(ax, 311, "b", tr("One redraw breaks the budget",
                                  "再一次重抽就超预算"))
    label(ax, 311, 24, tr("Minimum message length (96-bit budget)",
                           "最少消息长度（96 位预算）"),
          8.6, MUTED, align="left")
    redraws = range(30)
    bits = [minimum_bits(k) for k in redraws]
    if bits[N_REDRAWS:N_REDRAWS + 2] != [BITS, BITS + 1]:
        raise ValueError("The 23rd redraw must be the last to fit in 96 bits")
    if minimum_bits(len(bits)) != 98:
        raise ValueError("The chart must cover the entire 97-bit interval")

    plot = fig.add_axes([332 / WIDTH, 26 / HEIGHT, 151 / WIDTH, 56.5 / HEIGHT])
    plot.set(xlim=(-.65, 29.65), ylim=(93.67, 97.40), yticks=range(94, 98))
    plot.spines[:].set_visible(False)
    plot.tick_params(length=0, pad=3, colors=MUTED, labelsize=8.4)
    plot.step(redraws, bits, where="mid", lw=1.5, color=NAVY)
    centers, intervals = [], []
    for level, group in groupby(enumerate(bits), key=lambda pair: pair[1]):
        counts = [k for k, _ in group]
        first, last = counts[0], counts[-1]
        centers.append((first + last) / 2)
        intervals.append(f"{first}–{last}")
        if first:
            plot.vlines(first - .5, 93.67, level - 1, color="#AABFCE",
                        lw=.65, ls=(0, (2, 2)), zorder=1)
        if level == BITS:
            plot.axvspan(first - .5, last + .5, color="#FFF0DF", lw=0, zorder=0)
            plot.plot([first - .5, last + .5], [level, level], lw=2, color=AMBER,
                      solid_capstyle="butt")
    plot.set_xticks(centers, intervals)
    for ticks in (plot.get_xticklabels(), plot.get_yticklabels()):
        ticks[BITS - bits[0]].set(color=AMBER, weight="bold")
    plot.scatter(N_REDRAWS, BITS, s=21, ec="white", fc=AMBER, lw=.55, zorder=5)
    plot.scatter(N_REDRAWS + 1, BITS + 1, s=19, ec="white", fc=NAVY, marker="D", lw=.55, zorder=5)
    plot.axhline(BITS, color=AMBER, lw=.65, ls=(0, (2, 2)), zorder=1)
    label(plot, 18.1, 96.35, tr("up to 23", "最多 23 次"), 8.0, AMBER, bold=True, align="left")
    arrow(plot, (21.9, 96.29), (22.9, 96.05), AMBER)
    label(plot, 24.35, 97.18, tr("24 -> 97", "24 → 97"),
          7.6, NAVY, bold=True, align="left")
    label(ax, 407, 105, tr("Additional redraws", "额外重抽次数"), 8.5, NAVY)


def render(directory, counts, zh):
    def tr(en, cn):
        return cn if zh else en

    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=288, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    pooling(ax, tr, counts)
    boundary(fig, ax, tr)
    validate_labels(fig)
    stem = directory / ("figure_2_packet_zh" if zh else "figure_2_packet")
    title = tr("Pooling counts under a fixed message budget", "固定消息预算下的计数合并")
    fig.savefig(stem.with_suffix(".pdf"), dpi=432, metadata={"Title": title, "CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=432, metadata={"Title": title})
    svg = stem.with_suffix(".svg")
    fig.savefig(svg, dpi=432, metadata={"Title": title, "Date": None})
    svg.write_bytes(b"\n".join(row.rstrip() for row in svg.read_bytes().splitlines()) + b"\n")
    plt.close(fig)


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    counts = verified_counts()
    with plt.rc_context({**STYLE, "svg.hashsalt": "score-centering-capacity"}):
        for zh in (False, True):
            render(directory, counts, zh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    build(parser.parse_args().out_dir)
