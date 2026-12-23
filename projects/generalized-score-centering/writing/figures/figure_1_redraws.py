"""Figure 1. Fixed-support count redraws and the theoretical variance floor.

Run python -B figure_1_redraws.py to render the English and Chinese figures.
The repeat probabilities are computed from the illustrative law in §2.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath

from compose_figure_1_sampling_ticket import (
    CJK, LATIN, N_DRAWS, N_REDRAWS, OPERATORS, ROOT,
    cutout, label, line, validate_labels,
)

# At full manuscript width, 8 pt corresponds to a 16 pt label on a 2x canvas.
WIDTH, HEIGHT = 486, 143
BLACK, GRAY = "#272727", "#565656"
BLUE, AZURE, ICE = "#0F4D92", "#3775BA", "#E1ECF7"
AMBER, GOLD = "#AC4B04", "#FEDFB8"

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": [LATIN],
    "font.size": 8, "mathtext.fontset": "stix",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.05, "axes.edgecolor": BLACK,
    "legend.frameon": False, "pdf.fonttype": 42, "pdf.compression": 9,
    "svg.fonttype": "none", "svg.hashsalt": "score-centering-redraws",
    "image.composite_image": False,
}


def quantities():
    law = json.loads((ROOT / "figure_1_exact.json").read_text(encoding="utf-8"))
    masses = law["relative_masses"]
    if law["draws"] != N_DRAWS or law["histograms"] != N_REDRAWS + 1:
        raise ValueError("Incompatible sample size or layer count")
    if list(OPERATORS) != law["rows"][0]["support"] or len(OPERATORS) != N_DRAWS - 1:
        raise ValueError("The illustration requires exactly one repeat")
    # Each possible repeat i contributes (6! / 2!) q_i times the same support product.
    total = sum(masses[op] for op in OPERATORS)
    probs = {op: Fraction(masses[op], total) for op in OPERATORS}
    if sum(probs.values()) != 1 or probs["+"] != Fraction(law["rows"][0]["share"]):
        raise ValueError("Conditional probabilities disagree with the enumerated example")
    return {
        "source": "figure_1_exact.json, first support",
        "conditional_repeat_probabilities": {op: str(p) for op, p in probs.items()},
        "original_repeat": "+",
        "example_redraw_repeat": "-",
        "extra_redraws": N_REDRAWS,
        "bytes_per_position_per_replica": 12,
        "panel_b": "Qualitative descent. Heights and distances have no numerical scale.",
        "variance_law": "R_B + R_W / (1 + k), Corollary 2",
        "removed_coefficient_of_R_W": str(Fraction(N_REDRAWS, N_REDRAWS + 1)),
    }


def chip(ax, x, y, symbol, *, extra=False):
    fill, edge = (GOLD, AMBER) if extra else (ICE, BLUE)
    ax.add_patch(FancyBboxPatch((x-8.1, y-8.6), 16.2, 17.2, facecolor=fill, edgecolor=edge,
                                lw=.75, boxstyle="round,pad=0,rounding_size=2", zorder=3))
    label(ax, x, y + (1.8 if symbol == "*" else -.1), symbol, 12, BLACK, bold=True)


def mechanism(ax, tr, data):
    label(ax, 2, 8, "a", 12, BLACK, bold=True, align="left")
    label(ax, 17, 8, tr("Same tokens, different counts", "命中集合相同，出现次数不同"),
          10.1, BLACK, bold=True, align="left")
    x_positions = [62 + 19*i for i in range(len(OPERATORS))]
    x_extra = 166
    label(ax, 100, 23, tr("Five distinct tokens", "五种命中的符号"), 8.3, BLUE, bold=True)
    label(ax, x_extra, 23, tr("Repeat", "重复项"), 8.3, AMBER, bold=True)
    for row, key in [(39, "original_repeat"), (119, "example_redraw_repeat")]:
        for x, symbol in zip(x_positions, OPERATORS):
            chip(ax, x, row, symbol)
        chip(ax, x_extra, row, data[key], extra=True)
    cutout(ax, "sampler_machine", 3, 18, 45)
    label(ax, 22, 58, tr("Six draws", "原始六抽"), 7.9, BLACK, bold=True)
    cutout(ax, "probability_lens", 12, 65, 20)
    cutout(ax, "counter_pages", 3, 99, 39)
    redraws = data["extra_redraws"]
    label(ax, 100, 136, tr(f"One of {redraws} conditional redraws", f"{redraws} 次条件重抽中的一次"),
          8.0, BLACK, bold=True)

    # All five possible repeats share one zero and a common probability scale.
    label(ax, 100, 56, tr("Probability of repeating", "成为重复项的条件概率"), 8.2, BLACK)
    for x, value in zip(x_positions, data["conditional_repeat_probabilities"].values()):
        height = 49 * float(Fraction(value))
        ax.add_patch(Rectangle((x-6, 96-height), 12, height, fc=AZURE, ec=BLUE, lw=.6))
        label(ax, x, 96-height-5.8, value, 7.8, BLUE, bold=True)
    line(ax, [(52, 96), (148, 96)], BLACK, .8)
    ax.add_patch(FancyArrowPatch((149, 88), (x_extra, 109), arrowstyle="-|>",
                                 connectionstyle="angle,angleA=0,angleB=-90,rad=9",
                                 color=AMBER, lw=1.1, mutation_scale=9))

    for row in (39, 119):
        ax.add_patch(FancyArrowPatch((178, row), (191, 80), arrowstyle="-",
                                     color=GRAY, lw=.95, shrinkA=1, shrinkB=0,
                                     connectionstyle="angle,angleA=0,angleB=90,rad=6"))
    ax.add_patch(FancyArrowPatch((191, 80), (201, 80), arrowstyle="-|>",
                                 color=GRAY, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8))
    cutout(ax, "reader", 204, 22, 50)
    cutout(ax, "ticket", 201, 65, 40)
    label(ax, 221, 81.6, f"{data['bytes_per_position_per_replica']} B", 8.7, BLACK, bold=True)
    label(ax, 225, 108, tr("Original and", "原始计数"), 8.1, BLACK)
    label(ax, 225, 119, tr("pooled counts", "与合计计数"), 8.1, BLACK)


def skydiver(ax, x, y, pose):
    """Reuse the same helmet, goggles and harness through the three poses."""
    ink = "#15344D"
    orange = "#FA8B1F"

    def stroke(points, width=1.55, color=ink, z=7):
        line(ax, [(x+dx, y+dy) for dx,dy in points], color, width, zorder=z)

    def ellipse(dx, dy, width, height, fill, rim=ink, lw=.6, z=9):
        ax.add_patch(Ellipse((x+dx, y+dy), width, height, fc=fill, ec=rim, lw=lw, zorder=z))

    if pose == "launch":
        stroke([(-.6, 3), (-3, 7), (-1, 10)])
        stroke([(-.6, 3), (3.5, 4), (3.8, 7)])
        stroke([(1, -1), (-2, -2.6), (-5.5, -.7)])
        stroke([(1, -1), (4.8, .1), (7.5, -2.3)])
        stroke([(-.6, 3), (1, -1.6)], 3.8)
        stroke([(-3.2, .9), (-2, -2.7)], 2.4, BLUE)
        head = (2.1, -5.3)
    elif pose == "dive":
        stroke([(-3, -1), (-6, -4.5), (-10, -4.6)])
        stroke([(-3, -1), (-7.4, -1), (-10, -2.2)])
        stroke([(1.6, 1), (4.6, -2), (4.7, -4)])
        stroke([(1.6, 1), (1.5, 4.5), (5, 6.0)])
        stroke([(-3, -1), (1.9, 1.1)], 3.8)
        stroke([(-2.4, -3.8), (.4, -2.5)], 2.4, BLUE)
        head = (5.35, 2.1)
    else:
        # Two fans of suspension lines meet the raised hands and risers,
        # clear of the head. The harness hangs under the canopy centre.
        width = 47
        top = -45
        for side in (-1, 1):
            for offset in (.085, .27, .475):
                edge_y = top + width * (.283 if offset < .4 else .255)
                stroke([(side*offset*width, edge_y), (side*5.5, -6.2)], .48, ink, 1)
            stroke([(side*5.5, -6.2), (side*1.6, 1.1)], .76, ink)
            stroke([(side*1.4, -1.5), (side*4, -2.3), (side*5.5, -6.2)])
        cutout(ax, "parachute", x-width/2, y+top, width)
        stroke([(-.4, 2.4), (1, 6), (4.3, 7.5)])
        stroke([(.2, 2.5), (4.2, 3.7), (7.3, 2.5)])
        stroke([(0, 2.2), (0, -1.6)], 4.1)
        stroke([(-1.4, .9), (1.6, .9)], .8, orange, 8)
        head = (0, -5.35)

    hx, hy = head
    ellipse(hx, hy, 6.3, 6, orange, lw=.8)
    ellipse(hx+1.1, hy+.25, 4.35, 2.3, "#DCF1FF", lw=.7, z=10)
    stroke([(hx+1.3, hy-.4), (hx+.5, hy+.8)], .55, "white", 11)


def descent(ax, tr):
    """A qualitative sequence. No plot coordinates represent an empirical measurement."""
    label(ax, 265, 8, "b", 12, BLACK, bold=True, align="left")
    label(ax, 280, 8, tr("Variance approaches a floor", "方差逐渐逼近下界"), 10.1,
          BLACK, bold=True, align="left")
    cutout(ax, "mountain_pine", 264, 17, 87)
    cutout(ax, "cloud_bank", 263, 102, 222)
    skydiver(ax, 329, 31, "launch")
    skydiver(ax, 362, 76, "dive")
    skydiver(ax, 455, 99, "glide")
    for vertices in (
        [(339, 33), (348, 37), (353, 52), (355, 64)],
        [(373, 82), (389, 97), (414, 100), (443, 100)],
    ):
        motion = MplPath(vertices, [MplPath.MOVETO] + [MplPath.CURVE4]*3)
        ax.add_patch(FancyArrowPatch(path=motion, color=BLUE, lw=1.05,
                                     linestyle=(0, (2.7, 2.6)), arrowstyle="-|>",
                                     mutation_scale=8, capstyle="round"))
    label(ax, 342, 25, tr("Token IDs alone", "仅用编号"), 8.3, GRAY, bold=True, align="left")
    label(ax, 418, 45, tr("Averaging reduces count noise", "重抽后取平均，计数波动减小"),
          8.4, BLUE, bold=True)
    label(ax, 377, 134, tr("Variation across token sets remains",
                           "命中集合的变化决定方差下界"), 8.3, BLUE, bold=True)


def render(out, data, zh):
    def tr(en, cn):
        return cn if zh else en

    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), dpi=288, facecolor="white")
    overlay = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    overlay.set_axis_off()
    mechanism(overlay, tr, data)
    descent(overlay, tr)
    validate_labels(fig)
    title = tr("What Can Relative Probabilities Buy Us?", "相对概率究竟能够带来什么？")
    path = out / ("figure_1_descent_zh" if zh else "figure_1_descent")
    fig.savefig(path.with_suffix(".pdf"), dpi=432, metadata={"Title": title, "CreationDate": None})
    svg = path.with_suffix(".svg")
    fig.savefig(svg, dpi=432, metadata={"Title": title, "Date": None})
    # Matplotlib ends each coordinate line in a multiline SVG path with a space.
    lines = svg.read_bytes().splitlines()
    svg.write_bytes(b"\n".join(row.rstrip() for row in lines) + b"\n")
    fig.savefig(path.with_suffix(".png"), dpi=432, metadata={"Title": title})
    plt.close(fig)


def build(out):
    data = quantities()
    out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        render(out, data, zh=False)
        if CJK:
            render(out, data, zh=True)
    (out / "figure_1_descent_data.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    build(parser.parse_args().out_dir)
