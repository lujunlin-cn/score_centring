"""Build the bilingual sampling-ticket candidate for Figure 1.

Run with Python, matplotlib, NumPy and Pillow. The five retouched local
Ideogram cutouts are in ticket-art/. No model or network is needed to replot.
The default illustration uses only the theorem. The --empirical option
rebuilds the separate fixed-trajectory comparison from the two audited runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawPath
from PIL import Image

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parents[1] / "experiments" / "EXP-002"
ART = ROOT / "ticket-art"
ANALYSIS = ("metrics.csv", "bootstrap.csv", "summary.json")
COMPARISON = "C23_vs_MC6"
N_DRAWS, N_REDRAWS = 6, 23
LAYERS = N_REDRAWS + 1
OPERATORS = ("+", "-", "*", "/", ")")
WIDTH, HEIGHT = 486, 177  # physical PDF points, full text width
INK, NAVY, MUTED = "#242A30", "#16334B", "#485D6C"
BLUE, ORANGE = "#1D78B5", "#FB7E00"
PALE_BLUE, PALE_ORANGE = "#A6CEE3", "#FEDFB8"
BLUE_INK, RUST = "#145F92", "#AC4B04"
RULE = "#B4C4CE"
FONTS = {font.name for font in font_manager.fontManager.ttflist}
LATIN = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in FONTS)
CJK = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                        "Source Han Sans SC") if f in FONTS), None)


def result(model, phase, records, source):
    """Compute the ratio of aggregate MSEs and percentile interval from sealed tables."""
    summary = json.loads(records["summary.json"])
    if summary["phase"] != phase or summary["status"] != "COMPLETE":
        raise ValueError(f"Unexpected run identity or state in {source}")
    reference = summary["comparisons"][phase][COMPARISON]
    rows = csv.DictReader(records["metrics.csv"].decode().splitlines())
    aggregate = {
        row["method"]: row for row in rows
        if row["phase"] == phase and row["seed"] == "all"
    }
    base, pooled = aggregate["MC6"], aggregate["C23"]
    groups = int(base["groups"])
    if groups != summary["groups"] or groups != int(pooled["groups"]):
        raise ValueError(f"Question count mismatch in {source}")
    gain = 1.0 - float(pooled["mse"]) / float(base["mse"])
    draws = list(csv.DictReader(records["bootstrap.csv"].decode().splitlines()))
    if [int(row["draw"]) for row in draws] != list(range(5000)):
        raise ValueError(f"Missing or duplicate bootstrap draws in {source}")
    interval = np.quantile([float(row[COMPARISON]) for row in draws], [0.025, 0.975])
    np.testing.assert_allclose([gain, *interval], [reference["gain"], *reference["ci95"]],
                               rtol=0, atol=1e-14)
    return {
        "model": model, "role": phase.capitalize(), "groups": groups,
        "seed_count": len(summary["seed_order"]), "bootstrap_draws": len(draws),
        "original_mse": float(base["mse"]), "pooled_mse": float(pooled["mse"]),
        "gain": gain, "ci": interval.tolist(), "source": source,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in records.items()},
    }


def load_results():
    confirmation = EXP / "v1.5"
    records = {name: (confirmation / name).read_bytes() for name in ANALYSIS}
    large = result("Qwen3-1.7B", "confirmation", records, "v1.5/")
    # The separate replay006 directory contains a one-question smoke test.
    archive = "v1.4/engineering/run003_evidence.tar.gz"
    with tarfile.open(EXP / archive, "r:gz") as bundle:
        records = {name: bundle.extractfile("verify003/" + name).read() for name in ANALYSIS}
    small = result("Qwen3-0.6B", "development", records, archive + "!verify003/")
    return {"qwen17b": large, "qwen06b": small}


def axes(fig, x, y, w, h):
    """Top-left origin. One drawing unit is one point in every panel."""
    ax = fig.add_axes((x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT),
                      xlim=(0, w), ylim=(h, 0), facecolor="none")
    ax.set_axis_off()
    return ax


def label(ax, x, y, content, size=8, color=INK, *, bold=False, align="center"):
    cjk = any("\u4e00" <= char <= "\u9fff" for char in content)
    return ax.text(x, y, content, color=color, ha=align, va="center", fontsize=size,
                   fontfamily=CJK if cjk else LATIN, weight="bold" if bold else "normal", zorder=9)


def line(ax, points, color=RULE, lw=0.65, **kwargs):
    ax.plot(*zip(*points), color=color, lw=lw, solid_capstyle="round",
            solid_joinstyle="round", **kwargs)


def cutout(ax, name, x, y, width):
    with Image.open(ART / (name + ".png")) as im:
        height = width * im.height / im.width
        ax.imshow(im, origin="upper", extent=(x, x + width, y + height, y),
                  aspect="auto", interpolation="lanczos", zorder=2, gid=name)


def arrow(ax, x, end, y=25):
    line(ax, [(x, y), (end - 2, y)], color=NAVY, lw=1.05, zorder=5)
    ax.add_patch(Polygon([(end, y), (end - 4.4, y - 2.3), (end - 4.4, y + 2.3)],
                         facecolor=NAVY, edgecolor="none", zorder=5))


def histogram(ax, x, repeat, color, tint):
    """One example with five distinct IDs. Each dot accounts for one of six hits."""
    if repeat not in OPERATORS or len(OPERATORS) + 1 != N_DRAWS:
        raise ValueError("The illustrated support requires one repeated token.")
    y, width, height = 12.5, 59, 26
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=2",
                                facecolor="white", edgecolor=color, lw=.75, zorder=4))
    line(ax, [(x + 1, y + 13.7), (x + width - 1, y + 13.7)], tint, .55, zorder=5)
    for i, op in enumerate(OPERATORS):
        cx = x + 7.5 + 11 * i
        extra = op == repeat
        if extra:
            ax.add_patch(Rectangle((cx - 5.4, y + .6), 10.8, height - 1.2,
                                   facecolor=tint, edgecolor="none", alpha=.6, zorder=4.5))
        label(ax, cx, y + (8 if op == "*" else 6.7), op, 10.3, NAVY, bold=True)
        offsets = (-2.1, 2.1) if extra else (0,)
        for offset in offsets:
            ax.plot(cx + offset, y + 19.7, "o", ms=3.25, color=color, mec="none", zorder=6)


def mechanism(ax, tr):
    cutout(ax, "sampler_machine", 0, 3, 56)
    histogram(ax, 45, "+", BLUE, PALE_BLUE)
    arrow(ax, 110, 128)
    cutout(ax, "probability_lens", 132, 2, 32)
    cutout(ax, "counter_pages", 166, 1.6, 61)
    histogram(ax, 166, "-", ORANGE, PALE_ORANGE)
    arrow(ax, 232, 254)
    cutout(ax, "ticket", 259, 5, 48)
    label(ax, 283, 25, "12 B", 10.8, NAVY, bold=True)
    arrow(ax, 311, 332)
    cutout(ax, "reader", 330, 2, 54)
    for y, color, marker, name in [
        (14, BLUE, "o", tr("Original counts", "原始计数")),
        (36, ORANGE, "D", tr("Pooled counts", "合计计数")),
    ]:
        path = DrawPath([(383, 25), (393, 25), (390, y), (401, y)],
                        [DrawPath.MOVETO, DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.CURVE4])
        ax.add_patch(PathPatch(path, lw=1.25, edgecolor=color, facecolor="none", zorder=5))
        ax.plot(401, y, marker, color=color, ms=4.5, mec="none", zorder=6)
        label(ax, 408, y, name, 8.3, NAVY, align="left")
    for x, name in [
        (52, tr("Six auxiliary draws", "六次辅助抽样")),
        (178, tr("23 redraws with relative probabilities", "按相对概率重抽计数 23 次")),
        (283, tr("One ticket", "一张票")),
        (404, tr("Two gradient estimates", "两种梯度估计")),
    ]:
        label(ax, x, 54, name, 7.85, NAVY, bold=True)


def limits(ax, tr):
    label(ax, 0, 8, tr("(a)  Which part of the variance is removable?", "(a)  哪部分方差可以降低？"),
          10.3, NAVY, bold=True, align="left")
    label(ax, 0, 21, tr(r"$R_B$ reflects which tokens appear. $R_W$ reflects how often they repeat.",
                        r"$R_B$ 来自命中集合的变化，$R_W$ 来自集合固定后的计数波动。"),
          7.8, MUTED, align="left")
    start, end, y = 5, 245, 56
    step = (end - start) / LAYERS
    stop = start + N_REDRAWS * step
    middle = (start + stop) / 2
    label(ax, middle, 36, tr(r"23 redraws remove 23/24 of $R_W$",
                             r"重抽 23 次，消去 $R_W$ 的 23/24"),
          10, RUST, bold=True)
    line(ax, [(start, 48), (start, 44), (stop, 44), (stop, 48)], RUST, .8)
    for slot in range(LAYERS):
        left = start + slot * step
        fill = ORANGE if slot < N_REDRAWS else "#E3E9EE"
        ax.add_patch(Rectangle((left, y - 4), step, 8, color=fill, lw=0, zorder=2))
        if slot:
            line(ax, [(left, y - 4), (left, y + 4)], "white", 1, zorder=3)
    ax.plot(start, y, "o", ms=7.4, color=BLUE, mec="white", mew=.8, zorder=6)
    ax.plot(stop, y, "D", ms=6.7, color=ORANGE, mec=NAVY, mew=.8, zorder=6)
    line(ax, [(end, y - 6), (end, y + 6)], NAVY, 1.35, zorder=5)
    line(ax, [(start, 61), (start, 65), (10, 70), (22, 70)], BLUE, .8)
    line(ax, [(stop, 62), (stop - 4, 66), (130, 66), (126, 70)], RUST, .8)
    line(ax, [(end, 62), (end, 66), (241, 70), (224, 70)], NAVY, .8)
    for x, color, name, formula in [
        (23, BLUE_INK, tr("IDs alone", "仅用编号"), r"$R_B+R_W$"),
        (126, RUST, tr("23 redraws", "重抽 23 次"), r"$R_B+R_W/24$"),
        (224, NAVY, tr("Exact ratios", "精确概率比"), r"$R_B$"),
    ]:
        label(ax, x, 79, name, 8.2, color, bold=True)
        label(ax, x, 93, formula, 10.4, color)


def evidence(ax, tr, data):
    label(ax, 0, 8, tr("(b)  Full-gradient reconstruction error", "(b)  全参数梯度重建误差"),
          10.3, NAVY, bold=True, align="left")
    label(ax, 0, 21, tr("Total MSE drop vs. six-draw mean, fixed trajectories (95% CI)",
                        "固定轨迹上相对六抽均值的总均方误差降幅及 95% 区间"), 7.3, MUTED, align="left")

    def scale(fraction):
        return 5 + 195 * fraction / .5

    for row_y, item, confirmed in [(49, data["qwen17b"], True), (81, data["qwen06b"], False)]:
        model = item["model"]
        role = tr(item["role"], "确认" if confirmed else "开发")
        count = item["groups"]
        label(ax, 0, row_y - 13, model, 8.4, NAVY, bold=True, align="left")
        label(ax, 57, row_y - 13, tr(f"{role} · {count} groups", f"{role} · {count} 题组"),
              7.4, MUTED, align="left")
        label(ax, 206, row_y - 13, f"{item['gain']:.2%}", 10.4, RUST, bold=True, align="right")
        line(ax, [(scale(0), row_y), (scale(.5), row_y)], "#DAE1E6", .8)
        for tick in range(0, 51, 10):
            tx = scale(tick / 100)
            line(ax, [(tx, row_y - 1.7), (tx, row_y + 1.7)], RULE, .6)
        left, right = map(scale, item["ci"])
        line(ax, [(left, row_y), (right, row_y)], NAVY, 1.45, zorder=4)
        for cap in (left, right):
            line(ax, [(cap, row_y - 3.2), (cap, row_y + 3.2)], NAVY, .95, zorder=4)
        ax.plot(scale(item["gain"]), row_y, marker="D", ms=6.4, mec=NAVY, mew=.9,
                mfc=ORANGE if confirmed else "white", zorder=6)
    for tick in range(0, 51, 10):
        label(ax, scale(tick / 100), 94, f"{tick}%", 7.2, MUTED)


def theory_data():
    """Corollary 2 gives the exact coefficient of R_W for each integer redraw count."""
    remaining = [Fraction(1, 1 + k) for k in range(LAYERS)]
    return {
        "source": "writing/paper.tex, Theorem 1 and Corollary 2 (eq:total)",
        "auxiliary_draws": N_DRAWS,
        "illustrated_support": list(OPERATORS),
        "bytes_per_position_per_replica": 12,
        "variance": "R_B + R_W / (1 + k)",
        "horizontal_axis": "k independent conditional histogram redraws after the original",
        "remaining_coefficient_of_R_W": [str(f) for f in remaining],
        "removed_coefficient_of_R_W": str(1 - remaining[-1]),
    }


def decay(ax, tr, data):
    """Draw total risk in symbolic units, with the vertical origin at R_B."""
    label(ax, 0, 8, tr("(b)  How fast do we approach the floor?", "(b)  方差如何逼近下界？"),
          10.3, NAVY, bold=True, align="left")
    left, right, floor, span = 37, 198, 76, 54
    shares = [Fraction(s) for s in data["remaining_coefficient_of_R_W"]]
    x = np.linspace(left, right, len(shares))
    y = floor - span * np.array(shares, dtype=float)
    label(ax, left - 5, y[0], r"$R_B + R_W$", 9.2, BLUE_INK, align="right")
    label(ax, left - 5, floor, tr(r"Floor $R_B$", r"下界 $R_B$"), 8.6, NAVY, align="right")
    line(ax, [(left, y[0]), (left, floor)], RULE, .7)
    line(ax, [(left, floor), (right + 4, floor)], NAVY, .75, linestyle=(0, (3, 2)))
    ax.fill_between(x, y, floor, color=PALE_ORANGE, alpha=.53, lw=0, zorder=0)
    ax.plot(x, y, color=ORANGE, linewidth=1.15, marker="o", ms=2.1, mec="none", zorder=3)
    ax.plot(left, y[0], "o", ms=5.4, mfc=BLUE, mec="white", mew=.6, zorder=4)
    ax.plot(right, y[-1], "D", ms=3.0, mfc=ORANGE, mec=NAVY, mew=.42, zorder=4)
    label(ax, left + 6, y[0], tr("Six-draw mean", "六抽均值"), 7.8, BLUE_INK, align="left")
    ax.plot(x[1], y[1], "o", ms=4.2, mfc=ORANGE, mec=RUST, mew=.55, zorder=4)
    line(ax, [(x[1] + 4, y[1]), (x[1] + 13, 39), (x[1] + 22, 39)], RUST, .65)
    label(ax, x[1] + 25, 39, tr("One redraw halves the gap", "重抽一次，差距减半"),
          7.9, RUST, bold=True, align="left")
    label(ax, right, 55, tr("1/24 of the gap remains", "差距只剩原来的 1/24"),
          7.9, RUST, bold=True, align="right")
    line(ax, [(right - 20, 62), (right - 8, 62), (right, y[-1] - 4)], RUST, .65)
    for k in (0, 4, 8, 12, 16, 20, N_REDRAWS):
        line(ax, [(x[k], floor + 1), (x[k], floor + 3)], RULE, .55)
        label(ax, x[k], floor + 8, str(k), 7.25, MUTED)
    label(ax, (left + right) / 2, 97, tr("Additional conditional redraws",
                                          "额外条件重抽次数"), 8, NAVY)


def validate_labels(fig):
    """Catch label collisions and overflow at print size before writing the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for ax in fig.axes:
        for text in ax.texts:
            box = text.get_window_extent(renderer)
            if not fig.bbox.contains(*box.p0) or not fig.bbox.contains(*box.p1):
                raise ValueError(f"Label outside canvas: {text.get_text()}")
            for prior, other in boxes:
                if box.overlaps(other):
                    raise ValueError(f"Overlapping labels: {prior} and {text.get_text()}")
            boxes.append((text.get_text(), box))


def draw(out, data, zh, empirical):
    def tr(en, cn):
        return cn if zh else en

    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=288, facecolor="white")
    backdrop = axes(fig, 0, 0, WIDTH, HEIGHT)
    line(backdrop, [(2, 65), (484, 65)], RULE, .55)
    line(backdrop, [(265, 74), (265, 172)], RULE, .5)
    mechanism(axes(fig, 1, 0, 484, 61), tr)
    limits(axes(fig, 4, 71, 249, 105), tr)
    right = axes(fig, 276, 71, 206, 105)
    if empirical:
        evidence(right, tr, data)
    else:
        decay(right, tr, data)
    validate_labels(fig)
    title = tr("What Can Relative Probabilities Buy Us?", "相对概率究竟能够带来什么？")
    path = out.with_name(out.name + ("_zh" if zh else ""))
    fig.savefig(path.with_suffix(".pdf"), dpi=600, metadata={"Title": title, "CreationDate": None})
    fig.savefig(path.with_suffix(".svg"), dpi=600, metadata={"Title": title, "Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=432, metadata={"Title": title})
    plt.close(fig)


def build(out_dir=ROOT, *, empirical=False):
    data = load_results() if empirical else theory_data()
    out_dir.mkdir(exist_ok=True, parents=True)
    out = out_dir / ("figure_1_sampling_ticket" if empirical else "figure_1_variance")
    settings = {
        "pdf.fonttype": 42, "pdf.compression": 9, "svg.fonttype": "none",
        "svg.hashsalt": "score-centering-ticket", "image.composite_image": False,
        "mathtext.fontset": "stix", "font.sans-serif": [LATIN],
    }
    with mpl.rc_context(settings):
        draw(out, data, zh=False, empirical=empirical)
        if CJK:
            draw(out, data, zh=True, empirical=empirical)
    out.with_name(out.name + "_data.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empirical", action="store_true", help="Reproduce the earlier fixed-trajectory comparison.")
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.out_dir, empirical=args.empirical)
