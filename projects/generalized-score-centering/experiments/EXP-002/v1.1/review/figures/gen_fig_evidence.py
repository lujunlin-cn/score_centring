"""Data figures for TASK-043. Run with Python, NumPy and Matplotlib."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ART = Path(__file__).resolve().parent
ROOT = ART.parent
DATA = json.loads((ROOT / "group_evidence.json").read_bytes())
BUDGET = json.loads((ROOT / "center_budget.json").read_bytes())
BLUE, ORANGE, GREEN, INK, GRAY = "#0072B2", "#D55E00", "#009E73", "#172D40", "#61717E"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": INK,
        "axes.edgecolor": "#CAD3DA",
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)


def save(fig, name):
    fig.savefig(ART / (name + ".png"), dpi=300, facecolor="white")
    fig.savefig(ART / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def interval(ax, y, value, colour, scale=1, label=True):
    x = value.get("value", value.get("estimate")) * scale
    left, right = (scale * a for a in value["ci95"])
    ax.plot([left, right], [y, y], color=colour, lw=1.7)
    ax.scatter([x], [y], s=36, color=colour, edgecolor="white", linewidth=0.6, zorder=4)
    if label:
        ax.text(right + 0.19, y, f"{x:.2f}", va="center", color=colour, fontweight="bold", fontsize=8)


def scores():
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.55, 2.9), width_ratios=(1, 1))
    fig.subplots_adjust(left=0.142, right=0.967, bottom=0.245, top=0.84, wspace=0.58)
    names = ("initial", "matched", "cal", "hold")
    for i, name in enumerate(names):
        interval(left, 3 - i, DATA["score"][name]["pooled"]["raw_over_sc"], BLUE if i else GRAY)
    left.set_yticks(range(4), ["A32 holdout", "A32 calibration", "A32 paired", "Initial paired"])
    left.set_title("Ordinary / centered", loc="left", pad=11)
    left.axvline(1, color=INK, lw=0.85, ls=(0, (3, 3)))
    left.set_xlim(-0.1, 11.4)
    left.set_xticks([0, 2, 4, 6, 8, 10])
    left.set_xlabel("Group second moment ratio")
    ref = DATA["score"]["hold"]["pooled"]
    for i, name in enumerate(["mse_diff", "var_diff", "bias_sq", "raw_target_diff"]):
        interval(right, 3 - i, ref[name + "_over_sc"], ORANGE if i == 2 else BLUE)
    right.set_yticks(range(4), ["MSE (ordinary)", "Mean shift²", "Variance", "MSE (centered)"])
    right.set_title("A32 holdout contrasts", loc="left", pad=11)
    right.axvline(0, color=INK, lw=0.85, ls=(0, (3, 3)))
    right.set_xlim(-0.65, 10)
    right.set_xticks([0, 2, 4, 6, 8])
    right.set_xlabel("Difference / centered second moment")
    for ax in (left, right):
        ax.set_ylim(-0.55, 3.55)
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.grid(axis="x", lw=0.4, alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    fig.text(
        0.01,
        0.025,
        "Each row uses 24 prompts. Paired rows share trajectories. Intervals are pointwise 95% bootstrap estimates.",
        color=GRAY,
        fontsize=8,
    )
    save(fig, "score_risk")


def signs():
    with (ROOT / "holdout.csv").open(encoding="utf8", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["mixed"] == "True"]
    x, y = np.array([[float(r[k]) / float(r["M_U"]) * 100 for k in ("delta_D", "delta_M")] for r in rows]).T
    flip = x * y < 0
    assert len(rows) == 106 and flip.sum() == 4
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.55, 3.26), width_ratios=(1.12, 1))
    fig.subplots_adjust(left=0.102, right=0.973, bottom=0.222, top=0.864, wspace=0.34)
    for ax, limit, title in [(left, 45, "106 mixed groups"), (right, 6, "Near zero")]:
        ax.axhline(0, color=GRAY, lw=0.75)
        ax.axvline(0, color=GRAY, lw=0.75)
        ax.plot([-limit, limit], [-limit, limit], lw=0.8, color=GRAY, ls="--", alpha=0.65)
        ax.scatter(x[~flip], y[~flip], s=17, alpha=0.67, color=BLUE, linewidth=0)
        ax.scatter(x[flip], y[flip], marker="D", s=28, color=ORANGE, edgecolor="white", linewidth=0.55)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Diagonal difference")
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.tick_params(labelsize=8)
        ax.set_axisbelow(True)
    left.set_ylabel("Full group difference")
    labels = {(2, 45): (-36, 15), (3, 0): (-36, -14), (3, 22): (-9, 9), (3, 52): (8, -17)}
    for j in np.flatnonzero(flip):
        key = int(rows[j]["seed"][-2:]), int(rows[j]["index"])
        right.annotate(
            f"{key[0]:02d} / {key[1]:03d}",
            xy=(x[j], y[j]),
            xytext=labels[key],
            textcoords="offset points",
            fontsize=7.2,
            color=ORANGE,
            arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.6},
        )
    fig.text(
        0.02,
        0.023,
        "F minus U, divided by each prompt's U second moment. Diamonds mark four sample reversals. 86 all-zero groups omitted.",
        color=GRAY,
        fontsize=7.7,
    )
    save(fig, "group_order")


def budget():
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.88), sharey=True)
    fig.subplots_adjust(left=0.103, right=0.98, bottom=0.248, top=0.815, wspace=0.18)
    for ax, group, title in zip(
        axes, ("cal", "hold"), ("Calibration · 24 prompts", "Holdout · 24 prompts"), strict=True
    ):
        ax.set_title(title, loc="left", pad=10)
        ax.axhline(0, color=INK, lw=0.9, ls="--")
        for shift, target, colour, marker in [(-0.09, "mse", BLUE, "o"), (0.09, "alternative", ORANGE, "s")]:
            records = [
                BUDGET["budgets"][group]["pooled"][f"{target}_minus_bound_{n}"] for n in [1, 2, 4, 8, 16]
            ]
            observed = np.array([v["estimate"] for v in records]) / 1e6
            lo, hi = np.array([v["ci95"] for v in records]).T / 1e6
            ax.errorbar(
                np.arange(5) + shift,
                observed,
                yerr=[observed - lo, hi - observed],
                ls="none",
                marker=marker,
                markersize=4,
                elinewidth=1.1,
                capsize=2,
                color=colour,
            )
        ax.set_xticks(range(5), ["1", "2", "4", "8", "16"])
        ax.set_xlabel("Auxiliary draws per token")
        ax.set_ylim(-12, 19)
        ax.set_yticks([-10, -5, 0, 5, 10, 15])
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", lw=0.5, alpha=0.2)
    axes[0].set_ylabel("MSE margin bound (millions)")
    fig.text(0.027, 0.034, "●  Centered target", color=BLUE, fontsize=8)
    fig.text(0.21, 0.034, "■  Ordinary target", color=ORANGE, fontsize=8)
    fig.text(
        0.401,
        0.034,
        "Projected bounds only. Error bars are exploratory 95% intervals.",
        color=GRAY,
        fontsize=7.7,
    )
    save(fig, "noise_budget")


if __name__ == "__main__":
    scores()
    signs()
    budget()
