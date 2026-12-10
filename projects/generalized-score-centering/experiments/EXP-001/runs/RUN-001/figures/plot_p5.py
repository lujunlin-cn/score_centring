"""Render the two P5 objective curves from archived exact coefficients."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath


def quadratic_path(coefficients, right):
    c0, c1, c2 = map(Fraction, coefficients)
    start = (0, c0)
    control = (right / 2, c0 + c1 * right / 2)
    end = (right, c0 + c1 * right + c2 * right ** 2)
    return PlotPath([start, control, end], [PlotPath.MOVETO, PlotPath.CURVE3, PlotPath.CURVE3])


def render(results, destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3))
    fig.subplots_adjust(top=0.74, bottom=0.18, left=0.09, right=0.98, wspace=0.31)
    fig.suptitle("The local and full-gradient objectives select different baselines",
                 x=0.09, ha="left", fontsize=14, fontweight="bold", color="#17243b")
    styles = (
        ("local_objective", "step_opt", "local", "Local second-moment objective", "#176d91", "-"),
        ("variance", "full_opt", "variance", "Full-gradient variance", "#ac4930", "--"),
    )
    for axis, case, title, limits in zip(
        axes, ("P5a", "P5b"), ("P5a  On-policy XOR", "P5b  Nonzero TIM"),
        ((-0.025, 1.18), (-0.008, 0.28)), strict=True,
    ):
        data = results[case]
        if data["status"] != "CONFIRMED":
            raise ValueError(f"{case} has no confirmed result")
        for coefficients, optimum, value, label, color, linestyle in styles:
            curve = PathPatch(quadratic_path(data[coefficients], Fraction(3, 4)), fill=False,
                              linewidth=2.3, edgecolor=color, linestyle=linestyle, label=label)
            axis.add_patch(curve)
            point = data["objective_values"][optimum]
            x, y = float(Fraction(point["B"])), float(Fraction(point[value]))
            axis.scatter(x, y, color=color, s=34, zorder=4, edgecolor="white", linewidth=0.7)
            if optimum == "step_opt":
                offset = (8, -17) if case == "P5a" else (-7, 13)
                alignment = "left" if case == "P5a" else "right"
            else:
                offset, alignment = (5, 12), "left"
            axis.annotate(f"B = {x:g}", (x, y), xytext=offset, textcoords="offset points",
                          ha=alignment, color=color, fontsize=9, fontweight="bold")
        axis.set(title=title, xlim=(-0.032, 0.77), ylim=limits, xlabel="Constant baseline B",
                 ylabel="Objective value", xticks=[0, 0.25, 0.5, 0.75])
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e3eaf1", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#8796a4")
        axis.tick_params(labelsize=9, colors="#334258")
    legend = [Line2D([], [], color=color, linestyle=linestyle, linewidth=2.3, label=label)
              for _, _, _, label, color, linestyle in styles]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.079, 0.91), ncols=2,
               frameon=False, fontsize=9)
    fig.text(0.09, 0.038, "Source  EXP-001 RUN-001, exact enumeration of four trajectories per case",
             fontsize=8.5, color="#526479")
    with destination.open("xb") as handle:
        fig.savefig(handle, format=destination.suffix[1:], dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=folder / "p5_objectives.svg")
    arguments = parser.parse_args()
    results_path = folder.parent / "verification/exact_results.json"
    render(json.loads(results_path.read_text(encoding="utf-8")), arguments.output)
