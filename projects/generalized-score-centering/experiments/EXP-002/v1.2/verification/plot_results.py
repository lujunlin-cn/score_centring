"""Rebuild decision figures from a pinned v1.2 summary, group costs and theory checks."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

VERSION = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#162F42", "#526579", "#D6E0E5"
BLUE, TEAL, ORANGE = "#3958B8", "#08786F", "#B6421F"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "axes.unicode_minus": False,
    "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.bottom": False,
    "axes.spines.left": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def export(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=240, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def chart(title, subtitle, *, left=.21, right=.96, height=4.45):
    fig, ax = plt.subplots(figsize=(9.2, height))
    fig.subplots_adjust(left=left, right=right, top=.775, bottom=.155)
    fig.text(.035, .91, title, fontsize=15, weight="bold")
    fig.text(.035, .827, subtitle, fontsize=10.5, color=MUTED)
    ax.set_axisbelow(True)
    ax.tick_params(pad=7)
    return fig, ax


def risks(summary, dest):
    comparisons = summary["comparisons"]
    complete = summary["bootstrap"]["draws"] == 5000
    selected = ["G_vs_MC", "J_vs_MC", "C24_vs_MC24", "C32_vs_MC32"]
    cal = sum(s["observed"] for s in summary["coverage"] if s["phase"] == "cal")
    confirm = summary["groups"] - cal
    note = "横线为确认集 95% 配对重抽区间" if complete else "确认集覆盖不全，图中仅显示点估计"
    fig, ax = chart("固定日志下，全参数更新的均方误差降幅",
                    f"正值表示候选误差较低。{note}。", left=.22, right=.87, height=4.8)
    extremes = [0]
    handles = []
    for phase, label, offset, color, marker in [
        ("cal", f"校准 {cal} 题", .17, MUTED, "o"),
        ("confirm", f"确认 {confirm}/96 题", -.17, TEAL, "D"),
    ]:
        for i, key in enumerate(selected):
            point = comparisons[phase][key]
            y = len(selected)-i-1+offset
            x = 100*point["gain"]
            lo, hi = (100*value for value in point["ci95"]) if point["ci95"] else (x, x)
            extremes.extend([lo, hi, x])
            if hi > lo:
                ax.plot([lo, hi], [y, y], color=color, lw=1.8, marker="|", ms=8, zorder=2)
            dot = ax.scatter(x, y, marker=marker, s=47, color=color, zorder=3,
                             edgecolor="white", linewidth=.8, label=label)
            if i == 0:
                handles.append(dot)
            ax.text(1.025, y, f"{x:+.1f}%", transform=ax.get_yaxis_transform(), va="center",
                    color=color, weight="bold" if phase == "confirm" else "normal")
    ax.set_xlim(min(extremes)-6, max(extremes)+6)
    ax.axvline(0, lw=1.15, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.set_yticks([3, 2, 1, 0], labels=[key.replace("_vs_", " 对 ") for key in selected])
    ax.set_ylim(-.55, 3.55)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    fig.legend(handles=handles, frameon=False, ncol=2, loc="upper right",
               bbox_to_anchor=(.98, .987), fontsize=10, columnspacing=.9, handletextpad=.3)
    fig.text(.036, .026, "降幅 = 1 − 候选 MSE / 对照 MSE。每个种子内等题，三个种子等权。", color=MUTED, fontsize=10)
    export(fig, dest / "calibration_gains")


def timing(costs, dest):
    cal = [row for row in costs if row["phase"] == "cal"]
    seeds = sorted({row["seed"] for row in cal})
    if len(seeds) != 3 or any(sum(r["seed"] == s for r in cal) != 8 for s in seeds):
        raise ValueError("Timing chart needs exactly eight calibration groups per seed")
    fig, ax = chart("校准的主要耗时来自混合奖励题",
                    "每点代表一题，包含 8 条回答。菱形表示执行了 18 个整组反向方向的混合题。",
                    left=.17, right=.94)
    means = []
    for mixed, color, marker in ((False, BLUE, "o"), (True, ORANGE, "D")):
        selected = [r for r in cal if (0 < int(r["correct"]) < 8) == mixed]
        secs = [float(r["elapsed_s"]) for r in selected]
        name = "混合奖励" if mixed else "恒定奖励"
        means.append(f"{name} {len(secs)} 题，平均 {statistics.mean(secs)/60:.2f} 分钟")
        for row in selected:
            y = 2 - seeds.index(row["seed"]) + .073 * (int(row["index"]) - 3.5)
            ax.scatter(float(row["elapsed_s"])/60, y, s=43, color=color, marker=marker,
                       edgecolor="white", linewidth=.7, zorder=3)
    fig.subplots_adjust(bottom=.22)
    ax.set_yticks([2, 1, 0], labels=seeds)
    ax.set_xlim(left=0)
    ax.set_ylim(-.51, 2.51)
    ax.set_xlabel("每题实测用时（分钟，两张卡共同执行）", labelpad=5)
    ax.grid(axis="x", color=GRID, linewidth=.7)
    fig.text(.036, .022, "   ·   ".join(means), fontsize=10, color=MUTED)
    export(fig, dest / "calibration_runtime")


def payload(summary, dest):
    totals, tokens = summary["payload_totals"], summary["total_valid_tokens"]
    values = [(name, totals[name]/tokens) for name in ("C24", "MC24", "MC32", "G", "J", "TOP32", "L0")]
    if totals["C32"] != totals["MC"] or totals["MC"] != totals["G"]:
        raise ValueError("Expected four bytes per effective position")
    captions = ["C24", "MC24", "MC32", "MC / G / C32", "P / Ptail / J", "TOP32", "L0 全行等效"]
    fig, ax = chart("每个有效位置的单复本通信量",
                    f"{tokens:,} 个有效位置。MC24 和 MC32 按题打包 18 位编号，取实际总字节除以位置数。",
                    left=.18, right=.95, height=4.9)
    ax.set_xscale("log")
    ax.set_xlim(1, 8e6)
    ax.set_xticks([1, 10, 100, 1000, 10000, 100000, 1000000],
                  labels=["1", "10", "100", "1,000", "10,000", "100,000", "1,000,000"])
    ax.grid(axis="x", color=GRID, linewidth=.75)
    ax.minorticks_off()
    for i, (name, value) in enumerate(values):
        y = len(values)-i-1
        c = MUTED if name == "L0" else (BLUE if name in ("MC24", "MC32") else TEAL)
        ax.hlines(y, 1, value, color=c, alpha=.58, lw=2)
        ax.scatter(value, y, s=39, facecolor="white" if name == "L0" else c, edgecolor=c, zorder=3)
        label = f"{value:.5f}" if name in ("MC24", "MC32") else f"{value:,.0f}"
        ax.annotate(label+" B", (value, y), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=10, color=c)
    ax.set_yticks(range(len(values)), labels=captions[::-1])
    ax.set_ylim(-.5, len(values)-.5)
    fig.text(.035, .033, "横轴使用对数刻度。L0 按 151,936 个 FP32 值折算。其余方法统计实际编码字节。", fontsize=10, color=MUTED)
    export(fig, dest / "payload_cost")


def certificate(dest):
    data = json.loads((VERSION / "verification/theory_checks.json").read_bytes())["finite_certificate"]
    fig, ax = chart("均匀参考分布下，单次查询的最坏风险界",
                    "词表 151,936，逐表无偏。柱高为公开连续时钟加赢家的下界，减去逐半径选系数的码字上界。",
                    left=.12, right=.965, height=4.2)
    rows = data["rows"]
    for key, label, offset, color in [("c24_ceil", "24 位", -.18, BLUE), ("c32_ceil", "32 位", .18, TEAL)]:
        gaps = [(r["g_floor"]-r[key])/data["risk_scale"] for r in rows]
        bars = ax.bar([i+offset for i in range(len(gaps))], gaps, .33, label=label, color=color)
        ax.bar_label(bars, fmt="%.5f", fontsize=9, color=INK, padding=3)
    fig.subplots_adjust(bottom=.19)
    ax.set_xticks(range(len(rows)), labels=[str(float(Fraction(r["tv"]))) for r in rows])
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.set_ylim(0, .045)
    ax.set_ylabel("风险界之差")
    ax.set_xlabel("总变差半径", labelpad=2)
    ax.legend(ncol=2, loc="upper right", frameon=False, columnspacing=.8, fontsize=9)
    export(fig, dest / "finite_certificate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=VERSION/"runs/RUN-001")
    args = parser.parse_args()
    summary = json.loads((args.run/"summary.json").read_bytes())
    with (args.run/"costs.csv").open(encoding="utf-8", newline="") as file:
        costs = list(csv.DictReader(file))
    if len(costs) != summary["groups"] or sum(int(r["valid_tokens"]) for r in costs) != summary["total_valid_tokens"]:
        raise ValueError("Coverage differs between summary and group receipts")
    dest = args.run / "figures"
    dest.mkdir(exist_ok=True)
    risks(summary, dest)
    timing(costs, dest)
    payload(summary, dest)
    certificate(dest)


if __name__ == "__main__":
    main()
