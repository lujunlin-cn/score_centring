"""Bilingual experiment figure candidate. Read only the two audited evaluation sets."""

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compose_figure_1_sampling_ticket import (
    ANALYSIS, CJK, COMPARISON, EXP, LATIN, MUTED, NAVY, ROOT, label, result, validate_labels,
)
from figure_1_redraws import AMBER, BLUE, STYLE


WIDTH, HEIGHT = 486, 183
METHODS = ("Ptail", "MC6", "C23", "TOP32")
DEV_SHA = "f006ead582318d19994f619d811aec24c52be03bae2eea81da5c292f95e49d90"
SEEDS = (2026121401, 2026121402, 2026121403)


def read_tables():
    archive = EXP / "v1.4/engineering/run003_evidence.tar.gz"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DEV_SHA:
            raise ValueError("Development archive differs from RUN-003")
    with tarfile.open(archive, "r:gz") as bundle:
        dev = {name: bundle.extractfile("verify003/" + name).read() for name in ANALYSIS}

    root = EXP / "v1.5"
    audit = json.loads((root / "verification/strict_loader_audit.json").read_bytes())
    confirm = {name: (root / name).read_bytes() for name in ANALYSIS}
    for name, raw in confirm.items():
        if hashlib.sha256(raw).hexdigest() != audit["sha256"][name]:
            raise ValueError(f"Confirmation file differs from the audited copy: {name}")
    return (
        summarize(dev, "0.6B", "development", 8, "v1.4/RUN-003"),
        summarize(confirm, "1.7B", "confirmation", 48, "v1.5/R16b"),
    )


def summarize(records, model, phase, block_size, source):
    # Reuse the paper's percentile check. A seed's fractional gain is not its
    # contribution to the aggregate, which is a ratio of two equal-seed means.
    stats = result(model, phase, records, source)
    summary = json.loads(records["summary.json"])
    if tuple(summary["seed_order"]) != SEEDS or stats["groups"] != 3 * block_size:
        raise ValueError(f"Unexpected seed allocation in {source}")
    rows = list(csv.DictReader(records["metrics.csv"].decode().splitlines()))
    risks = {}
    for method in METHODS:
        values = [r for r in rows if r["method"] == method and r["phase"] == phase]
        if [r["seed"] for r in values] != [*map(str, SEEDS), "all"]:
            raise ValueError(f"Missing, duplicated or unsorted seeds for {method}")
        if [int(r["groups"]) for r in values] != [block_size] * 3 + [stats["groups"]]:
            raise ValueError(f"Group counts differ for {method}")
        mse = np.array([float(r["mse"]) for r in values])
        np.testing.assert_allclose(mse[:3].mean(), mse[3], rtol=1e-12)
        risks[method] = mse
    gains = 1 - risks["C23"] / risks["MC6"]
    frozen = summary["comparisons"][phase][COMPARISON]
    np.testing.assert_allclose(gains, [*frozen["seed_gains"], stats["gain"]], atol=1e-14, rtol=0)
    sizes = {m: summary["payload_totals"][m] / summary["total_valid_tokens"] for m in METHODS}
    if sizes != {"Ptail": 12, "MC6": 12, "C23": 12, "TOP32": 256}:
        raise ValueError(f"Unexpected message sizes in {source}")
    return dict(stats, gains=100 * gains, risks=risks, sizes=sizes)


def panel(fig, left, width):
    ax = fig.add_axes([left / WIDTH, (HEIGHT - 132) / HEIGHT, width / WIDTH, 93 / HEIGHT])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color("#9FAFBC")
    ax.spines["left"].set_linewidth(.6)
    ax.tick_params(axis="y", labelcolor=MUTED, color="#9FAFBC", labelsize=8, length=2.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, width)
    ax.grid(axis="y", color="#D9E2E8", linewidth=.45, linestyle=(0, (1.4, 3.2)))
    return ax


def estimates(ax, center, values, interval=None):
    # Three ordered seed observations and one aggregate, with no jitter.
    ax.scatter(center + np.array([-12, -5, 2]), values[:3], s=19, facecolor="#85B6DD",
               edgecolor=BLUE, linewidth=.7, zorder=3)
    x = center + 12
    if interval is not None:
        low, high = interval
        ax.vlines(x, low, high, colors=AMBER, linewidth=1.2)
        ax.hlines([low, high], x - 3, x + 3, colors=AMBER, linewidth=1.1)
    ax.scatter(x, values[3], marker="D", s=23, facecolor="#DE711D", edgecolor=AMBER,
               linewidth=.7, zorder=4)


def legend(sheet, zh):
    y = 174
    x = 114 if zh else 88
    sheet.scatter([x - 6, x, x + 6], [y] * 3, s=17, facecolor="#85B6DD", edgecolor=BLUE, lw=.7)
    label(sheet, x + 13, y, "三个种子，按顺序排列" if zh else "Seeds 1, 2 and 3 in order",
          8.2, MUTED, align="left")
    x = 226 if zh else 211
    sheet.scatter(x, y, marker="D", s=22, facecolor="#DE711D", edgecolor=AMBER, lw=.7)
    label(sheet, x + 8, y, "合并估计" if zh else "Aggregate", 8.2, MUTED, align="left")
    x = 284 if zh else 275
    sheet.vlines(x, y - 5, y + 5, color=AMBER, lw=1.1)
    sheet.hlines([y - 5, y + 5], x - 3, x + 3, color=AMBER, lw=1)
    label(sheet, x + 8, y, "图 (a) 的 95% 自助法区间" if zh else "95% bootstrap interval in (a)",
          8.2, MUTED, align="left")


def render(output, data, zh):
    def tr(en, cn):
        return cn if zh else en

    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=288, facecolor="white")
    sheet = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    sheet.set_axis_off()
    label(sheet, 3, 8, tr("(a)  MSE reduction at 12 bytes", "(a)  同为 12 字节时的 MSE 降幅"),
          10, NAVY, align="left", bold=True)
    label(sheet, 3, 23, tr("Adding 23 conditional redraws to the same six draws",
                          "在同样六次抽样上增加 23 次条件重抽"), 8.3, MUTED, align="left")
    label(sheet, 212, 8, tr("(b)  Full-gradient MSE on Qwen3-1.7B",
                            "(b)  Qwen3-1.7B 的全参数梯度重建 MSE"),
          10, NAVY, align="left", bold=True)
    label(sheet, 212, 23, tr("Error against full-vocabulary SC, shown on a log scale",
                            "以全词表 SC 为参照，纵轴为对数刻度"), 8.3, MUTED, align="left")
    a = panel(fig, 27, 163)
    a.set_ylim(0, 60)
    a.set_yticks(range(0, 61, 15), [f"{n}%" for n in range(0, 61, 15)])
    roles = (tr("Development", "开发集"), tr("Confirmation", "确认集"))
    for pos, stats, role in zip((41, 122), data, roles, strict=True):
        interval = np.array(stats["ci"]) * 100
        estimates(a, pos, stats["gains"], interval)
        label(a, pos, interval[1] + 5.8, f"{stats['gains'][3]:.2f}%", 9.3, AMBER, bold=True)
        label(sheet, 27 + pos, 142, stats["model"], 8.5, NAVY, bold=True)
        count = stats["groups"]
        label(sheet, 27 + pos, 155, tr(f"{role} ({count})", f"{role} · {count} 题"), 8.1, MUTED)

    b = panel(fig, 239, 245)
    b.set_yscale("log")
    b.set_ylim(1e3, 2e9)
    b.set_yticks([10**p for p in range(3, 10)], [rf"$10^{{{p}}}$" for p in range(3, 10)])
    b.minorticks_off()
    names = (tr("1-label tail", "单标签补尾"), tr("Six draws", "原始六抽"),
             tr("Pooled", "合并计数"), tr("Top-32 tail", "Top-32 补尾"))
    confirm = data[1]
    for pos, method, name in zip((30, 91, 152, 213), METHODS, names, strict=True):
        values = confirm["risks"][method]
        estimates(b, pos, values)
        exponent = int(np.floor(np.log10(values[3])))
        amount = values[3] / 10**exponent
        label(b, pos, max(values) * 3.2, rf"${amount:.3f}\times 10^{{{exponent}}}$", 9, AMBER)
        label(sheet, 239 + pos, 142, name, 8.3, NAVY, bold=True)
        label(sheet, 239 + pos, 155, f"{confirm['sizes'][method]:.0f} B", 8.1, MUTED)
    legend(sheet, zh)
    validate_labels(fig)
    stem = output / ("figure_3_reconstruction_zh" if zh else "figure_3_reconstruction")
    title = tr("Reconstructing the full score-centered gradient", "全词表得分中心化梯度的重建误差")
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "Title": title})
    fig.savefig(stem.with_suffix(".png"), dpi=360, metadata={"Title": title})
    svg = stem.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None, "Title": title})
    svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines()) + b"\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    output = parser.parse_args().out_dir
    results = read_tables()
    output.mkdir(exist_ok=True, parents=True)
    if CJK is None:
        raise RuntimeError("Install a Chinese font supported by the paper's figure scripts")
    with plt.rc_context({**STYLE, "font.sans-serif": [LATIN, CJK], "svg.hashsalt": "sc-recovery"}):
        for chinese in (False, True):
            render(output, results, chinese)
