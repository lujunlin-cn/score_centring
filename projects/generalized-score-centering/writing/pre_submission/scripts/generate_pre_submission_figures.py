"""Generate pre-submission figures from the audited RUN-003 summary."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / "experiments/EXP-002/v1.4/engineering/run003_extract/verify003/summary.json"
OUT = ROOT / "writing/pre_submission/figures"
OUT.mkdir(parents=True, exist_ok=True)
summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
comparisons = summary["comparisons"]["development"]

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
labels = ["C23 / MC6", "DC23 / DMC6", "MC6 / Ptail"]
keys = ["C23_vs_MC6", "DC23_vs_DMC6", "MC6_vs_Ptail"]
colors = ["#0072B2", "#009E73", "#D55E00"]
fig, ax = plt.subplots(figsize=(6.75, 2.8))
y = np.arange(len(labels))
for i, (label, key, color) in enumerate(zip(labels, keys, colors)):
    item = comparisons[key]
    gain = 100 * item["gain"]
    lo, hi = [100 * x for x in item["ci95"]]
    ax.errorbar(gain, i, xerr=[[gain - lo], [hi - gain]], fmt="o", color=color,
                capsize=4, markersize=5, linewidth=1.4, label=label)
ax.axvline(0, color="#555555", linewidth=0.8)
ax.axvline(5, color="#999999", linewidth=0.8, linestyle="--")
ax.set_yticks(y, labels)
ax.set_xlabel("Equal-seed MSE reduction (%)")
ax.set_xlim(-5, 80)
ax.grid(axis="x", alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "fixed_track_effects.pdf", bbox_inches="tight")
fig.savefig(OUT / "fixed_track_effects.svg", bbox_inches="tight")
plt.close(fig)

seed_gains = np.array([comparisons["C23_vs_MC6"]["seed_gains"],
                       comparisons["DC23_vs_DMC6"]["seed_gains"]]).T * 100
fig, ax = plt.subplots(figsize=(3.25, 2.5))
x = np.arange(3)
ax.plot(x, seed_gains[:, 0], "o-", label="C23 / MC6", color="#0072B2")
ax.plot(x, seed_gains[:, 1], "s--", label="DC23 / DMC6", color="#009E73")
ax.axhline(5, color="#999999", linewidth=0.8, linestyle="--")
ax.set_xticks(x, ["S1", "S2", "S3"])
ax.set_ylabel("MSE reduction (%)")
ax.set_ylim(0, max(seed_gains.max() * 1.2, 10))
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "seed_effects.pdf", bbox_inches="tight")
fig.savefig(OUT / "seed_effects.svg", bbox_inches="tight")
plt.close(fig)

print("generated", OUT / "fixed_track_effects.pdf", OUT / "seed_effects.pdf")
