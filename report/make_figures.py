"""Figures for the progress report, from results/v3 (run from the repo root)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = Path("results/v3")
OUT = Path("report/figures")
MODELS = {"length": "Length only", "rules_mean": "Rules only (mean)", "rules_mean+length": "Rules (mean) + length"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
BUCKETS = ["chosen more verbose", "equal verbosity", "rejected more verbose"]

v = pd.read_csv(RUN / "verbosity_split.csv", index_col=0).loc[BUCKETS]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.3, 2.1))
x, w = np.arange(len(BUCKETS)), 0.26
for k, (m, label) in enumerate(MODELS.items()):
    bars = ax.bar(x + (k - 1) * w, v[m], w - 0.03, color=COLORS[k], label=label)
    ax.bar_label(bars, fmt="%.2f", fontsize=6, padding=1, color="#52514e")
ax.axhline(0.5, color="#8a8984", lw=0.8, ls="--")
ax.set_xticks(x, [f"{b.replace(' more', chr(10) + 'more')}\n(n={int(n)})" for b, n in zip(BUCKETS, v.n)])
ax.set_ylabel("Held-out pairwise accuracy")
ax.set_ylim(0, 1.08)
ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color="#e5e4df", lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "verbosity_split.pdf")
fig.savefig(OUT / "verbosity_split.png", dpi=200)
