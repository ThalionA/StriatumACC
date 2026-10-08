"""Plot first-20-trial reliability per group x area, with a logistic fitted to each group mean.

Reads figures/reliability_first_trials_by_animal.csv (IntegratedAll_v1 export).
Writes figures/Reliability_First20_Sigmoid.{svg,png}.
Run: python3 plot_reliability_sigmoid.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reliability_sigmoid import LAST_TRIAL, fit_models, logistic

FIG_DIR = Path(__file__).parent / "figures"
GROUPS = ["Task (Spatial)", "Control 1 (Spatial)", "Control 2 (Temporal)"]
COLOURS = {"Task (Spatial)": "#1f6fb4", "Control 1 (Spatial)": "#d9822b", "Control 2 (Temporal)": "#7a7a7a"}
ROWS = ["DMS", "DLS", "ACC", "VELOCITY"]
FIRST_FIT = 3

table = pd.read_csv(FIG_DIR / "reliability_first_trials_by_animal.csv")
fig, axes = plt.subplots(len(ROWS), 1, figsize=(10, 2.4 * len(ROWS)), sharex=True)
for ax, area in zip(axes, ROWS):
    for group in GROUPS:
        d = table[(table.group == group) & (table.area == area)]
        if d.empty:
            continue
        wide = d.pivot(index="animal", columns="trial", values="reliability")
        mean, sem = wide.mean(), wide.sem()
        ax.plot(mean.index, mean.values, "o", ms=3, color=COLOURS[group])
        ax.fill_between(mean.index, mean - sem, mean + sem, color=COLOURS[group], alpha=0.15, lw=0)
        fit_t = mean.index[mean.index >= FIRST_FIT].values.astype(float)
        p = fit_models(fit_t, mean.loc[fit_t].values)["logistic"]["params"]
        grid = np.linspace(FIRST_FIT, LAST_TRIAL, 200)
        ax.plot(grid, logistic(grid, *p), color=COLOURS[group],
                label=f"{group} (n={len(wide)}; logistic t50={p[2]:.1f})")
        if d.shuffle.notna().any():
            shuf = d.pivot(index="animal", columns="trial", values="shuffle").mean()
            ax.plot(shuf.index, shuf.values, "--", lw=1, color=COLOURS[group], alpha=0.6)
    ax.axvspan(0.5, FIRST_FIT - 0.5, color="0.9", lw=0)
    ax.set_ylabel(f"{area}\nreliability (Pearson r)" if area != "VELOCITY" else "velocity profile\nreliability (Pearson r)")
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
axes[-1].set_xlabel("Trial (5-trial window centre; grey = truncated windows, not fitted)")
axes[-1].set_xticks(range(1, LAST_TRIAL + 1, 2))
fig.suptitle("Trial-to-trial reliability over the first 20 trials\n"
             "mean ± SEM across animals; line = logistic fit to the group mean; dashed = trial shuffle", fontsize=10)
fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(FIG_DIR / f"Reliability_First20_Sigmoid.{ext}", dpi=150)
print("wrote figures/Reliability_First20_Sigmoid.{svg,png}",
      "png px:", tuple(int(v * 150) for v in fig.get_size_inches()))
