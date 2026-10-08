"""Separate task / control TCA at the cross-validated rank: matched components side by side.

Reads figures/tca_factors_rank3.csv (export_tca_factors.m). Task components are
matched one-to-one to control components by the cosine of their spatial factors
(Hungarian assignment). Writes figures/TCA_Groups_Rank3{,_Unbalanced}.{svg,png}.
Run: python3 plot_tca_groups.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

FIG_DIR = Path(__file__).parent / "figures"
BIN_CM = 5
AREAS = ["DMS", "DLS", "ACC", "V1", "CA1"]
COLOURS = {"task": "#1f6fb4", "control": "#d9822b"}
factors = pd.read_csv(FIG_DIR / "tca_factors_rank3.csv")


def factor(variant, mode):
    d = factors[(factors.variant == variant) & (factors["mode"] == mode)]
    return d.pivot(index="index", columns="component", values="value")


for suffix, title in (("", "balanced (areas subsampled to the smallest)"), ("_unbalanced", "unbalanced (all units)")):
    task_v, ctrl_v = "task" + suffix, "control" + suffix
    s_task, s_ctrl = factor(task_v, "spatial"), factor(ctrl_v, "spatial")
    cos = (s_task.T.values @ s_ctrl.values) / np.outer(np.linalg.norm(s_task, axis=0), np.linalg.norm(s_ctrl, axis=0))
    rows, cols = linear_sum_assignment(-cos)
    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 3 * len(rows)))
    for r, (i, j) in enumerate(zip(rows, cols)):
        pairs = (("task", task_v, i + 1), ("control", ctrl_v, j + 1))
        for group, variant, comp in pairs:
            sp = factor(variant, "spatial")[comp]
            axes[r, 0].plot(sp.index * BIN_CM - BIN_CM / 2, sp.values, color=COLOURS[group], label=f"{group} C{comp}")
            tr = factor(variant, "trial")[comp]
            axes[r, 1].plot(tr.index, tr.values, "o-", ms=3, color=COLOURS[group], label=f"{group} C{comp}")
            neu = factors[(factors.variant == variant) & (factors["mode"] == "neuron") & (factors.component == comp)]
            by_area = neu.groupby("area").value
            x = np.arange(len(AREAS)) + (-0.2 if group == "task" else 0.2)
            axes[r, 2].bar(x, [by_area.mean().get(a, np.nan) for a in AREAS], 0.4,
                           yerr=[by_area.sem().get(a, np.nan) for a in AREAS], color=COLOURS[group], label=group)
        axes[r, 0].axvspan(100, 125, color="0.9", lw=0, zorder=0)
        axes[r, 0].axvspan(125, 168.75, color="#e6f2e6", lw=0, zorder=0)
        axes[r, 0].set(xlabel="corridor position (cm)", ylabel="spatial factor (max = 1)",
                       title=f"spatial: cosine task-control = {cos[i, j]:.2f}")
        for edge in (10.5, 20.5):
            axes[r, 1].axvline(edge, color="k", ls=":", lw=1)
        axes[r, 1].set(xlabel="aligned trial slot (1-10 naive | LP-10..-1 | LP+1..+10)",
                       ylabel="trial factor (max = 1)", title="trial factor")
        axes[r, 2].set_xticks(range(len(AREAS)), AREAS)
        axes[r, 2].set(ylabel="neuron weight (a.u.)", title="mean neuron weight by area ± SEM (units)")
        for ax in axes[r]:
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f"Separate task and Control 1 TCA, rank 3 (cross-validated), {title}\n"
                 "rows = task components matched to control components by spatial-factor cosine; "
                 "grey = visual zone, green = reward zone (task corridor)", fontsize=10)
    fig.tight_layout()
    name = "TCA_Groups_Rank3" + ("_Unbalanced" if suffix else "")
    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=120)
    print(f"wrote figures/{name}.{{svg,png}}", tuple(int(v * 120) for v in fig.get_size_inches()))
