"""Naive -> expert changes on full vs equal-length windows (tom_cca sync, 2026-10-08).

One figure, figures/length_matched_naive_expert.{svg,png}: rows = task learners (b25
canonical), task with position removed, yoked controls; columns = held-out CC1, IFI,
area-intrinsic Gini (y), connection-specific Gini (y), CCA-free Gini (y). Each panel
shows every animal's change (median over its pairs, later - earlier) on the full windows
and on the length-matched windows, joined by a line; the black bar is the median. Titles
carry the exact Wilcoxon p of each (animals as n). Data: results/length_matched*.csv.

Run:  python3 scripts/figs_length_matched.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import analyze_length_matched as alm  # noqa: E402  (inserts src/ on path itself)

FIGDIR = SCRIPTS.parent / "figures"
ROWS = [("", "task learners"), ("_posres", "task, position removed"),
        ("_control", "yoked controls")]
COLS = [("cc1", "held-out CC1"), ("ifi", "IFI (in-sample)"),
        ("gini_y", "Gini, area-intrinsic (y)"), ("gini_y_conn", "Gini, connection (y)"),
        ("gini_pearson_y", "Gini, CCA-free (y)")]
COLOUR = {"full": "#999999", "matched": "#0072B2"}


def main() -> None:
    fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(15, 8.4), squeeze=False)
    for i, (suffix, label) in enumerate(ROWS):
        path = alm.RESULTS / f"length_matched{suffix}.csv"
        d = pd.read_csv(path) if path.exists() else None
        for j, (m, title) in enumerate(COLS):
            ax = axes[i, j]
            ax.axhline(0, color="0.8", lw=0.8, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["full", "matched"], fontsize=8.5)
            ax.tick_params(labelsize=8)
            if j == 0:
                ax.set_ylabel(f"{label}\nexpert − naive", fontsize=9)
            if d is None:
                ax.text(0.5, 0.5, "not run", ha="center", transform=ax.transAxes)
                continue
            dt = d[d.transition == "naive->expert"]
            f = alm.deltas(dt, m, "full", True)
            mt = alm.deltas(dt, m, "matched", True)
            both = f.index.intersection(mt.index)
            for a in both:
                ax.plot([0, 1], [f[a], mt[a]], color="0.75", lw=0.8, zorder=1)
            for x, (kind, v) in enumerate((("full", f), ("matched", mt))):
                ax.plot(np.full(len(v), x), v, "o", ms=4.5, color=COLOUR[kind],
                        mec="white", mew=0.5, zorder=2)
                ax.plot([x - 0.18, x + 0.18], [v.median()] * 2, color="k", lw=2.2, zorder=3)
            tf, tm = alm.test(f), alm.test(mt)
            ax.set_title(f"{title}\nfull p={tf['p']:.3f} · matched p={tm['p']:.3f} (n={tm['n']})",
                         fontsize=8.5)
    fig.suptitle("Naive → expert change per animal (median over pairs), full windows vs "
                 "equal-length whole-trial windows (40 draws) — 25 ms bins, FS excluded, "
                 "partial CCA", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGDIR.mkdir(exist_ok=True)
    for ext, kw in (("svg", {}), ("png", {"dpi": 100})):
        fig.savefig(FIGDIR / f"length_matched_naive_expert.{ext}", **kw)
    plt.close(fig)
    print("wrote figures/length_matched_naive_expert.{svg,png}")


if __name__ == "__main__":
    main()
