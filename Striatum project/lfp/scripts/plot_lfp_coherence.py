"""Coherence between areas along the corridor and across learning -- descriptive.

Reads ``results/lfp_coherence_<cohort>.csv`` (``run_lfp_coherence.py``). For each
cohort, measure (magnitude-squared coherence, |imaginary coherency|) and pair
group (within a probe, across probes): rows = area pairs, columns = bands,
x = corridor position, one line per learning epoch (mean ± SEM over animals),
grey = the shuffled-trial floor, dotted line = reward-zone entry. Vertical
bipolar signals; a last figure compares them with monopolar. No tests.

    /opt/anaconda3/bin/python scripts/plot_lfp_coherence.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from striatum_lfp import config, figstyle, trials  # noqa: E402

BANDS = ("theta", "beta", "low_gamma", "high_gamma")
MEASURES = {"msc": ("msc", "floor_msc", "magnitude-squared coherence"),
            "imag": ("abs_imag", "floor_abs_imag", "|imaginary coherency|")}
EPOCH_COLOUR = {"Naive": "#9ecae1", "Intermediate": "#4292c6", "Expert": "#08306b"}
REWARD_ZONE_CM = 125.0          # reward-zone entry, bin 25 of the 5 cm grid
COHORT_LABEL = {"task": "Task", "control": "Control 1"}


def load(cohort: str) -> list[dict]:
    path = config.RESULTS_DIR / f"lfp_coherence_{cohort}.csv"
    if not path.exists():
        return []
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("msc", "abs_imag", "floor_msc", "floor_abs_imag", "position_cm"):
            r[k] = float(r[k])
    return rows


def mean_sem(values) -> tuple[float, float, int]:
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if not v.size:
        return np.nan, np.nan, 0
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0, v.size


def grid(rows, field):
    """{(pair, band, epoch): {position: [per-animal values]}}."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[(r["pair"], r["band"], r["epoch"])][r["position_cm"]].append(r[field])
    return out


def pair_order(rows):
    area_rank = {a: i for i, a in enumerate(config.AREAS)}
    pairs = {(r["pair"], r["area_a"], r["area_b"]) for r in rows}
    return [p for p, _, _ in sorted(pairs, key=lambda t: (area_rank[t[1]], area_rank[t[2]]))]


def figure(rows, cohort, measure, cross: bool) -> None:
    value, floor_field, label = MEASURES[measure]
    sel = [r for r in rows if r["reference"] == "bipolar"
           and (r["cross_probe"] == "True") == cross]
    if not sel:
        return
    pairs = pair_order(sel)
    vals, floors = grid(sel, value), grid(sel, floor_field)
    fig, axes = plt.subplots(len(pairs), len(BANDS), squeeze=False, sharex=True,
                             figsize=(3.1 * len(BANDS), 1.9 * len(pairs) + 1.2))
    for pi, pair in enumerate(pairs):
        n_animals = len({r["mouse_id"] for r in sel if r["pair"] == pair})
        for bi, band in enumerate(BANDS):
            ax = axes[pi][bi]
            fl = defaultdict(list)
            for ep in trials.EPOCHS:
                for pos, v in floors[(pair, band, ep)].items():
                    fl[pos] += v
            if fl:
                xs = sorted(fl)
                f = [np.nanmean(fl[x]) for x in xs]
                ax.fill_between(xs, 0, f, color="0.88", lw=0, zorder=0)
            for ep in trials.EPOCHS:
                cells = vals[(pair, band, ep)]
                if not cells:
                    continue
                xs = sorted(cells)
                stats = [mean_sem(cells[x]) for x in xs]
                m = np.array([s[0] for s in stats])
                e = np.array([s[1] for s in stats])
                ax.plot(xs, m, "-o", ms=2.5, lw=1.4, color=EPOCH_COLOUR[ep], label=ep)
                ax.fill_between(xs, m - e, m + e, color=EPOCH_COLOUR[ep], alpha=0.18, lw=0)
            ax.axvline(REWARD_ZONE_CM, color="#b3001b", lw=0.8, ls=":")
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=6.5)
            if pi == 0:
                ax.set_title(figstyle.BAND_LABEL[band], fontsize=9)
            if bi == 0:
                ax.set_ylabel(f"{pair}\nN = {n_animals}", fontsize=8)
            if pi == len(pairs) - 1:
                ax.set_xlabel("corridor position (cm)", fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    kind = "across probes" if cross else "within a probe"
    fig.suptitle(f"{COHORT_LABEL[cohort]} — {label}, area pairs {kind} (vertical bipolar)\n"
                 "lines = epoch mean ± SEM over animals; grey = shuffled-trial floor; "
                 "dotted = reward zone; 25 cm windows, 10 trials per epoch", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    figstyle.save_pair(fig, f"lfp_coherence_{measure}_{'cross' if cross else 'within'}_{cohort}")


def reference_figure(by_cohort) -> None:
    """Bipolar vs monopolar, averaged over position and epoch, per pair and band."""
    fig, axes = plt.subplots(len(by_cohort), 2, squeeze=False,
                             figsize=(13, 3.6 * len(by_cohort)))
    for ci, (cohort, rows) in enumerate(by_cohort.items()):
        pairs = pair_order(rows)
        for mi, measure in enumerate(MEASURES):
            value, _, label = MEASURES[measure]
            ax = axes[ci][mi]
            x = np.arange(len(pairs) * len(BANDS))
            for off, ref, colour in ((-0.2, "monopolar", "#c6c2bb"), (0.2, "bipolar", "#1c6b58")):
                per = defaultdict(lambda: defaultdict(list))
                for r in rows:
                    if r["reference"] == ref:
                        per[(r["pair"], r["band"])][r["mouse_id"]].append(r[value])
                means = [mean_sem([np.mean(v) for v in per[(p, b)].values()])[0]
                         for p in pairs for b in BANDS]
                ax.bar(x + off, means, 0.4, color=colour, label=ref)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{p} {b[:5]}" for p in pairs for b in BANDS],
                               rotation=90, fontsize=5.5)
            ax.set_ylabel(label, fontsize=8)
            ax.set_title(f"{COHORT_LABEL[cohort]} — mean over positions and epochs", fontsize=9)
            if ci == 0 and mi == 0:
                ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Referencing: vertical bipolar vs monopolar coherence", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    figstyle.save_pair(fig, "lfp_coherence_reference")


def main() -> None:
    by_cohort = {c: rows for c in ("task", "control") if (rows := load(c))}
    if not by_cohort:
        print("[plot] no coherence tables; run scripts/run_lfp_coherence.py first")
        return
    for cohort, rows in by_cohort.items():
        for measure in MEASURES:
            for cross in (False, True):
                figure(rows, cohort, measure, cross)
    reference_figure(by_cohort)


if __name__ == "__main__":
    main()
