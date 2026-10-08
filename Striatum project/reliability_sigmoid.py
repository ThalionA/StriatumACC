"""Early rise in single-unit trial-to-trial reliability over the first 20 trials.

Input: figures/reliability_first_trials_by_animal.csv (IntegratedAll_v1 export):
per animal x trial, the mean over units of the 5-trial moving-window spatial-
profile correlation (Section 6), plus VELOCITY/LICKS profile reliability (4.4).

Per animal x area, four models are fitted: flat, linear, saturating exponential
and 4-parameter logistic. They are ranked by AICc, which is DESCRIPTIVE only:
neighbouring trials share 4 of 5 window trials, so residuals are autocorrelated
and AICc overstates the evidence. Inference is at the animal level (paired and
Welch t): early (windows centred on the first 5 fitted trials) vs late (16-20),
which share no trials, and the logistic's predicted rise across the fit range.

Run: python3 reliability_sigmoid.py   (writes figures/reliability_sigmoid_*.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import ttest_1samp, ttest_ind, ttest_rel

HALF_WIN = 2                      # IntegratedAll_v1 window_size = 5
LAST_TRIAL = 20
LATE = range(16, LAST_TRIAL + 1)


def EARLY(first_trial):
    return range(first_trial, first_trial + 5)


def logistic(t, base, amp, t50, slope):
    return base + amp / (1.0 + np.exp(-(t - t50) / slope))


def _aicc(rss, n, k):
    return n * np.log(rss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def fit_models(t, r):
    """Fit flat/linear/saturating/logistic to one trajectory; return params, AICc, predicted rise."""
    t, r = np.asarray(t, float), np.asarray(r, float)
    n, t0, t1 = t.size, t.min(), t.max()
    span = np.ptp(r) or 0.01
    fits = {}

    def record(name, f, p):
        pred = f(t, *p)
        fits[name] = {"params": np.asarray(p), "aicc": _aicc(np.sum((r - pred) ** 2), n, len(p)),
                      "predicted_rise": float(f(np.array([t1]), *p)[0] - f(np.array([t0]), *p)[0])}

    record("flat", lambda x, c: np.full_like(x, c), [r.mean()])
    record("linear", lambda x, a, b: a + b * x, np.polyfit(t, r, 1)[::-1])

    def saturating(x, base, amp, tau):
        return base + amp * (1 - np.exp(-(x - t0) / tau))
    p, _ = curve_fit(saturating, t, r, p0=[r[0], r[-1] - r[0], 3.0],
                     bounds=([-1, -2, 0.2], [1, 2, 50]), maxfev=20000)
    record("saturating", saturating, p)

    # Multi-start over the midpoint: the logistic surface has local minima.
    best = None
    for t50 in np.linspace(t0, t1, 7):
        for slope in (0.5, 2.0):
            try:
                p, _ = curve_fit(logistic, t, r, p0=[r.min(), span * np.sign(r[-1] - r[0] or 1), t50, slope],
                                 bounds=([-1, -2, t0 - 5, 0.2], [1, 2, t1 + 5, 10]), maxfev=20000)
            except RuntimeError:
                continue
            rss = np.sum((r - logistic(t, *p)) ** 2)
            if best is None or rss < best[0]:
                best = (rss, p)
    record("logistic", logistic, best[1])
    return fits


def summarise(df, first_trial=3):
    """Per-animal fits and the group x area animal-level tests."""
    df = df[(df.trial >= first_trial) & (df.trial <= LAST_TRIAL)]
    early = list(EARLY(first_trial))
    per_animal = []
    for (group, area, animal), d in df.groupby(["group", "area", "animal"]):
        d = d.sort_values("trial")
        if len(d) < LAST_TRIAL - first_trial + 1:
            continue                              # incomplete trajectory
        fits = fit_models(d.trial.values, d.reliability.values)
        base, amp, t50, slope = fits["logistic"]["params"]
        per_animal.append({
            "group": group, "area": area, "animal": animal,
            "early": d[d.trial.isin(early)].reliability.mean(),
            "late": d[d.trial.isin(LATE)].reliability.mean(),
            "base": base, "amp": amp, "t50": t50, "slope": slope,
            "logistic_rise": fits["logistic"]["predicted_rise"],
            "best_model": min(fits, key=lambda m: fits[m]["aicc"]),
            **{f"aicc_{m}": fits[m]["aicc"] for m in fits},
        })
    per_animal = pd.DataFrame(per_animal)

    rows = []
    for (group, area), d in per_animal.groupby(["group", "area"]):
        n = len(d)
        rise = d.logistic_rise
        rows.append({
            "group": group, "area": area, "n": n,
            "early": d.early.mean(), "late": d.late.mean(),
            "late_minus_early": (d.late - d.early).mean(),
            "n_up": int((d.late > d.early).sum()),
            "early_late_p": ttest_rel(d.late, d.early).pvalue if n >= 3 else np.nan,
            "logistic_rise": rise.mean(),
            "logistic_rise_p": ttest_1samp(rise, 0).pvalue if n >= 3 else np.nan,
            "t50_median": d.t50.median(),
            "n_t50_at_bound": int(((d.t50 <= first_trial - 4.9) | (d.t50 >= LAST_TRIAL + 4.9)).sum()),
            **{f"best_{m}": int((d.best_model == m).sum()) for m in ("flat", "linear", "saturating", "logistic")},
        })
    return pd.DataFrame(rows), per_animal


def task_vs_control(per_animal, control="Control 1 (Spatial)"):
    """Welch t on the late-minus-early change, task vs one control group, per area."""
    per_animal = per_animal.assign(change=per_animal.late - per_animal.early)
    rows = []
    for area, d in per_animal.groupby("area"):
        x = d[d.group == "Task (Spatial)"].change
        y = d[d.group == control].change
        if len(x) >= 3 and len(y) >= 3:
            res = ttest_ind(x, y, equal_var=False)
            rows.append({"area": area, "control": control, "n_task": len(x), "n_ctrl": len(y),
                         "task_change": x.mean(), "ctrl_change": y.mean(), "t": res.statistic, "p": res.pvalue})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fig_dir = Path(__file__).parent / "figures"
    table = pd.read_csv(fig_dir / "reliability_first_trials_by_animal.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 3)
    for first_trial, tag in ((3, "primary"), (1, "sensitivity")):
        summary, per_animal = summarise(table, first_trial)
        contrast = pd.concat([task_vs_control(per_animal, c) for c in ("Control 1 (Spatial)", "Control 2 (Temporal)")])
        print(f"\n=== trials {first_trial}-{LAST_TRIAL} ({tag}) ===\n{summary.to_string(index=False)}\n\n{contrast.to_string(index=False)}")
        summary.to_csv(fig_dir / f"reliability_sigmoid_summary_from{first_trial}.csv", index=False)
        per_animal.to_csv(fig_dir / f"reliability_sigmoid_per_animal_from{first_trial}.csv", index=False)
