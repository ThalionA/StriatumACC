"""Known-answer tests for reliability_sigmoid (run: python3 -m pytest test_reliability_sigmoid.py)."""
import numpy as np
import pandas as pd

from reliability_sigmoid import fit_models, logistic, summarise

TRIALS = np.arange(3, 21, dtype=float)


def test_logistic_parameters_recovered():
    rng = np.random.default_rng(0)
    r = logistic(TRIALS, 0.20, 0.10, 8.0, 1.5) + rng.normal(0, 0.005, TRIALS.size)
    fits = fit_models(TRIALS, r)
    base, amp, t50, _slope = fits["logistic"]["params"]
    assert abs(base - 0.20) < 0.02
    assert abs(amp - 0.10) < 0.02
    assert abs(t50 - 8.0) < 1.0
    assert min(fits, key=lambda m: fits[m]["aicc"]) in {"logistic", "saturating"}


def test_flat_data_prefers_flat_and_no_amplitude():
    rng = np.random.default_rng(1)
    r = 0.25 + rng.normal(0, 0.01, TRIALS.size)
    fits = fit_models(TRIALS, r)
    assert fits["flat"]["aicc"] < fits["logistic"]["aicc"]
    # A flat line has no rise: the fitted step must be within noise of zero.
    assert abs(fits["logistic"]["predicted_rise"]) < 0.03


def _synthetic_table(amp_task, amp_ctrl, n_task=12, n_ctrl=6, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for group, amp, n in [("Task (Spatial)", amp_task, n_task), ("Control 1 (Spatial)", amp_ctrl, n_ctrl)]:
        for animal in range(1, n + 1):
            r = logistic(np.arange(1, 21.0), 0.2, amp, 7.0, 1.5) + rng.normal(0, 0.01, 20)
            rows += [(group, "DMS", animal, t + 1, r[t], np.nan) for t in range(20)]
    return pd.DataFrame(rows, columns=["group", "area", "animal", "trial", "reliability", "shuffle"])


def test_summary_detects_rise_in_task_only():
    summary, per_animal = summarise(_synthetic_table(0.08, 0.0), first_trial=3)
    task = summary.set_index("group").loc["Task (Spatial)"]
    ctrl = summary.set_index("group").loc["Control 1 (Spatial)"]
    assert task["early_late_p"] < 0.001 and task["late_minus_early"] > 0.05
    assert ctrl["early_late_p"] > 0.01
    assert set(per_animal.columns) >= {"group", "area", "animal", "amp", "t50", "best_model"}


def test_early_and_late_windows_share_no_trials():
    # 5-trial windows centred on 3..7 span trials 1..9; on 16..20 span 14..22.
    from reliability_sigmoid import EARLY, HALF_WIN, LATE
    assert max(EARLY(3)) + HALF_WIN < min(LATE) - HALF_WIN
