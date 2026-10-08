"""Position-locked mean removal at the temporal-bin level.

For each unit, the expected activity at a bin is the unit's mean activity at that position
bin over the OTHER trials of the window (leave-one-trial-out map); the residual is activity
minus that expectation. CCA on residuals then measures trial-to-trial covariation between
areas rather than shared position coding. This is Han & Helmchen 2024's subtraction of the
stimulus-triggered average, and the temporal analogue of the spatial arm's `core.residualise`
(UNDERSTANDING D2), which subtracted the per-position-bin trial mean within an epoch.
Review-driven, 2026-09-22.

Ported verbatim from TomLearning ``tom_cca/position_residual.py`` (86d62d9, 2026-09-30) on
2026-10-08; changes: the relative import in :func:`synthetic_cc1`, which also passes the
generator's position grid to the fit (this port's default grid is 50 bins, Tom's 40).
"""
from __future__ import annotations

import numpy as np


def residualise(X: np.ndarray, pos: np.ndarray, trial: np.ndarray, n_pos: int = 40) -> np.ndarray:
    """``X`` (n_bins, n_units); ``pos`` in [0, 1); ``trial`` id per bin. Returns residuals of the
    same shape. Position bins with no other-trial data fall back to the unit's window mean."""
    X = np.asarray(X, dtype=float); pos = np.asarray(pos, dtype=float); trial = np.asarray(trial)
    pbin = np.clip((pos * n_pos).astype(int), 0, n_pos - 1)
    trials = np.unique(trial)
    if trials.size < 2:
        return X - X.mean(axis=0)
    # per-trial sums and counts per position bin -> leave-one-trial-out means by subtraction
    tot_sum = np.zeros((n_pos, X.shape[1])); tot_cnt = np.zeros(n_pos)
    np.add.at(tot_sum, pbin, X); np.add.at(tot_cnt, pbin, 1)
    R = np.empty_like(X)
    grand = X.mean(axis=0)
    for t in trials:
        m = trial == t
        s = np.zeros_like(tot_sum); c = np.zeros(n_pos)
        np.add.at(s, pbin[m], X[m]); np.add.at(c, pbin[m], 1)
        other_sum, other_cnt = tot_sum - s, tot_cnt - c
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_other = other_sum / other_cnt[:, None]
        mean_other[other_cnt == 0] = grand
        R[m] = X[m] - mean_other[pbin[m]]
    return R



def residualise_split(X: np.ndarray, pos: np.ndarray, trial: np.ndarray, train: np.ndarray,
                      n_pos: int = 40) -> np.ndarray:
    """Fold-respecting position removal (review C4, 2026-09-30). Training rows: leave-one-trial-out maps over the
    TRAINING trials only (``residualise`` on the training rows). Held-out rows: minus the mean map of all training
    trials; position bins with no training data fall back to the training mean. No held-out trial enters a training
    residual, so a cross-validated score on the residuals is not inflated by the removal itself."""
    X = np.asarray(X, dtype=float); pos = np.asarray(pos, dtype=float); trial = np.asarray(trial)
    train = np.asarray(train, dtype=bool)
    R = np.empty_like(X)
    R[train] = residualise(X[train], pos[train], trial[train], n_pos)
    test = ~train
    if test.any():
        pbin = np.clip((pos * n_pos).astype(int), 0, n_pos - 1)
        s = np.zeros((n_pos, X.shape[1])); c = np.zeros(n_pos)
        np.add.at(s, pbin[train], X[train]); np.add.at(c, pbin[train], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / c[:, None]
        m[c == 0] = X[train].mean(axis=0)
        R[test] = X[test] - m[pbin[test]]
    return R

SYNTH_CASES = ("none", "trial", "position")


def synthetic_pair(case: str, rng, n_trials: int = 5, n_bins: int = 2500, n_pos: int = 40, n_units: int = 25,
                   comm: float = 0.3, tuning: float = 0.3, gain_sd: float = 0.3):
    """Known-answer model of the position removal (2026-09-22; shared by the test suite and the
    Supplementary Fig. 1 panel since 2026-09-23). Two populations with random place tuning scaled by a
    shared per-trial gain, plus one of three signals added with weight ``comm`` to the first five
    units of both areas:

    - ``"none"``: no communicated signal (shared tuning only);
    - ``"trial"``: a signal that varies from bin to bin and from trial to trial;
    - ``"position"``: the same kind of signal, but a fixed function of position, identical on
      every trial — communication that recurs at the same place, which the removal cannot tell
      apart from shared tuning.

    Returns ``X, Y, pos, trial`` (bins x units, position in [0, 1), trial id per bin)."""
    if case not in SYNTH_CASES:
        raise ValueError(f"case must be one of {SYNTH_CASES}, got {case!r}")
    pos = np.tile(np.linspace(0, 1, n_bins, endpoint=False), n_trials)
    trial = np.repeat(np.arange(n_trials), n_bins)
    pb = np.minimum((pos * n_pos).astype(int), n_pos - 1)
    tx, ty = rng.normal(size=(n_pos, n_units)), rng.normal(size=(n_pos, n_units))
    g = 1 + gain_sd * rng.normal(size=n_trials)
    X = tuning * tx[pb] * g[trial][:, None] + rng.normal(size=(pos.size, n_units))
    Y = tuning * ty[pb] * g[trial][:, None] + rng.normal(size=(pos.size, n_units))
    if case != "none":
        c = rng.normal(size=pos.size) if case == "trial" else rng.normal(size=n_pos)[pb]
        X[:, :5] += comm * c[:, None]
        Y[:, :5] += comm * c[:, None]
    return X, Y, pos, trial


def synthetic_cc1(case: str, rng, **kw) -> tuple[float, float]:
    """Held-out CC1 of the raw fit and of the position-removed fit on one synthetic pair
    (k = 20, five whole-trial folds, the removal's default 40 position bins)."""
    from . import subspace_window
    X, Y, pos, trial = synthetic_pair(case, rng, **kw)
    fit = dict(k=20, max_lag=1, n_shuffles=0, n_folds=5)
    raw = subspace_window.window_subspace(X, Y, trial, **fit).cc[0]
    # removal inside the folds (C4), on the generator's own position grid: this port's
    # window_subspace defaults to 50 bins (5 cm), Tom's to 40 (2026-10-08)
    res = subspace_window.window_subspace(X, Y, trial, pos=pos, n_pos=kw.get("n_pos", 40), **fit).cc[0]
    return float(raw), float(res)
