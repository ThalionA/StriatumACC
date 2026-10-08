"""striatum_tcca.position_residual (ported verbatim from tom_cca, 2026-10-08) — remove each unit's position-locked mean (estimated from the OTHER
trials of the window) from 10-ms z-scored activity, so that CCA sees trial-to-trial covariation
only (Han & Helmchen 2024's stimulus-triggered-average subtraction; the temporal analogue of the
project's original spatial `core.residualise`). Review-driven, 2026-09-22."""
from __future__ import annotations

import numpy as np

from striatum_tcca import position_residual as pr


def _synthetic(rng, n_trials=8, n_bins_per_trial=300, n_units=6, n_pos=20):
    pos = np.tile(np.linspace(0, 1, n_bins_per_trial, endpoint=False), n_trials)
    trial = np.repeat(np.arange(n_trials), n_bins_per_trial)
    tuning = rng.normal(size=(n_pos, n_units))                    # a place map per unit
    pbin = np.minimum((pos * n_pos).astype(int), n_pos - 1)
    shared = rng.normal(size=(trial.size, 1)) @ rng.normal(size=(1, n_units))   # trial-to-trial covariation
    X = tuning[pbin] * 3.0 + shared + rng.normal(scale=0.3, size=(trial.size, n_units))
    return X, pos, trial, tuning, pbin, shared


def test_removes_position_tuning_and_keeps_shared_noise():
    rng = np.random.default_rng(0)
    X, pos, trial, tuning, pbin, shared = _synthetic(rng)
    R = pr.residualise(X, pos, trial, n_pos=20)
    # position explains most of X and almost none of R
    for M, hi in ((X, True), (R, False)):
        means = np.array([M[pbin == b].mean(axis=0) for b in range(20)])
        frac = means.var(axis=0).sum() / M.var(axis=0).sum()
        assert (frac > 0.6) if hi else (frac < 0.05)
    # the shared component survives (correlation of R with it stays high)
    r = np.corrcoef(R[:, 0], shared[:, 0])[0, 1]
    assert abs(r) > 0.8


def test_leave_one_trial_out_uses_only_the_other_trial():
    rng = np.random.default_rng(1)
    X, pos, trial, *_ = _synthetic(rng, n_trials=2)
    R0 = pr.residualise(X, pos, trial, n_pos=20)
    X2 = X.copy(); X2[trial == 1] += 5.0
    R1 = pr.residualise(X2, pos, trial, n_pos=20)
    assert np.allclose(R1[trial == 1], R0[trial == 1] + 5.0)    # own activity moved, its map (from trial 0) did not
    assert np.allclose(R1[trial == 0], R0[trial == 0] - 5.0)    # trial 0 sees the change only through trial 1's map


def test_single_trial_window_returns_centered_activity():
    rng = np.random.default_rng(2)
    X, pos, trial, *_ = _synthetic(rng, n_trials=1)
    R = pr.residualise(X, pos, trial, n_pos=20)
    assert np.allclose(R, X - X.mean(axis=0))


def test_known_answer_raw_cca_reads_shared_tuning_and_residual_does_not():
    """Two areas with position tuning only (no communication) plus a per-trial shared gain: raw
    held-out CC1 is spuriously positive; after residualisation it is ~0. With planted
    communication that varies from trial to trial both read it (the 2026-09-22 synthetic, kept as
    the method's known-answer check; 25 units x 5 trials x 2,500 bins, k = 20). The generator is
    `pr.synthetic_pair`, shared with the Supplementary Fig. 1 panel (2026-09-23)."""
    raw, res = pr.synthetic_cc1("none", np.random.default_rng(0))
    assert raw > 0.03 and abs(res) < 0.02, (raw, res)
    raw, res = pr.synthetic_cc1("trial", np.random.default_rng(1))
    assert abs(raw - 0.3) < 0.06 and abs(res - 0.3) < 0.06, (raw, res)


def test_communication_locked_to_position_is_removed_with_the_shared_code():
    """What the removal cannot tell apart (2026-09-23): a communicated signal that recurs at the
    same place on every trial is indistinguishable from shared tuning — the raw fit reads it, the
    position-removed fit does not. So a raw-minus-removed difference means 'position-locked
    covariation', not 'no communication'."""
    # Same seed = same tuning, gain and noise; "position" only adds the place-locked signal, which
    # the leave-one-trial-out map removes exactly. Calibrated over 8 seeds (2026-09-23): the removed
    # fit's noise floor at 5 trials is -0.012..+0.026 in both cases, identical seed for seed.
    raw_none, res_none = pr.synthetic_cc1("none", np.random.default_rng(2))
    raw, res = pr.synthetic_cc1("position", np.random.default_rng(2))
    # raw(position) - raw(none) over 12 seeds: 0.08..0.28 (seed 2: 0.098) -> margin 0.05
    assert raw > raw_none + 0.05, (raw, raw_none)                 # the raw fit reads the planted signal
    assert np.isclose(res, res_none, atol=1e-6), (res, res_none)  # the removed fit cannot tell it from none


def test_synthetic_pair_rejects_an_unknown_case():
    import pytest
    with pytest.raises(ValueError):
        pr.synthetic_pair("sometimes", np.random.default_rng(0))


def test_residualise_split_keeps_held_out_trials_out_of_training_residuals():
    """Review C4 (2026-09-30): the fold-respecting removal. Training rows get leave-one-trial-out maps over the training
    trials only; held-out rows get the training trials' mean map. Changing a held-out trial moves no training residual."""
    rng = np.random.default_rng(3)
    X, pos, trial, *_ = _synthetic(rng, n_trials=6)
    train = trial < 4
    R = pr.residualise_split(X, pos, trial, train, n_pos=20)
    assert np.allclose(R[train], pr.residualise(X[train], pos[train], trial[train], n_pos=20))
    X2 = X.copy(); X2[~train] += 7.0
    R2 = pr.residualise_split(X2, pos, trial, train, n_pos=20)
    assert np.allclose(R2[train], R[train])
    assert np.allclose(R2[~train], R[~train] + 7.0)
    pb = np.minimum((pos * 20).astype(int), 19)
    m = np.array([X[train & (pb == b)].mean(axis=0) for b in range(20)])
    assert np.allclose(R[~train], X[~train] - m[pb[~train]])
