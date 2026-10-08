"""Tests for striatum_tcca.subspace_window (full per-window subspace readout)."""

from __future__ import annotations

import numpy as np

from striatum_tcca import subspace_window as sw


def _grouped(n, n_groups, rng):
    return rng.integers(0, n_groups, n)


def test_recovers_shared_dims_and_significance():
    rng = np.random.default_rng(0)
    n = 6000
    lat = rng.normal(0, 1, (n, 2))               # two shared latents
    X = rng.normal(0, 1, (n, 8))
    Y = rng.normal(0, 1, (n, 8))
    X[:, :2] += 1.5 * lat
    Y[:, :2] += 1.5 * lat
    g = _grouped(n, 10, rng)
    r = sw.window_subspace(X, Y, g, k=6, max_lag=5, n_shuffles=30)
    assert r.cc[0] > 0.5                          # dominant CC recovered
    assert r.n_sig >= 2                           # two significant dims
    assert r.mi_sig > 0
    assert r.weights_x.shape[0] == 8 and r.member_x.dtype == bool


def test_independent_has_no_significant_dims():
    rng = np.random.default_rng(1)
    n = 6000
    X = rng.normal(0, 1, (n, 8))
    Y = rng.normal(0, 1, (n, 8))
    g = _grouped(n, 10, rng)
    r = sw.window_subspace(X, Y, g, k=6, max_lag=5, n_shuffles=40)
    assert r.n_sig <= 1                           # ~0 false positives
    assert r.mi_sig < 0.05 or r.n_sig == 0


def test_optimal_lag_recovers_known_shift():
    # Y is X's shared latent delayed by +3 bins -> optimal lag should be near +3
    rng = np.random.default_rng(2)
    n = 8000
    lat = rng.normal(0, 1, n)
    X = rng.normal(0, 0.3, (n, 5))
    Y = rng.normal(0, 0.3, (n, 5))
    X[:, 0] += lat
    Y[3:, 0] += lat[:-3]                          # Y lags X by 3 bins
    g = (np.arange(n) // 800)                     # contiguous trial blocks
    r = sw.window_subspace(X, Y, g, k=4, max_lag=8, n_shuffles=10)
    assert abs(r.optimal_lag - 3) <= 1
    assert np.isfinite(r.ifi)


def test_split_half_floor_small_for_stable_subspace():
    # A strong, stable shared subspace -> the two halves agree -> small angle.
    rng = np.random.default_rng(7)
    n = 9000
    lat = rng.normal(0, 1, (n, 3))            # 3 shared latents == the 3 compared dims
    X = rng.normal(0, 0.3, (n, 8)); X[:, :3] += 1.8 * lat
    Y = rng.normal(0, 0.3, (n, 8)); Y[:, :3] += 1.8 * lat
    g = np.arange(n) // 300
    r = sw.window_subspace(X, Y, g, k=6, max_lag=3, n_shuffles=10)
    assert np.isfinite(r.split_half_x)
    assert r.split_half_x < 45     # halves agree -> well below orthogonal


def test_split_half_floor_large_for_noise():
    rng = np.random.default_rng(8)
    n = 8000
    X = rng.normal(0, 1, (n, 8)); Y = rng.normal(0, 1, (n, 8))
    g = np.arange(n) // 400
    r = sw.window_subspace(X, Y, g, k=6, max_lag=3, n_shuffles=10)
    # no real shared structure -> dominant direction unstable -> large angle
    assert r.split_half_x > 45


def test_per_dim_ifi_and_lag():
    # dim-1 latent: X leads Y by +3 bins; dim-2 latent: Y leads X by 2 bins.
    rng = np.random.default_rng(9)
    n = 9000
    l1 = rng.normal(0, 1, n); l2 = rng.normal(0, 1, n)
    X = rng.normal(0, 0.3, (n, 6)); Y = rng.normal(0, 0.3, (n, 6))
    X[:, 0] += l1; Y[3:, 0] += l1[:-3]              # Y lags X by 3 (X leads, +)
    Y[:, 1] += l2; X[2:, 1] += l2[:-2]              # X lags Y by 2 (Y leads, -)
    g = np.arange(n) // 450
    r = sw.window_subspace(X, Y, g, k=5, max_lag=8, n_shuffles=10)
    assert r.ifi_per_dim.shape == r.cc.shape
    assert r.lag_per_dim[0] > 0                     # dim-1: X leads (robust readout)
    assert r.lag_per_dim[1] < 0                     # dim-2: Y leads
    # IFI ordering tracks the lags (dim-1 more X-leading than dim-2); absolute
    # magnitude is weak because the lag curve is in-sample (a known caveat).
    assert r.ifi_per_dim[0] > r.ifi_per_dim[1]


def test_gini_and_members_present():
    rng = np.random.default_rng(3)
    n = 4000
    lat = rng.normal(0, 1, n)
    X = rng.normal(0, 1, (n, 10)); X[:, 0] += 2 * lat   # one unit dominates
    Y = rng.normal(0, 1, (n, 10)); Y[:, 0] += 2 * lat
    g = _grouped(n, 10, rng)
    r = sw.window_subspace(X, Y, g, k=5, max_lag=3, n_shuffles=10)
    assert 0.0 <= r.gini_x <= 1.0
    assert r.member_x.sum() >= 1                  # at least one member


def test_z_control_removes_confound_mediated_coupling_leakfree():
    # X and Y are coupled ONLY through a third area Z. Without Z the held-out CC
    # is high; partialling Z out (per-fold, train-only inside window_subspace)
    # collapses it — the leak-free held-out CC must not retain Z-driven coupling.
    rng = np.random.default_rng(5)
    n = 8000
    z = rng.normal(0, 1, (n, 6))
    X = rng.normal(0, 0.3, (n, 8)); X[:, :6] += z
    Y = rng.normal(0, 0.3, (n, 8)); Y[:, :6] += z       # shared only via z
    g = _grouped(n, 10, rng)
    plain = sw.window_subspace(X, Y, g, k=6, max_lag=3, n_shuffles=10)
    controlled = sw.window_subspace(X, Y, g, Z=z, k=6, max_lag=3, n_shuffles=10)
    assert plain.cc[0] > 0.6                             # strong Z-mediated coupling
    assert controlled.cc[0] < 0.3                        # collapses once Z removed
    assert controlled.n_sig <= plain.n_sig


def test_pearson_control_gini_present_and_tracks_concentration():
    # CCA-independent control. A coupling carried by ONE unit gives a higher
    # Pearson-coupling Gini than the SAME coupling spread over MANY units — the
    # de-sparsification the control is meant to corroborate.
    rng = np.random.default_rng(4)
    n = 5000
    lat = rng.normal(0, 1, n)
    g = _grouped(n, 10, rng)
    Xc = rng.normal(0, 0.3, (n, 12)); Xc[:, 0] += lat        # concentrated
    Yc = rng.normal(0, 0.3, (n, 12)); Yc[:, 0] += lat
    Xd = rng.normal(0, 0.3, (n, 12)) + lat[:, None]          # distributed
    Yd = rng.normal(0, 0.3, (n, 12)); Yd[:, 0] += lat
    rc = sw.window_subspace(Xc, Yc, g, k=6, max_lag=3, n_shuffles=10)
    rd = sw.window_subspace(Xd, Yd, g, k=6, max_lag=3, n_shuffles=10)
    assert 0.0 <= rc.gini_pearson_x <= 1.0
    assert 0.0 <= rd.gini_pearson_x <= 1.0
    assert rc.gini_pearson_x > rd.gini_pearson_x            # 1-unit > many-unit


def test_split_half_floor_tracks_true_dimensionality():
    """The split-half rotation floor must reflect the RECOVERABLE dimensionality,
    not be a fixed ~orthogonal value (a bug check: a near-orthogonal floor between
    two halves of one window is suspicious). With three genuinely shared dims the
    top-3 floor is small; with one shared dim only the CC1 floor is small while the
    top-3 max-angle is near-orthogonal (dims 2-3 are noise). This is why §3.4 reads
    rotation on CC1, not the top-3 subspace."""
    rng = np.random.default_rng(3)
    n_tr, n_bin, nx, ny = 14, 300, 12, 12
    g = np.repeat(np.arange(n_tr), n_bin)
    N = n_tr * n_bin

    def fit(n_shared, noise):
        S = rng.standard_normal((N, n_shared))
        Wx = rng.standard_normal((n_shared, nx)); Wy = rng.standard_normal((n_shared, ny))
        X = S @ Wx + noise * rng.standard_normal((N, nx))
        Y = S @ Wy + noise * rng.standard_normal((N, ny))
        return sw.window_subspace(X, Y, g, k=10, n_shuffles=5)

    three = fit(3, 0.4)                 # three genuinely shared dimensions
    assert three.split_half_x < 30.0    # top-3 subspace recovered in both halves -> SMALL
    assert three.split_half_x_cc1 < 30.0

    one = fit(1, 0.5)                    # only one shared dimension
    assert one.split_half_x_cc1 < 30.0  # CC1 direction is stable
    assert one.split_half_x > 60.0      # but top-3 max-angle ~orthogonal (dims 2-3 = noise)


def test_lag_curve_exported_with_expected_shape():
    # The CC1 lag curve must come back alongside its lag axis so drivers can
    # export it and IFI-by-integration-window can be recomputed offline.
    rng = np.random.default_rng(3)
    n = 4000
    lat = rng.normal(0, 1, n)
    X = rng.normal(0, 0.5, (n, 6))
    Y = rng.normal(0, 0.5, (n, 6))
    X[:, 0] += lat
    Y[:, 0] += lat
    g = _grouped(n, 10, rng)
    r = sw.window_subspace(X, Y, g, k=4, max_lag=5, n_shuffles=5)
    assert r.lags.shape == (11,) and r.lag_cc1.shape == (11,)
    assert int(r.lags[5]) == 0
    assert np.isfinite(r.lag_cc1[5]) and r.lag_cc1[5] > 0.3
    # zero-lag coupling with no built-in delay: the curve should peak at centre
    assert int(r.lags[int(np.nanargmax(r.lag_cc1))]) == 0


# ---------------------------------------------------------------------------
# tom_cca sync 2026-10-08: direction-index known answer, equal-length whole-trial
# cuts (C6) and position removal inside the folds (C4). Ported verbatim.
# ---------------------------------------------------------------------------
def test_synthetic_ifi_is_centred_on_zero_without_coupling():
    """The sign of the in-sample IFI is unbiased: with no coupling it is centred on zero at any window length."""
    rng = np.random.default_rng(3)
    for n_bins in (12_000, 30_000):
        v = np.array([sw.synthetic_ifi(n_bins, 0.0, 2, rng) for _ in range(12)])
        assert abs(v.mean()) < 3 * v.std(ddof=1) / np.sqrt(v.size)


def test_synthetic_ifi_follows_the_lead_and_shrinks_in_shorter_windows():
    """Same lead, same coupling: the index is about halved in a 12 000-bin window compared with a 30 000-bin one, so
    a change between windows of unequal length is not like-for-like (why IFI changes use matched windows)."""
    rng = np.random.default_rng(4)
    short = np.mean([sw.synthetic_ifi(12_000, 0.4, 2, rng) for _ in range(8)])
    long_ = np.mean([sw.synthetic_ifi(30_000, 0.4, 2, rng) for _ in range(8)])
    reverse = np.mean([sw.synthetic_ifi(30_000, 0.4, -2, rng) for _ in range(8)])
    assert 0 < short < 0.7 * long_
    assert reverse < 0 and abs(abs(reverse) - long_) < 0.25 * long_


def test_cut_to_length_keeps_whole_trials_adjacent_and_hits_the_target():
    """The equal-length cut for IFI changes (2026-09-26): exactly `target` rows, drawn as whole trials in random order,
    only the last one trimmed (at its end), returned in time order; within each kept trial the rows stay consecutive."""
    lengths = [300, 250, 400, 350, 200, 320]
    tids = np.concatenate([np.full(n, t) for t, n in enumerate(lengths)])
    rows = np.arange(tids.size) + 1000                              # row indices into a longer stream
    for seed in range(20):
        target = 900 + 7 * seed
        cut = sw.cut_to_length(rows, tids, target, np.random.default_rng(seed))
        assert cut.size == target and np.all(np.diff(cut) > 0) and np.isin(cut, rows).all()
        kept = tids[np.isin(rows, cut)]
        partial_trials = 0
        for t in np.unique(kept):
            r_t, c_t = rows[tids == t], cut[np.isin(cut, rows[tids == t])]
            assert np.array_equal(c_t, r_t[:c_t.size])                  # a prefix of the trial: consecutive, cut at its end
            partial_trials += c_t.size < r_t.size
        assert partial_trials <= 1
    a = sw.cut_to_length(rows, tids, 777, np.random.default_rng(3))
    assert np.array_equal(a, sw.cut_to_length(rows, tids, 777, np.random.default_rng(3)))     # deterministic per seed


def _trial_specific_maps(rng, n_trials=5, n_bins=1500, n_units=15, n_pos=40, amp=1.0):
    pos = np.tile(np.linspace(0, 1, n_bins, endpoint=False), n_trials)
    trial = np.repeat(np.arange(n_trials), n_bins)
    pb = np.minimum((pos * n_pos).astype(int), n_pos - 1)
    X = amp * rng.normal(size=(n_trials, n_pos, n_units))[trial, pb] + rng.normal(size=(pos.size, n_units))
    Y = amp * rng.normal(size=(n_trials, n_pos, n_units))[trial, pb] + rng.normal(size=(pos.size, n_units))
    return X, Y, pos, trial


def test_position_removal_inside_folds_leaves_no_spurious_heldout_coupling():
    """Review C4 (2026-09-30): no coupling, and every unit has a NEW random position map on every trial. Removing
    leave-one-trial-out maps on the whole window before the CV split leaks held-out trials into the training residuals
    (a spurious positive held-out CC1). Removing them inside each fold (``pos=``) leaves it centred on zero."""
    from striatum_tcca import position_residual as pr
    new, old = [], []
    for s in range(8):                                           # 4 trials, 20 units, k = 20: the uncued-block regime
        X, Y, pos, trial = _trial_specific_maps(np.random.default_rng(100 + s), n_trials=4, n_units=20)
        fit = dict(k=20, max_lag=1, n_shuffles=0, n_folds=4)
        new.append(sw.window_subspace(X, Y, trial, pos=pos, **fit).cc[0])
        old.append(sw.window_subspace(pr.residualise(X, pos, trial), pr.residualise(Y, pos, trial), trial, **fit).cc[0])
    new, old = np.array(new), np.array(old)
    assert np.all(old - new > 0) and np.mean(old - new) > 0.08, (old, new)     # the leak the review measured (+0.145)
    assert abs(np.mean(new)) < 3 * np.std(new) / np.sqrt(new.size), new       # centred on zero within 3 s.e.


def test_fold_groups_join_the_trimmed_trial_to_its_nearest_whole_trial():
    """Review C6 (2026-09-30): in a whole-trial cut, the one trimmed trial joins the whole trial nearest in time for the
    folds, so no held-out fold is a sliver of a trial."""
    lengths = [300, 250, 400, 350, 200, 320]
    tids = np.concatenate([np.full(n, t + 1) for t, n in enumerate(lengths)])
    rows = np.arange(tids.size)
    for seed in range(20):
        cut = sw.cut_to_length(rows, tids, 900 + 7 * seed, np.random.default_rng(seed))
        g = sw.fold_groups(tids[cut], tids)
        kept, counts = np.unique(tids[cut], return_counts=True)
        full = np.array([lengths[t - 1] for t in kept])
        n_whole = int((counts == full).sum())
        assert np.unique(g).size == n_whole                       # one label per whole trial
        assert set(np.unique(g)) <= set(kept[counts == full])     # the trimmed trial took a whole trial's label
    whole = np.concatenate([np.full(n, t + 1) for t, n in enumerate(lengths[:3])])
    assert np.array_equal(sw.fold_groups(whole, tids), whole)     # no trimmed trial: labels unchanged
