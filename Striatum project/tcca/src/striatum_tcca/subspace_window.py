"""Full per-window subspace readout for the continuous-regime (p)CCA.

Given one window's residualised activity (the caller does the pCCA control), this
computes the readouts both reference papers report, not just the dominant CC:

* ``cc``          -- held-out canonical correlation per dimension (whole-group CV)
* ``n_sig``       -- number of significant dimensions (circular-shift surrogate)
* ``mi_sig``      -- Gaussian-MI surrogate over the significant dims (strength)
* ``ifi``         -- information-flow index from the lagged curve (direction)
* ``optimal_lag`` -- bin lag maximising the dominant-dim correlation (direction)
* ``gini_x/y``    -- subspace-weight sparsity per area (membership concentration)
* ``weights_x/y`` -- neuron-space canonical weights (for cross-window angles)
* ``member_x/y``  -- top-quartile member masks (for cross-window Jaccard overlap)

Reuses the tested primitives in ``core``, ``membership``, ``lagged``. The driver
computes principal-angle rotation and member overlap *between* windows from the
returned weights/masks. Lags act on the concatenated running bins (small lags vs
thousands of bins -> trial-boundary leakage is negligible); noted as a caveat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from . import core, lagged, membership, partial, position_residual, subspace

CC_CLIP = 0.999


@dataclass
class WindowSubspace:
    cc: np.ndarray            # (d,) held-out per-dim canonical correlation
    n_sig: int
    mi_sig: float
    ifi: float
    optimal_lag: int
    ifi_per_dim: np.ndarray   # (d,) IFI for each canonical dimension
    lag_per_dim: np.ndarray   # (d,) optimal lag (bins) for each canonical dimension
    gini_x: float             # AREA-INTRINSIC (partner-invariant -- see membership docstring)
    gini_y: float
    gini_x_conn: float        # CONNECTION-SPECIFIC: canonical-r-weighted, depends on the partner
    gini_y_conn: float
    gini_x_sig: float         # CONNECTION-SPECIFIC: significant dims only (NaN if n_sig == 0)
    gini_y_sig: float
    gini_pearson_x: float     # CCA-INDEPENDENT control: Gini of raw cross-corr coupling
    gini_pearson_y: float
    weights_x: np.ndarray     # (n_units_x, d)
    weights_y: np.ndarray     # (n_units_y, d)
    member_x: np.ndarray      # (n_units_x,) bool
    member_y: np.ndarray      # (n_units_y,) bool
    split_half_x: float       # within-window split-half angle (deg) — rotation noise floor (top-3)
    split_half_y: float
    split_half_x_cc1: float   # CC1-only (dominant-dim) split-half floor — for CC1-only rotation
    split_half_y_cc1: float
    sig_mask: np.ndarray      # (d,) bool — which canonical dims are significant
    lags: np.ndarray          # (2*max_lag+1,) integer bin lags of the CC1 lag curve
    lag_cc1: np.ndarray       # (2*max_lag+1,) in-sample CC1 at each lag — lets
                              # IFI be recomputed at any integration window offline


def _pca_fit(M: np.ndarray, k: int):
    """``(mean, components (n_units, k))`` -- alias of :func:`core.pca_fit_flat`."""
    pca = core.pca_fit_flat(M, k)
    return pca.mean, pca.components


def _project(M: np.ndarray, mu: np.ndarray, comp: np.ndarray) -> np.ndarray:
    return (M - mu) @ comp


def _scores(M: np.ndarray, k: int):
    mu, comp = _pca_fit(M, k)
    return _project(M, mu, comp), comp


def _heldout_perdim_cv(X, Y, Z, groups, kx, ky, n_folds, seed, pos=None, n_pos=50):
    """LEAK-FREE held-out per-dim canonical correlation.

    For each whole-trial fold, the confound regression (partial-out Z), the PCA,
    and the CCA are all fit on the TRAINING trials only; the held-out trials are
    then residualised with the train coefficients, projected onto the train PCs,
    and scored. This keeps the held-out fold out of every preprocessing step, so
    the reported CC is an honest out-of-sample estimate. Returns the
    fold-averaged per-dim CC, or None if there are too few trials.

    With ``pos``, the position-locked means are removed inside each fold as well
    (``position_residual.residualise_split``: maps from training trials only), so no
    held-out trial enters a training residual (tom_cca review C4, 2026-09-30).
    """
    uniq = np.unique(groups)
    if uniq.size < n_folds:
        return None
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(uniq), n_folds)
    per = []
    for test_g in folds:
        te = np.isin(groups, test_g)
        tr = ~te
        if np.sum(tr) < 3:
            continue
        if pos is not None:
            Xf, Yf = (position_residual.residualise_split(M, pos, groups, tr, n_pos) for M in (X, Y))
            Zf = position_residual.residualise_split(Z, pos, groups, tr, n_pos) if Z is not None else None
        else:
            Xf, Yf, Zf = X, Y, Z
        Xr = partial.partial_out_cv(Xf, Zf, tr) if Zf is not None else Xf
        Yr = partial.partial_out_cv(Yf, Zf, tr) if Zf is not None else Yf
        mux, compx = _pca_fit(Xr[tr], kx)
        muy, compy = _pca_fit(Yr[tr], ky)
        model = core.cca_fit(_project(Xr[tr], mux, compx),
                             _project(Yr[tr], muy, compy))
        per.append(core.cca_score(_project(Xr[te], mux, compx),
                                  _project(Yr[te], muy, compy), model))
    if not per:
        return None
    d = min(p.size for p in per)
    return np.nanmean(np.array([p[:d] for p in per]), axis=0)


def _insample_perdim(Sx, Sy):
    model = core.cca_fit(Sx, Sy)
    return core.cca_score(Sx, Sy, model)


def _significance(Sx, Sy, cc_heldout, n_shuffles, alpha, seed):
    """Number of significant dims = held-out CC per dim exceeding a circular-shift
    threshold. The null is the distribution of the *dominant* canonical
    correlation under circular shift (the hardest bar); a dimension counts as
    significant only if its cross-validated CC clears that scalar threshold.
    Comparing the held-out CC (unbiased) to the dominant-dim shuffle avoids the
    overcounting of an in-sample, per-dim test.
    """
    d = cc_heldout.size
    if n_shuffles < 1 or d == 0:
        return np.zeros(d, dtype=bool)
    rng = np.random.default_rng(seed + 7)
    n = Sx.shape[0]
    null_top = np.empty(n_shuffles)
    for s in range(n_shuffles):
        shift = int(rng.integers(1, n))
        rs = _insample_perdim(Sx, np.roll(Sy, shift, axis=0))
        null_top[s] = rs[0] if rs.size else 0.0
    thr = float(np.quantile(null_top, 1 - alpha))
    return np.asarray(cc_heldout) > thr


def _lag_curve_perdim(Sx, Sy, lags, d):
    """Per-dimension in-sample canonical correlation vs integer bin lag → (n_lags, d).

    Positive lag = Y delayed relative to X (X leads). In-sample is sufficient for
    the *shape* used by IFI / optimal lag; both signs are equally biased.
    """
    n = Sx.shape[0]
    out = np.full((lags.size, d), np.nan)
    for i, L in enumerate(lags):
        if L >= 0:
            a, b = Sx[:n - L] if L else Sx, Sy[L:] if L else Sy
        else:
            a, b = Sx[-L:], Sy[:n + L]
        if a.shape[0] < 10:
            continue
        r = _insample_perdim(a, b)
        m = int(min(d, r.size))
        out[i, :m] = r[:m]
    return out


def _max_angle(wa, wb, d_use):
    d = int(min(d_use, wa.shape[1], wb.shape[1]))
    if d < 1:
        return float("nan")
    qa, _ = np.linalg.qr(wa[:, :d])
    qb, _ = np.linalg.qr(wb[:, :d])
    return float(np.degrees(np.nanmax(subspace.principal_angles(qa, qb))))


def _half_weights(X, Y, mask, k, d_use):
    if np.sum(mask) < 3 * (d_use + 1):
        return None, None
    Sx, cx = _scores(X[mask], int(min(k, X.shape[1])))
    Sy, cy = _scores(Y[mask], int(min(k, Y.shape[1])))
    model = core.cca_fit(Sx, Sy)
    d = int(min(d_use, cx.shape[1], cy.shape[1], model.A.shape[1]))
    return (membership.canonical_weight_scores(cx, model.A, d),
            membership.canonical_weight_scores(cy, model.B, d))


def _split_half_angles(X, Y, groups, k, d_use, seed):
    """Rotation NOISE FLOOR: max principal angle between subspaces fit on two
    random halves of the window's trials. A genuine cross-window rotation only
    means reorientation if it exceeds this within-window floor.

    Returns four floors from the SAME pair of half-fits (no extra fitting): the
    top-``d_use`` subspace floor (x, y) and the dominant-dimension-only / CC1 floor
    (x, y). The CC1 floor lets a CC1-only rotation be judged against its own noise."""
    nan4 = (float("nan"),) * 4
    uniq = np.unique(groups)
    if uniq.size < 4:
        return nan4
    rng = np.random.default_rng(seed + 11)
    perm = rng.permutation(uniq)
    h1 = perm[: uniq.size // 2]
    m1 = np.isin(groups, h1)
    wx1, wy1 = _half_weights(X, Y, m1, k, d_use)
    wx2, wy2 = _half_weights(X, Y, ~m1, k, d_use)
    if wx1 is None or wx2 is None:
        return nan4
    return (_max_angle(wx1, wx2, d_use), _max_angle(wy1, wy2, d_use),
            _max_angle(wx1, wx2, 1), _max_angle(wy1, wy2, 1))


def window_residuals(X, Y, groups, Z=None, pos=None, n_pos: int = 50):
    """The whole-window residuals every IN-SAMPLE readout of :func:`window_subspace` sees:
    position-locked means removed with leave-one-trial-out maps (``pos`` given), then Z
    partialled out with an intercept. Held-out CC never uses these (see
    :func:`_heldout_perdim_cv`)."""
    if pos is not None:
        pos = np.asarray(pos, dtype=float)
        X, Y = (position_residual.residualise(M, pos, groups, n_pos) for M in (X, Y))
        Z = position_residual.residualise(Z, pos, groups, n_pos) if Z is not None else None
    if Z is None:
        return X, Y
    return partial.partial_out(X, Z), partial.partial_out(Y, Z)


def window_subspace(X, Y, groups, Z=None, k: int = 30, max_lag: int = 10,
                    n_shuffles: int = 30, alpha: float = 0.05,
                    n_folds: int = 5, member_q: float = 0.75,
                    seed: int = 0, pos=None, n_pos: int = 50) -> WindowSubspace:
    """Full subspace readout for one window. ``X``/``Y`` are (n_samples, n_units)
    raw activity; ``Z`` (optional, (n_samples, n_confound)) is the third-area
    control to partial out. The IN-SAMPLE / descriptive readouts (Gini, weights,
    significance null, IFI, split-half, Pearson control) use the full-window
    residual; the held-out CC is computed LEAK-FREE — Z is partialled out, and the
    PCA and CCA are fit, on the training trials of each fold only.

    ``pos`` (optional, (n_samples,) in [0, 1)) removes each unit's position-locked mean
    from X, Y and Z before the fit (``position_residual``): leave-one-trial-out maps over
    the whole window for the in-sample readouts, and inside each fold for the held-out
    CC, so the removal itself cannot leak held-out trials into training (tom_cca review
    C4, 2026-09-30). ``n_pos`` = 50 position bins = the project's 5 cm grid."""
    Xr, Yr = window_residuals(X, Y, groups, Z, pos, n_pos)
    kx = int(min(k, Xr.shape[1]))
    ky = int(min(k, Yr.shape[1]))
    Sx, cx = _scores(Xr, kx)
    Sy, cy = _scores(Yr, ky)
    d = min(kx, ky)

    cc = _heldout_perdim_cv(X, Y, Z, groups, kx, ky, n_folds, seed, pos=pos, n_pos=n_pos)
    if cc is None:
        cc = np.full(d, np.nan)
    sig = _significance(Sx, Sy, np.nan_to_num(cc, nan=-1.0), n_shuffles, alpha, seed)
    sig = sig[:cc.size]
    n_sig = int(np.sum(sig))
    cc_clip = np.clip(cc, 0.0, CC_CLIP)
    if n_sig > 0:
        s = cc_clip[sig]
        s = s[np.isfinite(s) & (s > 0)]
        mi_sig = float(-0.5 * np.sum(np.log1p(-s ** 2)))
    else:
        mi_sig = 0.0

    lags = np.arange(-max_lag, max_lag + 1)
    lc = _lag_curve_perdim(Sx, Sy, lags, d)              # (n_lags, d)
    lag_cc1 = lc[:, 0]
    ifi = lagged.information_flow_index(lags, lag_cc1)
    optimal_lag = int(lags[int(np.nanargmax(lag_cc1))]) if np.any(np.isfinite(lag_cc1)) else 0
    ifi_per_dim = np.array([lagged.information_flow_index(lags, lc[:, j])
                            for j in range(d)])
    lag_per_dim = np.array([int(lags[int(np.nanargmax(lc[:, j]))])
                            if np.any(np.isfinite(lc[:, j])) else 0 for j in range(d)])

    model = core.cca_fit(Sx, Sy)
    wx = membership.canonical_weight_scores(cx, model.A, d)   # (n_units_x, d)
    wy = membership.canonical_weight_scores(cy, model.B, d)
    contrib_x = membership.subspace_contribution(wx)
    contrib_y = membership.subspace_contribution(wy)
    # Connection-specific participation: weight each canonical dim by its HELD-OUT
    # correlation (clipped at 0 -- a dim that fails to generalise carries no
    # communication). Unlike contrib_x/y above, this genuinely depends on the
    # partner area; see membership.subspace_contribution_connection.
    r_heldout = np.clip(np.nan_to_num(np.asarray(cc, dtype=float)), 0.0, 1.0)
    contrib_x_conn = membership.subspace_contribution_connection(wx, r_heldout)
    contrib_y_conn = membership.subspace_contribution_connection(wy, r_heldout)
    # Second connection-specific definition: restrict to the SIGNIFICANT dims only.
    # Cleaner conceptually ("participation in the dims that demonstrably carry
    # communication") and free of the r-weighting's confound between concentration
    # and how many dims survive clipping -- but undefined when nothing is
    # significant, which is exactly when the area-intrinsic version misleads most.
    sig_idx = np.flatnonzero(np.asarray(sig, dtype=bool)[:wx.shape[1]])
    if sig_idx.size > 0:
        gini_x_sig = membership.gini(membership.subspace_contribution(wx[:, sig_idx]))
        gini_y_sig = membership.gini(membership.subspace_contribution(wy[:, sig_idx]))
    else:
        gini_x_sig = float("nan")
        gini_y_sig = float("nan")
    # CCA-independent control: Gini of raw cross-area Pearson coupling (same
    # residualised window data, no CCA) — rules out the (p)CCA *weight machinery*
    # as the explanation for the weight-Gini de-sparsification. (It shares the
    # caller's residualisation/run-bin masking, so it is not orthogonal to those.)
    cpx, cpy = membership.pearson_coupling_scores(Xr, Yr)
    sh_x, sh_y, sh_x_cc1, sh_y_cc1 = _split_half_angles(Xr, Yr, groups, k, d_use=3, seed=seed)
    return WindowSubspace(
        cc=cc, n_sig=n_sig, mi_sig=mi_sig, ifi=ifi, optimal_lag=optimal_lag,
        ifi_per_dim=ifi_per_dim, lag_per_dim=lag_per_dim,
        gini_x=membership.gini(contrib_x), gini_y=membership.gini(contrib_y),
        gini_x_conn=membership.gini(contrib_x_conn),
        gini_y_conn=membership.gini(contrib_y_conn),
        gini_x_sig=gini_x_sig, gini_y_sig=gini_y_sig,
        gini_pearson_x=membership.gini(cpx), gini_pearson_y=membership.gini(cpy),
        weights_x=wx, weights_y=wy,
        member_x=membership.member_mask(contrib_x, member_q),
        member_y=membership.member_mask(contrib_y, member_q),
        split_half_x=sh_x, split_half_y=sh_y,
        split_half_x_cc1=sh_x_cc1, split_half_y_cc1=sh_y_cc1,
        sig_mask=np.asarray(sig, dtype=bool),
        lags=lags, lag_cc1=lag_cc1,
    )


# Ported verbatim from tom_cca subspace_window (d96ead4, 0938009, 86d62d9) on 2026-10-08.
def synthetic_ifi(n_bins: int, coupling: float, lead: int, rng, k: int = 20, max_lag: int = 5,
                  phi: float = 0.6) -> float:
    """Known answer for the direction index (2026-09-23). A shared AR(1) signal reaches Y ``lead`` bins after X
    (negative: Y first), added to the first of ``k`` AR(1) noise dimensions per side; the in-sample IFI is computed
    exactly as in :func:`window_subspace` (lag curve refitted at every lag, then
    :func:`lagged.information_flow_index`). Without coupling it is centred on zero, so its sign is testable against
    zero; for a FIXED lead it grows with ``n_bins``, because the in-sample floor of every lagged correlation shrinks
    as the window lengthens, so it is compared between windows only after matching their number of bins."""
    def ar1(n, m):
        return lfilter([1.0], [1.0, -phi], rng.standard_normal((n, m)), axis=0) * np.sqrt(1 - phi ** 2)
    L = abs(int(lead))
    s = ar1(n_bins + L, 1)[:, 0]
    early, late = s[L:], s[:n_bins]                      # late(t) = early(t - L)
    X, Y = ar1(n_bins, k), ar1(n_bins, k)
    X[:, 0] += coupling * (early if lead >= 0 else late)
    Y[:, 0] += coupling * (late if lead >= 0 else early)
    lags = np.arange(-max_lag, max_lag + 1)
    return lagged.information_flow_index(lags, _lag_curve_perdim(X, Y, lags, k)[:, 0])



def cut_to_length(rows: np.ndarray, trial_ids: np.ndarray, target: int, rng) -> np.ndarray:
    """Row indices of whole trials, drawn in random order, summing to exactly ``target`` running bins: trials are added
    until the total reaches the target and the last one is trimmed at its end. Returned in time order, so consecutive rows
    within a kept trial stay consecutive 10-ms bins — which a random draw of single bins would not (the equal-length
    windows of the IFI change tests, 2026-09-26; see GOTCHAS on sub-sampling and lag adjacency)."""
    rows, trial_ids = np.asarray(rows), np.asarray(trial_ids)
    if target > rows.size:
        raise ValueError(f"target {target} exceeds the {rows.size} rows available")
    keep, total = [], 0
    for t in rng.permutation(np.unique(trial_ids)):
        take = rows[trial_ids == t][: target - total]
        keep.append(take)
        total += take.size
        if total >= target:
            break
    return np.sort(np.concatenate(keep))



def fold_groups(trial_ids_cut: np.ndarray, trial_ids_window: np.ndarray) -> np.ndarray:
    """Fold labels for a whole-trial cut (``cut_to_length``): the one trimmed trial (fewer rows in the cut than in the
    window) takes the label of the whole trial nearest to it in time, so no held-out fold is a sliver of a trial
    (review C6, 2026-09-30). Without a trimmed trial the labels are returned unchanged."""
    g = np.asarray(trial_ids_cut).copy()
    ids, n_cut = np.unique(g, return_counts=True)
    n_full = np.array([np.sum(np.asarray(trial_ids_window) == i) for i in ids])
    partial_ids, whole_ids = ids[n_cut < n_full], ids[n_cut == n_full]
    if partial_ids.size == 0 or whole_ids.size == 0:
        return g
    for p in partial_ids:
        g[g == p] = whole_ids[np.argmin(np.abs(whole_ids.astype(float) - float(p)))]
    return g
