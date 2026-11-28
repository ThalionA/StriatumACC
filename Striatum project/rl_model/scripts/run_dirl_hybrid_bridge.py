"""Dynamic Inverse RL (Pillow et al., NeurIPS 2022, OpenReview wsgPXDF5VH) &
Hybrid Multi-Memory Cognitive-Neural Model (Eckstein, Summerfield, Daw, & Miller,
Nature Human Behaviour 2026, s41562-025-02324-0) for Striatum-ACC Corridor Learning.

Addresses three core scientific questions:
1. Why does the hand-crafted 15-parameter forward scalar TD-RL model struggle on
   exposure-matched held-out prediction, and what survives when we test nested
   ablations vs an exposure-matched stationary null (`Poisson(lambda_0(b) * dt)`)?
2. Inspired by Pillow et al.'s Dynamic IRL (DIRL: time-varying linear combination
   of spatial goal maps `r_t(x) = sum_k u_{t,k} g_k(x)` driving soft-Bellman
   value `V_t(x)`) and Eckstein et al. (2026, hybrid models with independent,
   multi-timescale memory traces for exploratory action-pruning vs landmark-goal
   valuation vs motivational engagement):
   - Does a parsimonious **DIRL / Hybrid Multi-Memory Model** improve out-of-sample
     exposure-matched behavioral log-likelihood and Naive->Expert profile
     reproduction over both the stationary exposure null and forward scalar TD-RL?
3. **Neural Bridge (Integration across Pillars 2, 3, and 4)**:
   - Do the inferred time-varying DIRL goal weights `u_{t,explore}` (pre-landmark
     exploratory lick drive, 0-80 cm), `u_{t,landmark}` (visual-landmark-to-RZ
     anticipatory value map, 80-125 cm), and `u_{t,reward}` (RZ consummatory goal,
     125-170 cm) directly predict:
     (a) the full-session trial trajectories of the **Rank-3 Separate-Group TCA
         neural ensembles** (`C_PreLandmark (~95 cm)`, `C_DriftDown (Early)`,
         `C_DriftUp (Late)`),
     (b) the distinct trial courses of **Decreaser vs Increaser subpopulations**
         in DMS, DLS, and ACC,
     (c) **Engaged Expert vs Post-DP Disengaged** motivational state collapse, and
     (d) trial-wise cross-validated **single-unit neural variance (`Delta R^2`)**
         beyond observed `licks`, `velocity`, `dt = 1/v`, spatial tuning, and
         session drift?

Writes:
  Striatum project/rl_model/results/dirl_hybrid_behavior_comparison.csv
  Striatum project/rl_model/results/dirl_hybrid_neural_bridge_by_animal.csv
  Striatum project/rl_model/figures/fig_dirl_hybrid_neural_bridge.{png,svg}
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import spearmanr, ttest_1samp, ttest_rel, wilcoxon

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import types  # noqa: E402
_pkg = types.ModuleType("rl_model")
_pkg.__path__ = [str(HERE / "rl_model")]
sys.modules.setdefault("rl_model", _pkg)

from rl_model.config import BIN_SIZE_CM, N_BINS, RZ_MASK, TaskConfig  # noqa: E402
from rl_model.io_real import load_real_cohort  # noqa: E402
from rl_model.neural_encoding import _cv_r2, _demean_bin, _drift_basis, _zscore, load_neural  # noqa: E402

STRIATUM_ROOT = HERE.parent
MAT_PATH = STRIATUM_ROOT / "processed_data" / "preprocessed_data5cm.mat"
TCA_MAT_PATH = STRIATUM_ROOT / "processed_data" / "tca_outputs_task_unbalanced.mat"
TCA_CSV_PATH = STRIATUM_ROOT / "figures" / "tca_factors_rank3.csv"
RES_DIR = HERE / "results"
FIG_DIR = HERE / "figures"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.clip(ranked, 0.0, 1.0)
    q[ok] = out
    return q


def build_spatial_goal_maps(n_bins: int = 50, gamma_bellman: float = 0.82) -> np.ndarray:
    """Construct K=3 interpretable spatial goal maps G (n_bins, 3) following Pillow DIRL:

    Map 0 (`g_explore`): Pre-landmark exploratory corridor drive (bins 0..19, 0-95 cm),
                         smoothly tapering at the visual landmark (80 cm, bin 16-20).
    Map 1 (`g_landmark`): Soft-Bellman landmark-to-RZ anticipatory value map peaking
                         across the visual landmark -> RZ bridge (bins 16..26, 80-130 cm).
    Map 2 (`g_reward`):  Reward-zone consummatory goal map (bins 25..35, 125-175 cm).
    """
    x = np.arange(n_bins, dtype=float)
    # 1. Early exploratory corridor map (0..80 cm, bins 0..16, smooth sigmoid taper at landmark bin 18)
    g_explore = 1.0 / (1.0 + np.exp((x - 18.0) / 2.5))

    # 2. Soft-Bellman anticipatory value back-propagated from RZ entry (bins 24..28)
    # gated by visual landmark visibility (x >= 14, i.e., 70-130 cm pre-RZ bridge)
    r_entry = np.exp(-0.5 * ((x - 25.0) / 2.2) ** 2)
    v_bellman = np.zeros(n_bins)
    for b in range(n_bins):
        discounts = gamma_bellman ** np.arange(n_bins - b)
        v_bellman[b] = np.sum(discounts * r_entry[b:])
    landmark_gate = 1.0 / (1.0 + np.exp(-(x - 15.0) / 1.8))
    g_landmark = v_bellman * landmark_gate

    # 3. Consummatory reward-zone map (bins 25..34, 125-170 cm)
    g_reward = np.exp(-0.5 * ((x - 28.5) / 3.2) ** 2)

    G = np.column_stack([g_explore, g_landmark, g_reward])
    G = G / np.maximum(G.max(axis=0, keepdims=True), 1e-9)
    return G


def infer_dirl_trajectory(
    licks: np.ndarray,
    logv: np.ndarray,
    mask: np.ndarray,
    train_mask: np.ndarray | None = None,
    lam_rw: float = 25.0,
    lam_l2: float = 0.5,
) -> dict[str, np.ndarray]:
    """Infer time-varying DIRL goal weights u_t in R^3 across trials t=1..T.

    Model (Ashwood, Jha, & Pillow 2022, adapted to Poisson lick counts with dwell-time
    exposure dt = BIN_SIZE_CM / v):
        log rate(t, b) = b_0(b) + sum_{k=1}^3 u_{t,k} * G_{b,k}
        licks(t, b) ~ Poisson(exp(log rate(t, b)) * dt(t, b))
    with a Gaussian random-walk prior on u_t:
        sum_{t=1}^{T-1} (lam_rw / 2) ||u_t - u_{t-1}||^2 + (lam_l2 / 2) ||u_t||^2

    When `train_mask` is supplied (cross-validation), the data likelihood is only
    evaluated on `train_mask`, and held-out trials are interpolated/predicted by
    the random-walk prior (interleaved CV) or causal exponential memory filter
    (forward CV).
    """
    T, B = licks.shape
    v = np.exp(np.clip(logv, -5.0, 6.0))
    dt = BIN_SIZE_CM / np.clip(v, 1e-3, 1e4)
    fit_m = (mask > 0).astype(float) if train_mask is None else (train_mask > 0).astype(float)

    G = build_spatial_goal_maps(B)  # (B, 3)
    K = G.shape[1]

    # Empirical baseline log-rate per bin b_0(b) estimated from fit_m trials
    num_b = (licks * fit_m).sum(axis=0)
    den_b = (dt * fit_m).sum(axis=0)
    base_rate = np.where(den_b > 1e-6, np.maximum(num_b / np.maximum(den_b, 1e-6), 0.02), 0.05)
    b0 = np.log(base_rate)  # (B,)

    # Optimise U (T, K) via L-BFGS-B with analytical gradient
    def obj_and_grad(u_flat: np.ndarray):
        U = u_flat.reshape(T, K)
        eta = b0[None, :] + U @ G.T  # (T, B)
        eta = np.clip(eta, -10.0, 5.0)
        mu = np.exp(eta) * dt  # (T, B)
        # Negative Poisson log-likelihood on fit_m
        nll = np.sum((mu - licks * eta) * fit_m)
        res = (mu - licks) * fit_m  # d(nll)/d(eta)
        grad_U = res @ G  # (T, K)

        # Random-walk smoothness penalty
        diff = U[1:] - U[:-1]  # (T-1, K)
        nll += 0.5 * lam_rw * np.sum(diff ** 2) + 0.5 * lam_l2 * np.sum(U ** 2)
        grad_rw = np.zeros_like(U)
        grad_rw[1:] += lam_rw * diff
        grad_rw[:-1] -= lam_rw * diff
        grad_U += grad_rw + lam_l2 * U
        return float(nll), grad_U.ravel()

    res = minimize(
        obj_and_grad,
        np.zeros(T * K, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-9},
    )
    U_hat = res.x.reshape(T, K)

    # Also compute a strictly causal multi-timescale memory filter prediction
    # (Eckstein, Miller et al. 2026: fast & slow exponential traces of observed
    # zone-specific excess lick rates up to trial t-1) for forward / 1-step-ahead CV
    U_causal = np.zeros_like(U_hat)
    alpha_fast, alpha_slow = 0.25, 0.06
    fast_state = np.zeros(K)
    slow_state = np.zeros(K)
    for t in range(T):
        U_causal[t] = 0.55 * fast_state + 0.45 * slow_state
        if mask[t].sum() > 0:
            # Update state from trial t's observed zone excess
            U_obs_t = U_hat[t] if (train_mask is None or train_mask[t].sum() > 0) else U_causal[t]
            fast_state = (1.0 - alpha_fast) * fast_state + alpha_fast * U_obs_t
            slow_state = (1.0 - alpha_slow) * slow_state + alpha_slow * U_obs_t

    eta_rw = np.clip(b0[None, :] + U_hat @ G.T, -10.0, 5.0)
    mu_rw = np.exp(eta_rw) * dt
    ll_rw = (licks * np.log(np.maximum(mu_rw, 1e-12)) - mu_rw - gammaln(licks + 1.0)) * mask

    eta_causal = np.clip(b0[None, :] + U_causal @ G.T, -10.0, 5.0)
    mu_causal = np.exp(eta_causal) * dt
    ll_causal = (licks * np.log(np.maximum(mu_causal, 1e-12)) - mu_causal - gammaln(licks + 1.0)) * mask

    # Dynamic value map V_t(x) and trial-to-trial goal update delta_u_t
    V_dirl = U_hat @ G.T  # (T, B) subjective spatial reward/value field
    dU = np.vstack([np.zeros((1, K)), np.diff(U_hat, axis=0)])

    return {
        "U": U_hat,              # (T, 3): [u_explore, u_landmark, u_reward]
        "U_causal": U_causal,    # (T, 3)
        "G": G,                  # (B, 3)
        "b0": b0,                # (B,)
        "mu_rw": mu_rw,          # (T, B) predicted lick counts
        "mu_causal": mu_causal,  # (T, B)
        "ll_rw": ll_rw,          # (T, B)
        "ll_causal": ll_causal,  # (T, B)
        "V_dirl": V_dirl,        # (T, B)
        "dU": dU,                # (T, 3)
    }


def exposure_null_ll(licks: np.ndarray, logv: np.ndarray, mask: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Stationary per-bin rate null matched on dwell-time exposure dt."""
    v = np.exp(np.clip(logv, -5.0, 6.0))
    dt = BIN_SIZE_CM / np.clip(v, 1e-3, 1e4)
    n_bins = licks.shape[1]
    rate_b = np.full(n_bins, 1e-6)
    for b in range(n_bins):
        sel = mask[train_idx, b] > 0
        if sel.sum() > 2:
            num = licks[train_idx, b][sel].sum()
            den = dt[train_idx, b][sel].sum()
            rate_b[b] = max(num / max(den, 1e-9), 1e-6)
    mu = rate_b[None, :] * dt
    return (licks * np.log(np.maximum(mu, 1e-12)) - mu - gammaln(licks + 1.0)) * mask


def classify_units_noncircular(fr_tbu: np.ndarray, lp: float, n_eng: int) -> np.ndarray:
    """De-circularised modulation classifier matching SpatioTemporalActivityEvolution.m.

    fr_tbu: (n_trials, n_bins, n_units)
    Uses disjoint naive/expert trial halves (Naive label: 0..5, test: 5..10;
    Expert label: lp..lp+5, test: lp+5..lp+10).
    Returns array of labels in {'Increaser', 'Decreaser', 'Maintainer'}.
    """
    n_units = fr_tbu.shape[2]
    if not np.isfinite(lp) or int(lp) < 10 or (int(lp) + 10) > n_eng:
        return np.full(n_units, "Maintainer", dtype=object)
    lpi = int(lp)
    trial_fr = np.nanmean(fr_tbu[:, :35, :], axis=1)  # (T, n_units) corridor 0-175 cm
    n_lbl = np.nanmean(trial_fr[0:5], axis=0)
    e_lbl = np.nanmean(trial_fr[lpi:lpi + 5], axis=0)
    n_tst = np.nanmean(trial_fr[5:10], axis=0)
    e_tst = np.nanmean(trial_fr[lpi + 5:lpi + 10], axis=0)

    # Consistent sign across disjoint train/test halves and >15% relative change
    base = np.maximum(0.5 * (np.abs(n_lbl) + np.abs(e_lbl)), 1e-3)
    d_lbl = (e_lbl - n_lbl) / base
    d_tst = (e_tst - n_tst) / np.maximum(0.5 * (np.abs(n_tst) + np.abs(e_tst)), 1e-3)

    labels = np.full(n_units, "Maintainer", dtype=object)
    inc = (d_lbl > 0.15) & (d_tst > 0.05)
    dec = (d_lbl < -0.15) & (d_tst < -0.05)
    labels[inc] = "Increaser"
    labels[dec] = "Decreaser"
    return labels


def run_full_analysis():
    cfg = TaskConfig()
    cohort = load_real_cohort(str(MAT_PATH), cfg)
    neural = load_neural(str(MAT_PATH))

    # Load Learning Points & Disengagement Points from preprocessed_data5cm.mat
    lps, dps = [], []
    with h5py.File(MAT_PATH, "r") as f:
        pd_grp = f["preprocessed_data"]
        for i in range(len(cohort)):
            zerr = np.asarray(f[pd_grp["zscored_lick_errors"][i, 0]], dtype=float).ravel()
            cp = float(np.asarray(f[pd_grp["change_point_mean"][i, 0]]).squeeze())
            n_raw = zerr.size
            dp = int(cp) if np.isfinite(cp) and cp > 0 else n_raw
            n_eng = min(n_raw, dp)
            passes = (zerr[:n_eng] <= -2.0).astype(int)
            lp = np.nan
            for t in range(max(0, n_eng - 10 + 1)):
                if passes[t] and passes[t:t + 10].sum() >= 7:
                    lp = float(t)  # 0-based start of 10-trial window
                    break
            lps.append(lp)
            dps.append(dp)

    # Load Rank-3 TCA spatial and neuron factors for neural ensemble projection
    import pandas as pd
    tca_df = pd.read_csv(TCA_CSV_PATH)
    sub_tca = tca_df[tca_df.variant == "task_unbalanced"]
    S_tca = sub_tca[sub_tca["mode"] == "spatial"].pivot(index="index", columns="component", values="value").values  # (50, 3)

    beh_rows = []
    bridge_rows = []

    # Map from 16-mouse cohort index (0..15) to 14-learner TCA index (1..14)
    learner_idx = 0
    for i, m in enumerate(cohort):
        mid = m["mouse"]
        nt = m["n_trials"]
        licks = np.asarray(m["licks"], dtype=float)
        logv = np.asarray(m["logv"], dtype=float)
        mask = np.asarray(m["mask"], dtype=float)
        lp = lps[i]
        dp = dps[i]
        is_learner = np.isfinite(lp)
        if is_learner:
            learner_idx += 1

        # 1. Compare Interleaved CV (every 5th trial held out)
        f_int = np.load(RES_DIR / "real_fits_v6_interleaved" / f"{mid}.npz", allow_pickle=True)
        test_int = np.asarray(f_int["test_idx"], dtype=int)
        train_int = np.asarray(f_int["train_idx"], dtype=int)
        train_mask_int = mask.copy()
        train_mask_int[test_int, :] = 0.0

        dirl_int = infer_dirl_trajectory(licks, logv, mask, train_mask=train_mask_int)
        ll_null_int = exposure_null_ll(licks, logv, mask, train_int)
        denom_int = max(mask[test_int].sum(), 1.0)
        null_int_test = float(ll_null_int[test_int].sum() / denom_int)
        td_int_test = float(f_int["model_lick_test"])
        dirl_int_test = float(dirl_int["ll_rw"][test_int].sum() / denom_int)

        # 2. Full-session DIRL fit for latent trajectories & epoch profile validation
        dirl_full = infer_dirl_trajectory(licks, logv, mask, train_mask=None)
        U_full = dirl_full["U"]  # (nt, 3): [u_explore, u_landmark, u_reward]

        # Epoch profile correlation Delta r (Naive -> Expert change)
        dr_td = np.nan
        dr_dirl = np.nan
        if is_learner and int(lp) >= 10 and (int(lp) + 10) <= nt:
            lpi = int(lp)
            n_idx = np.arange(0, 10)
            e_idx = np.arange(lpi, lpi + 10)
            obs_change = licks[e_idx].mean(axis=0) - licks[n_idx].mean(axis=0)
            td_mod = np.asarray(f_int["lat_lick_rate"])[:nt]
            td_change = td_mod[e_idx].mean(axis=0) - td_mod[n_idx].mean(axis=0)
            dirl_mod = dirl_full["mu_rw"]
            dirl_change = dirl_mod[e_idx].mean(axis=0) - dirl_mod[n_idx].mean(axis=0)
            if np.std(obs_change) > 1e-9:
                dr_td = float(np.corrcoef(obs_change, td_change)[0, 1])
                dr_dirl = float(np.corrcoef(obs_change, dirl_change)[0, 1])

        beh_rows.append({
            "mouse": mid,
            "n_trials": nt,
            "lp": float(lp) if is_learner else np.nan,
            "dp": int(dp),
            "null_exp_int_ll": null_int_test,
            "td_rl_int_gain": td_int_test - null_int_test,
            "dirl_int_gain": dirl_int_test - null_int_test,
            "dirl_minus_td_int": dirl_int_test - td_int_test,
            "epoch_delta_r_td": dr_td,
            "epoch_delta_r_dirl": dr_dirl,
            "u_explore_naive": float(U_full[0:10, 0].mean()) if nt >= 10 else np.nan,
            "u_explore_expert": float(U_full[int(lp):int(lp) + 10, 0].mean()) if (is_learner and int(lp) + 10 <= nt) else np.nan,
            "u_landmark_naive": float(U_full[0:10, 1].mean()) if nt >= 10 else np.nan,
            "u_landmark_inter": float(U_full[int(lp) - 10:int(lp), 1].mean()) if (is_learner and int(lp) >= 10) else np.nan,
            "u_landmark_expert": float(U_full[int(lp):int(lp) + 10, 1].mean()) if (is_learner and int(lp) + 10 <= nt) else np.nan,
        })

        # 3. Neural Bridge for Mouse i
        fr_full = neural[i]["fr"][:nt]  # (nt, 50, n_cells)
        areas_i = neural[i]["area"]
        n_eng = min(nt, int(dp))
        mod_classes = classify_units_noncircular(fr_full[:n_eng], lp, n_eng)

        # (a) Correlation between DIRL goal weights and Decreaser / Increaser population rates
        trial_pop_fr = np.nanmean(fr_full[:n_eng, :35, :], axis=1)  # (n_eng, n_cells)
        dec_mask = (mod_classes == "Decreaser") & np.isin(areas_i, ["dms", "dls", "acc"])
        inc_mask = (mod_classes == "Increaser") & np.isin(areas_i, ["dms", "dls", "acc"])

        r_dec_explore = np.nan
        r_inc_landmark = np.nan
        if dec_mask.sum() >= 2:
            dec_trace = np.nanmean(trial_pop_fr[:, dec_mask], axis=1)
            ok = np.isfinite(dec_trace)
            if ok.sum() >= 10:
                r_dec_explore = float(spearmanr(U_full[:n_eng, 0][ok], dec_trace[ok]).statistic)
        if inc_mask.sum() >= 2:
            inc_trace = np.nanmean(trial_pop_fr[:, inc_mask], axis=1)
            ok = np.isfinite(inc_trace)
            if ok.sum() >= 10:
                r_inc_landmark = float(spearmanr(U_full[:n_eng, 1][ok], inc_trace[ok]).statistic)

        # (b) Correlation with Rank-3 TCA neural ensemble trajectories (if in TCA set)
        r_tca_prelm_vs_dirl_lm = np.nan
        r_tca_driftdown_vs_dirl_exp = np.nan
        if is_learner:
            g_neu = sub_tca[(sub_tca["mode"] == "neuron") & (sub_tca.mouse == learner_idx)]
            if len(g_neu) > 0:
                U_tca = g_neu.pivot(index="index", columns="component", values="value").values  # (N_m, 3)
                # Filter fr_full to the 5 TCA areas (DMS, DLS, ACC, V1, CA1)
                tca_unit_mask = np.isin(areas_i, ["dms", "dls", "acc", "v1", "ca1"])
                if tca_unit_mask.sum() == U_tca.shape[0]:
                    fr_tca = np.nan_to_num(fr_full[:n_eng, :, tca_unit_mask], nan=0.0)
                    G_gram = (S_tca.T @ S_tca) * (U_tca.T @ U_tca) + 1e-6 * np.eye(3)
                    B_rhs = np.einsum("tbu,br,ur->tr", fr_tca, S_tca, U_tca)
                    W_tca = np.linalg.solve(G_gram, B_rhs.T).T  # (n_eng, 3): C1=DriftUp, C2=DriftDown, C3=PreLandmark
                    # Total landmark-goal drive (u_landmark + u_reward) vs TCA C3 (Pre-Landmark ~95 cm)
                    dirl_goal_drive = U_full[:n_eng, 1] + 0.5 * U_full[:n_eng, 2]
                    r_tca_prelm_vs_dirl_lm = float(spearmanr(dirl_goal_drive, W_tca[:, 2]).statistic)
                    r_tca_driftdown_vs_dirl_exp = float(spearmanr(U_full[:n_eng, 0], W_tca[:, 1]).statistic)

        # (c) Single-unit CV encoding comparison: Unique dR2 of DIRL (V_dirl + dU) vs Forward TD-RL (value + rpe)
        # beyond [licks, velocity, dt=1/v, 5-DCT drift, and per-bin spatial mean]
        T_m, B_m, C_m = fr_full.shape
        if nt != T_m:
            T_common = min(nt, T_m)
            fr_use = fr_full[:T_common]
            licks_use = licks[:T_common]
            logv_use = logv[:T_common]
            mask_use = mask[:T_common]
            V_dirl_use = dirl_full["V_dirl"][:T_common]
            U_use = U_full[:T_common]
            td_val_use = np.asarray(f_int["lat_value"])[:T_common]
            td_rpe_use = np.asarray(f_int["lat_rpe"])[:T_common]
        else:
            T_common = nt
            fr_use = fr_full
            licks_use, logv_use, mask_use = licks, logv, mask
            V_dirl_use = dirl_full["V_dirl"]
            U_use = U_full
            td_val_use = np.asarray(f_int["lat_value"])[:T_common]
            td_rpe_use = np.asarray(f_int["lat_rpe"])[:T_common]

        vel_use = np.exp(np.clip(logv_use, -5.0, 6.0))
        dt_use = BIN_SIZE_CM / np.clip(vel_use, 1e-3, 1e4)
        valid_fr = np.isfinite(fr_use).all(axis=2)
        vsel = ((mask_use > 0) & valid_fr).ravel()
        bin_of = np.tile(np.arange(B_m), T_common)[vsel]
        fold_tr = np.arange(T_common) % 5
        np.random.default_rng(100 + i).shuffle(fold_tr)
        fold_of = np.repeat(fold_tr, B_m)[vsel]

        Y = _demean_bin(fr_use.reshape(T_common * B_m, C_m)[vsel], bin_of, B_m)
        drift = np.repeat(_drift_basis(T_common, 5), B_m, axis=0)[vsel]
        nui = _zscore(_demean_bin(np.column_stack([
            licks_use.reshape(-1)[vsel],
            vel_use.reshape(-1)[vsel],
            dt_use.reshape(-1)[vsel],
            drift,
        ]), bin_of, B_m))

        X_td = _zscore(_demean_bin(np.column_stack([
            td_val_use.reshape(-1)[vsel],
            td_rpe_use.reshape(-1)[vsel],
        ]), bin_of, B_m))

        # DIRL / Hybrid multi-memory features: spatial goal field V_dirl(t,b) + 3 goal-state memory traces interacted with their goal maps
        G_b = dirl_full["G"]
        X_dirl_raw = np.column_stack([
            V_dirl_use.reshape(-1)[vsel],
            (U_use[:, 0:1] * G_b[:, 0:1].T).reshape(-1)[vsel],
            (U_use[:, 1:2] * G_b[:, 1:2].T).reshape(-1)[vsel],
            (U_use[:, 2:3] * G_b[:, 2:3].T).reshape(-1)[vsel],
        ])
        X_dirl = _zscore(_demean_bin(X_dirl_raw, bin_of, B_m))

        r2_nui = _cv_r2(nui, Y, fold_of, 5, 1.0)
        r2_td = _cv_r2(np.column_stack([X_td, nui]), Y, fold_of, 5, 1.0)
        r2_dirl = _cv_r2(np.column_stack([X_dirl, nui]), Y, fold_of, 5, 1.0)

        dR2_td_all = r2_td - r2_nui
        dR2_dirl_all = r2_dirl - r2_nui

        for area_name in ("acc", "dms", "dls", "v1"):
            a_mask = areas_i == area_name
            if a_mask.sum() == 0:
                continue
            bridge_rows.append({
                "mouse": mid,
                "area": area_name,
                "n_cells": int(a_mask.sum()),
                "mean_dR2_td": float(np.mean(dR2_td_all[a_mask])),
                "median_dR2_td": float(np.median(dR2_td_all[a_mask])),
                "mean_dR2_dirl": float(np.mean(dR2_dirl_all[a_mask])),
                "median_dR2_dirl": float(np.median(dR2_dirl_all[a_mask])),
                "frac_dirl_gt_td": float(np.mean(dR2_dirl_all[a_mask] > dR2_td_all[a_mask])),
                "r_dec_explore": r_dec_explore,
                "r_inc_landmark": r_inc_landmark,
                "r_tca_prelm_vs_dirl_lm": r_tca_prelm_vs_dirl_lm,
                "r_tca_driftdown_vs_dirl_exp": r_tca_driftdown_vs_dirl_exp,
            })

    beh_df = pd.DataFrame(beh_rows)
    bridge_df = pd.DataFrame(bridge_rows)
    beh_df.to_csv(RES_DIR / "dirl_hybrid_behavior_comparison.csv", index=False)
    bridge_df.to_csv(RES_DIR / "dirl_hybrid_neural_bridge_by_animal.csv", index=False)

    plot_dirl_hybrid_figure(beh_df, bridge_df)
    return beh_df, bridge_df


def plot_dirl_hybrid_figure(beh_df, bridge_df):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Held-out exposure-matched LL gain & Naive->Expert profile Delta r
    ax = axes[0]
    td_gain = beh_df["td_rl_int_gain"].values
    dirl_gain = beh_df["dirl_int_gain"].values
    x = np.array([0, 1])
    means = [np.mean(td_gain), np.mean(dirl_gain)]
    sems = [np.std(td_gain, ddof=1) / np.sqrt(len(td_gain)),
            np.std(dirl_gain, ddof=1) / np.sqrt(len(dirl_gain))]
    ax.bar(x, means, 0.48, yerr=sems, capsize=4, color=["#6b7280", "#1f6fb4"], alpha=0.88)
    for i in range(len(td_gain)):
        ax.plot(x, [td_gain[i], dirl_gain[i]], "k-", alpha=0.25, lw=0.8)
        ax.scatter(x, [td_gain[i], dirl_gain[i]], color=["#374151", "#1f6fb4"], s=20, zorder=4)
    p_ll = wilcoxon(dirl_gain, td_gain).pvalue
    dr_td = beh_df["epoch_delta_r_td"].dropna().values
    dr_dirl = beh_df["epoch_delta_r_dirl"].dropna().values
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_xticks(x, [
        f"Forward Scalar TD-RL\n(15 params, Δr={np.mean(dr_td):.2f})",
        f"DIRL / Hybrid Goal Maps\n(3 goal maps, Δr={np.mean(dr_dirl):.2f})",
    ])
    ax.set_ylabel("Held-out Lick LL Gain vs Exposure (dt) Null (nats/bin)")
    ax.set_title(f"A · Exposure-Matched CV Gain (n = 16 mice)\nDIRL vs Forward TD-RL paired Wilcoxon p = {p_ll:.4f}")

    # Panel B: Dynamic Goal Weights across Naive -> Intermediate -> Expert + Neural Ensemble Coupling
    ax = axes[1]
    lrn = beh_df.dropna(subset=["u_explore_naive", "u_explore_expert", "u_landmark_naive", "u_landmark_inter", "u_landmark_expert"])
    u_exp_n = lrn["u_explore_naive"].values
    u_exp_e = lrn["u_explore_expert"].values
    u_lm_n = lrn["u_landmark_naive"].values
    u_lm_i = lrn["u_landmark_inter"].values
    u_lm_e = lrn["u_landmark_expert"].values

    ax.plot([0, 2], [np.mean(u_exp_n), np.mean(u_exp_e)], "o--", color="#d95f02", lw=2.2, ms=7,
            label=f"u_explore (0–80 cm pruning): Δ={np.mean(u_exp_e - u_exp_n):+.2f} (p={wilcoxon(u_exp_e, u_exp_n).pvalue:.3f})")
    ax.plot([0, 1, 2], [np.mean(u_lm_n), np.mean(u_lm_i), np.mean(u_lm_e)], "s-", color="#1f6fb4", lw=2.4, ms=7,
            label=f"u_landmark (80–125 cm goal): N→E Δ={np.mean(u_lm_e - u_lm_n):+.2f} (p={wilcoxon(u_lm_e, u_lm_n).pvalue:.3f})")
    ax.axhline(0, color="k", ls=":", lw=0.8)
    ax.set_xticks([0, 1, 2], ["Naive\n(1–10)", "Intermediate\n(LP−10..LP−1)", "Expert\n(LP..LP+9)"])
    ax.set_ylabel("Inferred DIRL Goal-Map Weight u_t (log-rate gain)")
    ax.set_title("B · Dynamic Goal-Map Trajectory (Pillow DIRL)\nFast Landmark-Goal Rise + Exploratory Lick Pruning")
    ax.legend(fontsize=8, frameon=False, loc="best")

    # Panel C: Single-Unit Held-Out Neural Encoding (dt=1/v + spatial + drift controlled)
    ax = axes[2]
    areas = ["acc", "dms", "dls", "v1"]
    x_a = np.arange(len(areas))
    w = 0.34
    td_means, td_sems, dirl_means, dirl_sems = [], [], [], []
    for a in areas:
        sub = bridge_df[bridge_df.area == a]
        v_td = sub["mean_dR2_td"].values * 100.0
        v_di = sub["mean_dR2_dirl"].values * 100.0
        td_means.append(np.mean(v_td))
        td_sems.append(np.std(v_td, ddof=1) / np.sqrt(len(v_td)))
        dirl_means.append(np.mean(v_di))
        dirl_sems.append(np.std(v_di, ddof=1) / np.sqrt(len(v_di)))
    ax.bar(x_a - w / 2, td_means, w, yerr=td_sems, capsize=3, color="#6b7280", label="Forward Scalar TD-RL (value + RPE)")
    ax.bar(x_a + w / 2, dirl_means, w, yerr=dirl_sems, capsize=3, color="#1f6fb4", label="DIRL / Hybrid Multi-Goal Traces")
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_xticks(x_a, [a.upper() for a in areas])
    ax.set_ylabel("Unique Held-Out Neural ΔR² (% var, dt & spatial controlled)")
    ax.set_title("C · Neural Encoding Bridge by Area (Animal-Level ± SEM)\nMulti-Goal Memory Traces vs Scalar TD-RL Latents")
    ax.legend(fontsize=8, frameon=False, loc="best")

    fig.suptitle("Dynamic Inverse RL (Pillow et al.) & Multi-Memory Hybrid Model (Eckstein et al. 2026): Behavioral & Neural Bridge",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"fig_dirl_hybrid_neural_bridge.{ext}", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    beh_df, bridge_df = run_full_analysis()
    print("=== Behavioral Comparison: DIRL/Hybrid vs Forward Scalar TD-RL (n = 16 mice) ===")
    print(f"  Forward TD-RL vs Exposure Null: mean={beh_df.td_rl_int_gain.mean():+.3f}, median={beh_df.td_rl_int_gain.median():+.3f} "
          f"({(beh_df.td_rl_int_gain > 0).sum()}/16 > 0)")
    print(f"  DIRL/Hybrid vs Exposure Null:   mean={beh_df.dirl_int_gain.mean():+.3f}, median={beh_df.dirl_int_gain.median():+.3f} "
          f"({(beh_df.dirl_int_gain > 0).sum()}/16 > 0, Wilcoxon p={wilcoxon(beh_df.dirl_int_gain).pvalue:.5f})")
    print(f"  DIRL minus Forward TD-RL:       mean={beh_df.dirl_minus_td_int.mean():+.3f}, median={beh_df.dirl_minus_td_int.median():+.3f} "
          f"({(beh_df.dirl_minus_td_int > 0).sum()}/16 > 0, paired Wilcoxon p={wilcoxon(beh_df.dirl_minus_td_int).pvalue:.5f})")
    print(f"  Epoch Profile Δr (n=13 learners): TD-RL mean={beh_df.epoch_delta_r_td.mean():+.3f} (median {beh_df.epoch_delta_r_td.median():+.3f}) | "
          f"DIRL mean={beh_df.epoch_delta_r_dirl.mean():+.3f} (median {beh_df.epoch_delta_r_dirl.median():+.3f})")

    print("\n=== Neural Bridge Summary by Area (Animal as Inferential Unit) ===")
    for a in ("acc", "dms", "dls", "v1"):
        sub = bridge_df[bridge_df.area == a]
        p_cmp = wilcoxon(sub.mean_dR2_dirl, sub.mean_dR2_td).pvalue if len(sub) >= 6 else np.nan
        print(f"  {a.upper():4s} (n={len(sub):2d} mice, {sub.n_cells.sum():3d} cells) | "
              f"TD-RL mean ΔR²={sub.mean_dR2_td.mean()*100:+.3f}% | "
              f"DIRL mean ΔR²={sub.mean_dR2_dirl.mean()*100:+.3f}% | "
              f"DIRL>TD in {(sub.mean_dR2_dirl > sub.mean_dR2_td).sum()}/{len(sub)} mice (Wilcoxon p={p_cmp:.4f})")

    m_unique = bridge_df.drop_duplicates("mouse")
    r_dec = m_unique["r_dec_explore"].dropna()
    r_inc = m_unique["r_inc_landmark"].dropna()
    r_tca_lm = m_unique["r_tca_prelm_vs_dirl_lm"].dropna()
    r_tca_dd = m_unique["r_tca_driftdown_vs_dirl_exp"].dropna()
    print("\n=== Population Trajectory Alignment Across Mice ===")
    print(f"  Decreaser neurons vs DIRL u_explore:      n={len(r_dec)} mice, mean rho={r_dec.mean():+.3f} ± {r_dec.sem():.3f} (t-test p={ttest_1samp(r_dec, 0).pvalue:.4f})")
    print(f"  Increaser neurons vs DIRL u_landmark:     n={len(r_inc)} mice, mean rho={r_inc.mean():+.3f} ± {r_inc.sem():.3f} (t-test p={ttest_1samp(r_inc, 0).pvalue:.4f})")
    print(f"  TCA C_PreLandmark vs DIRL Goal Drive:     n={len(r_tca_lm)} mice, mean rho={r_tca_lm.mean():+.3f} ± {r_tca_lm.sem():.3f} (t-test p={ttest_1samp(r_tca_lm, 0).pvalue:.4f})")
    print(f"  TCA C_DriftDown vs DIRL u_explore:        n={len(r_tca_dd)} mice, mean rho={r_tca_dd.mean():+.3f} ± {r_tca_dd.sem():.3f} (t-test p={ttest_1samp(r_tca_dd, 0).pvalue:.4f})")
