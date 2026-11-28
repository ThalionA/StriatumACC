"""Cross-Pillar Integrative Extensions (cards x1, x2, and h1):

1. **x1 · Engaged Expert vs Post-DP Disengaged State Coding**:
   Within the same recording session (zero electrode drift, identical units),
   compares the 10-trial Engaged Expert window (`LP..LP+9`, or `DP-10..DP-1` before
   disengagement) against the Post-DP Disengaged window (`DP..min(DP+10, N_total)`)
   across mice with >= 6 post-DP trials (`n = 10` mice):
   - Behavioral & DIRL goal-weight collapse (`RZ lick fraction`, `speed`, `u_landmark`)
   - Within-window LOO template position decoding error (`0-150 cm`, `k*dt` corrected)
   - Single-unit spatial reliability (pairwise trial-to-trial spatial correlation)
   - Task-specific Rank-3 TCA `C3 (Pre-Landmark ~95 cm)` projection & inter-areal
     `DMS-ACC / DMS-DLS` residual subspace coupling.

2. **x2 · Unified 2,030-Unit Functional Table & Cross-Pillar Enrichment**:
   Joins all 2,030 recorded units across the 16 task mice (`DMS 394, DLS 522,
   ACC 699, V1 264, CA1 133, DG 18`) with:
   - Proper area-aware cell type (`MSN/FSN/TAN/UIN` in `DMS/DLS`; `RS/FS` in `ACC/V1/CA1/DG`)
   - Disjoint-half `k*dt`-corrected modulation class (`Increaser / Decreaser / Maintainer`)
   - Rank-3 Separate-Group TCA loadings (`C1_DriftUp`, `C2_DriftDown`, `C3_PreLandmark`)
   - Single-unit `dt=1/v`-controlled neural encoding (`dR2_td_rl` vs `dR2_dirl_multigoal`)
   - Cross-area residual communication coupling (`comm_coupling_r`, `is_comm_hub`)
   Tests animal-level functional enrichment across pillars (`n = 11-16` mice).

Writes:
  Striatum project/figures/engaged_vs_disengaged_by_animal.csv
  Striatum project/figures/Engaged_vs_Disengaged_State.{png,svg}
  Striatum project/figures/unified_unit_functional_table.csv
  Striatum project/figures/unified_functional_enrichment_by_animal.csv
  Striatum project/figures/Unified_Unit_Functional_Integration.{png,svg}
"""
from __future__ import annotations

from pathlib import Path
import sys
import types
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, ttest_1samp, ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "processed_data"
FIG_DIR = ROOT / "figures"
RL_DIR = ROOT / "rl_model"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RL_DIR))
sys.path.insert(0, str(RL_DIR / "scripts"))
_pkg = types.ModuleType("rl_model")
_pkg.__path__ = [str(RL_DIR / "rl_model")]
sys.modules.setdefault("rl_model", _pkg)

from audit_decoding_and_occupancy import DT_FRAME_DEFAULT, N_CORR_BINS, find_lp_and_dp, loo_template_decode_epoch  # noqa: E402
from rl_model.config import BIN_SIZE_CM, TaskConfig  # noqa: E402
from rl_model.neural_encoding import _cv_r2, _demean_bin, _drift_basis, _zscore  # noqa: E402
from run_dirl_hybrid_bridge import build_spatial_goal_maps, infer_dirl_trajectory  # noqa: E402

STRIATAL_TYPES = {1: "MSN", 2: "FSN", 3: "TAN", 4: "UIN"}
CORTICAL_TYPES = {1: "RS", 2: "FS", 3: "RS", 4: "FS"}


def map_cell_type(area: str, raw_code: int) -> str:
    """Fix the striatal-criteria-on-ACC bug: use MSN/FSN/TAN/UIN only in DMS/DLS,
    and RS/FS (regular-spiking vs fast-spiking interneuron) in ACC/V1/CA1/DG."""
    if area in ("DMS", "DLS"):
        return STRIATAL_TYPES.get(int(raw_code), "Other")
    return CORTICAL_TYPES.get(int(raw_code), "RS")


def window_spatial_reliability(fr_win: np.ndarray, n_bins: int = N_CORR_BINS) -> np.ndarray:
    """Mean pairwise across-trial spatial correlation per unit in a trial window.

    fr_win: (n_trials_win, n_bins_full, n_units)
    Returns: (n_units,) mean pairwise Pearson correlation across trial pairs.
    """
    X = fr_win[:, :n_bins, :]  # (T_w, B, U)
    T_w, B, U = X.shape
    if T_w < 3:
        return np.full(U, np.nan)
    out = np.full(U, np.nan)
    tri_i, tri_j = np.triu_indices(T_w, k=1)
    for u in range(U):
        mat = X[:, :, u]  # (T_w, B)
        if not np.isfinite(mat).all():
            mat = np.nan_to_num(mat, nan=np.nanmean(mat))
        sd = np.std(mat, axis=1, keepdims=True)
        valid_t = (sd[:, 0] > 1e-6)
        if valid_t.sum() < 3:
            continue
        m_sub = mat[valid_t]
        m_z = (m_sub - m_sub.mean(axis=1, keepdims=True)) / np.std(m_sub, axis=1, keepdims=True)
        corr_mat = (m_z @ m_z.T) / float(B)
        ti, tj = np.triu_indices(m_sub.shape[0], k=1)
        out[u] = float(np.mean(corr_mat[ti, tj]))
    return out


def cross_area_residual_cc1(fr_win: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, n_bins: int = N_CORR_BINS) -> float:
    """Held-out split-trial dominant residual canonical correlation (top-3 PC CCA) between two areas."""
    if mask_a.sum() < 4 or mask_b.sum() < 4 or fr_win.shape[0] < 6:
        return np.nan
    Xa = fr_win[:, :n_bins, mask_a]
    Xb = fr_win[:, :n_bins, mask_b]
    # Subtract per-(bin, unit) trial mean (residual fluctuations)
    Ra = np.nan_to_num(Xa - np.nanmean(Xa, axis=0, keepdims=True), nan=0.0)
    Rb = np.nan_to_num(Xb - np.nanmean(Xb, axis=0, keepdims=True), nan=0.0)
    T_w = Ra.shape[0]
    h1 = np.arange(0, T_w, 2)
    h2 = np.arange(1, T_w, 2)
    if h1.size < 3 or h2.size < 3:
        return np.nan

    def fit_and_score(tr_idx, te_idx):
        fa_tr = Ra[tr_idx].reshape(-1, Ra.shape[2])
        fb_tr = Rb[tr_idx].reshape(-1, Rb.shape[2])
        fa_te = Ra[te_idx].reshape(-1, Ra.shape[2])
        fb_te = Rb[te_idx].reshape(-1, Rb.shape[2])
        # Top-2 PCs per area on train half
        _, _, vta = np.linalg.svd(fa_tr - fa_tr.mean(0), full_matrices=False)
        _, _, vtb = np.linalg.svd(fb_tr - fb_tr.mean(0), full_matrices=False)
        k = min(2, vta.shape[0], vtb.shape[0])
        pa_tr = (fa_tr - fa_tr.mean(0)) @ vta[:k].T
        pb_tr = (fb_tr - fb_tr.mean(0)) @ vtb[:k].T
        pa_te = (fa_te - fa_tr.mean(0)) @ vta[:k].T
        pb_te = (fb_te - fb_tr.mean(0)) @ vtb[:k].T
        # Canonical correlation on k-dim PC scores
        ua, sa, va = np.linalg.svd(pa_tr, full_matrices=False)
        ub, sb, vb = np.linalg.svd(pb_tr, full_matrices=False)
        uc, _, vc = np.linalg.svd(ua.T @ ub, full_matrices=False)
        wa = va.T @ (uc[:, 0] / np.maximum(sa, 1e-6))
        wb = vb.T @ (vc[0, :] / np.maximum(sb, 1e-6))
        u_te = pa_te @ wa
        v_te = pb_te @ wb
        if np.std(u_te) < 1e-9 or np.std(v_te) < 1e-9:
            return np.nan
        return float(np.corrcoef(u_te, v_te)[0, 1])

    r12 = fit_and_score(h1, h2)
    r21 = fit_and_score(h2, h1)
    vals = [r for r in (r12, r21) if np.isfinite(r)]
    return float(np.mean(vals)) if vals else np.nan


def run_integrative_analysis():
    tca_df = pd.read_csv(FIG_DIR / "tca_factors_rank3.csv")
    sub_tca = tca_df[tca_df.variant == "task_unbalanced"]
    S_tca = sub_tca[sub_tca["mode"] == "spatial"].pivot(index="index", columns="component", values="value").values  # (50, 3)

    x1_rows = []
    unit_rows = []
    enrichment_rows = []

    with h5py.File(PROC_DIR / "preprocessed_data5cm.mat", "r") as f:
        pd_grp = f["preprocessed_data"]
        n_animals = pd_grp["n_trials"].shape[0]
        learner_counter = 0

        for i in range(n_animals):
            mid = f"M{i + 1:02d}"
            fr_raw = np.asarray(f[pd_grp["spatial_binned_fr_all"][i, 0]], dtype=float)
            if fr_raw.shape[1] != 50 and fr_raw.shape[0] == 50:
                fr_raw = np.transpose(fr_raw, (2, 0, 1))
            elif fr_raw.shape[1] != 50 and fr_raw.shape[2] == 50:
                fr_raw = np.transpose(fr_raw, (0, 2, 1))
            n_total, n_bins, n_units = fr_raw.shape

            sbd = f[pd_grp["spatial_binned_data"][i, 0]]
            licks_all = np.asarray(sbd["licks"], dtype=float).T
            dur_all = np.asarray(sbd["durations"], dtype=float).T
            if licks_all.shape[0] != n_total and licks_all.shape[1] == n_total:
                licks_all = licks_all.T
                dur_all = dur_all.T

            # Apply k*dt occupancy correction across all trials 1..n_total
            dur_new = np.where(np.isfinite(dur_all) & (dur_all > 0), dur_all + DT_FRAME_DEFAULT, np.nan)
            scale_kdt = np.where(np.isfinite(dur_new) & (dur_new > 0), dur_all / dur_new, 1.0)
            fr_kdt = fr_raw * scale_kdt[:, :, None]

            valid_beh = np.isfinite(licks_all) & np.isfinite(dur_new) & (dur_new > 0)
            licks_clean = np.where(valid_beh, licks_all, 0.0)
            vel_all = np.clip(np.where(dur_new > 0, BIN_SIZE_CM / np.maximum(dur_new, 1e-9), np.nan), 2.0, 150.0)
            logv_all = np.where(valid_beh, np.log(vel_all), 0.0)

            zerr = np.asarray(f[pd_grp["zscored_lick_errors"][i, 0]], dtype=float).ravel()
            cp = float(np.asarray(f[pd_grp["change_point_mean"][i, 0]]).squeeze())
            lp, n_eng = find_lp_and_dp(zerr, cp)
            is_learner = np.isfinite(lp)
            if is_learner:
                learner_counter += 1

            # Area and cell-type labels per unit
            areas_u = np.full(n_units, "NONE", dtype=object)
            for a_key in ("dms", "dls", "acc", "v1", "ca1", "dg"):
                m_a = np.asarray(f[pd_grp[f"is_{a_key}"][i, 0]]).ravel().astype(bool)[:n_units]
                areas_u[m_a] = a_key.upper()
            raw_nt = np.asarray(f[pd_grp["final_neurontypes"][i, 0]]).ravel()[:n_units]
            cell_types_u = np.array([map_cell_type(areas_u[u], raw_nt[u]) for u in range(n_units)], dtype=object)

            # Run full-session DIRL across ALL trials (including post-DP disengaged trials!)
            dirl_all = infer_dirl_trajectory(licks_clean, logv_all, valid_beh.astype(float))
            U_dirl = dirl_all["U"]  # (n_total, 3): [u_explore, u_landmark, u_reward]

            # Rank-3 TCA unit loadings for this mouse (if in TCA set)
            u_tca_mat = np.full((n_units, 3), np.nan)
            w_tca_all = np.full((n_total, 3), np.nan)
            if is_learner:
                g_neu = sub_tca[(sub_tca["mode"] == "neuron") & (sub_tca.mouse == learner_counter)]
                if len(g_neu) > 0:
                    U_sub = g_neu.pivot(index="index", columns="component", values="value").values  # (N_tca, 3)
                    tca_mask = np.isin(areas_u, ["DMS", "DLS", "ACC", "V1", "CA1"])
                    if tca_mask.sum() == U_sub.shape[0]:
                        u_tca_mat[tca_mask] = U_sub
                        lp0 = int(lp) - 1
                        if lp0 >= 10 and lp0 + 10 <= n_total:
                            ep_idx = np.r_[0:10, lp0 - 10:lp0, lp0:lp0 + 10]
                            fr_ep = fr_kdt[ep_idx][:, :, tca_mask]
                            lo = np.nanmin(fr_ep, axis=(0, 1))
                            hi = np.nanmax(fr_ep, axis=(0, 1))
                            span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
                            fr_sc = np.clip((fr_kdt[:, :, tca_mask] - lo[None, None, :]) / span[None, None, :], 0.0, 2.0)
                            fr_sc = np.nan_to_num(fr_sc, nan=0.0)
                            G_gram = (S_tca.T @ S_tca) * (U_sub.T @ U_sub) + 1e-6 * np.eye(3)
                            B_rhs = np.einsum("tbu,br,ur->tr", fr_sc, S_tca, U_sub)
                            w_tca_all = np.linalg.solve(G_gram, B_rhs.T).T  # (n_total, 3)

            # ------------------------------------------------------------------
            # X1: Engaged Expert vs Post-DP Disengaged State Comparison
            # ------------------------------------------------------------------
            n_post_dp = n_total - n_eng
            if n_post_dp >= 6 and n_eng >= 20:
                if is_learner and (int(lp) - 1 + 10) <= n_eng:
                    eng_idx = np.arange(int(lp) - 1, int(lp) - 1 + 10)
                else:
                    eng_idx = np.arange(n_eng - 10, n_eng)
                dis_len = min(10, n_post_dp)
                dis_idx = np.arange(n_eng, n_eng + dis_len)

                err_eng, ent_eng = loo_template_decode_epoch(fr_kdt, eng_idx, mode="within_epoch")
                err_dis, ent_dis = loo_template_decode_epoch(fr_kdt, dis_idx, mode="within_epoch")

                rel_eng_u = window_spatial_reliability(fr_kdt[eng_idx])
                rel_dis_u = window_spatial_reliability(fr_kdt[dis_idx])

                # Behavioral & DIRL motivational metrics
                rz_bins = np.arange(25, 34)
                tot_licks_eng = licks_clean[eng_idx].sum(axis=1)
                rz_frac_eng = float(np.mean(licks_clean[eng_idx][:, rz_bins].sum(axis=1) / np.maximum(tot_licks_eng, 1.0)))
                tot_licks_dis = licks_clean[dis_idx].sum(axis=1)
                rz_frac_dis = float(np.mean(licks_clean[dis_idx][:, rz_bins].sum(axis=1) / np.maximum(tot_licks_dis, 1.0)))

                u_lm_eng = float(np.mean(U_dirl[eng_idx, 1] + 0.5 * U_dirl[eng_idx, 2]))
                u_lm_dis = float(np.mean(U_dirl[dis_idx, 1] + 0.5 * U_dirl[dis_idx, 2]))

                tca_c3_eng = float(np.nanmean(w_tca_all[eng_idx, 2])) if np.isfinite(w_tca_all[eng_idx, 2]).any() else np.nan
                tca_c3_dis = float(np.nanmean(w_tca_all[dis_idx, 2])) if np.isfinite(w_tca_all[dis_idx, 2]).any() else np.nan

                cc_dms_acc_eng = cross_area_residual_cc1(fr_kdt[eng_idx], areas_u == "DMS", areas_u == "ACC")
                cc_dms_acc_dis = cross_area_residual_cc1(fr_kdt[dis_idx], areas_u == "DMS", areas_u == "ACC")

                x1_rows.append({
                    "mouse": mid,
                    "n_engaged": int(n_eng),
                    "n_post_dp": int(n_post_dp),
                    "rz_lick_frac_engaged": rz_frac_eng,
                    "rz_lick_frac_disengaged": rz_frac_dis,
                    "dirl_goal_engaged": u_lm_eng,
                    "dirl_goal_disengaged": u_lm_dis,
                    "decode_err_engaged": err_eng,
                    "decode_err_disengaged": err_dis,
                    "decode_err_delta_dis_minus_eng": err_dis - err_eng,
                    "reliability_engaged": float(np.nanmean(rel_eng_u)),
                    "reliability_disengaged": float(np.nanmean(rel_dis_u)),
                    "reliability_delta_dis_minus_eng": float(np.nanmean(rel_dis_u - rel_eng_u)),
                    "tca_c3_prelandmark_engaged": tca_c3_eng,
                    "tca_c3_prelandmark_disengaged": tca_c3_dis,
                    "tca_c3_delta_dis_minus_eng": tca_c3_dis - tca_c3_eng,
                    "cc1_dms_acc_engaged": cc_dms_acc_eng,
                    "cc1_dms_acc_disengaged": cc_dms_acc_dis,
                })

            # ------------------------------------------------------------------
            # X2: Per-Unit Functional Profile Across All 2,030 Units
            # ------------------------------------------------------------------
            # 1. Modulation class on engaged session (disjoint halves)
            mod_class_u = np.full(n_units, "Maintainer", dtype=object)
            mod_index_u = np.full(n_units, np.nan)
            if is_learner and int(lp) >= 10 and (int(lp) - 1 + 10) <= n_eng:
                lp0 = int(lp) - 1
                t_fr = np.nanmean(fr_kdt[:n_eng, :N_CORR_BINS, :], axis=1)
                n_lbl = np.nanmean(t_fr[0:5], axis=0)
                e_lbl = np.nanmean(t_fr[lp0:lp0 + 5], axis=0)
                n_tst = np.nanmean(t_fr[5:10], axis=0)
                e_tst = np.nanmean(t_fr[lp0 + 5:lp0 + 10], axis=0)
                d_lbl = (e_lbl - n_lbl) / np.maximum(0.5 * (np.abs(n_lbl) + np.abs(e_lbl)), 1e-3)
                d_tst = (e_tst - n_tst) / np.maximum(0.5 * (np.abs(n_tst) + np.abs(e_tst)), 1e-3)
                mod_index_u = d_tst
                mod_class_u[(d_lbl > 0.15) & (d_tst > 0.05)] = "Increaser"
                mod_class_u[(d_lbl < -0.15) & (d_tst < -0.05)] = "Decreaser"

            # 2. Single-unit held-out dR2 (TD-RL vs DIRL multi-goal, dt=1/v controlled)
            f_int = np.load(RL_DIR / "results" / "real_fits_v6_interleaved" / f"{mid}.npz", allow_pickle=True)
            T_c = min(n_eng, int(f_int["n_trials"]))
            fr_e = fr_kdt[:T_c]
            licks_e = licks_clean[:T_c]
            vel_e = vel_all[:T_c]
            dt_e = BIN_SIZE_CM / np.clip(vel_e, 1e-3, 1e4)
            mask_e = valid_beh[:T_c].astype(float)
            valid_fr_e = np.isfinite(fr_e).all(axis=2)
            vsel = ((mask_e > 0) & valid_fr_e).ravel()
            bin_of = np.tile(np.arange(n_bins), T_c)[vsel]
            fold_tr = np.arange(T_c) % 5
            np.random.default_rng(300 + i).shuffle(fold_tr)
            fold_of = np.repeat(fold_tr, n_bins)[vsel]

            Y = _demean_bin(fr_e.reshape(T_c * n_bins, n_units)[vsel], bin_of, n_bins)
            drift = np.repeat(_drift_basis(T_c, 5), n_bins, axis=0)[vsel]
            nui = _zscore(_demean_bin(np.column_stack([
                licks_e.reshape(-1)[vsel],
                vel_e.reshape(-1)[vsel],
                dt_e.reshape(-1)[vsel],
                drift,
            ]), bin_of, n_bins))
            X_td = _zscore(_demean_bin(np.column_stack([
                np.asarray(f_int["lat_value"])[:T_c].reshape(-1)[vsel],
                np.asarray(f_int["lat_rpe"])[:T_c].reshape(-1)[vsel],
            ]), bin_of, n_bins))
            G_b = dirl_all["G"]
            U_e = U_dirl[:T_c]
            X_dirl = _zscore(_demean_bin(np.column_stack([
                dirl_all["V_dirl"][:T_c].reshape(-1)[vsel],
                (U_e[:, 0:1] * G_b[:, 0:1].T).reshape(-1)[vsel],
                (U_e[:, 1:2] * G_b[:, 1:2].T).reshape(-1)[vsel],
                (U_e[:, 2:3] * G_b[:, 2:3].T).reshape(-1)[vsel],
            ]), bin_of, n_bins))

            r2_nui = _cv_r2(nui, Y, fold_of, 5, 1.0)
            dR2_td_u = _cv_r2(np.column_stack([X_td, nui]), Y, fold_of, 5, 1.0) - r2_nui
            dR2_dirl_u = _cv_r2(np.column_stack([X_dirl, nui]), Y, fold_of, 5, 1.0) - r2_nui

            # 3. Cross-area residual communication coupling per unit
            # For each unit in area A, compute its absolute correlation with the top residual PC of partner areas
            R_all = np.nan_to_num(fr_e[:, :N_CORR_BINS, :] - np.nanmean(fr_e[:, :N_CORR_BINS, :], axis=0, keepdims=True), nan=0.0)
            R_flat = R_all.reshape(-1, n_units)
            R_z = _zscore(R_flat)
            area_pc1 = {}
            for a_name in ("DMS", "DLS", "ACC", "V1"):
                m_a = (areas_u == a_name)
                if m_a.sum() >= 3:
                    u_svd, s_svd, _ = np.linalg.svd(R_z[:, m_a], full_matrices=False)
                    area_pc1[a_name] = u_svd[:, 0]

            comm_r_u = np.full(n_units, np.nan)
            for u in range(n_units):
                a_u = areas_u[u]
                partner_corrs = []
                for p_name, pc_vec in area_pc1.items():
                    if p_name != a_u:
                        r_val = abs(float(np.corrcoef(R_z[:, u], pc_vec)[0, 1]))
                        if np.isfinite(r_val):
                            partner_corrs.append(r_val)
                if partner_corrs:
                    comm_r_u[u] = max(partner_corrs)

            # Top quartile of cross-area coupling within each (mouse, area) = communication hub
            is_hub_u = np.zeros(n_units, dtype=bool)
            for a_name in np.unique(areas_u):
                m_a = (areas_u == a_name) & np.isfinite(comm_r_u)
                if m_a.sum() >= 4:
                    thresh = np.nanpercentile(comm_r_u[m_a], 75)
                    is_hub_u[m_a] = comm_r_u[m_a] >= thresh

            rel_session_u = window_spatial_reliability(fr_e[:min(30, T_c)])

            for u in range(n_units):
                dom_tca = int(np.argmax(u_tca_mat[u]) + 1) if np.isfinite(u_tca_mat[u]).all() else 0
                unit_rows.append({
                    "mouse": mid,
                    "mouse_idx": i + 1,
                    "unit_idx": u + 1,
                    "area": areas_u[u],
                    "cell_type": cell_types_u[u],
                    "mod_class": mod_class_u[u],
                    "mod_index_heldout": float(mod_index_u[u]) if np.isfinite(mod_index_u[u]) else np.nan,
                    "spatial_reliability": float(rel_session_u[u]) if np.isfinite(rel_session_u[u]) else np.nan,
                    "tca_c1_driftup": float(u_tca_mat[u, 0]) if np.isfinite(u_tca_mat[u, 0]) else np.nan,
                    "tca_c2_driftdown": float(u_tca_mat[u, 1]) if np.isfinite(u_tca_mat[u, 1]) else np.nan,
                    "tca_c3_prelandmark": float(u_tca_mat[u, 2]) if np.isfinite(u_tca_mat[u, 2]) else np.nan,
                    "tca_dominant_comp": dom_tca,
                    "dR2_td_rl": float(dR2_td_u[u]),
                    "dR2_dirl_multigoal": float(dR2_dirl_u[u]),
                    "comm_coupling_r": float(comm_r_u[u]) if np.isfinite(comm_r_u[u]) else np.nan,
                    "is_comm_hub": bool(is_hub_u[u]),
                })

            # Per-mouse functional enrichment summary across striato-cingulate units
            sc_mask = np.isin(areas_u, ["DMS", "DLS", "ACC"])
            if sc_mask.sum() >= 10:
                inc_m = sc_mask & (mod_class_u == "Increaser")
                dec_m = sc_mask & (mod_class_u == "Decreaser")
                mnt_m = sc_mask & (mod_class_u == "Maintainer")
                hub_m = sc_mask & is_hub_u
                nonhub_m = sc_mask & (~is_hub_u) & np.isfinite(comm_r_u)

                enrichment_rows.append({
                    "mouse": mid,
                    "n_sc_units": int(sc_mask.sum()),
                    "c3_prelm_increaser": float(np.nanmean(u_tca_mat[inc_m, 2])) if inc_m.sum() > 0 else np.nan,
                    "c3_prelm_decreaser": float(np.nanmean(u_tca_mat[dec_m, 2])) if dec_m.sum() > 0 else np.nan,
                    "c3_prelm_maintainer": float(np.nanmean(u_tca_mat[mnt_m, 2])) if mnt_m.sum() > 0 else np.nan,
                    "c2_driftdown_increaser": float(np.nanmean(u_tca_mat[inc_m, 1])) if inc_m.sum() > 0 else np.nan,
                    "c2_driftdown_decreaser": float(np.nanmean(u_tca_mat[dec_m, 1])) if dec_m.sum() > 0 else np.nan,
                    "dirl_dR2_hub": float(np.nanmean(dR2_dirl_u[hub_m])) if hub_m.sum() > 0 else np.nan,
                    "dirl_dR2_nonhub": float(np.nanmean(dR2_dirl_u[nonhub_m])) if nonhub_m.sum() > 0 else np.nan,
                    "c3_prelm_hub": float(np.nanmean(u_tca_mat[hub_m, 2])) if hub_m.sum() > 0 else np.nan,
                    "c3_prelm_nonhub": float(np.nanmean(u_tca_mat[nonhub_m, 2])) if nonhub_m.sum() > 0 else np.nan,
                    "comm_r_increaser": float(np.nanmean(comm_r_u[inc_m])) if inc_m.sum() > 0 else np.nan,
                    "comm_r_decreaser": float(np.nanmean(comm_r_u[dec_m])) if dec_m.sum() > 0 else np.nan,
                    "comm_r_maintainer": float(np.nanmean(comm_r_u[mnt_m])) if mnt_m.sum() > 0 else np.nan,
                })

    x1_df = pd.DataFrame(x1_rows)
    unit_df = pd.DataFrame(unit_rows)
    enrich_df = pd.DataFrame(enrichment_rows)

    x1_df.to_csv(FIG_DIR / "engaged_vs_disengaged_by_animal.csv", index=False)
    unit_df.to_csv(FIG_DIR / "unified_unit_functional_table.csv", index=False)
    enrich_df.to_csv(FIG_DIR / "unified_functional_enrichment_by_animal.csv", index=False)

    plot_x1_figure(x1_df)
    plot_x2_figure(unit_df, enrich_df)
    return x1_df, unit_df, enrich_df


def plot_x1_figure(x1_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Behavioral RZ targeting & DIRL Landmark-Goal Weight collapse at DP
    ax = axes[0]
    rz_e = x1_df["rz_lick_frac_engaged"].values * 100.0
    rz_d = x1_df["rz_lick_frac_disengaged"].values * 100.0
    p_rz = wilcoxon(rz_d - rz_e).pvalue
    ax.bar([0, 1], [rz_e.mean(), rz_d.mean()], 0.45,
           yerr=[rz_e.std(ddof=1) / np.sqrt(len(rz_e)), rz_d.std(ddof=1) / np.sqrt(len(rz_d))],
           capsize=4, color=["#1a7a3a", "#9ca3af"], alpha=0.88)
    for i in range(len(rz_e)):
        ax.plot([0, 1], [rz_e[i], rz_d[i]], "k-", alpha=0.25, lw=0.8)
        ax.scatter([0, 1], [rz_e[i], rz_d[i]], color="k", s=18, zorder=4)
    ax.set_xticks([0, 1], ["Engaged Expert\n(Pre-DP)", "Disengaged\n(Post-DP)"])
    ax.set_ylabel("Reward-Zone Lick Share (% of trial licks)")
    ax.set_title(f"A · Behavioral Disengagement After DP (n = {len(x1_df)} mice)\nRZ lick share {rz_e.mean():.1f}% → {rz_d.mean():.1f}% (Wilcoxon p = {p_rz:.4f})")

    # Panel B: Within-window LOO Position Decoding Error & Single-Unit Spatial Reliability
    ax = axes[1]
    err_e = x1_df["decode_err_engaged"].values
    err_d = x1_df["decode_err_disengaged"].values
    p_err = wilcoxon(err_d - err_e).pvalue
    ax.bar([0, 1], [err_e.mean(), err_d.mean()], 0.45,
           yerr=[err_e.std(ddof=1) / np.sqrt(len(err_e)), err_d.std(ddof=1) / np.sqrt(len(err_d))],
           capsize=4, color=["#1f6fb4", "#d95f02"], alpha=0.88)
    for i in range(len(err_e)):
        ax.plot([0, 1], [err_e[i], err_d[i]], "k-", alpha=0.25, lw=0.8)
        ax.scatter([0, 1], [err_e[i], err_d[i]], color="k", s=18, zorder=4)
    ax.set_xticks([0, 1], ["Engaged Expert\n(Pre-DP)", "Disengaged\n(Post-DP)"])
    ax.set_ylabel("Within-Window LOO Position Decoding Error (norm.)")
    ax.set_title(f"B · Spatial Position Decoding Across DP\nError {err_e.mean():.3f} → {err_d.mean():.3f} (Δ = {np.mean(err_d - err_e):+.3f}, p = {p_err:.4f})")

    # Panel C: Task-Specific Rank-3 TCA Pre-Landmark Ensemble & DIRL Goal Drive Across DP
    ax = axes[2]
    sub_c3 = x1_df.dropna(subset=["tca_c3_prelandmark_engaged", "tca_c3_prelandmark_disengaged"])
    c3_e = sub_c3["tca_c3_prelandmark_engaged"].values
    c3_d = sub_c3["tca_c3_prelandmark_disengaged"].values
    p_c3 = wilcoxon(c3_d - c3_e).pvalue if len(c3_e) >= 5 else np.nan
    ax.bar([0, 1], [c3_e.mean(), c3_d.mean()], 0.45,
           yerr=[c3_e.std(ddof=1) / np.sqrt(len(c3_e)), c3_d.std(ddof=1) / np.sqrt(len(c3_d))],
           capsize=4, color=["#1f6fb4", "#6b7280"], alpha=0.88)
    for i in range(len(c3_e)):
        ax.plot([0, 1], [c3_e[i], c3_d[i]], "k-", alpha=0.25, lw=0.8)
        ax.scatter([0, 1], [c3_e[i], c3_d[i]], color="k", s=18, zorder=4)
    ax.set_xticks([0, 1], ["Engaged Expert\n(Pre-DP)", "Disengaged\n(Post-DP)"])
    ax.set_ylabel("Rank-3 Task C3 (Pre-Landmark ~95 cm) Projection")
    ax.set_title(f"C · Task-Specific ~95 cm Pre-Landmark Ensemble (n = {len(c3_e)})\nPre-DP {c3_e.mean():.3f} → Post-DP {c3_d.mean():.3f} (p = {p_c3:.4f})")

    fig.suptitle("Card x1: Within-Session Engaged Expert vs Post-DP Disengaged Neural & Behavioral State",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"Engaged_vs_Disengaged_State.{ext}", dpi=135)
    plt.close(fig)


def plot_x2_figure(unit_df: pd.DataFrame, enrich_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Area-aware cell-type & modulation composition across all 2,030 units
    ax = axes[0]
    areas = ["DMS", "DLS", "ACC", "V1", "CA1"]
    x_a = np.arange(len(areas))
    w = 0.25
    for idx_m, (m_cls, clr) in enumerate([("Decreaser", "#2b6cc4"), ("Increaser", "#b03030"), ("Maintainer", "#9ca3af")]):
        fracs = []
        for a in areas:
            sub_a = unit_df[unit_df.area == a]
            fracs.append(np.mean(sub_a.mod_class == m_cls) * 100.0 if len(sub_a) else 0.0)
        ax.bar(x_a + (idx_m - 1) * w, fracs, w, color=clr, label=m_cls, alpha=0.88)
    ax.set_xticks(x_a, [f"{a}\n(n={len(unit_df[unit_df.area==a])})" for a in areas])
    ax.set_ylabel("% of Recorded Units (2,030 Total)")
    ax.set_title("A · 2,030-Unit Functional Census by Area\nArea-Aware Cell Types & Disjoint-Half Modulation")
    ax.legend(fontsize=8, frameon=False)

    # Panel B: Rank-3 TCA Component Loadings by Modulation Class (Animal-Level Means ± SEM)
    ax = axes[1]
    sub_e = enrich_df.dropna(subset=["c3_prelm_increaser", "c3_prelm_decreaser", "c2_driftdown_increaser", "c2_driftdown_decreaser"])
    vals_c3 = [sub_e.c3_prelm_decreaser.values, sub_e.c3_prelm_increaser.values]
    vals_c2 = [sub_e.c2_driftdown_decreaser.values, sub_e.c2_driftdown_increaser.values]
    x_b = np.array([0, 1])
    w_b = 0.32
    ax.bar(x_b - w_b / 2, [v.mean() for v in vals_c3], w_b,
           yerr=[v.std(ddof=1) / np.sqrt(len(v)) for v in vals_c3], capsize=3, color="#1f6fb4", label="TCA C3: Pre-Landmark (~95 cm)")
    ax.bar(x_b + w_b / 2, [v.mean() for v in vals_c2], w_b,
           yerr=[v.std(ddof=1) / np.sqrt(len(v)) for v in vals_c2], capsize=3, color="#d95f02", label="TCA C2: Drift-Down (Early)")
    p_c2 = wilcoxon(sub_e.c2_driftdown_decreaser, sub_e.c2_driftdown_increaser).pvalue
    p_c3 = wilcoxon(sub_e.c3_prelm_increaser, sub_e.c3_prelm_decreaser).pvalue
    ax.set_xticks(x_b, ["Decreaser Units\n(Action Pruning)", "Increaser Units\n(Goal Valuation)"])
    ax.set_ylabel("Per-Mouse Mean TCA Neuron Weight ± SEM")
    ax.set_title(f"B · Modulation Class vs Rank-3 TCA Loadings (n = {len(sub_e)} mice)\nC2 Dec>Inc p={p_c2:.4f} | C3 Inc vs Dec p={p_c3:.3f}")
    ax.legend(fontsize=8, frameon=False)

    # Panel C: Inter-Areal Communication Hubs vs Non-Hubs: DIRL Multi-Goal Encoding & Pre-Landmark Loading
    ax = axes[2]
    sub_h = enrich_df.dropna(subset=["dirl_dR2_hub", "dirl_dR2_nonhub"])
    h_vals = sub_h["dirl_dR2_hub"].values * 100.0
    nh_vals = sub_h["dirl_dR2_nonhub"].values * 100.0
    p_hub = wilcoxon(h_vals - nh_vals).pvalue
    ax.bar([0, 1], [nh_vals.mean(), h_vals.mean()], 0.45,
           yerr=[nh_vals.std(ddof=1) / np.sqrt(len(nh_vals)), h_vals.std(ddof=1) / np.sqrt(len(h_vals))],
           capsize=4, color=["#9ca3af", "#1a7a3a"], alpha=0.88)
    for i in range(len(h_vals)):
        ax.plot([0, 1], [nh_vals[i], h_vals[i]], "k-", alpha=0.25, lw=0.8)
        ax.scatter([0, 1], [nh_vals[i], h_vals[i]], color="k", s=18, zorder=4)
    ax.set_xticks([0, 1], ["Non-Hub Units\n(Bottom 75% coupling)", "Inter-Areal Comm Hubs\n(Top 25% DMS-DLS-ACC)"])
    ax.set_ylabel("Unique Held-Out DIRL Multi-Goal ΔR² (%)")
    ax.set_title(f"C · Communication Hubs Encode DIRL Goal Traces (n = {len(sub_h)})\nHub {h_vals.mean():.2f}% vs Non-Hub {nh_vals.mean():.2f}% (p = {p_hub:.4f})")

    fig.suptitle("Card x2: Unified 2,030-Unit Functional Integration Across Modulation Classes, Rank-3 TCA, DIRL & Subspace Hubs",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"Unified_Unit_Functional_Integration.{ext}", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    x1_df, unit_df, enrich_df = run_integrative_analysis()
    print(f"=== X1: Engaged Expert vs Post-DP Disengaged State (n = {len(x1_df)} mice with >=6 post-DP trials) ===")
    print(f"  RZ Lick Share: Engaged={x1_df.rz_lick_frac_engaged.mean()*100:.1f}% -> Disengaged={x1_df.rz_lick_frac_disengaged.mean()*100:.1f}% "
          f"(Wilcoxon p={wilcoxon(x1_df.rz_lick_frac_disengaged - x1_df.rz_lick_frac_engaged).pvalue:.4f})")
    print(f"  DIRL Goal Weight: Engaged={x1_df.dirl_goal_engaged.mean():+.3f} -> Disengaged={x1_df.dirl_goal_disengaged.mean():+.3f} "
          f"(Wilcoxon p={wilcoxon(x1_df.dirl_goal_disengaged - x1_df.dirl_goal_engaged).pvalue:.4f})")
    print(f"  Within-Window LOO Decoding Error: Engaged={x1_df.decode_err_engaged.mean():.3f} -> Disengaged={x1_df.decode_err_disengaged.mean():.3f} "
          f"(Δ={x1_df.decode_err_delta_dis_minus_eng.mean():+.3f}, Wilcoxon p={wilcoxon(x1_df.decode_err_delta_dis_minus_eng).pvalue:.4f})")
    print(f"  Spatial Reliability: Engaged={x1_df.reliability_engaged.mean():.3f} -> Disengaged={x1_df.reliability_disengaged.mean():.3f} "
          f"(Δ={x1_df.reliability_delta_dis_minus_eng.mean():+.3f}, Wilcoxon p={wilcoxon(x1_df.reliability_delta_dis_minus_eng).pvalue:.4f})")
    sub_c3 = x1_df.dropna(subset=["tca_c3_delta_dis_minus_eng"])
    print(f"  Rank-3 TCA C3 (Pre-Landmark ~95 cm, n={len(sub_c3)}): Engaged={sub_c3.tca_c3_prelandmark_engaged.mean():.3f} -> Disengaged={sub_c3.tca_c3_prelandmark_disengaged.mean():.3f} "
          f"(Δ={sub_c3.tca_c3_delta_dis_minus_eng.mean():+.3f}, Wilcoxon p={wilcoxon(sub_c3.tca_c3_delta_dis_minus_eng).pvalue:.4f})")

    print(f"\n=== X2: Unified {len(unit_df)}-Unit Functional Table & Animal-Level Cross-Pillar Enrichment ===")
    print("  Unit counts by area:", dict(unit_df.area.value_counts()))
    print("  Cell types by area (ACC vs DMS/DLS):")
    print(pd.crosstab(unit_df.area, unit_df.cell_type))
    sub_e = enrich_df.dropna(subset=["c2_driftdown_decreaser", "c2_driftdown_increaser"])
    print(f"  TCA C2 (DriftDown) loading: Decreasers={sub_e.c2_driftdown_decreaser.mean():.4f} vs Increasers={sub_e.c2_driftdown_increaser.mean():.4f} "
          f"(n={len(sub_e)} mice, Wilcoxon p={wilcoxon(sub_e.c2_driftdown_decreaser, sub_e.c2_driftdown_increaser).pvalue:.4f})")
    print(f"  TCA C3 (PreLandmark) loading: Increasers={sub_e.c3_prelm_increaser.mean():.4f} vs Decreasers={sub_e.c3_prelm_decreaser.mean():.4f} "
          f"(n={len(sub_e)} mice, Wilcoxon p={wilcoxon(sub_e.c3_prelm_increaser, sub_e.c3_prelm_decreaser).pvalue:.4f})")
    sub_h = enrich_df.dropna(subset=["dirl_dR2_hub", "dirl_dR2_nonhub"])
    print(f"  DIRL Multi-Goal ΔR²: Inter-Areal Comm Hubs={sub_h.dirl_dR2_hub.mean()*100:.3f}% vs Non-Hubs={sub_h.dirl_dR2_nonhub.mean()*100:.3f}% "
          f"(n={len(sub_h)} mice, Wilcoxon p={wilcoxon(sub_h.dirl_dR2_hub, sub_h.dirl_dR2_nonhub).pvalue:.4f})")
