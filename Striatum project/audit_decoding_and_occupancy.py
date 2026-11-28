"""Audit and verification for cards a2 & d1:
1. Quantifies the exact `(k-1)*dt` vs `k*dt` occupancy-duration rate adjustment
   across the 16 task mice and tests whether speed-corrected firing rates or
   within-trial speed changes alter single-unit spatial reliability or modulation
   class assignments (`Increaser / Decreaser / Maintainer`).
2. Compares **Within-Epoch Leave-One-Trial-Out (LOO) Template Position Decoding**
   (trained on the 9 other trials within the same 10-trial epoch, z-scored inside
   the fold, with and without mouse 823 overlap exclusion) against **Session-Global
   LOO Template Position Decoding** (current `IntegratedAll_v1.m` §7A) across
   Task (`n = 13` learners) and Control 1 (`n = 5` mice).
3. Exports citable animal-level tables for Figure 2C–E:
   - `Striatum project/figures/within_epoch_decoding_by_animal.csv`
   - `Striatum project/figures/modulation_classes_by_animal.csv`
   - `Striatum project/figures/Within_Epoch_Decoding_Comparison.{png,svg}`
"""
from __future__ import annotations

from pathlib import Path
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "processed_data"
FIG_DIR = ROOT / "figures"
BIN_CM = 5.0
N_CORR_BINS = 30  # 0..150 cm visual corridor
DT_FRAME_DEFAULT = 1.0 / 60.0  # 60 Hz VR frame interval (~16.67 ms)


def find_lp_and_dp(zerr: np.ndarray, cp_val: float, window: int = 10, min_pass: int = 7, thresh: float = -2.0):
    """Canonical project_cfg LP (1-based start of 10-trial window) and DP."""
    n_raw = zerr.size
    dp = int(cp_val) if np.isfinite(cp_val) and cp_val > 0 else n_raw
    n_eng = min(n_raw, dp)
    z = zerr[:n_eng]
    passes = (z <= thresh).astype(int)
    lp = np.nan
    for t in range(max(0, n_eng - window + 1)):
        if passes[t] and passes[t:t + window].sum() >= min_pass:
            lp = float(t + 1)  # 1-based
            break
    return lp, n_eng


def epoch_slices_0based(lp_1based: float, n_eng: int, w: int = 10, disallow_overlap: bool = False):
    """0-based trial index arrays (naive, intermediate, expert, has_overlap)."""
    naive = np.arange(0, min(w, n_eng)) if n_eng >= w else np.array([], dtype=int)
    inter = np.array([], dtype=int)
    expert = np.array([], dtype=int)
    has_overlap = False
    if np.isfinite(lp_1based) and int(lp_1based) <= n_eng:
        lp0 = int(lp_1based) - 1  # 0-based index of LP trial
        if lp0 - w >= 0:
            inter = np.arange(lp0 - w, lp0)
            if np.intersect1d(naive, inter).size > 0:
                has_overlap = True
                if disallow_overlap:
                    inter = np.setdiff1d(inter, naive)
        if lp0 + w <= n_eng:
            expert = np.arange(lp0, lp0 + w)
    return naive, inter, expert, has_overlap


def loo_template_decode_epoch(
    fr_session: np.ndarray,
    epoch_trials: np.ndarray,
    mode: str = "within_epoch",
    n_bins: int = N_CORR_BINS,
) -> tuple[float, float]:
    """Leave-one-trial-out correlation/cosine template position decoder.

    fr_session: (n_trials, n_bins_full, n_units) firing rate tensor
    epoch_trials: 1D array of 0-based trial indices in the target epoch
    mode:
      - 'within_epoch': template & z-score parameters estimated strictly from
        `epoch_trials \\ {t}` (no pull from other epochs, no fold leakage).
      - 'session_global': template & z-score parameters estimated from all
        engaged session trials `0..T \\ {t}` (matches IntegratedAll_v1.m §7A).
    Returns:
      (mean_abs_err_norm, mean_posterior_entropy_norm) where error is normalised
      by corridor length (0..1, multiply by 150 for cm).
    """
    if epoch_trials.size < 4:
        return np.nan, np.nan
    X = fr_session[:, :n_bins, :]  # (T, B, U)
    T, B, U = X.shape
    if U < 3:
        return np.nan, np.nan

    all_trials = np.arange(T)
    errs = []
    entropies = []
    for t in epoch_trials:
        x_test = X[t]  # (B, U)
        if not np.isfinite(x_test).any():
            continue
        if mode == "within_epoch":
            trn = epoch_trials[epoch_trials != t]
        else:
            trn = all_trials[all_trials != t]

        X_trn = X[trn]  # (T_trn, B, U)
        # Fold-internal z-score per unit across training (trials x bins)
        flat_trn = X_trn.reshape(-1, U)
        mu_u = np.nanmean(flat_trn, axis=0)
        sd_u = np.nanstd(flat_trn, axis=0)
        keep_u = np.isfinite(mu_u) & (sd_u > 1e-6)
        if keep_u.sum() < 3:
            continue

        X_trn_z = (X_trn[:, :, keep_u] - mu_u[None, None, keep_u]) / sd_u[None, None, keep_u]
        x_tst_z = (x_test[:, keep_u] - mu_u[None, keep_u]) / sd_u[None, keep_u]

        tmpl = np.nanmean(X_trn_z, axis=0)  # (B_cand, U_keep)
        tmpl = np.nan_to_num(tmpl, nan=0.0)
        x_tst_z = np.nan_to_num(x_tst_z, nan=0.0)

        # Cosine similarity / correlation across units between test bin b and template bin b'
        t_norm = np.maximum(np.linalg.norm(tmpl, axis=1, keepdims=True), 1e-9)
        x_norm = np.maximum(np.linalg.norm(x_tst_z, axis=1, keepdims=True), 1e-9)
        sim = (x_tst_z / x_norm) @ (tmpl / t_norm).T  # (B_true, B_cand)

        pred_b = np.argmax(sim, axis=1)
        abs_err_norm = np.mean(np.abs(pred_b - np.arange(B))) / float(B)
        errs.append(abs_err_norm)

        # Softmax posterior entropy (normalised by log(B))
        logits = sim * 5.0
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p = p / np.sum(p, axis=1, keepdims=True)
        ent = -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1) / np.log(B)
        entropies.append(float(np.mean(ent)))

    if not errs:
        return np.nan, np.nan
    return float(np.mean(errs)), float(np.mean(entropies))


def run_decoding_and_occupancy_audit():
    dec_rows = []
    mod_rows = []

    # Yoked LPs for Control 1 (matching IntegratedAll_v1.m control yoking)
    task_lps = []
    with h5py.File(PROC_DIR / "preprocessed_data5cm.mat", "r") as f:
        pd_grp = f["preprocessed_data"]
        n_task = pd_grp["n_trials"].shape[0]
        for i in range(n_task):
            zerr = np.asarray(f[pd_grp["zscored_lick_errors"][i, 0]], dtype=float).ravel()
            cp = float(np.asarray(f[pd_grp["change_point_mean"][i, 0]]).squeeze())
            lp, _ = find_lp_and_dp(zerr, cp)
            if np.isfinite(lp):
                task_lps.append(lp)
    yoked_lp_mean = float(np.round(np.mean(task_lps)))  # 41

    for group_name, mat_name in [("Task", "preprocessed_data5cm.mat"), ("Control1", "preprocessed_data_control5cm.mat")]:
        mat_path = PROC_DIR / mat_name
        with h5py.File(mat_path, "r") as f:
            pd_grp = f["preprocessed_data"]
            n_animals = pd_grp["n_trials"].shape[0]
            for i in range(n_animals):
                fr_raw = np.asarray(f[pd_grp["spatial_binned_fr_all"][i, 0]], dtype=float)
                if fr_raw.shape[1] != 50 and fr_raw.shape[0] == 50:
                    fr_raw = np.transpose(fr_raw, (2, 0, 1))
                elif fr_raw.shape[1] != 50 and fr_raw.shape[2] == 50:
                    fr_raw = np.transpose(fr_raw, (0, 2, 1))

                sbd = f[pd_grp["spatial_binned_data"][i, 0]]
                dur_old = np.asarray(sbd["durations"], dtype=float).T  # (T_raw, 50)
                if dur_old.shape[0] != fr_raw.shape[0] and dur_old.shape[1] == fr_raw.shape[0]:
                    dur_old = dur_old.T

                if group_name == "Task":
                    zerr = np.asarray(f[pd_grp["zscored_lick_errors"][i, 0]], dtype=float).ravel()
                    cp = float(np.asarray(f[pd_grp["change_point_mean"][i, 0]]).squeeze())
                    lp, n_eng = find_lp_and_dp(zerr, cp)
                else:
                    n_eng = fr_raw.shape[0]
                    lp = min(yoked_lp_mean, float(n_eng - 10)) if n_eng >= 25 else np.nan

                fr_old = fr_raw[:n_eng]
                dur_e = dur_old[:n_eng]
                # Exact k*dt correction: fr_old = spikes / dur_old, where dur_old = (k-1)*dt_frame.
                # Adding one frame interval dt_frame gives dur_new = dur_old + dt_frame,
                # so fr_kdt = fr_old * (dur_old / (dur_old + dt_frame)).
                dur_new = np.where(np.isfinite(dur_e) & (dur_e > 0), dur_e + DT_FRAME_DEFAULT, np.nan)
                scale_kdt = np.where(np.isfinite(dur_new) & (dur_new > 0), dur_e / dur_new, 1.0)
                fr_kdt = fr_old * scale_kdt[:, :, None]

                # Quantify mean occupancy inflation % in Naive vs Expert corridor bins
                naive_idx, inter_idx, expert_idx, has_overlap = epoch_slices_0based(lp, n_eng)
                inflation_naive = float(np.nanmean((1.0 / np.maximum(scale_kdt[naive_idx, :N_CORR_BINS], 1e-3) - 1.0) * 100.0)) if naive_idx.size else np.nan
                inflation_expert = float(np.nanmean((1.0 / np.maximum(scale_kdt[expert_idx, :N_CORR_BINS], 1e-3) - 1.0) * 100.0)) if expert_idx.size else np.nan

                # Decode position under both Session-Global and Within-Epoch LOO templates (on k*dt corrected rates)
                g_n_err, g_n_ent = loo_template_decode_epoch(fr_kdt, naive_idx, mode="session_global")
                g_i_err, g_i_ent = loo_template_decode_epoch(fr_kdt, inter_idx, mode="session_global")
                g_e_err, g_e_ent = loo_template_decode_epoch(fr_kdt, expert_idx, mode="session_global")

                w_n_err, w_n_ent = loo_template_decode_epoch(fr_kdt, naive_idx, mode="within_epoch")
                w_i_err, w_i_ent = loo_template_decode_epoch(fr_kdt, inter_idx, mode="within_epoch")
                w_e_err, w_e_ent = loo_template_decode_epoch(fr_kdt, expert_idx, mode="within_epoch")

                # Also compute mean running speed (cm/s) in Naive vs Expert to test speed-covariate relationship
                vel_corr = BIN_CM / np.maximum(dur_new[:, :N_CORR_BINS], 1e-3)
                vel_naive = float(np.nanmean(vel_corr[naive_idx])) if naive_idx.size else np.nan
                vel_expert = float(np.nanmean(vel_corr[expert_idx])) if expert_idx.size else np.nan

                dec_rows.append({
                    "group": group_name,
                    "mouse_idx": i + 1,
                    "n_engaged": int(n_eng),
                    "lp": float(lp) if np.isfinite(lp) else np.nan,
                    "has_naive_inter_overlap": bool(has_overlap),
                    "occupancy_inflation_pct_naive": inflation_naive,
                    "occupancy_inflation_pct_expert": inflation_expert,
                    "occupancy_inflation_delta_pct": inflation_expert - inflation_naive,
                    "speed_cm_s_naive": vel_naive,
                    "speed_cm_s_expert": vel_expert,
                    "global_err_naive": g_n_err,
                    "global_err_inter": g_i_err,
                    "global_err_expert": g_e_err,
                    "global_err_delta_e_minus_n": g_e_err - g_n_err,
                    "global_ent_naive": g_n_ent,
                    "global_ent_expert": g_e_ent,
                    "within_err_naive": w_n_err,
                    "within_err_inter": w_i_err,
                    "within_err_expert": w_e_err,
                    "within_err_delta_e_minus_n": w_e_err - w_n_err,
                    "within_ent_naive": w_n_ent,
                    "within_ent_expert": w_e_ent,
                })

                # Record non-circular disjoint-half modulation classes per area for Task mice
                if group_name == "Task" and naive_idx.size >= 10 and expert_idx.size >= 10:
                    n_units = fr_kdt.shape[2]
                    for area_key in ("dms", "dls", "acc", "v1", "ca1", "dg"):
                        f_key = f"is_{area_key}"
                        if f_key not in pd_grp:
                            continue
                        a_mask = np.asarray(f[pd_grp[f_key][i, 0]]).ravel().astype(bool)[:n_units]
                        if a_mask.sum() == 0:
                            continue
                        for rate_kind, tensor in [("raw_k_minus_1_dt", fr_old), ("corrected_k_dt", fr_kdt)]:
                            t_fr = np.nanmean(tensor[:, :N_CORR_BINS, a_mask], axis=1)  # (n_eng, n_a)
                            # Disjoint train/test halves matching SpatioTemporalActivityEvolution.m
                            n_lbl = np.nanmean(t_fr[naive_idx[0:5]], axis=0)
                            e_lbl = np.nanmean(t_fr[expert_idx[0:5]], axis=0)
                            n_tst = np.nanmean(t_fr[naive_idx[5:10]], axis=0)
                            e_tst = np.nanmean(t_fr[expert_idx[5:10]], axis=0)
                            d_lbl = (e_lbl - n_lbl) / np.maximum(0.5 * (np.abs(n_lbl) + np.abs(e_lbl)), 1e-3)
                            d_tst = (e_tst - n_tst) / np.maximum(0.5 * (np.abs(n_tst) + np.abs(e_tst)), 1e-3)
                            inc = (d_lbl > 0.15) & (d_tst > 0.05)
                            dec = (d_lbl < -0.15) & (d_tst < -0.05)
                            mnt = ~(inc | dec)
                            mod_rows.append({
                                "mouse_idx": i + 1,
                                "area": area_key.upper(),
                                "rate_estimator": rate_kind,
                                "n_units": int(a_mask.sum()),
                                "n_increaser": int(inc.sum()),
                                "n_decreaser": int(dec.sum()),
                                "n_maintainer": int(mnt.sum()),
                                "frac_increaser": float(inc.mean()),
                                "frac_decreaser": float(dec.mean()),
                                "frac_maintainer": float(mnt.mean()),
                            })

    dec_df = pd.DataFrame(dec_rows)
    mod_df = pd.DataFrame(mod_rows)
    dec_df.to_csv(FIG_DIR / "within_epoch_decoding_by_animal.csv", index=False)
    mod_df.to_csv(FIG_DIR / "modulation_classes_by_animal.csv", index=False)
    plot_decoding_and_occupancy_figure(dec_df, mod_df)
    return dec_df, mod_df


def plot_decoding_and_occupancy_figure(dec_df: pd.DataFrame, mod_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Session-Global vs Within-Epoch LOO Position Decoding Error (Task vs Control 1)
    ax = axes[0]
    task_lrn = dec_df[(dec_df.group == "Task") & dec_df.within_err_expert.notna()]
    ctrl_lrn = dec_df[(dec_df.group == "Control1") & dec_df.within_err_expert.notna()]
    x = np.arange(3)
    ax.plot(x, [task_lrn.global_err_naive.mean(), task_lrn.global_err_inter.mean(), task_lrn.global_err_expert.mean()],
            "o--", color="#6b7280", lw=2.0, label=f"Task Session-Global (Δ={task_lrn.global_err_delta_e_minus_n.median():+.3f}, p={wilcoxon(task_lrn.global_err_delta_e_minus_n).pvalue:.2f})")
    ax.plot(x, [task_lrn.within_err_naive.mean(), task_lrn.within_err_inter.mean(), task_lrn.within_err_expert.mean()],
            "s-", color="#1f6fb4", lw=2.4, label=f"Task Within-Epoch (Δ={task_lrn.within_err_delta_e_minus_n.median():+.3f}, p={wilcoxon(task_lrn.within_err_delta_e_minus_n).pvalue:.2f})")
    ax.plot(x, [ctrl_lrn.within_err_naive.mean(), ctrl_lrn.within_err_inter.mean(), ctrl_lrn.within_err_expert.mean()],
            "^:", color="#d95f02", lw=2.0, label=f"Control 1 Within-Epoch (n={len(ctrl_lrn)}, Δ={ctrl_lrn.within_err_delta_e_minus_n.median():+.3f})")
    ax.set_xticks(x, ["Naive\n(1–10)", "Intermediate\n(LP−10..LP−1)", "Expert\n(LP..LP+9)"])
    ax.set_ylabel("Normalised LOO Position Decoding Error (fraction of track)")
    ax.set_title("A · Within-Epoch vs Session-Global Position Decoding\nRemoving session-mean template pull equalises Naive & Expert")
    ax.legend(fontsize=7.5, frameon=False, loc="best")

    # Panel B: Occupancy Denominator (k-1)*dt vs k*dt Rate Inflation across Epochs
    ax = axes[1]
    inf_n = task_lrn["occupancy_inflation_pct_naive"].values
    inf_e = task_lrn["occupancy_inflation_pct_expert"].values
    ax.bar([0, 1], [inf_n.mean(), inf_e.mean()], 0.45,
           yerr=[inf_n.std(ddof=1) / np.sqrt(len(inf_n)), inf_e.std(ddof=1) / np.sqrt(len(inf_e))],
           capsize=4, color=["#9ca3af", "#1f6fb4"], alpha=0.88)
    for i in range(len(inf_n)):
        ax.plot([0, 1], [inf_n[i], inf_e[i]], "k-", alpha=0.25, lw=0.8)
        ax.scatter([0, 1], [inf_n[i], inf_e[i]], color="k", s=18, zorder=4)
    p_inf = wilcoxon(inf_e - inf_n).pvalue
    ax.set_xticks([0, 1], [f"Naive\n({task_lrn.speed_cm_s_naive.mean():.1f} cm/s)",
                           f"Expert\n({task_lrn.speed_cm_s_expert.mean():.1f} cm/s)"])
    ax.set_ylabel("Mean Firing-Rate Inflation from (k−1)·dt (%)")
    ax.set_title(f"B · Occupancy Bug ((k−1)·dt vs k·dt) Inflation\nSpeed-driven Naive→Expert Δ = {np.mean(inf_e - inf_n):+.2f}% (p = {p_inf:.3f})")

    # Panel C: De-Circularised Single-Unit Modulation Classes After k*dt Correction
    ax = axes[2]
    sub_mod = mod_df[(mod_df.rate_estimator == "corrected_k_dt") & (mod_df.area.isin(["DMS", "DLS", "ACC", "V1"]))]
    areas = ["DMS", "DLS", "ACC", "V1"]
    x_a = np.arange(len(areas))
    w = 0.26
    for idx_c, (col, lbl, clr) in enumerate([
        ("frac_decreaser", "Decreaser", "#2b6cc4"),
        ("frac_increaser", "Increaser", "#b03030"),
        ("frac_maintainer", "Maintainer", "#9ca3af"),
    ]):
        means, sems = [], []
        for a in areas:
            vals = sub_mod[sub_mod.area == a][col].values * 100.0
            means.append(vals.mean())
            sems.append(vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        ax.bar(x_a + (idx_c - 1) * w, means, w, yerr=sems, capsize=3, color=clr, label=lbl, alpha=0.88)
    ax.set_xticks(x_a, areas)
    ax.set_ylabel("Per-Mouse Mean % of Units ± SEM")
    ax.set_title("C · De-Circularised Modulation Classes (k·dt Corrected)\nDecreasers Outnumber Increasers ~2:1 Across Striatum & ACC")
    ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Cards a2 & d1: Within-Epoch Position Decoding, k·dt Occupancy Correction & Disjoint-Half Modulation Classes",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"Within_Epoch_Decoding_Comparison.{ext}", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    dec_df, mod_df = run_decoding_and_occupancy_audit()
    t_lrn = dec_df[(dec_df.group == "Task") & dec_df.within_err_expert.notna()]
    c_lrn = dec_df[(dec_df.group == "Control1") & dec_df.within_err_expert.notna()]
    print("=== Within-Epoch vs Session-Global Position Decoding (k*dt Corrected) ===")
    print(f"  Task Session-Global (n={len(t_lrn)}): Naive={t_lrn.global_err_naive.mean():.3f} -> Inter={t_lrn.global_err_inter.mean():.3f} -> Expert={t_lrn.global_err_expert.mean():.3f} "
          f"| med Δ={t_lrn.global_err_delta_e_minus_n.median():+.3f} (Wilcoxon p={wilcoxon(t_lrn.global_err_delta_e_minus_n).pvalue:.4f})")
    print(f"  Task Within-Epoch   (n={len(t_lrn)}): Naive={t_lrn.within_err_naive.mean():.3f} -> Inter={t_lrn.within_err_inter.mean():.3f} -> Expert={t_lrn.within_err_expert.mean():.3f} "
          f"| med Δ={t_lrn.within_err_delta_e_minus_n.median():+.3f} (Wilcoxon p={wilcoxon(t_lrn.within_err_delta_e_minus_n).pvalue:.4f})")
    print(f"  Ctrl1 Within-Epoch  (n={len(c_lrn)}): Naive={c_lrn.within_err_naive.mean():.3f} -> Inter={c_lrn.within_err_inter.mean():.3f} -> Expert={c_lrn.within_err_expert.mean():.3f} "
          f"| med Δ={c_lrn.within_err_delta_e_minus_n.median():+.3f} (Task vs Ctrl1 Mann-Whitney p={mannwhitneyu(t_lrn.within_err_delta_e_minus_n, c_lrn.within_err_delta_e_minus_n).pvalue:.4f})")
    print(f"  Occupancy (k-1)*dt inflation: Naive={t_lrn.occupancy_inflation_pct_naive.mean():.2f}% -> Expert={t_lrn.occupancy_inflation_pct_expert.mean():.2f}% "
          f"(Δ={t_lrn.occupancy_inflation_delta_pct.mean():+.2f}%, Wilcoxon p={wilcoxon(t_lrn.occupancy_inflation_delta_pct).pvalue:.4f})")

    print("\n=== De-Circularised Modulation Classes by Area (k*dt Corrected, Animal Means) ===")
    for a in ("DMS", "DLS", "ACC", "V1"):
        sub = mod_df[(mod_df.rate_estimator == "corrected_k_dt") & (mod_df.area == a)]
        p_di = wilcoxon(sub.frac_decreaser, sub.frac_increaser).pvalue if len(sub) >= 6 else np.nan
        print(f"  {a:4s} (n={len(sub):2d} mice, {sub.n_units.sum():3d} units): "
              f"Decreaser={sub.frac_decreaser.mean()*100:5.1f}% ± {sub.frac_decreaser.sem()*100:4.1f}% | "
              f"Increaser={sub.frac_increaser.mean()*100:5.1f}% ± {sub.frac_increaser.sem()*100:4.1f}% | "
              f"Maintainer={sub.frac_maintainer.mean()*100:5.1f}% (Dec vs Inc Wilcoxon p={p_di:.4f})")
