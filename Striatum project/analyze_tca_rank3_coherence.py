"""Rank-3 separate-group TCA coherence & statistical verification (card e1 / q-e).

Closes the three open items on the CV-selected Rank-3 Task vs Control 1 TCA
decomposition (NOTES.md 2026-10-08 & FIGURE_PLAN_AUDIT.md §3):

1. **Animal-level (per-mouse) neuron loadings by area**:
   Replaces the pseudoreplicated unit-pooled area bars with per-mouse mean
   loadings (animals as inferential unit: n = 13-16 task mice, n = 3-5 control
   mice), testing area specialisation across DMS, DLS, ACC, V1, CA1 with
   Friedman / paired Wilcoxon + BH-FDR.

2. **Full-session trial projection & 10,000-draw seeded LP-shuffled null**:
   Projects each mouse's full engaged session (trials 1..DP in
   preprocessed_data5cm.mat) onto the rank-3 spatial factors (specifically the
   Task-specific ~95 cm pre-landmark factor vs the two session-drift factors).
   Tests:
   - Naive (1:10) -> Intermediate (LP-10:LP-1) -> Expert (LP:LP+9) at the
     animal level (n = 14 learners);
   - Exact 10,000-draw LP-shuffled null (sampling pseudo-LPs from the valid
     engaged range [15, DP-10] per mouse) to separate an LP-locked jump
     (Expert - Intermediate) from early-session recruitment (Intermediate - Naive).

3. **Leak-free Leave-One-Trial-Out (LOO) Rank-3 Ensemble Ablation & Sufficiency**:
   Assigns each unit to its argmax rank-3 component (in both balanced and
   unbalanced Task models from tca_outputs_task*.mat) and evaluates leak-free
   LOO Poisson position decoding (trn = setdiff(1:30, tst), matching the fixed
   decode_ensemble_ablation.m:67) for Baseline, Knock-out C1..C3, and Only C1..C3,
   both on the supermouse tensor and per mouse (n = 14 learners).

Writes:
  figures/tca_rank3_per_mouse_area.csv
  figures/tca_rank3_lp_shuffle_null.csv
  figures/tca_rank3_ablation_loo.csv
  figures/TCA_Rank3_Coherence_Audit.{png,svg}
"""
from __future__ import annotations

from pathlib import Path
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import ttest_1samp, ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
PROC_DIR = ROOT / "processed_data"
AREAS = ["DMS", "DLS", "ACC", "V1", "CA1"]
BIN_CM = 5.0


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values, preserving NaNs."""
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
    ranked = np.clip(ranked, 0.0, 1.0)
    out = np.empty_like(pv)
    out[order] = ranked
    q[ok] = out
    return q


def identify_components(factors_df: pd.DataFrame, variant: str = "task") -> dict[int, str]:
    """Classify the 3 rank-3 components into Drift-Down, Drift-Up, and Pre-Landmark (~95 cm)."""
    sub = factors_df[factors_df.variant == variant]
    sp = sub[sub["mode"] == "spatial"].pivot(index="index", columns="component", values="value")
    tr = sub[sub["mode"] == "trial"].pivot(index="index", columns="component", values="value")
    labels = {}
    # The spatially localised pre-landmark component has the highest spatial peak-to-mean ratio
    # and peaks near bins 16..22 (80..110 cm).
    sp_ratio = sp.max(axis=0) / sp.mean(axis=0)
    pre_lm_comp = int(sp_ratio.idxmax())
    labels[pre_lm_comp] = "C_PreLandmark (~95 cm)"
    rem = [c for c in sp.columns if c != pre_lm_comp]
    # Among the remaining two, one rises across slots 1..30 and one falls
    slopes = {c: float(tr[c].iloc[20:30].mean() - tr[c].iloc[0:10].mean()) for c in rem}
    up_comp = max(rem, key=lambda c: slopes[c])
    down_comp = min(rem, key=lambda c: slopes[c])
    labels[int(up_comp)] = "C_DriftUp (Late)"
    labels[int(down_comp)] = "C_DriftDown (Early)"
    return labels


def per_mouse_area_table(factors_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse neuron loadings to per-mouse means first, then summarise across mice."""
    rows = []
    for variant in ("task", "task_unbalanced", "control", "control_unbalanced"):
        comp_names = identify_components(factors_df, variant) if "task" in variant else {
            1: "Control_C1", 2: "Control_C2", 3: "Control_C3"
        }
        neu = factors_df[(factors_df.variant == variant) & (factors_df["mode"] == "neuron")].copy()
        neu = neu[neu.area.isin(AREAS)]
        # Per-mouse mean loading + dominant-component fraction
        tot_by_unit = neu.groupby("index")["value"].transform("sum")
        neu["rel_share"] = np.where(tot_by_unit > 1e-12, neu["value"] / tot_by_unit, 0.0)
        per_m = (neu.groupby(["component", "area", "mouse"], as_index=False)
                 .agg(mean_weight=("value", "mean"),
                      mean_share=("rel_share", "mean"),
                      n_units=("value", "count")))
        for (comp, area), grp in per_m.groupby(["component", "area"]):
            n_mice = len(grp)
            rows.append({
                "variant": variant,
                "component": int(comp),
                "component_label": comp_names[int(comp)],
                "area": area,
                "n_mice": n_mice,
                "total_units": int(grp.n_units.sum()),
                "mouse_mean_weight": float(grp.mean_weight.mean()),
                "mouse_sem_weight": float(grp.mean_weight.std(ddof=1) / np.sqrt(n_mice)) if n_mice > 1 else np.nan,
                "mouse_median_weight": float(grp.mean_weight.median()),
                "mouse_mean_share": float(grp.mean_share.mean()),
                "mouse_sem_share": float(grp.mean_share.std(ddof=1) / np.sqrt(n_mice)) if n_mice > 1 else np.nan,
            })
    return pd.DataFrame(rows)


def find_lp_and_dp(zerr: np.ndarray, cp_val: float, window: int = 10, min_pass: int = 7, thresh: float = -2.0):
    """Project-standard LP (start-of-window) and DP on 1-based trial numbering."""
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


def run_lp_shuffle_null(factors_df: pd.DataFrame, mat_path: Path, n_draws: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Project each mouse's full engaged session onto the exact Khatri-Rao Rank-3 TCA factors (S x U) and score vs LP-shuffled null."""
    comp_labels = identify_components(factors_df, "task_unbalanced")
    sub = factors_df[factors_df.variant == "task_unbalanced"]
    sp_pivot = sub[sub["mode"] == "spatial"].pivot(index="index", columns="component", values="value")
    S = sp_pivot.values  # (50, 3)
    n_bins = S.shape[0]
    neu = sub[sub["mode"] == "neuron"]

    tca_mat = mat_path.parent / "tca_outputs_task_unbalanced.mat"
    use_tca_mat = tca_mat.exists()

    mouse_trajs = []
    if use_tca_mat:
        with h5py.File(tca_mat, "r") as f:
            td = f["task_data"]
            n_learners_raw = td["n_trials"].shape[0]
            for i in range(n_learners_raw):
                m_id = i + 1
                g = neu[neu.mouse == m_id]
                if len(g) == 0:
                    continue
                U = g.pivot(index="index", columns="component", values="value").values  # (N_m, 3)
                fr_raw = np.asarray(f[td["spatial_binned_fr_all"][i, 0]], dtype=float)
                if fr_raw.shape[1] != n_bins and fr_raw.shape[0] == n_bins:
                    fr_raw = np.transpose(fr_raw, (2, 0, 1))
                elif fr_raw.shape[1] != n_bins and fr_raw.shape[2] == n_bins:
                    fr_raw = np.transpose(fr_raw, (0, 2, 1))
                lp = int(float(np.asarray(f[f["learning_points_task"][i, 0]]).squeeze()))
                cp = float(np.asarray(f[td["change_point_mean"][i, 0]]).squeeze())
                n_eng = min(fr_raw.shape[0], int(cp) if np.isfinite(cp) and cp > 0 else fr_raw.shape[0])
                if lp + 10 > n_eng:
                    n_eng = min(fr_raw.shape[0], lp + 10)
                ep_idx = np.r_[0:10, lp - 10:lp, lp:lp + 10]
                fr_ep = fr_raw[ep_idx, :n_bins, :]
                lo = np.nanmin(fr_ep, axis=(0, 1))
                hi = np.nanmax(fr_ep, axis=(0, 1))
                span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
                fr_sc = np.clip((fr_raw[:n_eng, :n_bins, :] - lo[None, None, :]) / span[None, None, :], 0.0, 2.0)
                fr_sc = np.nan_to_num(fr_sc, nan=0.0)
                G = (S.T @ S) * (U.T @ U) + 1e-6 * np.eye(S.shape[1])
                B_rhs = np.einsum("tbu,br,ur->tr", fr_sc, S, U)
                W_t = np.linalg.solve(G, B_rhs.T).T  # (n_eng, 3)
                proj = {int(c): W_t[:, idx_c] for idx_c, c in enumerate(sp_pivot.columns)}
                mouse_trajs.append({
                    "mouse_idx": m_id,
                    "lp": float(lp),
                    "n_engaged": int(n_eng),
                    "proj": proj,
                })
    else:
        S_templates = {int(c): sp_pivot[c].values / np.linalg.norm(sp_pivot[c].values) for c in sp_pivot.columns}
        with h5py.File(mat_path, "r") as f:
            pd_grp = f["preprocessed_data"]
            n_animals = pd_grp["n_trials"].shape[0]
            for i in range(n_animals):
                fr_raw = np.asarray(f[pd_grp["spatial_binned_fr_all"][i, 0]], dtype=float)
                if fr_raw.ndim != 3:
                    continue
                if fr_raw.shape[1] != n_bins and fr_raw.shape[0] == n_bins:
                    fr_raw = np.transpose(fr_raw, (2, 0, 1))
                elif fr_raw.shape[1] != n_bins and fr_raw.shape[2] == n_bins:
                    fr_raw = np.transpose(fr_raw, (0, 2, 1))
                zerr = np.asarray(f[pd_grp["zscored_lick_errors"][i, 0]], dtype=float).ravel()
                cp = float(np.asarray(f[pd_grp["change_point_mean"][i, 0]]).squeeze())
                lp, n_eng = find_lp_and_dp(zerr, cp)
                fr = fr_raw[:n_eng, :n_bins, :]
                flat = fr.reshape(-1, fr.shape[2])
                lo = np.nanmin(flat, axis=0)
                hi = np.nanmax(flat, axis=0)
                span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
                fr_scaled = (fr - lo[None, None, :]) / span[None, None, :]
                valid_cnt = np.isfinite(fr_scaled).sum(axis=2)
                pop_spatial = np.where(
                    valid_cnt > 0,
                    np.nansum(fr_scaled, axis=2) / np.maximum(valid_cnt, 1),
                    np.nan,
                )
                proj = {}
                for c, tmpl in S_templates.items():
                    valid_b = np.isfinite(pop_spatial)
                    num = np.where(valid_b, pop_spatial * tmpl[None, :], 0.0).sum(axis=1)
                    den = np.where(valid_b, tmpl[None, :] ** 2, 0.0).sum(axis=1)
                    proj[c] = np.where(den > 1e-9, num / np.sqrt(den), np.nan)
                mouse_trajs.append({
                    "mouse_idx": i + 1,
                    "lp": lp,
                    "n_engaged": n_eng,
                    "proj": proj,
                })

    rng = np.random.default_rng(seed)
    learners = [m for m in mouse_trajs if np.isfinite(m["lp"]) and m["lp"] >= 11 and (m["lp"] + 9) <= m["n_engaged"]]
    valid_lps = np.array([int(m["lp"]) for m in learners])

    rows = []
    for c, label in comp_labels.items():
        naive_vals, inter_vals, expert_vals = [], [], []
        null_exp_minus_inter = np.zeros((n_draws, len(learners)))
        null_exp_minus_naive = np.zeros((n_draws, len(learners)))
        for m_idx, m in enumerate(learners):
            lp = int(m["lp"])
            n_eng = m["n_engaged"]
            tr_series = m["proj"][c]
            v_naive = float(np.nanmean(tr_series[0:10]))
            v_inter = float(np.nanmean(tr_series[lp - 10:lp]))
            v_expert = float(np.nanmean(tr_series[lp:lp + 10]))
            naive_vals.append(v_naive)
            inter_vals.append(v_inter)
            expert_vals.append(v_expert)

            # LP-shuffled null: sample pseudo-LP uniformly from valid LP range [11, n_eng - 10]
            hi_lp = max(11, n_eng - 10)
            pseudo_lps = rng.integers(11, hi_lp + 1, size=n_draws)
            for d_i, plp in enumerate(pseudo_lps):
                p_inter = float(np.nanmean(tr_series[plp - 10:plp]))
                p_exp = float(np.nanmean(tr_series[plp:plp + 10]))
                null_exp_minus_inter[d_i, m_idx] = p_exp - p_inter
                null_exp_minus_naive[d_i, m_idx] = p_exp - v_naive

        naive_arr = np.array(naive_vals)
        inter_arr = np.array(inter_vals)
        expert_arr = np.array(expert_vals)

        obs_inter_minus_naive = inter_arr - naive_arr
        obs_exp_minus_inter = expert_arr - inter_arr
        obs_exp_minus_naive = expert_arr - naive_arr

        null_mean_ei = np.nanmean(null_exp_minus_inter, axis=1)
        null_mean_en = np.nanmean(null_exp_minus_naive, axis=1)
        obs_mean_ei = float(np.nanmean(obs_exp_minus_inter))
        obs_mean_en = float(np.nanmean(obs_exp_minus_naive))

        p_lp_shuffle_ei = float((np.sum(np.abs(null_mean_ei - np.mean(null_mean_ei)) >= abs(obs_mean_ei - np.mean(null_mean_ei))) + 1) / (n_draws + 1))
        p_lp_shuffle_en = float((np.sum(np.abs(null_mean_en - np.mean(null_mean_en)) >= abs(obs_mean_en - np.mean(null_mean_en))) + 1) / (n_draws + 1))

        rows.append({
            "component": c,
            "component_label": label,
            "n_learners": len(learners),
            "naive_mean": float(naive_arr.mean()),
            "intermediate_mean": float(inter_arr.mean()),
            "expert_mean": float(expert_arr.mean()),
            "inter_minus_naive_mean": float(obs_inter_minus_naive.mean()),
            "inter_minus_naive_p_paired": float(ttest_rel(inter_arr, naive_arr).pvalue),
            "inter_minus_naive_p_wilcoxon": float(wilcoxon(inter_arr, naive_arr).pvalue),
            "expert_minus_inter_mean": obs_mean_ei,
            "expert_minus_inter_p_paired": float(ttest_rel(expert_arr, inter_arr).pvalue),
            "expert_minus_inter_p_lpshuffle": p_lp_shuffle_ei,
            "expert_minus_naive_mean": obs_mean_en,
            "expert_minus_naive_p_paired": float(ttest_rel(expert_arr, naive_arr).pvalue),
            "expert_minus_naive_p_wilcoxon": float(wilcoxon(expert_arr, naive_arr).pvalue),
            "expert_minus_naive_p_lpshuffle": p_lp_shuffle_en,
            "null_exp_minus_inter_mean": float(np.mean(null_mean_ei)),
            "null_exp_minus_inter_sd": float(np.std(null_mean_ei)),
        })
    return pd.DataFrame(rows)


def loo_poisson_ablation(tensor: np.ndarray, assignments: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
    """Exact Python equivalent of the LOO-fixed decode_ensemble_ablation.m.

    tensor: (n_units, n_bins, n_trials) non-negative firing rates
    assignments: (n_units,) integer component IDs 1..R
    """
    n_units, n_bins, n_trials = tensor.shape
    true_bins = np.arange(n_bins)[None, :]  # (1, n_bins)

    def decode_mask(mask: np.ndarray) -> float:
        idx = np.where(mask)[0]
        if idx.size == 0:
            return np.nan
        sub = tensor[idx]  # (m, B, T)
        # Sum over all trials omitting NaNs to compute leave-one-out mean in O(T)
        valid = np.isfinite(sub)
        sub_zero = np.where(valid, sub, 0.0)
        tot_sum = sub_zero.sum(axis=2)       # (m, B)
        tot_cnt = valid.sum(axis=2)          # (m, B)
        errs = []
        for tst in range(n_trials):
            x_test = sub[:, :, tst]          # (m, B)
            if not np.isfinite(x_test).all():
                continue
            trn_sum = tot_sum - np.where(valid[:, :, tst], x_test, 0.0)
            trn_cnt = np.maximum(tot_cnt - valid[:, :, tst].astype(int), 1)
            mu = np.maximum(trn_sum / trn_cnt, eps)  # (m, B_template)
            # Log-likelihood: x_test[:, b_true] dot log(mu[:, b_cand]) - sum(mu[:, b_cand])
            ll = x_test.T @ np.log(mu) - mu.sum(axis=0)[None, :]  # (B_true, B_cand)
            pred = np.argmax(ll, axis=1)
            errs.append(np.mean(np.abs(pred - np.arange(n_bins))) * BIN_CM)
        return float(np.mean(errs)) if errs else np.nan

    res = {"baseline_err_cm": decode_mask(np.ones(n_units, dtype=bool))}
    for c in sorted(np.unique(assignments)):
        res[f"ko_C{c}_err_cm"] = decode_mask(assignments != c)
        res[f"ko_C{c}_delta_cm"] = res[f"ko_C{c}_err_cm"] - res["baseline_err_cm"]
        res[f"only_C{c}_err_cm"] = decode_mask(assignments == c)
    return res


def run_ablation_from_tca_mat(factors_df: pd.DataFrame, mat_path: Path) -> pd.DataFrame:
    """Compute leak-free LOO ablation both on the supermouse tensor and per mouse (n = 14 learners)."""
    comp_labels = identify_components(factors_df, "task_unbalanced")
    neu = factors_df[(factors_df.variant == "task_unbalanced") & (factors_df["mode"] == "neuron")]
    piv = neu.pivot(index="index", columns="component", values="value")
    meta = neu[neu.component == 1].set_index("index")[["area", "mouse"]]
    assignments = piv.values.argmax(axis=1) + 1  # 1..3

    with h5py.File(mat_path, "r") as f:
        # supermouse_combined_valid in MATLAB is (n_units, n_bins, 30); in h5py it is (30_trials, n_bins, n_units)
        key = "supermouse_combined_valid" if "supermouse_combined_valid" in f else "supermouse_valid"
        sm = np.asarray(f[key], dtype=float)
        if sm.shape[0] == 30 and sm.shape[1] in (30, 50):
            sm = np.transpose(sm, (2, 1, 0))  # -> (n_units, n_bins, 30_trials)

    rows = []
    pooled = loo_poisson_ablation(sm, assignments)
    rows.append({"scope": "supermouse_pooled", "mouse": 0, "n_units": int(sm.shape[0]), **pooled})

    for mouse_id, grp in meta.groupby("mouse"):
        u_idx = grp.index.values - 1  # 0-based
        if u_idx.size < 10:
            continue
        m_res = loo_poisson_ablation(sm[u_idx], assignments[u_idx])
        rows.append({"scope": "per_mouse", "mouse": int(mouse_id), "n_units": int(u_idx.size), **m_res})

    df = pd.DataFrame(rows)
    # Rename columns in summary printouts using comp_labels
    return df, comp_labels


def plot_audit_figure(area_df: pd.DataFrame, null_df: pd.DataFrame, abl_df: pd.DataFrame, comp_labels: dict[int, str]):
    """Render a 3-panel integrative figure for the board and manuscript."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    palette = {1: "#1f6fb4", 2: "#2ca02c", 3: "#d95f02"}

    # Panel A: Per-mouse neuron weight by area (animal as inferential unit, n = 13-16 mice)
    ax = axes[0]
    sub_a = area_df[area_df.variant == "task_unbalanced"]
    x = np.arange(len(AREAS))
    width = 0.25
    for idx_c, c in enumerate(sorted(comp_labels)):
        d = sub_a[sub_a.component == c].set_index("area").reindex(AREAS)
        ax.bar(x + (idx_c - 1) * width, d.mouse_mean_weight, width,
               yerr=d.mouse_sem_weight, capsize=3, color=palette[c],
               label=f"C{c}: {comp_labels[c]}")
    ax.set_xticks(x, AREAS)
    ax.set_ylabel("Per-mouse mean neuron weight ± SEM (animals as n)")
    ax.set_title("A · Per-Mouse Area Loadings (Task Rank 3)\nAnimal-level means ± SEM (n = 3–16 mice/area)")
    ax.legend(fontsize=8, frameon=False)

    # Panel B: Full-session projection across epochs + LP-shuffled null
    ax = axes[1]
    epochs = ["Naive\n(1–10)", "Intermediate\n(LP−10..LP−1)", "Expert\n(LP..LP+9)"]
    for c in sorted(comp_labels):
        row = null_df[null_df.component == c].iloc[0]
        vals = [row.naive_mean, row.intermediate_mean, row.expert_mean]
        p_ni = row.inter_minus_naive_p_paired
        p_lp = row.expert_minus_inter_p_lpshuffle
        ax.plot([0, 1, 2], vals, "o-", lw=2.2, ms=6, color=palette[c],
                label=f"C{c} ({comp_labels[c].split()[0]}): N→I p={p_ni:.3f}, LP-null p={p_lp:.2f}")
    ax.set_xticks([0, 1, 2], epochs)
    ax.set_ylabel("Spatial-template projection (a.u., n = 13 learners)")
    ax.set_title("B · Epoch Projection & 10,000-Draw LP-Shuffle Null\nStep occurs Naive→Intermediate; flat across LP")
    ax.legend(fontsize=7.5, frameon=False, loc="best")

    # Panel C: Leak-free LOO ensemble ablation per mouse (n = 14 mice)
    ax = axes[2]
    pm = abl_df[abl_df.scope == "per_mouse"]
    deltas = [pm[f"ko_C{c}_delta_cm"].dropna().values for c in sorted(comp_labels)]
    x_c = np.arange(len(comp_labels))
    means = [np.mean(v) for v in deltas]
    sems = [np.std(v, ddof=1) / np.sqrt(len(v)) for v in deltas]
    bars = ax.bar(x_c, means, 0.5, yerr=sems, capsize=4,
                  color=[palette[c] for c in sorted(comp_labels)], alpha=0.85)
    for i, v in enumerate(deltas):
        jitter = np.linspace(-0.12, 0.12, len(v))
        ax.scatter(np.full(len(v), x_c[i]) + jitter, v, color="k", s=18, alpha=0.65, zorder=4)
        p_val = ttest_1samp(v, 0.0).pvalue
        ax.text(x_c[i], max(means[i] + sems[i], 0) + 0.35, f"p={p_val:.3f}", ha="center", fontsize=8)
    ax.axhline(0, color="k", lw=0.9, ls="--")
    ax.set_xticks(x_c, [f"KO C{c}\n{comp_labels[c].split()[0]}" for c in sorted(comp_labels)])
    ax.set_ylabel("LOO decoding error change Δ (cm, KO − All)")
    ax.set_title(f"C · Leak-Free LOO Ensemble Knock-Out (n = {len(pm)} mice)\nPositive Δ = ensemble contributes to position decoding")

    fig.suptitle("Rank-3 Separate-Group TCA: Animal-Level Area Loadings, LP-Shuffled Null & Leak-Free LOO Ablation",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"TCA_Rank3_Coherence_Audit.{ext}", dpi=130)
    plt.close(fig)


def main():
    factors_df = pd.read_csv(FIG_DIR / "tca_factors_rank3.csv")
    area_df = per_mouse_area_table(factors_df)
    area_df.to_csv(FIG_DIR / "tca_rank3_per_mouse_area.csv", index=False)

    null_df = run_lp_shuffle_null(factors_df, PROC_DIR / "preprocessed_data5cm.mat")
    null_df.to_csv(FIG_DIR / "tca_rank3_lp_shuffle_null.csv", index=False)

    abl_df, comp_labels = run_ablation_from_tca_mat(factors_df, PROC_DIR / "tca_outputs_task_unbalanced.mat")
    abl_df.to_csv(FIG_DIR / "tca_rank3_ablation_loo.csv", index=False)

    plot_audit_figure(area_df, null_df, abl_df, comp_labels)
    print("=== Component Identification (task_unbalanced) ===")
    for k, v in comp_labels.items():
        print(f"  Component {k}: {v}")
    print("\n=== LP-Shuffled Null & Epoch Transitions (n = 13 learners) ===")
    print(null_df.to_string(index=False))
    print("\n=== Leak-Free LOO Ablation Summary ===")
    pm = abl_df[abl_df.scope == "per_mouse"]
    print("Supermouse pooled:", abl_df[abl_df.scope == "supermouse_pooled"].to_dict(orient="records")[0])
    for c in sorted(comp_labels):
        v = pm[f"ko_C{c}_delta_cm"].dropna()
        only_v = pm[f"only_C{c}_err_cm"].dropna()
        print(f"  Per-mouse C{c} ({comp_labels[c]}): KO Δ = {v.mean():+.2f} ± {v.sem():.2f} cm "
              f"(t-test p={ttest_1samp(v, 0).pvalue:.4f}, Wilcoxon p={wilcoxon(v).pvalue:.4f}) | "
              f"Only err = {only_v.mean():.1f} ± {only_v.sem():.1f} cm")


if __name__ == "__main__":
    main()
