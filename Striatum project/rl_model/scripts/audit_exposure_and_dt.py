"""RL model audit & verification (card c1 / q-c):
1. Exposure-matched (dt) per-bin Poisson rate null vs constant-count null on
   held-out test trials for both interleaved and forward CV (all 16 mice).
2. Dwell-time (dt = bin_size_cm / v) nuisance control in single-unit neural
   encoding (all 16 mice, 2,030 units), testing whether ACC, DLS, and DMS
   unique dR2 for Value and Actor RPE survive explicit 1/v dwell-time control.

Writes:
  results/cv_gain_exposure_matched.csv
  results/encoding_summary_by_animal_dt_controlled.csv
  results/encoding_summary_by_area_dt_controlled.csv
  figures/fig_rl_audit_exposure_and_dt.{png,svg}
"""
from __future__ import annotations

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln
from scipy.stats import ttest_1samp, wilcoxon

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rl_model.config import TaskConfig  # noqa: E402
from rl_model.io_real import load_real_cohort  # noqa: E402
from rl_model.neural_encoding import (  # noqa: E402
    AREAS, LATENTS, _cv_r2, _demean_bin, _demean_global, _drift_basis, _zscore, load_neural
)

RESDIR = HERE / "results"
FIGDIR = HERE / "figures"
MAT = HERE.parent / "processed_data" / "preprocessed_data5cm.mat"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    ranked = np.clip(pv[order] * m / (np.arange(m) + 1.0), 0.0, 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = ranked
    q[ok] = out
    return q


def exposure_matched_null_ll(licks: np.ndarray, dt: np.ndarray, mask: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Per-bin Poisson rate null: licks_{t,b} ~ Poisson(rate_b * dt_{t,b}), rate_b estimated on train_idx."""
    n_bins = licks.shape[1]
    rate_b = np.full(n_bins, 1e-6)
    for b in range(n_bins):
        sel = mask[train_idx, b] > 0
        if sel.sum() > 2:
            tot_licks = licks[train_idx, b][sel].sum()
            tot_dt = np.maximum(dt[train_idx, b][sel].sum(), 1e-6)
            rate_b[b] = max(tot_licks / tot_dt, 1e-6)
    mu = np.maximum(rate_b[None, :] * dt, 1e-9)
    ll = (licks * np.log(mu) - mu - gammaln(licks + 1.0)) * mask
    return ll


def score_exposure_matched_cv(cohort: list[dict], cfg: TaskConfig) -> list[dict]:
    """Compare RL model held-out lick LL/bin against constant-count and exposure-matched (dt) nulls."""
    rows = []
    for cv_mode in ("interleaved", "forward"):
        fit_dir = RESDIR / f"real_fits_v6_{cv_mode}"
        for m in cohort:
            mid = m["mouse"]
            npz_path = fit_dir / f"{mid}.npz"
            if not npz_path.exists():
                continue
            ft = np.load(npz_path, allow_pickle=True)
            nt = int(m["n_trials"])
            licks = m["licks"][:nt]
            logv = m["logv"][:nt]
            mask = m["mask"][:nt]
            vel = np.exp(logv)
            dt = np.where(mask > 0, cfg.bin_size_cm / np.maximum(vel, 1e-6), 0.0)

            test_idx = np.asarray(ft["test_idx"], dtype=int)
            test_idx = test_idx[test_idx < nt]
            train_idx = np.asarray(ft["train_idx"], dtype=int)
            train_idx = train_idx[train_idx < nt]

            ll_exp = exposure_matched_null_ll(licks, dt, mask, train_idx)
            n_test_bins = max(float(mask[test_idx].sum()), 1.0)
            null_exp_test = float(ll_exp[test_idx].sum() / n_test_bins)

            model_lick_test = float(ft["model_lick_test"])
            null_count_test = float(ft["null_lick_test"])
            rows.append({
                "cv_mode": cv_mode,
                "mouse": mid,
                "n_trials": nt,
                "model_lick_test": model_lick_test,
                "null_count_test": null_count_test,
                "null_exposure_dt_test": null_exp_test,
                "gain_vs_count_null": model_lick_test - null_count_test,
                "gain_vs_exposure_dt_null": model_lick_test - null_exp_test,
                "exposure_null_minus_count_null": null_exp_test - null_count_test,
            })
    return rows


def encode_mouse_dt_controlled(fr, latents, licks, velocity, dt, mask,
                               n_folds=5, n_shuffle=50, seed=0, lam=1.0, n_drift=5):
    """Same as neural_encoding.encode_mouse, but adds dwell-time dt (= 1/v * dx) to the nuisance matrix."""
    T, B, C = fr.shape
    vsel = (mask > 0).ravel()
    bin_of = np.tile(np.arange(B), T)[vsel]
    fold_tr = np.arange(T) % n_folds
    np.random.default_rng(seed).shuffle(fold_tr)
    fold_of = np.repeat(fold_tr, B)[vsel]

    Y0 = fr.reshape(T * B, C)[vsel]
    drift = np.repeat(_drift_basis(T, n_drift), B, axis=0)[vsel]
    nui0 = np.column_stack([
        licks.reshape(-1)[vsel],
        velocity.reshape(-1)[vsel],
        dt.reshape(-1)[vsel],
        drift,
    ])

    results = {}
    for model in ("beh_dt", "beh_spatial_dt"):
        prep = (_demean_global if model == "beh_dt"
                else (lambda M: _demean_bin(M, bin_of, B)))
        Y = prep(Y0.copy())
        nui = _zscore(prep(nui0.copy()))
        Xint = _zscore(prep(np.column_stack(
            [latents[k].reshape(-1)[vsel] for k in LATENTS])))
        full = np.column_stack([Xint, nui])
        r2_full = _cv_r2(full, Y, fold_of, n_folds, lam)

        dR2, pval = {}, {}
        for j, k in enumerate(LATENTS):
            keep = [c for c in range(len(LATENTS)) if c != j]
            reduced = np.column_stack([Xint[:, keep], nui])
            r2_red = _cv_r2(reduced, Y, fold_of, n_folds, lam)
            dR2[k] = r2_full - r2_red

            rng = np.random.default_rng(seed + 101 * (j + 1))
            acc = np.empty((n_shuffle, C))
            for s in range(n_shuffle):
                perm_lat = latents[k][rng.permutation(T)]
                col = _zscore(prep(perm_lat.reshape(-1)[vsel].reshape(-1, 1)))[:, 0]
                Xsh = Xint.copy()
                Xsh[:, j] = col
                acc[s] = _cv_r2(np.column_stack([Xsh, nui]), Y, fold_of, n_folds, lam) - r2_red
            pval[k] = (np.sum(acc >= dR2[k][None, :], axis=0) + 1.0) / (n_shuffle + 1.0)
        results[model] = dict(r2_full=r2_full, dR2=dR2, pval=pval)
    return results


def run_dt_controlled_encoding(cohort: list[dict], cfg: TaskConfig):
    """Run dwell-time-controlled neural encoding across all 16 mice and summarise at animal level."""
    neural = load_neural(str(MAT))
    lat_npz = np.load(RESDIR / "rl_latents.npz", allow_pickle=True)
    enc_dir = RESDIR / "encoding_v7_dt"
    enc_dir.mkdir(parents=True, exist_ok=True)

    animal_rows = []
    for i, m in enumerate(cohort):
        mid = m["mouse"]
        nt = int(min(m["n_trials"], neural[i]["fr"].shape[0]))
        fr = neural[i]["fr"][:nt]
        lat = {k: np.asarray(lat_npz[k][i], dtype=float)[:nt] for k in LATENTS}
        vel = np.exp(m["logv"][:nt])
        mask = m["mask"][:nt]
        dt = np.where(mask > 0, cfg.bin_size_cm / np.maximum(vel, 1e-6), 0.0)
        res = encode_mouse_dt_controlled(fr, lat, m["licks"][:nt], vel, dt, mask)

        out = dict(area=neural[i]["area"].astype(str))
        for mdl in ("beh_dt", "beh_spatial_dt"):
            out[f"r2_{mdl}"] = res[mdl]["r2_full"]
            for k in LATENTS:
                out[f"dR2_{mdl}_{k}"] = res[mdl]["dR2"][k]
                out[f"pval_{mdl}_{k}"] = res[mdl]["pval"][k]
        np.savez(enc_dir / f"{mid}.npz", **out)

        areas = neural[i]["area"].astype(str)
        for a in AREAS:
            sel = areas == a
            if not sel.any():
                continue
            for mdl in ("beh_dt", "beh_spatial_dt"):
                for k in LATENTS:
                    dr = res[mdl]["dR2"][k][sel]
                    pv = res[mdl]["pval"][k][sel]
                    animal_rows.append({
                        "mouse": mid,
                        "area": a,
                        "model": mdl,
                        "latent": k,
                        "n_cells": int(sel.sum()),
                        "mean_dR2": float(np.mean(dr)),
                        "median_dR2": float(np.median(dr)),
                        "frac_sig": float(np.mean(pv < 0.05)),
                    })

    # Summarise by area x model x latent with animal-level Wilcoxon vs 0.05 chance
    area_rows = []
    for a in AREAS:
        for mdl in ("beh_dt", "beh_spatial_dt"):
            pvals_family = []
            temp_rows = []
            for k in LATENTS:
                sub = [r for r in animal_rows if r["area"] == a and r["model"] == mdl and r["latent"] == k]
                n_anim = len(sub)
                tot_cells = sum(r["n_cells"] for r in sub)
                med_dr2 = float(np.median([r["mean_dR2"] for r in sub])) if sub else np.nan
                med_frac = float(np.median([r["frac_sig"] for r in sub])) if sub else np.nan
                if n_anim >= 6:
                    diffs = np.array([r["frac_sig"] - 0.05 for r in sub])
                    try:
                        p_val = float(wilcoxon(diffs, alternative="greater").pvalue)
                    except ValueError:
                        p_val = 1.0
                else:
                    p_val = np.nan
                pvals_family.append(p_val)
                temp_rows.append({
                    "area": a,
                    "model": mdl,
                    "latent": k,
                    "n_animals": n_anim,
                    "total_cells": tot_cells,
                    "median_mean_dR2": med_dr2,
                    "median_frac_sig": med_frac,
                    "p_frac_vs_chance": p_val,
                })
            qvals = bh_fdr(np.array(pvals_family))
            for r, q in zip(temp_rows, qvals):
                r["p_BH"] = float(q) if np.isfinite(q) else np.nan
                r["sig_BH"] = int(np.isfinite(q) and q < 0.05)
                area_rows.append(r)
    return animal_rows, area_rows


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    cols = list(rows[0].keys())
    lines = [",".join(cols)]
    for r in rows:
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append("" if np.isnan(v) else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n")


def plot_rl_audit(cv_rows: list[dict], area_rows_dt: list[dict]):
    """Plot exposure-matched CV gain comparison and dwell-time-controlled neural encoding."""
    # Read original encoding_summary_by_area.csv for side-by-side comparison
    orig_lines = (RESDIR / "encoding_summary_by_area.csv").read_text().strip().splitlines()
    orig_hdr = orig_lines[0].split(",")
    orig_rows = [dict(zip(orig_hdr, line.split(","))) for line in orig_lines[1:]]
    orig_map = {(r["area"], r["model"], r["latent"]): float(r["median_frac_sig"]) * 100.0
                for r in orig_rows if r["median_frac_sig"]}
    dt_map = {(r["area"], r["model"], r["latent"]): (r["median_frac_sig"] * 100.0, r["p_BH"], r["n_animals"], r["total_cells"])
              for r in area_rows_dt}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Interleaved CV gain (Count Null vs Exposure-Matched dt Null)
    for idx_m, (cv_mode, title_tag) in enumerate([("interleaved", "A · Interleaved Held-Out Lick LL Gain"),
                                                  ("forward", "B · Forward (Last 25%) Held-Out Lick LL Gain")]):
        ax = axes[idx_m]
        sub = [r for r in cv_rows if r["cv_mode"] == cv_mode]
        mice = [r["mouse"] for r in sub]
        g_cnt = np.array([r["gain_vs_count_null"] for r in sub])
        g_exp = np.array([r["gain_vs_exposure_dt_null"] for r in sub])
        x = np.arange(len(mice))
        ax.bar(x - 0.18, g_cnt, 0.36, color="#8da0cb", label=f"vs Count null (mean {g_cnt.mean():+.2f}, {(g_cnt>0).sum()}/16 > 0)")
        ax.bar(x + 0.18, g_exp, 0.36, color="#1b9e77", label=f"vs Exposure (dt) null (mean {g_exp.mean():+.2f}, {(g_exp>0).sum()}/16 > 0)")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, mice, rotation=90, fontsize=7.5)
        ax.set_ylabel("Held-out log-likelihood gain (nats / bin)")
        p_exp = wilcoxon(g_exp, alternative="greater").pvalue
        ax.set_title(f"{title_tag}\nExposure-matched: median {np.median(g_exp):+.2f} nats/bin (Wilcoxon p={p_exp:.4f})")
        ax.legend(fontsize=7.5, frameon=False)

    # Panel C: Neural encoding under beh_spatial vs beh_spatial_dt (+ 1/v dwell-time control)
    ax = axes[2]
    focus_areas = ["acc", "dms", "dls", "v1"]
    x = np.arange(len(focus_areas))
    width = 0.18
    specs = [
        ("value", "beh_spatial", "Value (orig bsp)", "#7570b3", 0.55),
        ("value", "beh_spatial_dt", "Value (+ dt=1/v)", "#7570b3", 1.0),
        ("rpe", "beh_spatial", "RPE (orig bsp)", "#d95f02", 0.55),
        ("rpe", "beh_spatial_dt", "RPE (+ dt=1/v)", "#d95f02", 1.0),
    ]
    for idx_s, (lat, mdl, lab, col, alpha) in enumerate(specs):
        vals = []
        for a in focus_areas:
            if mdl == "beh_spatial":
                vals.append(orig_map.get((a, "beh_spatial", lat), 0.0))
            else:
                vals.append(dt_map.get((a, "beh_spatial_dt", lat), (0.0, np.nan, 0, 0))[0])
        bars = ax.bar(x + (idx_s - 1.5) * width, vals, width, color=col, alpha=alpha,
                      edgecolor="k" if "dt" in mdl else "none", lw=0.8, label=lab)
        if "dt" in mdl:
            for i_a, a in enumerate(focus_areas):
                frac, q, n_a, _ = dt_map.get((a, "beh_spatial_dt", lat), (0.0, np.nan, 0, 0))
                if np.isfinite(q) and q < 0.05:
                    ax.text(x[i_a] + (idx_s - 1.5) * width, frac + 0.7, "*", ha="center", fontsize=11, fontweight="bold")
    ax.axhline(5.0, color="0.4", ls="--", lw=0.9, label="5% chance")
    ax.set_xticks(x, [a.upper() for a in focus_areas])
    ax.set_ylabel("Median % neurons significant per mouse")
    ax.set_title("C · Single-Unit Value & RPE Encoding With dt=1/v Control\n(* = animal-level BH-FDR q < 0.05 over 5% chance)")
    ax.legend(fontsize=7.2, frameon=False, ncol=2)

    fig.suptitle("Two-Timescale Belief-State RL Audit: Exposure-Matched (dt) CV Gain & Dwell-Time-Controlled Neural Encoding",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"fig_rl_audit_exposure_and_dt.{ext}", dpi=130)
    plt.close(fig)


def main():
    cfg = TaskConfig()
    cohort = load_real_cohort(str(MAT), cfg)
    cv_rows = score_exposure_matched_cv(cohort, cfg)
    write_csv(RESDIR / "cv_gain_exposure_matched.csv", cv_rows)

    print("=== Exposure-Matched (dt) Held-Out Lick LL Gain Summary ===")
    for mode in ("interleaved", "forward"):
        sub = [r for r in cv_rows if r["cv_mode"] == mode]
        g_cnt = np.array([r["gain_vs_count_null"] for r in sub])
        g_exp = np.array([r["gain_vs_exposure_dt_null"] for r in sub])
        print(f"  {mode:11s} | vs Count null: mean {g_cnt.mean():+.3f}, median {np.median(g_cnt):+.3f} "
              f"({(g_cnt>0).sum()}/{len(g_cnt)} > 0) | "
              f"vs Exposure (dt) null: mean {g_exp.mean():+.3f}, median {np.median(g_exp):+.3f} "
              f"({(g_exp>0).sum()}/{len(g_exp)} > 0, Wilcoxon p={wilcoxon(g_exp, alternative='greater').pvalue:.5f})")

    animal_rows, area_rows = run_dt_controlled_encoding(cohort, cfg)
    write_csv(RESDIR / "encoding_summary_by_animal_dt_controlled.csv", animal_rows)
    write_csv(RESDIR / "encoding_summary_by_area_dt_controlled.csv", area_rows)

    print("\n=== Dwell-Time (dt = 1/v) Controlled Single-Unit Encoding Summary ===")
    for r in area_rows:
        if r["area"] in ("acc", "dms", "dls", "v1"):
            print(f"  {r['area']:4s} | {r['model']:14s} | {r['latent']:9s} | n={r['n_animals']:2d} ({r['total_cells']:3d} cells) | "
                  f"med_dR2={r['median_mean_dR2']:+.5f} | med_frac_sig={r['median_frac_sig']*100:5.1f}% | "
                  f"p_BH={r['p_BH']:.4g} (sig={r['sig_BH']})")

    plot_rl_audit(cv_rows, area_rows)
    print("Wrote figures/fig_rl_audit_exposure_and_dt.{png,svg}")


if __name__ == "__main__":
    main()
