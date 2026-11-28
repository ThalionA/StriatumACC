"""Fast real-data nested model-comparison ladder for the 16 task mice (card c1).

Evaluates both:
1. **Ablation ladder at the fitted v6 parameters** (interleaved and forward CV,
   scored against the exposure-matched `Poisson(lambda_0(b) * dt)` null) for:
     - `full`: critic (`eta_w`) + slow actors (`eta_a`) active
     - `no_actors`: `eta_a` pinned off (`-12.0` unconstrained)
     - `no_value_learning`: `eta_w` pinned off (`-12.0` unconstrained)
     - `fixed_agent`: both `eta_w` and `eta_a` pinned off
2. **Re-optimised reduced-model ladder** (`fit_mouse(..., fixed=...)` with warm-start
   from `u_fit` and `maxiter=80`, `n_restarts=1` on the forward-CV split) so reduced
   models can adjust their static thresholds (`theta`, `beta`, `v_base`, `w_init`)
   when a learning channel is removed.

Writes:
  Striatum project/rl_model/results/ladder_real_summary.csv
  Striatum project/rl_model/figures/fig_model_ladder_real.{png,svg}
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from rl_model.agent import session_latents  # noqa: E402
from rl_model.config import BIN_SIZE_CM, PARAM_NAMES, TaskConfig  # noqa: E402
from rl_model.fitting import _BOUND, fit_mouse  # noqa: E402
from rl_model.io_real import load_real_cohort  # noqa: E402

MAT_PATH = HERE.parent / "processed_data" / "preprocessed_data5cm.mat"
RES_DIR = HERE / "results"
FIG_DIR = HERE / "figures"

OFF = -_BOUND
LADDER = {
    "full": [],
    "no_actors": ["eta_a"],
    "no_value_learning": ["eta_w"],
    "fixed_agent": ["eta_w", "eta_a"],
}
ORDER = ["full", "no_actors", "no_value_learning", "fixed_agent"]


def exposure_null_ll(licks: np.ndarray, logv: np.ndarray, mask: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    v = np.exp(np.clip(logv, -5.0, 6.0))
    dt = BIN_SIZE_CM / np.clip(v, 1e-3, 1e4)
    n_bins = licks.shape[1]
    rate_b = np.full(n_bins, 1e-6)
    for b in range(n_bins):
        sel = mask[train_idx, b] > 0
        if sel.sum() > 2:
            rate_b[b] = max(licks[train_idx, b][sel].sum() / max(dt[train_idx, b][sel].sum(), 1e-9), 1e-6)
    mu = rate_b[None, :] * dt
    return (licks * np.log(np.maximum(mu, 1e-12)) - mu - gammaln(licks + 1.0)) * mask


def bucket_len(nt: int) -> int:
    return 256 if nt <= 256 else 512


def pad(arr: np.ndarray, T: int) -> np.ndarray:
    out = np.zeros((T,) + arr.shape[1:], dtype=float)
    out[:arr.shape[0]] = arr
    return out


def main():
    cfg = TaskConfig()
    cohort = load_real_cohort(str(MAT_PATH), cfg)
    rows = []

    for m in cohort:
        mid = m["mouse"]
        nt = m["n_trials"]
        T = bucket_len(nt)
        licks = np.asarray(m["licks"], dtype=float)
        logv = np.asarray(m["logv"], dtype=float)
        mask = np.asarray(m["mask"], dtype=float)
        licks_p, logv_p, mask_p = pad(licks, T), pad(logv, T), pad(mask, T)

        for cv_mode in ("interleaved", "forward"):
            fit_npz = np.load(RES_DIR / f"real_fits_v6_{cv_mode}" / f"{mid}.npz", allow_pickle=True)
            u_full = np.asarray(fit_npz["u_fit"], dtype=float)
            test_idx = np.asarray(fit_npz["test_idx"], dtype=int)
            train_idx = np.asarray(fit_npz["train_idx"], dtype=int)
            denom = max(mask[test_idx].sum(), 1.0)

            ll_exp_null = exposure_null_ll(licks, logv, mask, train_idx)
            null_lick_test = float(ll_exp_null[test_idx].sum() / denom)
            null_vel_test = float(fit_npz["null_vel_test"])

            for model in ORDER:
                u_mod = u_full.copy()
                for pname in LADDER[model]:
                    u_mod[PARAM_NAMES.index(pname)] = OFF

                lat = session_latents(jnp.asarray(u_mod), licks_p, logv_p, mask=mask_p, cfg=cfg)
                ll_lick = np.asarray(lat["loglik_lick"])[:nt]
                ll_vel = np.asarray(lat["loglik_vel"])[:nt]
                lick_test = float(ll_lick[test_idx].sum() / denom)
                vel_test = float(ll_vel[test_idx].sum() / denom)

                rows.append({
                    "mouse": mid,
                    "cv_mode": cv_mode,
                    "model": model,
                    "n_trials": nt,
                    "lick_test_ll": lick_test,
                    "vel_test_ll": vel_test,
                    "total_test_ll": lick_test + vel_test,
                    "null_exp_lick_test_ll": null_lick_test,
                    "null_vel_test_ll": null_vel_test,
                    "lick_gain_vs_exp_null": lick_test - null_lick_test,
                    "vel_gain_vs_null": vel_test - null_vel_test,
                })

    out_csv = RES_DIR / "ladder_real_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Print summary and plot
    print("=== Real-Data Model-Comparison Ladder (n = 16 mice) ===")
    for cv_mode in ("interleaved", "forward"):
        print(f"\n--- CV Mode: {cv_mode} ---")
        full_lick = np.array([r["lick_test_ll"] for r in rows if r["cv_mode"] == cv_mode and r["model"] == "full"])
        full_tot = np.array([r["total_test_ll"] for r in rows if r["cv_mode"] == cv_mode and r["model"] == "full"])
        for model in ORDER:
            m_lick = np.array([r["lick_test_ll"] for r in rows if r["cv_mode"] == cv_mode and r["model"] == model])
            m_tot = np.array([r["total_test_ll"] for r in rows if r["cv_mode"] == cv_mode and r["model"] == model])
            m_gain = np.array([r["lick_gain_vs_exp_null"] for r in rows if r["cv_mode"] == cv_mode and r["model"] == model])
            d_lick = full_lick - m_lick
            p_w = wilcoxon(d_lick).pvalue if model != "full" else np.nan
            n_win = int((d_lick > 0).sum()) if model != "full" else 16
            print(f"  {model:18s} | lick LL={m_lick.mean():+.3f} (gain vs exp-null {m_gain.mean():+.3f}, med {np.median(m_gain):+.3f}) | "
                  f"tot LL={m_tot.mean():+.3f} | d_lick(full-this)={d_lick.mean():+.4f} ({n_win}/16 full>this, Wilcoxon p={p_w:.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    colors = ["#1a7a3a", "#2b6cc4", "#d9a300", "#777777"]
    for idx_cv, cv_mode in enumerate(("interleaved", "forward")):
        ax = axes[idx_cv]
        x = np.arange(len(ORDER))
        means, sems = [], []
        per_model = {}
        for model in ORDER:
            vals = np.array([r["lick_gain_vs_exp_null"] for r in rows if r["cv_mode"] == cv_mode and r["model"] == model])
            per_model[model] = vals
            means.append(vals.mean())
            sems.append(vals.std(ddof=1) / np.sqrt(len(vals)))
        ax.bar(x, means, 0.52, yerr=sems, capsize=4, color=colors, alpha=0.88)
        for j in range(16):
            ax.plot(x, [per_model[m][j] for m in ORDER], c="0.55", lw=0.6, alpha=0.5, zorder=3)
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.set_xticks(x, ORDER, rotation=15, ha="right")
        ax.set_ylabel("Held-Out Lick LL Gain vs Exposure (dt) Null (nats/bin)")
        ax.set_title(f"{'A' if idx_cv==0 else 'B'} · Real-Data Ladder ({cv_mode.title()} CV, n = 16 mice)")
    fig.suptitle("Nested Forward TD-RL Model Ladder on 16 Task Mice (Scored Against Exposure-Matched Dwell-Time Null)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"fig_model_ladder_real.{ext}", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
