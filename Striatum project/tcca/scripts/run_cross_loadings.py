"""Which units carry the communication? Per-unit cross-loading null (tom_cca sync, 2026-10-08).

Statistic: each unit's cross-loading, |corr(unit, partner's CC1 variate)|, on the window's
in-sample residuals (``subspace_window.window_residuals``: position removed if
``--pos-resid``, the other areas partialled out). A per-unit null on raw canonical weights
cannot do this: units that share the real signal split its weight, while a chance CC1 often
loads one noise unit heavily (tom_cca GOTCHAS 2026-10-08; ``tests/test_membership.py``).
The ``member_x/y`` top-quartile sets behind ``epoch_cross`` Jaccard are built on exactly
those raw weights, so membership turnover is re-read here.

Null: the partner's PC scores and activity are circularly shifted by >= 10 s and the CCA
refitted, ``--shuffles`` times (default 1000); p per unit, BH within each fit and side
(``paired_stats.bh_q``). Windows are built exactly as ``run_epochs.py`` builds them (same
flags, same suffix), and before any null is drawn the rebuilt per-unit contributions are
asserted to equal ``epoch_weights{suffix}.csv`` (6-decimal rounding there).

Writes results/xload_units{suffix}.csv (one row per animal x pair x epoch x unit) and
results/xload_cross{suffix}.csv (per transition: the Jaccard overlap of the q < 0.05 unit
sets, and its expectation for independent sets of the same sizes).

Run:  python3 scripts/run_cross_loadings.py [the run_epochs.py flags] [--shuffles 1000]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_epochs  # noqa: E402  (one window definition for every driver)

from striatum_tcca import config, core, membership, paired_stats, runner  # noqa: E402
from striatum_tcca import subspace_window as sw  # noqa: E402

MIN_SHIFT_MS = 10_000          # tom_cca run_weight_null.py: 10 s
Q = 0.05
TOL = 2e-6                     # epoch_weights is rounded to 6 decimals


def jaccard_expected(a: int, b: int, n: int) -> float:
    """E[|A&B|] / E[|A|B|] for independent random sets of sizes a, b out of n."""
    inter = a * b / n
    union = a + b - inter
    return inter / union if union > 0 else float("nan")


def main():
    shuffles = 1000
    if "--shuffles" in sys.argv:
        i = sys.argv.index("--shuffles")
        shuffles = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    args = run_epochs.parse_args()
    cfg, suffix, pairs, _ = run_epochs.config_from_args(args)
    min_shift = MIN_SHIFT_MS // cfg.temporal_bin_ms
    stored = pd.read_csv(config.RESULTS_DIR / f"epoch_weights{suffix}.csv")
    stored = {k: g.sort_values("unit").contrib.to_numpy()
              for k, g in stored.groupby(["animal", "pair", "epoch", "area"])}
    published = pd.read_csv(config.RESULTS_DIR / f"epoch_metrics{suffix}.csv")
    published = set(zip(published.animal, published.pair, published.epoch))
    t_start = time.time()
    units, cross = [], []
    for ae in run_epochs.iter_animals(args, cfg):
        t0 = time.time()
        aid = int(ae.animal.animal_id)
        for ax, ay in pairs:
            pair = f"{ax}-{ay}"
            members = {}
            for ep, trials in ae.epochs.items():
                if (aid, pair, ep) not in published:          # too sparse or saturated there
                    continue
                m = np.isin(ae.trial_ids, trials)
                X, Y, Z = runner.cell_inputs(ae.present, ax, ay, m, not args.no_partial)
                g = ae.trial_ids[m]
                Xr, Yr = sw.window_residuals(X, Y, g, Z, ae.pos[m] if args.pos_resid else None)
                k = run_epochs.K
                Sx, cx = sw._scores(Xr, int(min(k, Xr.shape[1])))
                Sy, cy = sw._scores(Yr, int(min(k, Yr.shape[1])))
                d = min(cx.shape[1], cy.shape[1])
                model = core.cca_fit(Sx, Sy)
                for area, comp, W in ((ax, cx, model.A), (ay, cy, model.B)):
                    contrib = np.linalg.norm(membership.canonical_weight_scores(comp, W, d), axis=1)
                    ref = stored[(aid, pair, ep, area)]
                    err = np.max(np.abs(ref - contrib)) if ref.size == contrib.size else np.inf
                    assert err < TOL, f"{aid} {pair} {ep} {area}: rebuilt weights differ by {err:.1e}"
                lx, ly = membership.cross_loadings(Xr, Yr, Sx, Sy)
                nx, ny = membership.cross_loading_null(
                    Xr, Yr, Sx, Sy, n_shuffles=shuffles, min_shift=min_shift,
                    seed=[aid, config.PAIRS.index((ax, ay)), config.EPOCH_NAMES.index(ep)])
                for side, area, obs, null in (("x", ax, lx, nx), ("y", ay, ly, ny)):
                    p = membership.null_p(obs, null)
                    q = paired_stats.bh_q(p)
                    members[(ep, side)] = set(np.flatnonzero(q < Q))
                    for u in range(obs.size):
                        units.append({"animal": aid, "role": ae.entry.role, "pair": pair,
                                      "epoch": ep, "area": area, "side": side, "unit": u,
                                      "cross_loading": round(float(obs[u]), 6),
                                      "null_p95": round(float(np.quantile(null[:, u], 0.95)), 6),
                                      "p": float(p[u]), "q": float(q[u])})
            n_units = {"x": ae.present[ax].shape[1] if ax in ae.present else 0,
                       "y": ae.present[ay].shape[1] if ay in ae.present else 0}
            for ea, eb in run_epochs.TRANSITIONS:
                if (ea, "x") not in members or (eb, "x") not in members:
                    continue
                row = {"animal": aid, "role": ae.entry.role, "pair": pair,
                       "transition": f"{ea}->{eb}"}
                for side in ("x", "y"):
                    A, B = members[(ea, side)], members[(eb, side)]
                    row[f"n_sig_{side}_a"], row[f"n_sig_{side}_b"] = len(A), len(B)
                    row[f"jaccard_{side}"] = len(A & B) / len(A | B) if A | B else float("nan")
                    row[f"jaccard_{side}_chance"] = jaccard_expected(len(A), len(B), n_units[side])
                cross.append(row)
        print(f"  animal {aid} ({ae.entry.role}): {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(units).to_csv(config.RESULTS_DIR / f"xload_units{suffix}.csv", index=False)
    pd.DataFrame(cross).to_csv(config.RESULTS_DIR / f"xload_cross{suffix}.csv", index=False)
    print(f"wrote xload_units{suffix}.csv ({len(units)}), xload_cross{suffix}.csv ({len(cross)}) "
          f"in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
