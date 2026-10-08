"""Temporal CCA on the naive / intermediate / expert learning epochs.

For each learner and area pair, fit the full ``subspace_window`` readout on the
running, in-corridor bins of each epoch (``dataio.epoch_windows`` from the
animal's learning point), partialling out every other recorded area. Writes
per (animal, pair, epoch) metrics, per-dim rows (dims-as-n), per-neuron weight
contributions (Gini CDF), and cross-epoch rotation/Jaccard. Learners only by
default; ``--cohort all`` adds the non-learners at the learners' mean learning
point (suffix ``_all``). ``--pos-resid`` removes each unit's position-locked mean
inside the fit (suffix ``_posres``; tom_cca review C4, ported 2026-10-08).

Epoch CHANGES (naive -> expert) are not tested on these full windows: held-out
CC1, the IFI and the Ginis all depend on window length, and the naive window
holds ~20 % more running bins than the expert one. ``run_length_matched.py``
compares epochs on equal-length whole-trial windows.

Run:  python3 scripts/run_epochs.py [--group task] [--bin-ms 10] [--smooth-ms 2.5]
                                     [--max-lag 5] [--include-fs] [--no-partial]
                                     [--pos-resid] [--cohort learners|all]
                                     [--pairs A-B,C-D] [--limit N] [--tag _bin10]

Grid axes (2026-08-11): --bin-ms {25,10} x --include-fs x --no-partial. Output
suffix encodes the config, e.g. epoch_metrics_fsincl_plain_b10.csv. The CC1 lag
curve is exported per cell (epoch_lagcurves*.csv) so IFI can be recomputed at
any integration window offline via ``lagged.ifi_by_window``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from striatum_tcca import config, runner  # noqa: E402

K = 20                       # PCA components per area (report Section 2.5: epochs)
SAT = 0.99                   # drop saturated (degenerate) cells
MIN_CELL_BINS = K * 30       # >= 600 running bins per (pair, epoch) cell
TRANSITIONS = [("naive", "intermediate"), ("intermediate", "expert"),
               ("naive", "expert")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="task", choices=["task", "control"])
    p.add_argument("--bin-ms", type=int, default=25,
                   help="25 = magnitude reference (report/Tom default); "
                        "10 = fine/directionality view (noisier per-cell cc1)")
    p.add_argument("--smooth-ms", type=float, default=2.5)
    p.add_argument("--max-lag", type=int, default=0,
                   help="IFI lag half-width in bins; 0 = auto (+/-50 ms headline)")
    p.add_argument("--include-fs", action="store_true")
    p.add_argument("--no-partial", action="store_true",
                   help="plain CCA: do not partial out the other recorded areas "
                        "(shared-drive contrast vs the partial default)")
    p.add_argument("--pos-resid", action="store_true",
                   help="remove each unit's position-locked mean inside the fit "
                        "(leave-one-trial-out maps; per fold for held-out CC)")
    p.add_argument("--cohort", default="learners", choices=["learners", "all"],
                   help="all = learners + non-learners at the learners' mean LP")
    p.add_argument("--pairs", default="", help="comma list A-B,C-D to restrict pairs")
    p.add_argument("--limit", type=int, default=0, help="cap number of learners (smoke)")
    p.add_argument("--tag", default="")
    # A yoked control has no learning point of its own -- that is what makes it a
    # control. classify_cohort keeps only animals with a DETECTED one, which for
    # the control group is 1 of 5. Imposing the TASK cohort's mean LP on every
    # control animal is the convention the LFP arm already uses
    # (analysis.cohort_learning_points fills non-learners the same way). The
    # resulting "expert" epoch is a matched TIME window, not a matched level of
    # performance, and every row says so in lp_source.
    p.add_argument("--yoked-lp", type=int, default=0,
                   help="impose this learning point on EVERY animal in the group "
                        "(use the other cohort's mean; sets lp_source=imposed)")
    return p.parse_args()


def config_from_args(args):
    """``(cfg, suffix, pairs, max_lag)`` -- shared with run_length_matched / run_cross_loadings."""
    cfg = dataclasses.replace(config.DEFAULT, temporal_bin_ms=args.bin_ms,
                              gaussian_sd_ms=args.smooth_ms,
                              exclude_fast_spiking=not args.include_fs)
    suffix = (("_fsincl" if args.include_fs else "")
              + ("_plain" if args.no_partial else "")
              + ("_posres" if args.pos_resid else "")
              + ("_all" if args.cohort == "all" else "") + args.tag)
    pairs = ([tuple(p.split("-")) for p in args.pairs.split(",")]
             if args.pairs else list(config.PAIRS))
    # IFI integration half-width: report headline is +/-50 ms, so scale to bins.
    max_lag = args.max_lag or max(2, round(50 / args.bin_ms))
    return cfg, suffix, pairs, max_lag


def iter_animals(args, cfg):
    return runner.iter_epoch_animals(args.group, cfg, cohort=args.cohort,
                                     yoked_lp=args.yoked_lp, limit=args.limit)


def main():
    args = parse_args()
    cfg, suffix, pairs, max_lag = config_from_args(args)
    print(f"{args.group} | bin={args.bin_ms}ms sigma={args.smooth_ms} K={K} "
          f"max_lag={max_lag} shuffles={config.SURROGATE_SHUFFLES} "
          f"FS={'incl' if args.include_fs else 'excl'} "
          f"cca={'plain' if args.no_partial else 'partial'} "
          f"pos={'removed' if args.pos_resid else 'raw'} | cohort={args.cohort}\n",
          flush=True)

    metrics, dims, weights, cross, lagcurves = [], [], [], [], []
    for ae in iter_animals(args, cfg):
        a, e, present, trial_ids = ae.animal, ae.entry, ae.present, ae.trial_ids
        pos_run = ae.pos if args.pos_resid else None
        n_rows = 0
        for ax, ay in pairs:
            if ax not in present or ay not in present:
                continue
            # Recorded per cell so magnitude comparisons are auditable: min_units
            # is 5 but K is 20, and window_subspace caps each side at
            # min(k, n_units), so effective dimensionality varies 5-20 across
            # cells. n_units_z is the partial-out (control) dimensionality.
            n_units_x = int(present[ax].shape[1])
            n_units_y = int(present[ay].shape[1])
            # n_units_z documents the partial-out dimensionality; 0 = plain CCA.
            n_units_z = (0 if args.no_partial else
                         int(sum(present[z].shape[1] for z in present
                                 if z not in (ax, ay))))
            k_eff = int(min(K, n_units_x, n_units_y))
            ws_by_epoch = {}
            for epoch in config.EPOCH_NAMES:
                trials = ae.epochs[epoch]
                ws = runner.fit_window(
                    present, trial_ids, ax, ay, trials, cfg,
                    k=K, max_lag=max_lag, n_shuffles=config.SURROGATE_SHUFFLES,
                    n_folds=cfg.n_folds, min_cell_bins=MIN_CELL_BINS,
                    partial_z=not args.no_partial, pos=pos_run)
                if ws is None:
                    continue
                cc1 = float(ws.cc[0]) if ws.cc.size else float("nan")
                if not np.isfinite(cc1) or cc1 >= SAT:
                    continue
                ws_by_epoch[epoch] = (ws, trials)
                in_window = np.isin(trial_ids, trials)
                metrics.append({
                    "animal": a.animal_id, "role": e.role, "lp": e.lp,
                    "pair": f"{ax}-{ay}", "epoch": epoch,
                    "n_bins": int(in_window.sum()), "n_trials": int(trials.size),
                    "speed": round(float(ae.vel[in_window].mean()), 2),
                    "n_units_x": n_units_x, "n_units_y": n_units_y,
                    "n_units_z": n_units_z, "k_eff": k_eff,
                    "cc1": round(cc1, 4), "n_sig": ws.n_sig,
                    "mi_sig": round(ws.mi_sig, 4), "ifi": round(ws.ifi, 4),
                    "optimal_lag": ws.optimal_lag,
                    "gini_x": round(ws.gini_x, 4), "gini_y": round(ws.gini_y, 4),
                    # CONNECTION-SPECIFIC participation (ported from tom_cca
                    # e099eca): canonical-r-weighted, and the significant-dims-only
                    # variant. These DO depend on the partner area, so they are the
                    # ones that can answer "is the sparsity change a property of the
                    # area or of the connection?" -- gini_x/y cannot.
                    "gini_x_conn": round(ws.gini_x_conn, 4),
                    "gini_y_conn": round(ws.gini_y_conn, 4),
                    "gini_x_sig": round(ws.gini_x_sig, 4),
                    "gini_y_sig": round(ws.gini_y_sig, 4),
                    # Partner-DEPENDENT sparsity control (CCA-free cross-area
                    # coupling). gini_x/y above is partner-invariant
                    # (area-intrinsic) — see FIGURE_PLAN_AUDIT.md §6.
                    "gini_pearson_x": round(ws.gini_pearson_x, 4),
                    "gini_pearson_y": round(ws.gini_pearson_y, 4),
                    "sh_x_cc1": round(ws.split_half_x_cc1, 2),
                    "sh_y_cc1": round(ws.split_half_y_cc1, 2)})
                n_rows += 1
                for i, L in enumerate(ws.lags):
                    v = float(ws.lag_cc1[i])
                    lagcurves.append({
                        "animal": a.animal_id, "pair": f"{ax}-{ay}",
                        "epoch": epoch, "lag_bin": int(L),
                        "lag_ms": int(L) * args.bin_ms,
                        "cc1": round(v, 4) if np.isfinite(v) else ""})
                for d in range(int(ws.cc.size)):
                    dims.append({
                        "animal": a.animal_id, "pair": f"{ax}-{ay}", "epoch": epoch,
                        "dim": d + 1, "peak_cc": round(float(ws.cc[d]), 4),
                        "sig": int(bool(ws.sig_mask[d])) if d < ws.sig_mask.size else 0,
                        "ifi": round(float(ws.ifi_per_dim[d]), 4) if d < ws.ifi_per_dim.size else "",
                        "lag": int(ws.lag_per_dim[d]) if d < ws.lag_per_dim.size else ""})
                for area, W in ((ax, ws.weights_x), (ay, ws.weights_y)):
                    contrib = np.linalg.norm(np.atleast_2d(W), axis=1)
                    for u, c in enumerate(contrib):
                        weights.append({"animal": a.animal_id, "pair": f"{ax}-{ay}",
                                        "epoch": epoch, "area": area, "unit": u,
                                        "contrib": round(float(c), 6)})
            for ea, eb in TRANSITIONS:
                if ea in ws_by_epoch and eb in ws_by_epoch:
                    cw = runner.cross_window(ws_by_epoch[ea][0], ws_by_epoch[eb][0])
                    cross.append({"animal": a.animal_id, "pair": f"{ax}-{ay}",
                                  "transition": f"{ea}->{eb}", "k_eff": k_eff,
                                  **dataclasses.asdict(cw)})
        print(f"  animal {a.animal_id}: lp={e.lp} -> {n_rows} cells")

    _write(config.RESULTS_DIR / f"epoch_metrics{suffix}.csv", metrics)
    _write(config.RESULTS_DIR / f"epoch_dims{suffix}.csv", dims)
    _write(config.RESULTS_DIR / f"epoch_weights{suffix}.csv", weights)
    _write(config.RESULTS_DIR / f"epoch_cross{suffix}.csv",
           [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}
            for r in cross])
    _write(config.RESULTS_DIR / f"epoch_lagcurves{suffix}.csv", lagcurves)
    print(f"\nwrote epoch_metrics{suffix}.csv ({len(metrics)} cells), "
          f"epoch_dims ({len(dims)}), epoch_weights ({len(weights)}), "
          f"epoch_cross ({len(cross)}), epoch_lagcurves ({len(lagcurves)})")


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
