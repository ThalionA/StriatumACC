"""Epoch contrasts on equal-length windows built from WHOLE trials (tom_cca sync, 2026-10-08).

Held-out CC1, the in-sample IFI and the Gini coefficients all depend on how many running
bins a window holds (tom_cca GOTCHAS 2026-09-23 / 2026-09-30: a planted rho of 0.1 reads
0.035 at 8k bins and 0.083 at 30k; the IFI is about halved in a 12k- vs a 30k-bin window).
Here the naive window holds a median 20 % more running bins than the expert one (0.71-1.22
across animal-pairs, 2026-09-18 grid), so a change between full windows carries a length
term. Each transition is therefore also compared on equal-length windows.

HOW (ported from tom_cca ``run_length_matched.py``, review C6). Windows are built exactly
as ``run_epochs.py`` builds them (``runner.iter_epoch_animals``, same flags, same suffix).
Per (animal, pair, transition) the longer window is cut to the shorter's number of running
bins by drawing whole trials in random order and trimming the last one at its end
(``subspace_window.cut_to_length``), 40 draws, with a seed per (animal, pair, transition)
so a learner's draws are identical in the learner and ``--cohort all`` runs. The trimmed
trial joins its nearest whole trial for the folds (``fold_groups``); both windows use
n_folds = min(5, fold groups of either window). The shorter window keeps all its rows and
is refitted once per fold count. Unlike tom_cca, every measure (not only the IFI) is
matched for every transition: here no transition has a structurally different window.

Full windows are refitted with the main driver's folds and asserted to reproduce
``epoch_metrics{suffix}.csv`` (4-decimal rounding there) -- run ``run_epochs.py`` with the
same flags first.

Writes results/length_matched{suffix}.csv, one row per (animal, pair, transition, window):
n_bins_full, n_bins_used, n_trials_full, n_folds_min, n_draws, speed_full, speed_used, and
<m>_full / <m>_matched for every measure in MEASURES.

Run:  python3 scripts/run_length_matched.py [the run_epochs.py flags]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_epochs import (  # noqa: E402  (one window definition for every driver)
    MIN_CELL_BINS,
    SAT,
    TRANSITIONS,
    K,
    config_from_args,
    iter_animals,
    parse_args,
)

from striatum_tcca import config, runner  # noqa: E402
from striatum_tcca import subspace_window as sw  # noqa: E402

N_DRAWS = 40
MEASURES = ("cc1", "ifi", "gini_x", "gini_y", "gini_x_conn", "gini_y_conn",
            "gini_pearson_x", "gini_pearson_y")


def readout(ws: sw.WindowSubspace) -> dict[str, float]:
    return {"cc1": float(ws.cc[0]), "ifi": float(ws.ifi),
            "gini_x": ws.gini_x, "gini_y": ws.gini_y,
            "gini_x_conn": ws.gini_x_conn, "gini_y_conn": ws.gini_y_conn,
            "gini_pearson_x": ws.gini_pearson_x, "gini_pearson_y": ws.gini_pearson_y}


def main():
    args = parse_args()
    cfg, suffix, pairs, max_lag = config_from_args(args)
    t_start = time.time()
    rows, full_rows = [], []
    for ae in iter_animals(args, cfg):
        t0 = time.time()
        aid = int(ae.animal.animal_id)
        win = {ep: np.flatnonzero(np.isin(ae.trial_ids, tr)) for ep, tr in ae.epochs.items()}

        for ax, ay in pairs:
            if ax not in ae.present or ay not in ae.present:
                continue

            def fit(r, groups, n_folds, ax=ax, ay=ay, ae=ae):
                X, Y, Z = runner.cell_inputs(ae.present, ax, ay, r, not args.no_partial)
                return readout(sw.window_subspace(
                    X, Y, groups, Z=Z, k=K, max_lag=max_lag, n_shuffles=0,
                    n_folds=int(n_folds), seed=cfg.cv_seed,
                    pos=ae.pos[r] if args.pos_resid else None))

            full = {}
            for ep, r in win.items():
                if r.size < MIN_CELL_BINS:
                    continue
                f = fit(r, ae.trial_ids[r], cfg.n_folds)
                if not np.isfinite(f["cc1"]) or f["cc1"] >= SAT:      # as run_epochs drops it
                    continue
                full[ep] = f
                full_rows.append({"animal": aid, "pair": f"{ax}-{ay}", "epoch": ep, **f})

            for ti, (wa, wb) in enumerate(TRANSITIONS):
                if wa not in full or wb not in full:
                    continue
                n = {w: win[w].size for w in (wa, wb)}
                short, long_ = (wa, wb) if n[wa] <= n[wb] else (wb, wa)
                r_s, r_l = win[short], win[long_]
                g_s, g_l = ae.trial_ids[r_s], ae.trial_ids[r_l]
                rng = np.random.default_rng([0, aid, config.PAIRS.index((ax, ay)), ti])
                acc = {w: {m: [] for m in MEASURES} for w in (short, long_)}
                short_fits, folds, speed_used = {}, [], []
                for _ in range(N_DRAWS):
                    c = sw.cut_to_length(r_l, g_l, n[short], rng)
                    g_c = sw.fold_groups(ae.trial_ids[c], g_l)
                    nf = int(min(cfg.n_folds, np.unique(g_c).size, np.unique(g_s).size))
                    if nf not in short_fits:
                        short_fits[nf] = fit(r_s, g_s, nf)
                    f_l = fit(c, g_c, nf)
                    for m in MEASURES:
                        acc[long_][m].append(f_l[m])
                        acc[short][m].append(short_fits[nf][m])
                    folds.append(nf)
                    speed_used.append(float(ae.vel[c].mean()))
                for w in (wa, wb):
                    is_long = w == long_
                    row = {"animal": aid, "role": ae.entry.role, "pair": f"{ax}-{ay}",
                           "transition": f"{wa}->{wb}", "window": w,
                           "n_bins_full": int(n[w]), "n_bins_used": int(n[short]),
                           "n_trials_full": int(np.unique(ae.trial_ids[win[w]]).size),
                           "n_folds_min": int(min(folds)),
                           "n_draws": N_DRAWS if is_long else 1,
                           "speed_full": round(float(ae.vel[win[w]].mean()), 3),
                           "speed_used": round(float(np.mean(speed_used)) if is_long
                                               else float(ae.vel[r_s].mean()), 3)}
                    for m in MEASURES:
                        row[f"{m}_full"] = full[w][m]
                        row[f"{m}_matched"] = float(np.nanmean(acc[w][m]))
                    rows.append(row)
        print(f"  animal {aid} ({ae.entry.role}): {time.time() - t0:.0f} s", flush=True)

    # the full windows must reproduce the main driver's table (4-decimal rounding there)
    pub = pd.read_csv(config.RESULTS_DIR / f"epoch_metrics{suffix}.csv").set_index(
        ["animal", "pair", "epoch"])
    F = pd.DataFrame(full_rows).set_index(["animal", "pair", "epoch"])
    assert F.index.equals(F.index.intersection(pub.index)) and len(F) == len(pub), \
        f"cells differ from epoch_metrics{suffix}.csv: {len(F)} refitted vs {len(pub)} published"
    for m in MEASURES:
        worst = float((F[m] - pub.loc[F.index, m]).abs().max())
        print(f"  {m}: max |full - epoch_metrics| = {worst:.1e} on {len(F)} fits")
        assert worst < 1e-4 + 1e-9, f"full-window {m} does not reproduce epoch_metrics{suffix}.csv"
    out = config.RESULTS_DIR / f"length_matched{suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out.name} ({len(rows)} rows) in {time.time() - t_start:.0f} s")



if __name__ == "__main__":
    main()
