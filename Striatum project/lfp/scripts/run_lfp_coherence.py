"""Coherence between areas, per band, along the corridor and across learning.

For every animal, every area pair -- within a probe and, where both probes were
recorded, across probes -- both references (vertical bipolar and monopolar), the
three learning epochs, and ten 25 cm corridor windows: magnitude-squared
coherence and imaginary coherency per band, each with its shuffled-trial floor
(``striatum_lfp.coherence``). Descriptive: one row per animal and cell, no tests.

Trials and epochs come from ``striatum_lfp.trials`` (good, engaged, covered;
Naive / Intermediate / Expert, ten trials each, so the small-sample bias of
coherence is the same in every epoch). Signals come from ``area_signals``
(notched, reference site excluded). A window is cut from each probe with that
probe's OWN bin timings, so cross-probe windows are aligned through the VR
frames both probes stamp -- the control probe-2 clocks drift up to 159 ms from
probe 1's. A trial whose window is shorter than MIN_WINDOW_MS is left out of
that window; a cell needs MIN_TRIALS.

Run from ``Striatum project/lfp``::

    /opt/anaconda3/bin/python scripts/run_lfp_coherence.py --cohort task

Writes ``results/lfp_coherence_<cohort>.csv``.
"""

from __future__ import annotations

import argparse
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from striatum_lfp import (  # noqa: E402
    analysis, area_signals, bandpower, coherence, config, results_io, trials,
)

BANDS = {b: bandpower.ANALYSIS_BANDS[b] for b in ("theta", "beta", "low_gamma", "high_gamma")}
BINS_PER_WINDOW = 5                         # 5 x 5 cm = 25 cm, 10 windows
WINDOW_CM = BINS_PER_WINDOW * analysis.BIN_SIZE_CM
MIN_WINDOW_MS = 400                         # at least ~2 theta cycles
MIN_READ_SAMPLES = 1000
MIN_TRIALS = 8                              # of the ten in an epoch
N_SHUFFLES = 10
REFS = ("bipolar", "monopolar")


def probe_signals(z, ch):
    """``(areas, per_trial, windows)`` for one probe's cache, or ``None``."""
    chans, per_trial, _ = area_signals.read_trial_signals(z, ch, min_samples=MIN_READ_SAMPLES,
                                                          min_areas=1)
    if not chans or not per_trial:
        return None
    windows = {t: coherence.corridor_windows(z["corridor_bin_start_ms"][:, t],
                                             z["corridor_bin_stop_ms"][:, t],
                                             BINS_PER_WINDOW)
               for t in per_trial}
    return sorted(chans, key=config.AREAS.index), per_trial, windows


def segments(sig_trials, windows, trial_ids, area, ref, w):
    """``{trial: segment}`` for window ``w``; trials without it or too short are absent."""
    out = {}
    for t in trial_ids:
        if t not in sig_trials:
            continue
        win = windows[t][w]
        if win is None or win[1] - win[0] + 1 < MIN_WINDOW_MS:
            continue
        sig = sig_trials[t][(area, ref)]
        seg = sig[win[0]:win[1] + 1]
        if seg.size >= MIN_WINDOW_MS and np.all(np.isfinite(seg)):
            out[t] = seg
    return out


def run_mouse(mouse: int, cohort_name: str) -> list[dict]:
    ch = config.get_cohort(cohort_name)
    t0 = time.time()
    cache_dir = config.RESULTS_DIR / f"lfp_band_trials_{cohort_name}"
    probes = {}
    for probe in ("striatum", "visual"):
        path = cache_dir / f"{mouse}_{probe}.npz"
        if path.exists():
            got = probe_signals(np.load(path, allow_pickle=False), ch)
            if got is not None:
                probes[probe] = got
    if not probes:
        return []
    good = np.load(cache_dir / f"{mouse}_{next(iter(probes))}.npz")["good_trials"]
    epochs = trials.sessions_for(ch.name)[mouse].with_data(good).epochs()

    # Every (probe, area) this animal has, in project order; pairs within and across.
    sites = [(p, a) for p in probes for a in probes[p][0]]
    rows = []
    n_windows = bandpower.N_SPATIAL_BINS // BINS_PER_WINDOW
    for (pa, a), (pb, b) in combinations(sites, 2):
        for ref in REFS:
            for epoch, raw in epochs.items():
                if raw.size == 0:
                    continue
                for w in range(n_windows):
                    xa = segments(probes[pa][1], probes[pa][2], raw, a, ref, w)
                    yb = segments(probes[pb][1], probes[pb][2], raw, b, ref, w)
                    shared = sorted(set(xa) & set(yb))
                    if len(shared) < MIN_TRIALS:
                        continue
                    x = [xa[t] for t in shared]
                    y = [yb[t] for t in shared]
                    coh = coherence.coherency_bands(x, y, BANDS, fs=config.FS)
                    floor = coherence.shuffled_floor(x, y, BANDS, fs=config.FS,
                                                     n_shuffles=N_SHUFFLES, seed=mouse)
                    for band in BANDS:
                        m = coherence.measures(coh[band])
                        rows.append({
                            "cohort": cohort_name, "mouse_id": mouse,
                            "pair": f"{a}-{b}", "area_a": a, "area_b": b,
                            "probe_a": pa, "probe_b": pb, "cross_probe": pa != pb,
                            "reference": ref, "epoch": epoch, "window": w,
                            "position_cm": (w + 0.5) * WINDOW_CM, "band": band,
                            "n_trials": len(shared), **m,
                            "floor_msc": floor[band]["msc"],
                            "floor_abs_imag": floor[band]["abs_imag"],
                        })
    print(f"[coh] {cohort_name[:4]:<4} {mouse:>5}: probes {sorted(probes)}, "
          f"{len(sites)} sites, {len(rows):5d} rows  ({time.time() - t0:.0f}s)", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    config.add_cohort_argument(ap)
    ap.add_argument("--only", default="", help="comma-separated mouse ids")
    args = ap.parse_args()
    ch = config.get_cohort(args.cohort)
    mice = [int(m) for m in args.only.split(",")] if args.only else list(ch.mouse_ids)
    rows: list[dict] = []
    for mouse in mice:
        rows += run_mouse(mouse, args.cohort)
    results_io.write_rows(rows, config.RESULTS_DIR / f"lfp_coherence_{args.cohort}.csv",
                          tag="coh")


if __name__ == "__main__":
    main()
