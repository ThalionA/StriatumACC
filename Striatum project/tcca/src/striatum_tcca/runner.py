"""Shared per-cohort fitting for the continuous-regime drivers (epochs, engagement).

The report's temporal pipeline fits, per (animal, area-pair, window), the full
``subspace_window`` readout on the **running, in-corridor** time bins of that
window, partialling out every other simultaneously recorded area (Z). This module
holds the reusable pieces so ``run_epochs`` (naive/intermediate/expert) and
``run_engagement`` (engaged vs disengaged) share identical fitting logic.

All inputs are the z-scored, run-masked per-area activity; the windowing differs
between drivers (epoch trial-windows vs engagement periods).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from . import config, dataio, membership, subspace, subspace_window


# ---------------------------------------------------------------------------
# per-area activity on the running, in-corridor timeline
# ---------------------------------------------------------------------------
def build_present(streams: dataio.TemporalStreams, run: np.ndarray, animal, cfg,
                  ref_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Z-scored, run-masked activity for every area with >= min_units.

    ``run`` is the in-trial running mask over the full timeline. Each kept area's
    activity is z-scored over ``ref_mask`` (defaults to ``run`` -- the engaged
    running reference, report Section 2.2) then restricted to the running bins.
    Returns ``{area: (n_run_bins, n_units_kept)}``.
    """
    if ref_mask is None:
        ref_mask = run
    present: dict[str, np.ndarray] = {}
    for area in config.AREAS:
        idx = dataio.select_units(animal, area, cfg)
        if len(idx) < cfg.min_units:
            continue
        spikes = streams.spikes[:, idx]
        if cfg.zscore_units:
            spikes = dataio.zscore_over_reference(spikes, ref_mask)
        present[area] = spikes[run]
    return present


def cell_inputs(present: dict[str, np.ndarray], ax: str, ay: str, rows,
                partial_z: bool = True):
    """``(X, Y, Z)`` for one (pair, rows) cell; ``rows`` is a mask or row indices.

    Z = every other present area concatenated (partial CCA control, report 2.4),
    or None with ``partial_z=False`` (plain CCA).
    """
    others = [present[z][rows] for z in present if z not in (ax, ay)]
    Z = np.concatenate(others, axis=1) if (others and partial_z) else None
    return present[ax][rows], present[ay][rows], Z


def fit_window(present: dict[str, np.ndarray], trial_ids_run: np.ndarray,
               ax: str, ay: str, trials_in_window: np.ndarray, cfg, *,
               k: int, max_lag: int, n_shuffles: int, n_folds: int,
               min_cell_bins: int,
               partial_z: bool = True,
               pos: np.ndarray | None = None) -> subspace_window.WindowSubspace | None:
    """Fit ``subspace_window`` for one (pair, window) cell, or None if too sparse.

    ``partial_z=False`` runs plain CCA (no partialling) — the shared-drive
    contrast: plain minus partial isolates what the other areas' common input
    contributes to the pair's apparent coupling. ``pos`` (the running timeline's
    corridor fraction) removes each unit's position-locked mean inside the fit
    (``window_subspace(pos=...)``); None keeps the raw activity.
    """
    if ax not in present or ay not in present:
        return None
    mask = np.isin(trial_ids_run, trials_in_window)
    if int(mask.sum()) < min_cell_bins:
        return None
    X, Y, Z = cell_inputs(present, ax, ay, mask, partial_z)
    return subspace_window.window_subspace(
        X, Y, trial_ids_run[mask], Z=Z, k=k, max_lag=max_lag,
        n_shuffles=n_shuffles, n_folds=n_folds, seed=cfg.cv_seed,
        pos=pos[mask] if pos is not None else None,
    )


# ---------------------------------------------------------------------------
# one animal's running timeline + learning-epoch windows (shared by the drivers)
# ---------------------------------------------------------------------------
@dataclass
class AnimalEpochs:
    """One animal's running, in-corridor timeline and its learning-epoch windows."""

    animal: dataio.Animal
    entry: dataio.CohortEntry
    present: dict[str, np.ndarray]     # area -> (n_run, n_units), z-scored
    trial_ids: np.ndarray              # (n_run,) traversal id per running bin
    pos: np.ndarray                    # (n_run,) corridor fraction
    vel: np.ndarray                    # (n_run,) cm/s
    epochs: dict[str, np.ndarray]      # epoch -> the window's traversal ids


def iter_epoch_animals(group: str, cfg, *, cohort: str = "learners",
                       yoked_lp: int = 0, limit: int = 0,
                       log: Callable[[str], None] = print) -> Iterator[AnimalEpochs]:
    """Yield every animal whose three epoch windows fit, as ``run_epochs`` fits them.

    ``cohort="all"`` keeps the non-learners, whose epochs sit at the learners' mean
    learning point (``classify_cohort``): a matched TIME window, not a matched level
    of performance. ``yoked_lp`` imposes one learning point on every animal (the
    control-group convention; every animal then counts as a learner).
    """
    animals = dataio.load_animals(group=group)
    entries, _ = dataio.classify_cohort(animals, cfg)
    if yoked_lp:
        entries = {aid: dataclasses.replace(e, lp=yoked_lp, role="learner")
                   for aid, e in entries.items()}
    keep = [a for a in animals
            if cohort == "all" or entries[a.animal_id].role == "learner"]
    if limit:
        keep = keep[:limit]
    for a in keep:
        e = entries[a.animal_id]
        streams = dataio.load_temporal_streams(a, cfg, period="engaged")
        run = dataio.running_mask(streams, cfg)
        trial_ids = streams.trial_idx[run]
        uniq = np.unique(trial_ids)
        ew = dataio.epoch_windows(int(e.lp), uniq.size, cfg)
        if ew is None:
            log(f"  animal {a.animal_id}: lp={e.lp}, {uniq.size} run-trials -> "
                f"epochs don't fit (skip)")
            continue
        epochs = {ep: uniq[ix[(ix >= 0) & (ix < uniq.size)]] for ep, ix in ew.items()}
        yield AnimalEpochs(a, e, build_present(streams, run, a, cfg), trial_ids,
                           streams.pos[run], streams.vel[run], epochs)


# ---------------------------------------------------------------------------
# cross-window subspace comparison (rotation + membership turnover)
# ---------------------------------------------------------------------------
def _max_angle(wa: np.ndarray, wb: np.ndarray, d_use: int) -> float:
    """Max principal angle (deg) between the top-``d_use`` columns of two weight sets."""
    d = int(min(d_use, wa.shape[1], wb.shape[1]))
    if d < 1:
        return float("nan")
    qa, _ = np.linalg.qr(wa[:, :d])
    qb, _ = np.linalg.qr(wb[:, :d])
    return float(np.degrees(np.nanmax(subspace.principal_angles(qa, qb))))


@dataclass
class CrossWindow:
    rot_x_cc1: float          # CC1 (dominant-dim) cross-window rotation, X side
    rot_y_cc1: float
    floor_x_cc1: float        # within-window split-half CC1 floor (mean of the two windows)
    floor_y_cc1: float
    rot_x_top3: float         # top-3 subspace rotation
    rot_y_top3: float
    jaccard_x: float          # member-set turnover
    jaccard_y: float


def cross_window(wa: subspace_window.WindowSubspace,
                 wb: subspace_window.WindowSubspace) -> CrossWindow:
    """Rotation (CC1 + top-3) and membership Jaccard between two windows' fits.

    A rotation counts as reorientation only if it exceeds the within-window
    split-half floor (averaged across the two windows); the driver records both.
    """
    return CrossWindow(
        rot_x_cc1=_max_angle(wa.weights_x, wb.weights_x, 1),
        rot_y_cc1=_max_angle(wa.weights_y, wb.weights_y, 1),
        floor_x_cc1=float(np.nanmean([wa.split_half_x_cc1, wb.split_half_x_cc1])),
        floor_y_cc1=float(np.nanmean([wa.split_half_y_cc1, wb.split_half_y_cc1])),
        rot_x_top3=_max_angle(wa.weights_x, wb.weights_x, 3),
        rot_y_top3=_max_angle(wa.weights_y, wb.weights_y, 3),
        jaccard_x=membership.jaccard(wa.member_x, wb.member_x),
        jaccard_y=membership.jaccard(wa.member_y, wb.member_y),
    )
