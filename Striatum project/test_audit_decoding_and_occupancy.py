"""Unit tests for audit_decoding_and_occupancy.py (cards a2 & d1)."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from audit_decoding_and_occupancy import epoch_slices_0based, find_lp_and_dp, loo_template_decode_epoch  # noqa: E402


def test_epoch_slices_overlap_guard():
    # Mouse 823 has LP = 14 (1-based) -> Naive is 0..9, Intermediate is 3..12 (7 overlapping trials)
    naive, inter, expert, has_ov = epoch_slices_0based(14.0, 100, w=10, disallow_overlap=False)
    assert has_ov is True
    assert len(np.intersect1d(naive, inter)) == 7

    naive2, inter2, expert2, has_ov2 = epoch_slices_0based(14.0, 100, w=10, disallow_overlap=True)
    assert has_ov2 is True
    assert len(np.intersect1d(naive2, inter2)) == 0
    assert list(inter2) == [10, 11, 12]


def test_within_epoch_decoder_removes_global_template_pull():
    rng = np.random.default_rng(123)
    # 30 trials (0..9 Naive, 10..29 Expert), 20 bins, 30 units
    # Suppose Naive and Expert have equally sharp spatial tuning (identical SNR),
    # ONLY their tuning curves are shifted/remapped between Naive and Expert.
    # A session-global template (dominated 2:1 by Expert trials 10..29) will artificially
    # make Naive look much worse than Expert, whereas within-epoch LOO decoding sees equal accuracy!
    B, U = 20, 30
    centers_naive = rng.uniform(0, B, size=U)
    centers_expert = rng.uniform(0, B, size=U)
    x_grid = np.arange(B)[:, None]
    tmpl_naive = np.exp(-0.5 * ((x_grid - centers_naive[None, :]) / 2.0) ** 2)
    tmpl_expert = np.exp(-0.5 * ((x_grid - centers_expert[None, :]) / 2.0) ** 2)

    fr = np.zeros((30, B, U))
    for t in range(10):
        fr[t] = tmpl_naive + 0.25 * rng.standard_normal((B, U))
    for t in range(10, 30):
        fr[t] = tmpl_expert + 0.25 * rng.standard_normal((B, U))

    naive_idx = np.arange(0, 10)
    expert_idx = np.arange(20, 30)

    g_err_n, _ = loo_template_decode_epoch(fr, naive_idx, mode="session_global", n_bins=B)
    g_err_e, _ = loo_template_decode_epoch(fr, expert_idx, mode="session_global", n_bins=B)
    w_err_n, _ = loo_template_decode_epoch(fr, naive_idx, mode="within_epoch", n_bins=B)
    w_err_e, _ = loo_template_decode_epoch(fr, expert_idx, mode="within_epoch", n_bins=B)

    # Under session-global template, Naive error is artificially inflated vs Expert
    assert g_err_n > g_err_e + 0.08
    # Under within-epoch template, Naive and Expert both decode accurately (< 0.05)
    assert w_err_n < 0.05
    assert w_err_e < 0.05
