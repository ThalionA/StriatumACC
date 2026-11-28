"""Unit tests for the Dynamic IRL / Multi-Memory Hybrid model (run_dirl_hybrid_bridge.py)."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts"))

from run_dirl_hybrid_bridge import build_spatial_goal_maps, infer_dirl_trajectory  # noqa: E402


def test_goal_maps_geometry():
    G = build_spatial_goal_maps(50)
    assert G.shape == (50, 3)
    # Map 0 (explore) peaks in early corridor (0..15)
    assert np.argmax(G[:, 0]) < 10
    # Map 1 (landmark anticipatory) peaks between landmark (bin 16) and RZ entry (bin 25)
    assert 15 <= np.argmax(G[:, 1]) <= 25
    # Map 2 (reward consummatory) peaks inside RZ (bins 25..33)
    assert 25 <= np.argmax(G[:, 2]) <= 33


def test_infer_dirl_recovers_synthetic_goal_shift():
    rng = np.random.default_rng(7)
    T, B = 60, 50
    G = build_spatial_goal_maps(B)
    # True trajectory: exploratory weight drops from +1.2 to -0.8; landmark weight rises from -0.6 to +1.4
    u_true = np.zeros((T, 3))
    u_true[:, 0] = np.linspace(1.2, -0.8, T)
    u_true[:, 1] = np.linspace(-0.6, 1.4, T)
    u_true[:, 2] = 0.5
    logv = np.full((T, B), 3.2)
    dt = 5.0 / np.exp(logv)
    rate = np.exp(-0.5 + u_true @ G.T) * dt
    licks = rng.poisson(rate).astype(float)
    mask = np.ones((T, B), dtype=float)

    out = infer_dirl_trajectory(licks, logv, mask, lam_rw=15.0)
    U_hat = out["U"]
    assert U_hat.shape == (T, 3)
    # Check correlation with true time-varying goal weights
    r0 = np.corrcoef(u_true[:, 0], U_hat[:, 0])[0, 1]
    r1 = np.corrcoef(u_true[:, 1], U_hat[:, 1])[0, 1]
    assert r0 > 0.85
    assert r1 > 0.85
