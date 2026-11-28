"""Unit tests for scripts/audit_exposure_and_dt.py."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_exposure_and_dt import encode_mouse_dt_controlled, exposure_matched_null_ll  # noqa: E402


def test_exposure_matched_null_Recovers_exact_rate_times_dt():
    rng = np.random.default_rng(42)
    T, B = 60, 10
    true_rate = np.linspace(1.0, 5.0, B)
    dt = rng.uniform(0.2, 2.0, size=(T, B))
    licks = rng.poisson(true_rate[None, :] * dt).astype(float)
    mask = np.ones((T, B))
    train_idx = np.arange(0, 45)
    test_idx = np.arange(45, 60)

    ll_exp = exposure_matched_null_ll(licks, dt, mask, train_idx)
    # Compare against an exposure-blind constant-count null
    mean_cnt = licks[train_idx].mean(axis=0)
    from scipy.special import gammaln
    ll_cnt = (licks * np.log(np.maximum(mean_cnt, 1e-6))[None, :] - mean_cnt[None, :] - gammaln(licks + 1.0))
    assert ll_exp[test_idx].mean() > ll_cnt[test_idx].mean() + 0.15


def test_encode_mouse_dt_controlled_rejects_pure_dwell_time_neuron():
    rng = np.random.default_rng(11)
    T, B = 80, 20
    vel = rng.uniform(10.0, 40.0, size=(T, B))
    dt = 5.0 / vel
    licks = rng.poisson(1.5 * dt).astype(float)
    # RPE correlates with dt (as in actor RPE = r - c*lick - rho*dt + ...), plus its own genuine signal
    genuine_rpe = rng.standard_normal((T, B))
    rpe = -0.8 * dt + 0.6 * genuine_rpe
    value = rng.standard_normal((T, B))
    precision = rng.standard_normal((T, B))
    mask = np.ones((T, B))

    # Neuron 0 is driven purely by dwell-time dt (1/v); Neuron 1 is driven by genuine RPE
    n0 = (dt - dt.mean()) / dt.std() + 0.3 * rng.standard_normal((T, B))
    n1 = (rpe - rpe.mean()) / rpe.std() + 0.3 * rng.standard_normal((T, B))
    fr = np.stack([n0, n1], axis=-1)

    res = encode_mouse_dt_controlled(
        fr, dict(value=value, rpe=rpe, precision=precision),
        licks, vel, dt, mask, n_shuffle=100, seed=3
    )
    # Neuron 0 (pure dt=1/v) must NOT be called significant for RPE once dt is in the nuisance set
    assert res["beh_spatial_dt"]["pval"]["rpe"][0] >= 0.05
    # Neuron 1 (true RPE) MUST be called significant for RPE
    assert res["beh_spatial_dt"]["pval"]["rpe"][1] < 0.05
