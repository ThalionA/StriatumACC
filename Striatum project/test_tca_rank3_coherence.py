"""Unit tests for analyze_tca_rank3_coherence.py (known-answer synthetic checks)."""
import numpy as np
import pandas as pd

from analyze_tca_rank3_coherence import bh_fdr, find_lp_and_dp, loo_poisson_ablation, per_mouse_area_table


def test_bh_fdr_monotonic_and_preserves_nan():
    p = np.array([0.001, 0.01, np.nan, 0.04, 0.50])
    q = bh_fdr(p)
    assert np.isnan(q[2])
    assert q[0] < q[1] < q[3] < q[4]
    assert np.allclose(q[[0, 1, 3, 4]], [0.004, 0.02, 0.05333333, 0.5])


def test_find_lp_and_dp_clips_at_disengagement():
    z = np.zeros(50)
    z[20:30] = -2.5  # LP at 1-based trial 21
    lp, n_eng = find_lp_and_dp(z, cp_val=40)
    assert lp == 21.0 and n_eng == 40
    # If DP happens before the learning window at trial 18, LP is NaN
    lp_early_dp, n_eng2 = find_lp_and_dp(z, cp_val=18)
    assert np.isnan(lp_early_dp) and n_eng2 == 18


def test_loo_poisson_ablation_identifies_informative_ensemble():
    rng = np.random.default_rng(7)
    n_bins, n_trials = 20, 15
    bins = np.arange(n_bins)
    # 10 informative place-tuned units in ensemble 1; 10 pure-noise units in ensemble 2
    place_templates = np.array([0.5 + 8.0 * np.exp(-0.5 * ((bins - (i * 2)) / 1.5) ** 2) for i in range(10)])
    e1 = rng.poisson(place_templates[:, :, None], size=(10, n_bins, n_trials)).astype(float)
    e2 = rng.poisson(2.0, size=(10, n_bins, n_trials)).astype(float)
    tensor = np.concatenate([e1, e2], axis=0)
    assignments = np.array([1] * 10 + [2] * 10)

    res = loo_poisson_ablation(tensor, assignments)
    # Knocking out informative ensemble 1 increases decoding error substantially;
    # knocking out noise ensemble 2 does not hurt.
    assert res["ko_C1_delta_cm"] > 10.0
    assert res["ko_C2_delta_cm"] < 2.0
    assert res["only_C1_err_cm"] < res["only_C2_err_cm"]


def test_per_mouse_area_table_aggregates_at_mouse_level():
    rows = []
    # Mouse 1 has 10 units in DMS with weight 1.0; Mouse 2 has 2 units in DMS with weight 4.0.
    # Unit-pooled mean would be (10*1 + 2*4)/12 = 1.5, whereas animal-level mean is (1.0 + 4.0)/2 = 2.5.
    idx = 1
    for m, n_u, val in [(1, 10, 1.0), (2, 2, 4.0)]:
        for _ in range(n_u):
            for c in (1, 2, 3):
                rows.append({"variant": "task", "component": c, "mode": "neuron",
                             "index": idx, "value": val if c == 1 else 0.1, "area": "DMS", "mouse": m})
            idx += 1
    for c in (1, 2, 3):
        for b in range(1, 31):
            rows.append({"variant": "task", "component": c, "mode": "spatial",
                         "index": b, "value": 1.0 if (c == 3 and b == 19) else 0.2, "area": "", "mouse": np.nan})
            rows.append({"variant": "task", "component": c, "mode": "trial",
                         "index": b, "value": b / 30.0 if c == 2 else (1.0 - b / 30.0), "area": "", "mouse": np.nan})
    # Also add dummy rows for other variants so loop runs
    df = pd.DataFrame(rows)
    for v in ("task_unbalanced", "control", "control_unbalanced"):
        d2 = df.copy()
        d2["variant"] = v
        df = pd.concat([df, d2], ignore_index=True)

    out = per_mouse_area_table(df)
    dms_c1 = out[(out.variant == "task") & (out.component == 1) & (out.area == "DMS")].iloc[0]
    assert dms_c1["n_mice"] == 2
    assert dms_c1["total_units"] == 12
    assert abs(dms_c1["mouse_mean_weight"] - 2.5) < 1e-9
