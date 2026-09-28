"""Coherence between area signals, per band, from trial-averaged cross-spectra.

Known answers on synthetic trials: identical signals, a shared zero-lag source
(what volume conduction looks like), a genuinely lagged relation, and
independent noise. Plus the corridor-window cutting and the shuffled-trial floor.
"""

import numpy as np
import pytest

from striatum_lfp import coherence

FS = 1000
THETA = (4.0, 8.0)


def _trials(n=20, length=900, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(length) for _ in range(n)], rng


def test_identical_signals_are_fully_coherent_with_no_imaginary_part():
    x, _ = _trials()
    c = coherence.band_coherency(x, x, THETA, fs=FS)
    assert abs(c) == pytest.approx(1.0)
    assert c.imag == pytest.approx(0.0, abs=1e-12)


def test_a_shared_zero_lag_source_is_coherent_but_not_imaginary():
    """Volume conduction: one source, seen instantly by both areas."""
    src, rng = _trials(seed=1)
    x = [s + 0.5 * rng.standard_normal(s.size) for s in src]
    y = [s + 0.5 * rng.standard_normal(s.size) for s in src]
    c = coherence.band_coherency(x, y, THETA, fs=FS)
    assert abs(c) ** 2 > 0.6
    assert abs(c.imag) < 0.05


def test_a_lag_shows_up_in_the_imaginary_part_with_a_fixed_sign():
    """y is x delayed by 40 ms (about a quarter theta cycle): y lags x -> Im > 0."""
    rng = np.random.default_rng(2)
    t = np.arange(1000) / FS
    x, y = [], []
    for _ in range(30):
        phase = rng.uniform(0, 2 * np.pi)
        x.append(np.sin(2 * np.pi * 6 * t + phase) + 0.3 * rng.standard_normal(t.size))
        y.append(np.sin(2 * np.pi * 6 * (t - 0.040) + phase) + 0.3 * rng.standard_normal(t.size))
    c = coherence.band_coherency(x, y, THETA, fs=FS)
    assert c.imag > 0.5
    c_rev = coherence.band_coherency(y, x, THETA, fs=FS)
    assert c_rev.imag == pytest.approx(-c.imag)


def test_independent_noise_leaves_only_the_small_sample_floor():
    x, rng = _trials(n=10, seed=3)
    y = [rng.standard_normal(s.size) for s in x]
    c = coherence.band_coherency(x, y, THETA, fs=FS)
    assert abs(c) ** 2 < 0.3


def test_segments_of_unequal_length_are_trimmed_pairwise():
    rng = np.random.default_rng(4)
    x = [rng.standard_normal(900), rng.standard_normal(700)]
    y = [x[0][:898].copy(), x[1].copy()]           # 898 vs 900 samples; 700 vs 700
    c = coherence.band_coherency(x, y, THETA, fs=FS)
    assert abs(c) == pytest.approx(1.0, abs=1e-6)


def test_shuffled_floor_breaks_trial_pairing_but_keeps_trial_statistics():
    src, rng = _trials(seed=5)
    x = [s + 0.3 * rng.standard_normal(s.size) for s in src]
    y = [s + 0.3 * rng.standard_normal(s.size) for s in src]
    real = coherence.band_coherency(x, y, THETA, fs=FS)
    floor = coherence.shuffled_floor(x, y, {"theta": THETA}, fs=FS, n_shuffles=10, seed=0)
    assert abs(real) ** 2 > 0.8
    assert floor["theta"]["msc"] < 0.3
    assert set(floor["theta"]) == {"msc", "abs_imag"}


def test_all_bands_from_one_set_of_spectra_match_band_by_band():
    x, rng = _trials(seed=6)
    y = [s + rng.standard_normal(s.size) for s in x]
    bands = {"theta": THETA, "beta": (15.0, 30.0)}
    together = coherence.coherency_bands(x, y, bands, fs=FS)
    for name, edges in bands.items():
        assert together[name] == pytest.approx(coherence.band_coherency(x, y, edges, fs=FS))


def test_corridor_windows_group_five_bins_and_need_all_of_them():
    start = np.arange(50) * 150
    stop = start + 140
    start[7] = stop[7] = -1                      # bin 7 absent -> window 1 unusable
    wins = coherence.corridor_windows(start, stop, bins_per_window=5)
    assert len(wins) == 10
    assert wins[0] == (0, 4 * 150 + 140)
    assert wins[1] is None
    assert wins[9] == (45 * 150, 49 * 150 + 140)


def test_measures_from_a_coherency():
    m = coherence.measures(0.6 + 0.3j)
    assert m["msc"] == pytest.approx(0.45)
    assert m["imag"] == pytest.approx(0.3) and m["abs_imag"] == pytest.approx(0.3)
