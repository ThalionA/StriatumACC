"""Unit tests for run_integrative_extensions.py (cards x1 & x2)."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_integrative_extensions import cross_area_residual_cc1, map_cell_type, window_spatial_reliability  # noqa: E402


def test_map_cell_type_separates_striatal_and_cortical():
    # Striatal areas use MSN/FSN/TAN/UIN
    assert map_cell_type("DMS", 1) == "MSN"
    assert map_cell_type("DLS", 2) == "FSN"
    assert map_cell_type("DMS", 3) == "TAN"
    # Cortical/hippocampal areas never get MSN/TAN labels
    assert map_cell_type("ACC", 1) == "RS"
    assert map_cell_type("ACC", 2) == "FS"
    assert map_cell_type("V1", 1) == "RS"
    assert map_cell_type("CA1", 2) == "FS"


def test_window_spatial_reliability_and_cross_area_cc1():
    rng = np.random.default_rng(99)
    T, B = 10, 30
    # 5 tuned units + 5 pure-noise units
    template = np.sin(np.linspace(0, 2 * np.pi, B))[None, :, None]
    tuned = np.repeat(template, T, axis=0) * np.ones((1, 1, 5)) + 0.1 * rng.standard_normal((T, B, 5))
    noisy = rng.standard_normal((T, B, 5))
    fr = np.concatenate([tuned, noisy], axis=2)

    rel = window_spatial_reliability(fr, n_bins=B)
    assert rel.shape == (10,)
    assert np.mean(rel[:5]) > 0.85
    assert abs(np.mean(rel[5:])) < 0.15

    # Coupled residual signal between area A (0..5) and area B (5..10)
    shared = rng.standard_normal((T, B, 1))
    fr_coupled = 0.2 * rng.standard_normal((T, B, 10)) + shared
    mask_a = np.arange(10) < 5
    mask_b = np.arange(10) >= 5
    cc1 = cross_area_residual_cc1(fr_coupled, mask_a, mask_b, n_bins=B)
    assert cc1 > 0.7
