"""Coherence between two areas' signals, per band, from trial-averaged cross-spectra.

For a set of trial segments (one per trial, same stretch of corridor in both
areas) each pair is trimmed to a common length, demeaned, Hann-tapered and
Fourier-transformed on one shared frequency grid. The cross- and auto-spectra
are averaged over trials and then over the band's frequencies, giving one
complex coherency per band:

    C = sum_f <X conj(Y)> / sqrt(sum_f <|X|^2> * sum_f <|Y|^2>)

* ``msc = |C|^2`` -- magnitude-squared coherence. On one shank it is dominated by
  the shared, zero-lag field (volume conduction).
* ``imag = Im C`` -- the part a zero-lag mixture cannot produce. Positive when the
  second signal lags the first (``y(t) = x(t - d)`` gives ``X conj(Y) ~ e^{+i w d}``).

Both are biased upward at small trial counts, so only count-matched sets are
compared, and :func:`shuffled_floor` gives the value with the trial pairing
broken -- what "no coupling" looks like at that count.
"""

from __future__ import annotations

import numpy as np

from .config import FS

MIN_NFFT = 1024


def _spectra(x_segs, y_segs, fs: float):
    pairs = []
    for x, y in zip(x_segs, y_segs):
        n = min(len(x), len(y))
        if n < 2:
            continue
        pairs.append((np.asarray(x[:n], float), np.asarray(y[:n], float)))
    if not pairs:
        raise ValueError("no usable segment pairs")
    longest = max(len(x) for x, _ in pairs)
    nfft = max(MIN_NFFT, 1 << int(np.ceil(np.log2(longest))))
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    sxy = np.zeros(freqs.size, complex)
    sxx = np.zeros(freqs.size)
    syy = np.zeros(freqs.size)
    for x, y in pairs:
        w = np.hanning(len(x))
        norm = np.sum(w ** 2)
        fx = np.fft.rfft((x - x.mean()) * w, nfft)
        fy = np.fft.rfft((y - y.mean()) * w, nfft)
        sxy += fx * np.conj(fy) / norm
        sxx += np.abs(fx) ** 2 / norm
        syy += np.abs(fy) ** 2 / norm
    return freqs, sxy, sxx, syy


def _coherency_from_spectra(freqs, sxy, sxx, syy, band) -> complex:
    sel = (freqs >= band[0]) & (freqs <= band[1])
    denom = np.sqrt(sxx[sel].sum() * syy[sel].sum())
    return complex(sxy[sel].sum() / denom) if denom > 0 else complex(np.nan, np.nan)


def coherency_bands(x_segs, y_segs, bands: dict, *, fs: float = FS) -> dict:
    """``{band: complex coherency}`` from ONE set of trial-averaged spectra."""
    spectra = _spectra(x_segs, y_segs, fs)
    return {name: _coherency_from_spectra(*spectra, edges) for name, edges in bands.items()}


def band_coherency(x_segs, y_segs, band: tuple[float, float], *, fs: float = FS) -> complex:
    """Complex coherency of two sets of paired trial segments, pooled over ``band``."""
    return coherency_bands(x_segs, y_segs, {"b": band}, fs=fs)["b"]


def measures(c: complex) -> dict:
    """``msc``, signed ``imag`` and ``abs_imag`` from one complex coherency."""
    return {"msc": float(abs(c) ** 2), "imag": float(c.imag), "abs_imag": float(abs(c.imag))}


def shuffled_floor(x_segs, y_segs, bands: dict, *, fs: float = FS, n_shuffles: int = 20,
                   seed: int = 0) -> dict:
    """``{band: {msc, abs_imag}}`` averaged over re-pairings where no y meets its own x.

    Each trial keeps its own spectrum; only the trial-by-trial pairing is gone.
    Segments are trimmed pairwise, so trials of different length still pair.
    """
    n = len(x_segs)
    if n < 2:
        return {b: {"msc": np.nan, "abs_imag": np.nan} for b in bands}
    rng = np.random.default_rng(seed)
    acc = {b: {"msc": [], "abs_imag": []} for b in bands}
    for _ in range(n_shuffles):
        while True:
            order = rng.permutation(n)
            if np.all(order != np.arange(n)):
                break
        got = coherency_bands(x_segs, [y_segs[k] for k in order], bands, fs=fs)
        for b, c in got.items():
            m = measures(c)
            acc[b]["msc"].append(m["msc"])
            acc[b]["abs_imag"].append(m["abs_imag"])
    return {b: {k: float(np.mean(v)) for k, v in d.items()} for b, d in acc.items()}


def corridor_windows(bin_start_ms, bin_stop_ms, bins_per_window: int = 5):
    """``[(lo_ms, hi_ms) | None]`` per corridor window for one trial.

    ``bin_start_ms`` / ``bin_stop_ms`` are the cube's per-bin first and last VR-frame
    times (ms after corridor onset; -1 = bin absent). A window spans
    ``bins_per_window`` consecutive bins and exists only if all of them do.
    """
    start = np.asarray(bin_start_ms)
    stop = np.asarray(bin_stop_ms)
    out = []
    for w in range(start.size // bins_per_window):
        sl = slice(w * bins_per_window, (w + 1) * bins_per_window)
        if np.any(start[sl] < 0):
            out.append(None)
            continue
        out.append((int(start[sl].min()), int(stop[sl].max())))
    return out
