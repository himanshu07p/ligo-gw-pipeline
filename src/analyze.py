"""
src/analyze.py
~~~~~~~~~~~~~~
Post-conditioning astrophysical diagnostics: peak whitened SNR and
inter-detector cross-correlation arrival-time lag.
"""

import numpy as np
from scipy import signal as ss
from gwpy.timeseries import TimeSeries


def compute_peak_snr(
    conditioned_strain: TimeSeries,
    gps_center: float,
    window_s: float = 0.5,
) -> float:
    """Return peak whitened amplitude (in sigma) around ``gps_center``."""
    half = window_s / 2.0
    t_min = float(conditioned_strain.t0.value)
    t_max = t_min + float(conditioned_strain.duration.value)
    crop = conditioned_strain.crop(
        max(t_min, gps_center - half),
        min(t_max, gps_center + half),
    )
    return float(np.max(np.abs(crop.value)))


def compute_detector_lag(
    strain_a: TimeSeries,
    strain_b: TimeSeries,
    gps_center: float,
    window_s: float = 0.4,
    max_lag_ms: float = 15.0,
) -> tuple[float, float]:
    """Compute arrival-time lag (ms) and normalized cross-correlation between two detectors.

    A positive ``lag_ms`` indicates ``strain_a`` arrived after ``strain_b``.
    Search uses ``abs(corr)`` so opposite-polarity detector orientations (e.g. H1 vs L1)
    still match cleanly, returning the signed correlation coefficient.
    """
    half = window_s / 2.0
    t_start = gps_center - half
    t_end = gps_center + half

    a = strain_a.crop(t_start, t_end).value.astype(np.float64)
    b = strain_b.crop(t_start, t_end).value.astype(np.float64)
    n = min(len(a), len(b))
    a = a[:n] - np.mean(a[:n])
    b = b[:n] - np.mean(b[:n])

    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0, 0.0

    corr = ss.correlate(a, b, mode="full") / denom
    lags = ss.correlation_lags(n, n, mode="full")
    sample_rate = float(strain_a.sample_rate.value)
    lag_ms_arr = (lags / sample_rate) * 1000.0

    mask = np.abs(lag_ms_arr) <= max_lag_ms
    if not np.any(mask):
        return 0.0, 0.0

    masked_corr = corr[mask]
    masked_lags = lag_ms_arr[mask]
    best_idx = int(np.argmax(np.abs(masked_corr)))
    return float(masked_lags[best_idx]), float(masked_corr[best_idx])
