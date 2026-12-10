"""
src/preprocess.py
~~~~~~~~~~~~~~~~~
Signal conditioning module: bandpass filtering and noise whitening.

Raw LIGO strain data is dominated by:
  - Seismic / suspension noise below ~35 Hz (low-frequency rumble)
  - Shot / quantum noise above ~250 Hz (high-frequency)
  - Broadband non-stationary noise coloured by the detector's noise curve

A two-stage pipeline isolates the astrophysical signal:
  1. Noise whitening via estimated PSD flattens the in-band noise floor so
     that the GW chirp stands out linearly rather than being buried under the
     detector's characteristic resonances.
  2. Zero-phase Butterworth bandpass (default 43–300 Hz) removes out-of-band power.
"""

import logging

from gwpy.timeseries import TimeSeries

logger = logging.getLogger(__name__)


def condition_strain_data(
    strain: TimeSeries,
    f_low: float = 43.0,
    f_high: float = 300.0,
) -> TimeSeries:
    """Apply noise whitening followed by bandpass filtering to raw strain data.

    Parameters
    ----------
    strain : gwpy.timeseries.TimeSeries
        Raw, unconditioned gravitational-wave strain time-series.
    f_low : float, optional
        Lower edge of bandpass filter in Hz. Default is 43.0 Hz.
    f_high : float, optional
        Upper edge of bandpass filter in Hz. Default is 300.0 Hz.

    Returns
    -------
    gwpy.timeseries.TimeSeries
        Conditioned strain time-series (whitened then bandpassed).
    Raises
    ------
    ValueError
        If frequency bounds are invalid (``f_low <= 0``, ``f_low >= f_high``,
        or ``f_high >= nyquist``).
    """
    nyquist = float(strain.sample_rate.value) / 2.0
    if f_low <= 0 or f_low >= f_high or f_high >= nyquist:
        raise ValueError(
            f"Invalid bandpass bounds ({f_low}, {f_high}) Hz for Nyquist {nyquist:.1f} Hz."
        )

    logger.info("[WHITEN]    Estimating PSD and whitening strain")
    whitened: TimeSeries = strain.whiten(4, 2)

    logger.info(
        "[BANDPASS]  Butterworth filter  %.1f – %.1f Hz", f_low, f_high
    )
    bandpassed: TimeSeries = whitened.bandpass(f_low, f_high)

    logger.info("[PREPROCESS] Conditioning complete")
    return bandpassed
