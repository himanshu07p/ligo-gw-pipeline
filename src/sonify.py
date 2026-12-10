"""
src/sonify.py
~~~~~~~~~~~~~
Acoustic sonification module: gravitational-wave strain → WAV audio.

The conditioned strain time-series is a low-amplitude, band-limited signal
(43–300 Hz) with a sample rate of 4096 Hz.  Direct playback is already in
the audible frequency range; the pipeline crops around the merger (excluding
filter edge transients), normalises, and encodes the data as 16-bit PCM WAV,
producing a file that plays back the GW150914 "chirp" as a brief (~0.2 s)
upward sweep audible to the human ear.

Optional frequency-shifted variants (pitch-shifted up by 100× for dramatic
effect) are a common outreach choice — this module provides both options.
"""

import logging
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from gwpy.timeseries import TimeSeries

logger = logging.getLogger(__name__)

# 16-bit PCM amplitude range
_INT16_MAX: int = np.iinfo(np.int16).max  # 32 767


def export_strain_to_wav(
    conditioned_strain: TimeSeries,
    filename: str = "outputs/gw150914_sound.wav",
    freq_scale: float = 1.0,
    gps_center: float | None = None,
    window_s: float = 4.0,
) -> None:
    """Normalise conditioned GW strain and write it as a 16-bit PCM WAV file.

    Parameters
    ----------
    conditioned_strain : gwpy.timeseries.TimeSeries
        Bandpassed and whitened strain time-series as returned by
        :func:`preprocess.condition_strain_data`.
    filename : str, optional
        Output WAV file path.  Parent directories are created if absent.
        Default is ``"outputs/gw150914_sound.wav"``.
    freq_scale : float, optional
        Frequency-scaling multiplier applied by resampling the waveform.
        ``1.0`` (default) plays back at the native sample rate (4096 Hz),
        keeping the signal in the 35–250 Hz band.
        A value of ``4.0`` would pitch-shift the audio upward by two octaves,
        which can make subtleties of the chirp more perceptible through
        consumer speakers.

    Returns
    -------
    None
        Side-effect: writes a WAV file to ``filename``.

    Raises
    ------
    ValueError
        If ``freq_scale <= 0``, ``window_s <= 0``, or the extracted strain array
        contains only NaN or infinite values.
    """
    if freq_scale <= 0:
        raise ValueError(f"freq_scale must be positive, got {freq_scale}")
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s}")

    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    # ── Crop around merger (or trim 2s edges) to avoid filter-ringing peaks ────
    t_min = float(conditioned_strain.t0.value)
    t_max = t_min + float(conditioned_strain.duration.value)
    if gps_center is not None:
        half = window_s / 2.0
        crop_start = max(t_min, gps_center - half)
        crop_end = min(t_max, gps_center + half)
        segment = conditioned_strain.crop(crop_start, crop_end)
    elif float(conditioned_strain.duration.value) > 6.0:
        segment = conditioned_strain.crop(t_min + 2.0, t_max - 2.0)
    else:
        segment = conditioned_strain

    # ── Extract raw numpy array ───────────────────────────────────────────────
    raw: np.ndarray = segment.value.copy().astype(np.float64)
    sample_rate: int = int(segment.sample_rate.value)

    if not np.isfinite(raw).any():
        raise ValueError(
            "Strain array contains no finite values — cannot sonify."
        )

    # Replace any residual NaN / Inf (edge effects from filtering)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Normalise to [-1, 1] ─────────────────────────────────────────────────
    peak = np.max(np.abs(raw))
    epsilon = 1e-10
    normalised: np.ndarray = np.clip(raw / (peak + epsilon), -1.0, 1.0)

    # ── Optional frequency scaling via output sample rate (varispeed) ────────
    out_rate = max(1, int(round(sample_rate * freq_scale)))
    if freq_scale != 1.0:
        logger.info(
            "[SONIFY]  Pitch-shifted ×%.1f  out_rate=%d Hz",
            freq_scale, out_rate,
        )

    # ── Scale to 16-bit PCM ───────────────────────────────────────────────────
    pcm: np.ndarray = (normalised * _INT16_MAX).astype(np.int16)

    # ── Write WAV ─────────────────────────────────────────────────────────────
    wavfile.write(filename, out_rate, pcm)
    duration_s = len(pcm) / out_rate
    logger.info(
        "[SAVED]  WAV → %s  |  rate=%d Hz  |  %.2f s  |  %d samples",
        filename, out_rate, duration_s, len(pcm),
    )


