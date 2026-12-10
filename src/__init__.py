"""
gravitational-wave-analysis.src
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Multi-messenger astrophysics pipeline sub-package.

Modules
-------
fetch_data    GWOSC ingestion and HDF5 local caching
preprocess    Butterworth bandpass filter + PSD noise whitening
visualize     Q-transform spectrogram and time-series plot generation
sonify        GW strain → 16-bit PCM WAV acoustic conversion
"""

from .fetch_data   import get_detector_data
from .preprocess   import condition_strain_data
from .visualize    import generate_q_transform, plot_time_series
from .sonify       import export_strain_to_wav
from .analyze      import compute_peak_snr, compute_detector_lag

__all__ = [
    # GW pipeline
    "get_detector_data",
    "condition_strain_data",
    "generate_q_transform",
    "plot_time_series",
    "export_strain_to_wav",
    "compute_peak_snr",
    "compute_detector_lag",
]
