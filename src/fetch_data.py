"""
src/fetch_data.py
~~~~~~~~~~~~~~~~~
Data ingestion and local caching module for GWOSC strain data.

Downloads GW strain time-series from the Gravitational Wave Open Science
Center (GWOSC) for a specified detector and GPS epoch, then caches the
result as an HDF5 file for zero-latency offline replay.
"""

import logging
from pathlib import Path

from gwpy.timeseries import TimeSeries

logger = logging.getLogger(__name__)


def get_detector_data(
    detector: str,
    gps_center: float = 1126259462.4,
    duration: int = 32,
    cache_dir: str = "data",
) -> TimeSeries:
    """Fetch strain data from GWOSC, falling back to a local HDF5 cache.

    The function checks for a previously saved HDF5 file at
    ``{cache_dir}/{detector}_{gps_center:.3f}_{duration}s.hdf5``. On a cache hit
    the data are loaded from disk, avoiding any network round-trip. On a cache
    miss (or corrupt cache) the data are downloaded from GWOSC and atomically
    written for future use.

    Parameters
    ----------
    detector : str
        LIGO detector identifier, e.g. ``"H1"`` (Hanford) or ``"L1"``
        (Livingston).
    gps_center : float, optional
        Exact GPS time of the event centre in seconds. Default is 1126259462.4.
    duration : int, optional
        Total window length in seconds. Default is ``32``.
    cache_dir : str, optional
        Directory path for HDF5 cache files. Created automatically if it
        does not exist. Default is ``"data"``.

    Returns
    -------
    gwpy.timeseries.TimeSeries
        Raw strain time-series with native sample rate (typically 4096 Hz).

    Raises
    ------
    ValueError
        If ``duration`` is not positive.
    RuntimeError
        If the GWOSC download fails and no valid local cache exists.
    """
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")

    cache_tag = f"{gps_center:.3f}_{duration}s".replace(".", "_")
    cache_path = Path(cache_dir) / f"{detector}_{cache_tag}.hdf5"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        logger.info("[CACHE HIT]  Loading %s from %s", detector, cache_path)
        try:
            strain = TimeSeries.read(str(cache_path), format="hdf5")
            return strain
        except Exception as exc:
            logger.warning(
                "[CACHE CORRUPT] Failed to read %s (%s); re-fetching from GWOSC.",
                cache_path, exc,
            )

    # ── Network fetch ────────────────────────────────────────────────────────
    half = duration / 2.0
    start = gps_center - half
    end = gps_center + half

    logger.info(
        "[FETCH]  Downloading %s strain  GPS %.1f – %.1f  (%d s)",
        detector, start, end, duration,
    )
    try:
        strain = TimeSeries.fetch_open_data(detector, start, end, verbose=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download {detector} data from GWOSC: {exc}"
        ) from exc

    # ── Persist to disk atomically ───────────────────────────────────────────
    tmp_path = cache_path.with_suffix(".tmp.hdf5")
    logger.info("[SAVE]   Writing cache → %s", cache_path)
    strain.write(str(tmp_path), format="hdf5", path=strain.name or detector, overwrite=True)
    tmp_path.replace(cache_path)

    return strain
