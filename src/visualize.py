"""
src/visualize.py
~~~~~~~~~~~~~~~~
Visualization module: Q-transform spectrogram and time-series plots.

The Q-transform decomposes the strain into the time–frequency plane using
logarithmically-spaced frequency tiles, each with a Q-factor (cycles per
tile) chosen to balance time and frequency resolution.  The characteristic
GW150914 "chirp" — a rapid upward sweep from ~35 Hz to ~150 Hz in under
0.2 s — appears as a bright arc in this representation.

All figures are written to disk via the non-interactive Agg backend so the
pipeline runs safely in headless (server / CI) environments.
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend; must precede pyplot import
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from gwpy.timeseries import TimeSeries

logger = logging.getLogger(__name__)

# ── Shared style ──────────────────────────────────────────────────────────────
FIGURE_DPI = 150
CMAP = "inferno"


def generate_q_transform(
    strain: TimeSeries,
    gps_center: float = 1126259462.4,
    detector_name: str = "H1",
    save_path: str = "outputs/gw150914_qtransform.png",
    frange: tuple[float, float] = (32.0, 512.0),
    t_window: tuple[float, float] = (-0.22, 0.08),
    vmax: float = 25.0,
    cmap: str = CMAP,
    whiten: bool = True,
    event_name: str = "GW150914",
) -> None:
    """Compute and save a publication-grade Q-transform spectrogram for a GW event.

    Matches the structural scale, axes, and visual proportions of the official
    LIGO discovery announcement figure (Abbott et al. 2016, PRL 116, 061102):
      - Frequency Axis (Y): Logarithmic scale strictly locked between 32 Hz and 512 Hz
        with binary multiple ticks [32, 64, 128, 256, 512].
      - Time Axis (X): Locked to [-0.22, 0.08] relative to the exact merger epoch
        t0 = 1126259462.4 s, placing the upward sweeping chirp hook precisely on the right.

    Parameters
    ----------
    strain : gwpy.timeseries.TimeSeries
        Conditioned (bandpassed + whitened) strain time-series.
    gps_center : float, optional
        Exact GPS time of the event centre (merger epoch t0). Default is 1126259462.4.
    detector_name : str, optional
        Human-readable detector label, e.g. "H1" or "L1".
    save_path : str, optional
        Full filesystem path for the output PNG file.
    frange : tuple of float, optional
        Frequency range in Hz for the Q-transform. Defaults to (32.0, 512.0).
    t_window : tuple of float, optional
        Time window relative to merger (t - t0) in seconds. Defaults to (-0.22, 0.08).
    vmax : float, optional
        Maximum normalised energy for the colormap. Defaults to 25.0.
    cmap : str, optional
        Matplotlib colormap name. Defaults to "inferno".
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # Compute over a slightly wider segment to avoid edge padding artifacts
    pad = 0.3
    t_start = gps_center + t_window[0] - pad
    t_end = gps_center + t_window[1] + pad
    logger.info(
        "[Q-TRANSFORM]  %s  frange=(%.1f, %.1f) Hz  outseg=(%.3f, %.3f)",
        detector_name, frange[0], frange[1], t_start, t_end,
    )

    qgram = strain.q_transform(
        frange=frange,
        outseg=(t_start, t_end),
        whiten=whiten,
    )

    # Shift time axis relative to the exact merger epoch
    times = qgram.times.value - gps_center
    freqs = qgram.frequencies.value
    energy = qgram.value.T  # shape: (n_freq, n_time)

    # ── Figure matching official LIGO discovery proportions ───────────────────
    fig, ax = plt.subplots(figsize=(10, 5))

    norm = mcolors.Normalize(vmin=0, vmax=vmax)
    pcm = ax.pcolormesh(
        times, freqs, energy,
        norm=norm,
        cmap=cmap,
        shading="auto",
    )

    # Lock Frequency Axis strictly to [32, 512] Hz with binary interval ticks
    ax.set_yscale("log")
    ax.set_ylim(frange[0], frange[1])
    freq_ticks = [32, 64, 128, 256, 512]
    ax.set_yticks(freq_ticks)
    ax.set_yticklabels([str(f) for f in freq_ticks])

    # Lock Time Axis strictly to match official release proportions
    ax.set_xlim(t_window[0], t_window[1])
    ax.set_xlabel(f"Time relative to {event_name} merger (s)", fontsize=12)
    ax.set_ylabel("Frequency (Hz)", fontsize=12)
    ax.set_title(
        f"{event_name} Q-Transform Spectrogram — {detector_name}",
        fontsize=14, fontweight="bold",
    )

    cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label("Normalised Energy (SNR²)", fontsize=11)

    # Merger reference line
    ax.axvline(
        x=0.0,
        color="white",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8,
        label=f"Merger epoch $t_0$ ({gps_center:.1f} s)",
    )
    ax.legend(loc="upper left", fontsize=9, framealpha=0.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("[SAVED]  Q-transform → %s", save_path)


def plot_time_series(
    strain_raw: TimeSeries,
    strain_conditioned: TimeSeries,
    gps_center: float = 1126259462.422,
    detector_name: str = "H1",
    save_path: str = "outputs/gw150914_timeseries.png",
    raw_window: tuple[float, float] = (-0.15, 0.05),
    cond_window: tuple[float, float] = (-0.15, 0.05),
    f_low: float = 43.0,
    f_high: float = 300.0,
    event_name: str = "GW150914",
    raw_ylim: tuple[float, float] | None = None,
    cond_ylim: tuple[float, float] | None = None,
) -> None:
    """Save a two-panel time-series plot for a gravitational-wave detector.

    Panel 1 (Upper): Physical bandpassed strain h(t) scaled to 10^-21 units,
    stripping the low-frequency DC drift and showing the physical strain amplitude.

    Panel 2 (Lower): Whitened + bandpassed strain showing normalized chirp oscillations.

    Parameters
    ----------
    strain_raw : gwpy.timeseries.TimeSeries
        Unconditioned raw strain.
    strain_conditioned : gwpy.timeseries.TimeSeries
        Conditioned (whitened + bandpassed) strain.
    gps_center : float, optional
        Exact GPS time of merger epoch t0 (default 1126259462.422).
    detector_name : str, optional
        Detector label ("H1" or "L1").
    save_path : str, optional
        Output PNG path.
    raw_window : tuple of float, optional
        Time window for upper panel in seconds relative to t0. Defaults to (-0.15, 0.05).
    cond_window : tuple of float, optional
        Time window for lower panel in seconds relative to t0. Defaults to (-0.15, 0.05).
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. Crop with 2s pad before bandpassing to avoid filtering the full window
    pad_s = 2.0
    t_min = float(strain_raw.t0.value)
    t_max = t_min + float(strain_raw.duration.value)
    bp_start = max(t_min, gps_center + raw_window[0] - pad_s)
    bp_end = min(t_max, gps_center + raw_window[1] + pad_s)
    strain_bp = strain_raw.crop(bp_start, bp_end).bandpass(f_low, f_high)
    raw_crop = strain_bp.crop(gps_center + raw_window[0], gps_center + raw_window[1])
    times_raw = raw_crop.times.value - gps_center
    raw_scaled = raw_crop.value * 1e21

    # 2. Conditioned (whitened + bandpassed) strain
    cond_crop = strain_conditioned.crop(gps_center + cond_window[0], gps_center + cond_window[1])
    times_cond = cond_crop.times.value - gps_center
    cond_vals = cond_crop.value

    fig, (ax_raw, ax_cond) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=(raw_window == cond_window)
    )

    # Line color
    line_color = "#d62728" if detector_name == "H1" else "#1f77b4"
    band_label = f"{f_low:g}–{f_high:g} Hz"

    # ── Upper Panel: Bandpassed Physical Strain ───────────────────────────────
    ax_raw.plot(
        times_raw, raw_scaled,
        color=line_color, linewidth=1.4,
        label=f"{detector_name} Bandpassed Strain ({band_label})",
    )
    ax_raw.set_xlim(raw_window[0], raw_window[1])
    if raw_ylim is not None:
        ax_raw.set_ylim(*raw_ylim)
    else:
        ax_raw.margins(y=0.1)
    ax_raw.set_ylabel(r"Strain  $h(t) \; [10^{-21}]$", fontsize=11)
    ax_raw.set_title(
        f"LIGO {detector_name} — Physical Strain Amplitude ($h(t)$ in $10^{{-21}}$)",
        fontsize=12, fontweight="bold",
    )
    ax_raw.grid(True, linestyle=":", alpha=0.5)
    ax_raw.axvline(
        x=0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.8, label="Merger Epoch ($t_0$)",
    )
    ax_raw.legend(loc="upper left", fontsize=9, framealpha=0.7)

    # ── Lower Panel: Zoomed whitened physical oscillations ───────────────────
    ax_cond.plot(
        times_cond, cond_vals,
        color=line_color, linewidth=1.4,
        label=f"{detector_name} Whitened + Bandpassed ({band_label})",
    )
    ax_cond.set_xlim(cond_window[0], cond_window[1])
    if cond_ylim is not None:
        ax_cond.set_ylim(*cond_ylim)
    else:
        ax_cond.margins(y=0.1)
    ax_cond.set_xlabel(f"Time relative to {event_name} merger (s)", fontsize=11)
    ax_cond.set_ylabel(r"Whitened Strain [$\sigma$]", fontsize=11)
    ax_cond.set_title(
        f"LIGO {detector_name} — Whitened Waveform (SNR Normalized)",
        fontsize=12, fontweight="bold",
    )
    ax_cond.grid(True, linestyle=":", alpha=0.5)
    ax_cond.axvline(
        x=0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.8, label="Merger ($t_0$)",
    )
    ax_cond.legend(loc="upper left", fontsize=9, framealpha=0.7)

    plt.tight_layout()
    fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("[SAVED]  Time-series → %s", save_path)
