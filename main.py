#!/usr/bin/env python3
"""
main.py
~~~~~~~
Master execution pipeline for the Gravitational-Wave analysis suite (LIGO GW150914).

Pipeline Stages
---------------
1. Fetch raw 32-second strain windows for H1 and L1 from GWOSC, caching
   as HDF5 for offline use.
2. Condition strain: PSD whitening + Butterworth bandpass (43–300 Hz).
3. Generate high-resolution Q-transform spectrograms (PNG) → outputs/.
4. Generate two-panel time-series comparison plots (PNG) → outputs/.
5. Export conditioned H1 strain as 4s 16-bit PCM WAV (native + pitch ×4).

Usage
-----
    python main.py [--gps 1126259462.422] [--detectors H1 L1] [--event-name GW150914]
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ANSI colours (gracefully degraded on Windows cmd; works in PowerShell / WT)
_CYAN   = "\033[96m"
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_BOLD   = "\033[1m"
_RESET  = "\033[0m"


def _banner(msg: str, colour: str = _CYAN) -> None:
    """Print a colour-coded stage banner to stdout."""
    width = 72
    print(f"\n{colour}{_BOLD}+{'-' * width}+{_RESET}")
    print(f"{colour}{_BOLD}|  {msg:<{width - 2}}|{_RESET}")
    print(f"{colour}{_BOLD}+{'-' * width}+{_RESET}\n")


# ── Pipeline constants ────────────────────────────────────────────────────────
GPS_CENTER:   float = 1126259462.422  # Exact GW150914 merger epoch (Abbott et al. 2016)
DETECTORS:    list  = ["H1", "L1"]    # LIGO Hanford + Livingston
RAW_DURATION: int   = 32              # Fetch window (seconds)
F_LOW:        float = 43.0            # Bandpass lower bound (Hz)
F_HIGH:       float = 300.0           # Bandpass upper bound (Hz)

BASE_DIR   = Path(__file__).parent
CACHE_DIR  = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_gw_pipeline(
    gps_center: float = GPS_CENTER,
    detectors: list[str] | None = None,
    duration: int = RAW_DURATION,
    f_low: float = F_LOW,
    f_high: float = F_HIGH,
    event_name: str = "GW150914",
    cache_dir: Path = CACHE_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Execute LIGO gravitational-wave strain analysis pipeline."""
    from src.fetch_data  import get_detector_data
    from src.preprocess  import condition_strain_data
    from src.visualize   import generate_q_transform, plot_time_series
    from src.sonify      import export_strain_to_wav
    from src.analyze     import compute_peak_snr, compute_detector_lag

    if detectors is None:
        detectors = list(DETECTORS)

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = event_name.lower().replace(" ", "_")

    strains_raw:         dict = {}
    strains_conditioned: dict = {}

    # ── Stage 1: Fetch ────────────────────────────────────────────────────────
    _banner("STAGE 1 / 5  ·  GW — Fetching strain data from GWOSC", _CYAN)
    for det in detectors:
        logger.info("→ %s  GPS %.3f  ±%d s", det, gps_center, duration // 2)
        strains_raw[det] = get_detector_data(
            detector=det,
            gps_center=gps_center,
            duration=duration,
            cache_dir=str(cache_dir),
        )
        logger.info(
            "   %s  duration=%.1f s  rate=%.0f Hz  samples=%d",
            det,
            strains_raw[det].duration.value,
            strains_raw[det].sample_rate.value,
            len(strains_raw[det]),
        )
    print(f"{_GREEN}✓  Strain data ready ({' + '.join(detectors)}){_RESET}")

    # ── Stage 2: Conditioning ─────────────────────────────────────────────────
    _banner("STAGE 2 / 5  ·  GW — Whitening + Bandpass", _CYAN)
    for det in detectors:
        logger.info("→ Conditioning %s  [%.1f – %.1f Hz]", det, f_low, f_high)
        strains_conditioned[det] = condition_strain_data(
            strain=strains_raw[det],
            f_low=f_low,
            f_high=f_high,
        )
        peak_snr = compute_peak_snr(strains_conditioned[det], gps_center)
        logger.info("   %s  peak whitened SNR = %.2f σ", det, peak_snr)

    if len(detectors) >= 2:
        d0, d1 = detectors[0], detectors[1]
        lag_ms, corr = compute_detector_lag(
            strains_conditioned[d0], strains_conditioned[d1], gps_center
        )
        logger.info(
            "   %s–%s arrival lag = %+.2f ms  (corr = %+.3f)",
            d0, d1, lag_ms, corr,
        )
    print(f"{_GREEN}✓  Conditioning complete{_RESET}")

    # ── Stage 3: Q-Transform spectrograms ─────────────────────────────────────
    _banner("STAGE 3 / 5  ·  GW — Q-Transform Spectrograms", _CYAN)
    for det in detectors:
        out = str(output_dir / f"{slug}_qtransform_{det.lower()}.png")
        logger.info("→ %s → %s", det, out)
        generate_q_transform(
            strain=strains_raw[det],
            gps_center=gps_center,
            detector_name=det,
            save_path=out,
            whiten=True,
            event_name=event_name,
        )
    print(f"{_GREEN}✓  Q-transform spectrograms saved{_RESET}")

    # ── Stage 4: Time-series comparison ──────────────────────────────────────
    _banner("STAGE 4 / 5  ·  GW — Time-Series Comparison Plots", _CYAN)
    for det in detectors:
        out = str(output_dir / f"{slug}_timeseries_{det.lower()}.png")
        logger.info("→ %s → %s", det, out)
        plot_time_series(
            strain_raw=strains_raw[det],
            strain_conditioned=strains_conditioned[det],
            gps_center=gps_center,
            detector_name=det,
            save_path=out,
            f_low=f_low,
            f_high=f_high,
            event_name=event_name,
        )
    print(f"{_GREEN}✓  Time-series plots saved{_RESET}")

    # ── Stage 5: Sonification ─────────────────────────────────────────────────
    primary_det = detectors[0]
    _banner(f"STAGE 5 / 5  ·  GW — Acoustic Sonification ({primary_det})", _CYAN)
    wav_native  = str(output_dir / f"{slug}_sound_{primary_det.lower()}.wav")
    wav_pitched = str(output_dir / f"{slug}_sound_{primary_det.lower()}_pitched4x.wav")

    logger.info("→ Native-pitch WAV  → %s", wav_native)
    export_strain_to_wav(
        conditioned_strain=strains_conditioned[primary_det],
        filename=wav_native,
        freq_scale=1.0,
        gps_center=gps_center,
        window_s=4.0,
    )
    logger.info("→ Pitch-shifted ×4  → %s", wav_pitched)
    export_strain_to_wav(
        conditioned_strain=strains_conditioned[primary_det],
        filename=wav_pitched,
        freq_scale=4.0,
        gps_center=gps_center,
        window_s=4.0,
    )
    print(f"{_GREEN}✓  WAV files saved{_RESET}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gravitational-Wave Strain Analysis Pipeline")
    parser.add_argument("--gps", type=float, default=GPS_CENTER, help="Merger GPS epoch (s)")
    parser.add_argument("--detectors", nargs="+", default=DETECTORS, help="Detector list (e.g. H1 L1)")
    parser.add_argument("--duration", type=int, default=RAW_DURATION, help="Fetch window duration (s)")
    parser.add_argument("--f-low", type=float, default=F_LOW, help="Bandpass low cutoff (Hz)")
    parser.add_argument("--f-high", type=float, default=F_HIGH, help="Bandpass high cutoff (Hz)")
    parser.add_argument("--event-name", type=str, default="GW150914", help="Event label for plots/files")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="HDF5 cache directory")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory")
    return parser.parse_args()


def main() -> None:
    """Run the complete gravitational wave analysis pipeline."""
    args = _parse_args()
    t0 = time.perf_counter()

    _banner(
        f"GRAVITATIONAL-WAVE PIPELINE  ·  {args.event_name} Analysis",
        _YELLOW,
    )
    print(
        f"  {_YELLOW}Target Event:{_RESET} LIGO {args.event_name} strain  "
        f"(GPS {args.gps},  {' + '.join(args.detectors)})\n"
    )

    # ── Run pipeline ─────────────────────────────────────────────────────────
    run_gw_pipeline(
        gps_center=args.gps,
        detectors=args.detectors,
        duration=args.duration,
        f_low=args.f_low,
        f_high=args.f_high,
        event_name=args.event_name,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
    )

    # ── Final summary ────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    _banner(
        f"ALL STAGES COMPLETE  ·  Total elapsed: {elapsed:.1f} s", _GREEN
    )

    print(f"{_YELLOW}Generated outputs:{_RESET}")
    for f in sorted(args.output_dir.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"   {f.name:<50}  {size_kb:>8.1f} KB")


if __name__ == "__main__":
    main()
