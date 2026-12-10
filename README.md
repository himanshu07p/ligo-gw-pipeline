# Gravitational-Wave Analysis Pipeline (`ligo-gw-pipeline`)

> A modular Python pipeline for LIGO gravitational-wave strain ingestion, signal conditioning, time–frequency Q-transform spectrograms, inter-detector arrival-lag diagnostics, and acoustic sonification.

---

## Overview

This project processes open strain data from the **Gravitational Wave Open Science Center (GWOSC)** for **any public gravitational-wave event** and detector combination (`H1`, `L1`, `V1`). Default CLI arguments target **GW150914** (`H1` + `L1`) as a ready-to-run baseline.

### Key Features

- **Offline-first GWOSC caching:** Downloads strain time-series as HDF5 (`data/{detector}_{gps:.3f}_{duration}s.hdf5`) using atomic writes and automatic corrupt-cache recovery.
- **Signal conditioning:** Estimates the detector Power Spectral Density (PSD) to whiten coloured noise, followed by zero-phase Butterworth bandpass filtering (default `43–300 Hz`).
- **Astrophysical diagnostics:** Reports peak whitened SNR ($\sigma$) per detector and computes the inter-detector arrival-time lag ($\Delta t$ in ms) and cross-correlation coefficient.
- **Publication-style visualizations:** Generates logarithmic-frequency Q-transform spectrograms (`32–512 Hz`) and two-panel time-series plots (physical $h(t)$ in $10^{-21}$ vs. whitened SNR).
- **Acoustic sonification:** Crops a `4.0 s` window (`±2.0 s` around merger) to avoid filter edge transients and exports 16-bit PCM WAV audio at native (`4096 Hz`) and `×4` pitch-shifted (`16384 Hz`) sample rates.

---

## Repository Structure

```text
gravitational-wave-analysis/
├── data/                        # HDF5 strain cache (gitignored)
├── outputs/                     # Generated PNG plots & WAV audio (gitignored)
├── src/
│   ├── __init__.py              # Package exports
│   ├── fetch_data.py            # GWOSC ingestion & atomic HDF5 caching
│   ├── preprocess.py            # PSD whitening + Butterworth bandpass
│   ├── analyze.py               # Peak whitened SNR & H1–L1 cross-correlation lag
│   ├── visualize.py             # Q-transform spectrogram & time-series plots
│   └── sonify.py                # 4s merger crop → 16-bit PCM WAV export
├── tests/
│   └── test_pipeline.py         # Offline unit tests (synthetic chirp + noise)
├── main.py                      # CLI & 5-stage pipeline orchestrator
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

---

## Installation & Quick Start

```bash
# 1. Enter the repository
cd gravitational-wave-analysis

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run with default settings (GW150914) or pass any event via CLI
python main.py
python main.py --gps 1186741861.5 --detectors H1 L1 V1 --event-name GW170814
```

### Generated Outputs (`outputs/`)

Outputs are named dynamically from `--event-name` (`<event>`) and `--detectors` (`<det>`):

| File | Description |
| :--- | :--- |
| `<event>_qtransform_<det>.png` | Q-transform spectrogram (`32–512 Hz`) per detector |
| `<event>_timeseries_<det>.png` | Physical bandpassed strain vs. whitened SNR per detector |
| `<event>_sound_<primary_det>.wav` | 4.0 s merger audio at native `4096 Hz` sample rate |
| `<event>_sound_<primary_det>_pitched4x.wav` | 1.0 s pitch-shifted `×4` (+2 octaves, `16384 Hz`) WAV |

---

## Usage Guide

### CLI Reference

`main.py` exposes all pipeline parameters via command-line flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--gps` | `1126259462.422` | Merger GPS epoch in seconds |
| `--detectors` | `H1 L1` | Space-separated list of detectors (e.g. `H1 L1 V1`) |
| `--duration` | `32` | Fetch window duration around `--gps` (seconds) |
| `--f-low` | `43.0` | Butterworth bandpass lower cutoff (Hz) |
| `--f-high` | `300.0` | Butterworth bandpass upper cutoff (Hz) |
| `--event-name` | `GW150914` | Event label used in plot titles and output filenames |
| `--cache-dir` | `data` | Directory for cached HDF5 strain files |
| `--output-dir` | `outputs` | Directory for generated PNG and WAV files |

### Examples

Analyze another event (e.g., **GW170814** with Virgo `V1` included):

```bash
python main.py \
  --gps 1186741861.5 \
  --detectors H1 L1 V1 \
  --event-name GW170814
```

Use a wider conditioning band and custom output directory:

```bash
python main.py --f-low 35.0 --f-high 350.0 --output-dir outputs/custom_band
```

---

## Pipeline Stages & Scientific Background

```text
Stage 1  ·  Fetch strain from GWOSC (cached as HDF5)
Stage 2  ·  PSD whitening + Butterworth bandpass (43–300 Hz) + SNR & lag diagnostics
Stage 3  ·  Q-transform spectrograms (computed on raw strain with internal whitening)
Stage 4  ·  Two-panel time-series plots (cropped ±2s before bandpass for speed)
Stage 5  ·  Acoustic sonification (4s merger crop → 16-bit PCM WAV)
```

- **Noise conditioning:** Raw LIGO strain is dominated by seismic/suspension noise (`< 35 Hz`) and photon shot noise (`> 300 Hz`). Whitening divides the spectrum by $\sqrt{\text{PSD}}$ to flatten the noise floor, and zero-phase Butterworth filtering isolates the `43–300 Hz` merger band.
- **Q-transform:** Decomposes raw strain into logarithmically spaced constant-$Q$ tiles (`32–512 Hz`), resolving both low-frequency inspiral and high-frequency merger/ringdown.
- **Arrival-time lag:** Cross-correlates the first two detectors within `±15 ms` around `gps_center` (using `abs(corr)` to handle opposite detector arm orientations), recovering the physical inter-detector light-travel delay.

---

## Running Tests

All unit tests run offline using synthetic Gaussian noise + sine-Gaussian chirp fixtures:

```bash
python -m unittest discover -s tests -v
```

---

## Contributor Notes

Contributions, bug fixes, and new astrophysical analysis modules are welcome.

### Development Workflow
1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Keep modules single-purpose under `src/` and export public functions in `src/__init__.py`.
3. Validate input parameters explicitly (e.g., positive durations/scales, Nyquist frequency bounds) and avoid hardcoding event names or filter bands.
4. Add or update unit tests in `tests/test_pipeline.py` using synthetic `gwpy.timeseries.TimeSeries` data so tests run without network access.
5. Verify the full test suite passes before opening a pull request:
   ```bash
   python -m unittest discover -s tests -v
   ```

### Dependencies

| Package | Version | Role |
| :--- | :--- | :--- |
| `gwpy` | `3.0.10` | GW data I/O, bandpass, whitening, Q-transform |
| `astropy` | `6.1.3` | Units and GPS time handling |
| `matplotlib` | `3.9.2` | Headless (`Agg`) spectrogram & time-series plotting |
| `numpy` | `1.26.4` | Numerical array operations |
| `scipy` | `1.13.1` | Cross-correlation lag & WAV export |
| `h5py` | `3.11.0` | HDF5 strain cache storage |

---

## License & Attribution

- Open strain data provided by the **Gravitational Wave Open Science Center (GWOSC)**: [https://gwosc.org](https://gwosc.org)
- Reference: Abbott et al. (2016), *Observation of Gravitational Waves from a Binary Black Hole Merger*, *Phys. Rev. Lett.* **116**, 061102.
