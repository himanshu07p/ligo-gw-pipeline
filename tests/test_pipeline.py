"""Unit tests for the gravitational-wave-analysis pipeline."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from gwpy.timeseries import TimeSeries
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analyze import compute_detector_lag, compute_peak_snr
from src.fetch_data import get_detector_data
from src.preprocess import condition_strain_data
from src.sonify import export_strain_to_wav
from src.visualize import generate_q_transform, plot_time_series


def _make_synthetic_strain(
    gps_center: float = 1000.0,
    duration: float = 16.0,
    sample_rate: float = 4096.0,
    shift_s: float = 0.0,
    sign: float = 1.0,
    seed: int = 42,
) -> TimeSeries:
    """Create Gaussian noise + injected 100 Hz sine-Gaussian pulse."""
    rng = np.random.default_rng(seed)
    n = int(duration * sample_rate)
    t0 = gps_center - duration / 2.0
    dt = 1.0 / sample_rate
    times = t0 + np.arange(n) * dt
    noise = rng.normal(0.0, 1e-21, size=n)
    tau = times - (gps_center + shift_s)
    pulse = sign * 5e-21 * np.exp(-0.5 * (tau / 0.02) ** 2) * np.sin(2.0 * np.pi * 100.0 * tau)
    return TimeSeries(noise + pulse, t0=t0, sample_rate=sample_rate)


class TestFetchData(unittest.TestCase):
    def test_invalid_duration_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_detector_data("H1", duration=0)

    def test_cache_key_includes_duration_and_recovers_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s16 = _make_synthetic_strain(gps_center=1000.0, duration=16.0)
            s8 = _make_synthetic_strain(gps_center=1000.0, duration=8.0)

            with patch("src.fetch_data.TimeSeries.fetch_open_data", side_effect=[s16, s8]) as mock_fetch:
                out16 = get_detector_data("H1", gps_center=1000.0, duration=16, cache_dir=tmp)
                out8 = get_detector_data("H1", gps_center=1000.0, duration=8, cache_dir=tmp)
                self.assertEqual(mock_fetch.call_count, 2)
                self.assertAlmostEqual(out16.duration.value, 16.0)
                self.assertAlmostEqual(out8.duration.value, 8.0)

            # Corrupt the 8s cache and verify recovery
            cache_8 = Path(tmp) / "H1_1000_000_8s.hdf5"
            cache_8.write_bytes(b"corrupt-data")
            with patch("src.fetch_data.TimeSeries.fetch_open_data", return_value=s8) as mock_fetch:
                recovered = get_detector_data("H1", gps_center=1000.0, duration=8, cache_dir=tmp)
                self.assertEqual(mock_fetch.call_count, 1)
                self.assertAlmostEqual(recovered.duration.value, 8.0)


class TestPreprocess(unittest.TestCase):
    def test_invalid_bandpass_bounds(self) -> None:
        strain = _make_synthetic_strain(duration=8.0)
        with self.assertRaises(ValueError):
            condition_strain_data(strain, f_low=0.0, f_high=300.0)
        with self.assertRaises(ValueError):
            condition_strain_data(strain, f_low=300.0, f_high=100.0)
        with self.assertRaises(ValueError):
            condition_strain_data(strain, f_low=43.0, f_high=2048.0)

    def test_condition_preserves_shape_and_rate(self) -> None:
        strain = _make_synthetic_strain(duration=16.0)
        cond = condition_strain_data(strain, f_low=43.0, f_high=300.0)
        self.assertEqual(len(cond), len(strain))
        self.assertEqual(cond.sample_rate.value, strain.sample_rate.value)


class TestSonify(unittest.TestCase):
    def test_invalid_params_raise(self) -> None:
        strain = _make_synthetic_strain(duration=8.0)
        with self.assertRaises(ValueError):
            export_strain_to_wav(strain, freq_scale=0.0)
        with self.assertRaises(ValueError):
            export_strain_to_wav(strain, window_s=-1.0)

        nan_strain = TimeSeries(np.full(4096, np.nan), t0=999.0, sample_rate=4096.0)
        with self.assertRaises(ValueError):
            export_strain_to_wav(nan_strain)

    def test_export_crops_to_4s_and_scales_rate(self) -> None:
        strain = _make_synthetic_strain(gps_center=1000.0, duration=16.0)
        with tempfile.TemporaryDirectory() as tmp:
            wav_1x = Path(tmp) / "native.wav"
            wav_4x = Path(tmp) / "pitched.wav"
            export_strain_to_wav(strain, str(wav_1x), freq_scale=1.0, gps_center=1000.0, window_s=4.0)
            export_strain_to_wav(strain, str(wav_4x), freq_scale=4.0, gps_center=1000.0, window_s=4.0)

            r1, d1 = wavfile.read(wav_1x)
            r4, d4 = wavfile.read(wav_4x)
            self.assertEqual(r1, 4096)
            self.assertEqual(r4, 4096 * 4)
            self.assertAlmostEqual(len(d1) / r1, 4.0, delta=0.01)
            self.assertAlmostEqual(len(d4) / r4, 1.0, delta=0.01)
            self.assertEqual(d1.dtype, np.int16)


class TestVisualizeAndAnalyze(unittest.TestCase):
    def test_plots_generate_pngs(self) -> None:
        raw = _make_synthetic_strain(gps_center=1000.0, duration=16.0)
        cond = condition_strain_data(raw, f_low=43.0, f_high=300.0)
        with tempfile.TemporaryDirectory() as tmp:
            q_png = Path(tmp) / "q.png"
            ts_png = Path(tmp) / "ts.png"
            generate_q_transform(raw, gps_center=1000.0, save_path=str(q_png), whiten=True, event_name="TEST")
            plot_time_series(
                raw, cond, gps_center=1000.0, save_path=str(ts_png),
                raw_window=(-0.2, 0.1), cond_window=(-0.15, 0.05),
                f_low=43.0, f_high=300.0, event_name="TEST",
            )
            self.assertTrue(q_png.exists() and q_png.stat().st_size > 0)
            self.assertTrue(ts_png.exists() and ts_png.stat().st_size > 0)

    def test_detector_lag_and_peak_snr(self) -> None:
        # Inject pulse in A delayed by +7.0 ms relative to B, with inverted sign
        s_a = _make_synthetic_strain(gps_center=1000.0, duration=8.0, shift_s=0.007, sign=-1.0, seed=1)
        s_b = _make_synthetic_strain(gps_center=1000.0, duration=8.0, shift_s=0.0, sign=1.0, seed=2)
        lag_ms, corr = compute_detector_lag(s_a, s_b, gps_center=1000.0)
        self.assertAlmostEqual(lag_ms, 7.0, delta=0.6)
        self.assertLess(corr, -0.5)
        self.assertGreater(compute_peak_snr(s_a, gps_center=1000.0), 0.0)


if __name__ == "__main__":
    unittest.main()
