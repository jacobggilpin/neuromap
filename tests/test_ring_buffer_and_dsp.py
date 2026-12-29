"""Tests for EEGRingBuffer, EEGDataLoader DSP/FastICA, PlaybackEngine, and inference latency."""

from __future__ import annotations

import threading
import time
from unittest.mock import patch

import numpy as np
import pytest

from neuromap.bci_worker import EEGRingBuffer
from neuromap.config import STANDARD_64_CHANNELS
from neuromap.engine import EEGDataLoader, PlaybackEngine


# ==============================================================================
# EEGRingBuffer tests
# ==============================================================================


class TestEEGRingBuffer:
    def test_shape_invariants_and_constructor_validation(self):
        with pytest.raises(ValueError):
            EEGRingBuffer(n_channels=0, window_samples=16)
        with pytest.raises(ValueError):
            EEGRingBuffer(n_channels=-4, window_samples=16)
        with pytest.raises(ValueError):
            EEGRingBuffer(n_channels=64, window_samples=0)
        with pytest.raises(ValueError):
            EEGRingBuffer(n_channels=64, window_samples=-10)

        buf = EEGRingBuffer(n_channels=64, window_samples=10)
        assert buf.n_channels == 64
        assert buf.window_samples == 10
        assert not buf.is_ready
        assert buf.get_window() is None

        # Empty chunk is a no-op
        buf.push(np.empty((64, 0), dtype=np.float64))
        assert not buf.is_ready
        assert buf.get_window() is None

        # 1D chunk of shape (64,) is accepted as a single sample
        single = np.arange(64, dtype=np.float64)
        buf.push(single)
        assert not buf.is_ready

        # Wrong shapes raise ValueError
        with pytest.raises(ValueError):
            buf.push(np.zeros((63, 5)))
        with pytest.raises(ValueError):
            buf.push(np.zeros((65,)))
        with pytest.raises(ValueError):
            buf.push(np.zeros((64, 2, 1)))
        with pytest.raises(ValueError):
            buf.push(np.zeros((5, 64)))

        # Still only 1 sample written after rejected pushes
        assert not buf.is_ready
        buf.push(np.zeros((64, 9)))
        assert buf.is_ready
        win = buf.get_window()
        assert win is not None
        assert win.shape == (64, 10)
        np.testing.assert_array_equal(win[:, 0], single)

    def test_wrap_around_oversized_chunks_and_chronological_order(self):
        rng = np.random.default_rng(7)
        win_len = 25
        buf = EEGRingBuffer(n_channels=64, window_samples=win_len)

        stream_parts = []
        # Cross wrap boundary multiple times with variable chunk sizes including > window_samples
        for size in (7, 10, 8, 13, 3, 25, 40, 1, 19, 12):
            chunk = rng.standard_normal((64, size))
            buf.push(chunk)
            stream_parts.append(chunk)
            full_stream = np.concatenate(stream_parts, axis=1)
            if full_stream.shape[1] < win_len:
                assert not buf.is_ready
                assert buf.get_window() is None
            else:
                assert buf.is_ready
                win = buf.get_window()
                assert win is not None
                assert win.shape == (64, win_len)
                assert win.flags["C_CONTIGUOUS"]
                np.testing.assert_array_equal(win, full_stream[:, -win_len:])

    def test_get_window_returns_copy(self):
        buf = EEGRingBuffer(n_channels=64, window_samples=8)
        data = np.ones((64, 8), dtype=np.float64) * 3.0
        buf.push(data)
        win = buf.get_window()
        assert win is not None
        win[:, :] = -999.0
        np.testing.assert_array_equal(buf.get_window(), data)

    def test_clear_resets_state(self):
        buf = EEGRingBuffer(n_channels=64, window_samples=16)
        buf.push(np.ones((64, 20), dtype=np.float64))
        assert buf.is_ready
        assert buf.get_window() is not None

        buf.clear()
        assert not buf.is_ready
        assert buf.get_window() is None
        np.testing.assert_array_equal(buf._buffer, 0.0)

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_non_finite_push_rejected_without_poisoning(self, bad_val):
        buf = EEGRingBuffer(n_channels=64, window_samples=10)
        good = np.arange(64 * 10, dtype=np.float64).reshape(64, 10)
        buf.push(good)
        assert buf.is_ready

        bad = np.ones((64, 4), dtype=np.float64)
        bad[17, 2] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            buf.push(bad)

        # Prior state must remain completely intact and finite
        win = buf.get_window()
        assert win is not None
        assert np.all(np.isfinite(win))
        np.testing.assert_array_equal(win, good)

    def test_concurrent_producer_consumer_thread_safety(self):
        buf = EEGRingBuffer(n_channels=64, window_samples=64)
        errors: list[BaseException] = []
        stop = threading.Event()
        windows_read = 0
        count_lock = threading.Lock()

        def producer(offset: float):
            try:
                for i in range(400):
                    val = offset + i
                    chunk = np.full((64, 7), val, dtype=np.float64)
                    buf.push(chunk)
            except BaseException as exc:
                errors.append(exc)

        def consumer():
            nonlocal windows_read
            try:
                while not stop.is_set():
                    w = buf.get_window()
                    if w is not None:
                        if w.shape != (64, 64) or not np.all(np.isfinite(w)):
                            raise AssertionError(f"Invalid window shape/values: {w.shape}")
                        # Every column must have identical value across all 64 channels (no torn write)
                        col_ptp = np.ptp(w, axis=0)
                        if not np.all(col_ptp == 0.0):
                            raise AssertionError(f"Torn column detected: max ptp={col_ptp.max()}")
                        with count_lock:
                            windows_read += 1
            except BaseException as exc:
                errors.append(exc)

        def clearer():
            try:
                for _ in range(40):
                    time.sleep(0.001)
                    buf.clear()
            except BaseException as exc:
                errors.append(exc)

        t_prod1 = threading.Thread(target=producer, args=(1000.0,))
        t_prod2 = threading.Thread(target=producer, args=(5000.0,))
        t_cons1 = threading.Thread(target=consumer)
        t_cons2 = threading.Thread(target=consumer)
        t_clr = threading.Thread(target=clearer)

        for t in (t_cons1, t_cons2, t_prod1, t_prod2, t_clr):
            t.start()
        for t in (t_prod1, t_prod2, t_clr):
            t.join(timeout=10.0)
        stop.set()
        for t in (t_cons1, t_cons2):
            t.join(timeout=10.0)

        assert not errors, f"Concurrency errors occurred: {errors}"
        assert windows_read > 0


# ==============================================================================
# EEGDataLoader DSP & FastICA tests
# ==============================================================================


class TestEEGDataLoaderDSP:
    def test_procedural_eeg_and_canonical_channels(self):
        loader = EEGDataLoader()
        loader._generate_procedural_eeg()
        assert loader.channel_names == STANDARD_64_CHANNELS
        assert len(loader.channel_names) == 64
        assert loader.raw_data is not None
        assert loader.raw_data.shape == (64, int(160.0 * 125.0))
        assert np.all(np.isfinite(loader.raw_data))
        assert len(loader.events) > 0

    def test_apply_dsp_filters_validity_and_bad_bounds(self):
        loader = EEGDataLoader()
        with pytest.raises(ValueError):
            loader.apply_dsp_filters()

        loader._generate_procedural_eeg()
        # Bad bandpass / notch bounds
        with pytest.raises(ValueError):
            loader.apply_dsp_filters(l_freq=0.0, h_freq=40.0)
        with pytest.raises(ValueError):
            loader.apply_dsp_filters(l_freq=30.0, h_freq=10.0)
        with pytest.raises(ValueError):
            loader.apply_dsp_filters(l_freq=1.0, h_freq=80.0)  # == Nyquist (80 Hz)
        with pytest.raises(ValueError):
            loader.apply_dsp_filters(l_freq=1.0, h_freq=40.0, notch_freq=80.0)
        with pytest.raises(ValueError):
            loader.apply_dsp_filters(l_freq=1.0, h_freq=40.0, notch_freq=-5.0)

        loader.apply_dsp_filters(l_freq=1.0, h_freq=40.0, notch_freq=60.0)
        assert loader.filtered_data is not None
        assert loader.filtered_data.shape == loader.raw_data.shape
        assert np.all(np.isfinite(loader.filtered_data))
        assert loader.gfp_envelope is not None
        assert np.all(np.isfinite(loader.gfp_envelope))

        # 60 Hz notch should attenuate the embedded 60 Hz line noise substantially
        raw_fft = np.abs(np.fft.rfft(loader.raw_data[10]))
        filt_fft = np.abs(np.fft.rfft(loader.filtered_data[10]))
        freqs = np.fft.rfftfreq(loader.n_samples, 1.0 / loader.sfreq)
        bin_60 = int(np.argmin(np.abs(freqs - 60.0)))
        assert filt_fft[bin_60] < raw_fft[bin_60] * 0.1

    def test_fastica_full_rank_subspace_preservation(self):
        loader = EEGDataLoader()
        loader._generate_procedural_eeg()
        loader.apply_dsp_filters()

        assert loader.ica_mixing is not None
        assert loader.ica_unmixing is not None
        assert loader.ica_sources is not None

        for preset, n_rej in [
            ("Ocular / Blinks (IC0)", 1),
            ("Ocular + Saccades (IC0, IC1)", 2),
            ("Aggressive EOG + EMG (IC0, IC1, IC2)", 3),
        ]:
            loader.apply_ica_rejection(preset)
            assert loader.spatial_proj is not None
            assert loader.clean_data is not None
            assert np.all(np.isfinite(loader.clean_data))

            # Must preserve full-rank complement (64 - n_rej), NOT collapse to n_ica_components=16!
            rank = int(np.linalg.matrix_rank(loader.spatial_proj, tol=1e-4))
            assert rank == 64 - n_rej, f"Preset {preset}: expected rank {64 - n_rej}, got {rank}"

            # Check non-artifact subspace variance is preserved accurately
            base_c = loader.base_filtered_data - loader.ica_mean
            clean_c = loader.clean_data - loader.ica_mean
            # Construct an orthonormal basis for the nullspace of W_rej (the unrejected subspace)
            W_rej = loader.ica_unmixing[:n_rej, :].astype(np.float64)
            _, _, Vt = np.linalg.svd(W_rej, full_matrices=True)
            Q_keep = Vt[n_rej:, :].T  # (64, 64 - n_rej)

            # Variance of centered EEG projected onto the kept subspace should match closely
            base_proj = Q_keep.T @ base_c
            clean_proj = Q_keep.T @ clean_c
            # Check total signal and variance in the orthogonal complement of A_rej are preserved exactly
            A_rej = loader.ica_mixing[:, :n_rej].astype(np.float64)
            _, _, Vt_a = np.linalg.svd(A_rej.T, full_matrices=True)
            Q_orth = Vt_a[n_rej:, :].T
            base_orth = Q_orth.T @ base_c
            clean_orth = Q_orth.T @ clean_c
            np.testing.assert_allclose(clean_orth, base_orth, rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(np.var(clean_orth), np.var(base_orth), rtol=1e-3)

            # Verify non-artifact spatial projection still retains substantial signal energy
            # (embedded blinks/saccades/alpha dominate raw variance, especially for 3 rejected ICs)
            assert np.var(clean_proj) > 0.4 * np.var(base_proj)
            assert np.var(clean_c) > 0.1 * np.var(base_c)

        # Toggle enabled swaps active filtered_data buffer
        loader.ica_enabled = True
        loader.apply_ica_rejection("Ocular / Blinks (IC0)")
        assert loader.filtered_data is loader.clean_data
        loader.ica_enabled = False
        loader.apply_ica_rejection("Ocular / Blinks (IC0)")
        assert loader.filtered_data is loader.base_filtered_data


# ==============================================================================
# PlaybackEngine tests
# ==============================================================================


class TestPlaybackEngine:
    @pytest.mark.parametrize("speed,expected_min_steps", [(0.05, 2), (0.1, 4)])
    def test_fractional_accumulator_slow_speeds(self, qapp, speed, expected_min_steps):
        loader = EEGDataLoader()
        loader._generate_procedural_eeg()
        loader.filtered_data = loader.raw_data.copy()

        engine = PlaybackEngine(loader)
        ring = EEGRingBuffer(n_channels=64, window_samples=320)
        engine.ring_buffer = ring
        engine.set_speed(speed)
        assert engine.playback_speed == pytest.approx(speed)

        # Simulate 20 ticks of 30 ms (0.6 s total)
        # At 160 Hz: 0.6 * 160 * 0.05 = 4.8 samples; 0.6 * 160 * 0.10 = 9.6 samples
        fake_now = [100.0]

        def fake_perf():
            return fake_now[0]

        with patch("neuromap.engine.time.perf_counter", side_effect=fake_perf):
            engine._last_tick_time = 100.0
            engine._sample_accum = 0.0
            for _ in range(20):
                fake_now[0] += 0.030
                engine._on_tick()

        assert engine.current_sample >= expected_min_steps
        expected_floor = int(0.6 * 160.0 * speed)
        assert abs(engine.current_sample - expected_floor) <= 1

    def test_seek_sample_clears_ring_buffer_and_emits_buffer_reset(self, qapp):
        loader = EEGDataLoader()
        loader._generate_procedural_eeg()
        loader.filtered_data = loader.raw_data.copy()

        engine = PlaybackEngine(loader)
        ring = EEGRingBuffer(n_channels=64, window_samples=16)
        engine.ring_buffer = ring
        ring.push(np.ones((64, 20), dtype=np.float64))
        assert ring.is_ready

        reset_events = []
        frame_events = []
        engine.buffer_reset.connect(lambda: reset_events.append(True))
        engine.frame_changed.connect(lambda s, t: frame_events.append((s, t)))

        engine.seek_sample(500)
        assert len(reset_events) == 1
        assert not ring.is_ready
        assert ring.get_window() is None
        assert frame_events == [(500, pytest.approx(500 / 160.0))]


# ==============================================================================
# Inference latency budget test
# ==============================================================================


def test_single_window_inference_latency_budget(fitted_synthetic_decoder):
    rng = np.random.default_rng(99)
    window = rng.standard_normal((64, 320)) * 1e-5
    # Warm-up (populates SOS cache)
    fitted_synthetic_decoder.predict_window(window, sfreq=160.0)

    latencies_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        fitted_synthetic_decoder.predict_window(window, sfreq=160.0)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(latencies_ms))
    assert median_ms < 20.0, f"Median inference latency {median_ms:.3f} ms exceeded 20 ms budget"
