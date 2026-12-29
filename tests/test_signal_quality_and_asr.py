"""Tests for Upgrade #4: SignalQualityEstimator, bad-ch interpolation, CausalASR, and QC HUD."""

from __future__ import annotations

import numpy as np

from neuromap.artifact_rejection import CausalASR, SpatialArtifactPipeline
from neuromap.config import STANDARD_64_CHANNELS
from neuromap.qc_hud import SignalQualityHUDWidget
from neuromap.signal_quality import SignalQualityEstimator, interpolate_bad_channels


def _clean_eeg(n_ch: int = 64, n_t: int = 640, sfreq: float = 160.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_t) / sfreq
    data = rng.standard_normal((n_ch, n_t)) * 8.0  # 8 uV background
    data += 10.0 * np.sin(2.0 * np.pi * 10.5 * t)  # mu/alpha rhythm
    return data


def test_sqi_detects_flatline_rail_line_noise_blink_and_emg():
    sfreq = 160.0
    t = np.arange(640) / sfreq
    eeg = _clean_eeg(n_ch=64, n_t=640, sfreq=sfreq)

    # Inject controlled faults
    eeg[0] = 0.0  # Fp1 flatline
    eeg[1, 100:110] = 500.0  # Fpz rail saturation
    eeg[2] += 120.0 * np.sin(2.0 * np.pi * 60.0 * t)  # Fp2 60 Hz hum
    eeg[26] += 80.0 * np.sin(2.0 * np.pi * 40.0 * t)  # T7 EMG burst
    # High-kurtosis transient blink on F3 (ch 10)
    eeg[10] = np.random.default_rng(0).standard_normal(640) * 3.0
    eeg[10, 300:312] += 180.0 * np.hanning(12)

    est = SignalQualityEstimator(sfreq=sfreq, line_freq=60.0)
    report = est.evaluate(eeg, channel_names=STANDARD_64_CHANNELS, sfreq=sfreq)

    by_name = {c.name: c for c in report.channels}
    assert "FLATLINE" in by_name["Fp1"].flags and by_name["Fp1"].status == "BAD"
    assert "RAIL" in by_name["Fpz"].flags and by_name["Fpz"].status == "BAD"
    assert "LINE_NOISE" in by_name["Fp2"].flags and by_name["Fp2"].status == "BAD"
    assert "EMG" in by_name["T7"].flags
    assert "BLINK" in by_name["F3"].flags
    assert report.aggregate_sqi < 100.0


def test_interpolate_bad_channels_repairs_flatline():
    eeg = _clean_eeg(n_ch=64, n_t=320)
    orig_c3 = eeg[28].copy()
    eeg[28] = 0.0  # dead C3
    repaired = interpolate_bad_channels(eeg, bad_indices=[28], channel_names=STANDARD_64_CHANNELS)
    corr = np.corrcoef(orig_c3, repaired[28])[0, 1]
    assert corr > 0.60  # matches theoretical limit for 8 uV iid noise + 10 uV shared mu
    assert np.std(repaired[28]) > 1.0

    # Smooth spatial dipole field should recover almost exactly
    t = np.arange(320) / 160.0
    smooth = np.tile(15.0 * np.sin(2.0 * np.pi * 10.0 * t), (64, 1))
    smooth_dead = smooth.copy()
    smooth_dead[28] = 0.0
    smooth_rep = interpolate_bad_channels(smooth_dead, bad_indices=[28], channel_names=STANDARD_64_CHANNELS)
    assert np.corrcoef(smooth[28], smooth_rep[28])[0, 1] > 0.999
    assert np.allclose(smooth[28], smooth_rep[28], atol=1e-6)


def test_causal_asr_preserves_clean_and_attenuates_burst():
    clean = _clean_eeg(n_ch=16, n_t=1600, seed=1)
    test_clean = _clean_eeg(n_ch=16, n_t=320, seed=2)
    asr = CausalASR(cutoff_k=15.0).fit(clean)

    out_clean, frac_clean = asr.apply(test_clean)
    assert frac_clean == 0.0
    corr = np.corrcoef(test_clean.ravel(), out_clean.ravel())[0, 1]
    assert corr > 0.99

    # Inject large artifact burst
    corrupted = test_clean.copy()
    corrupted[:3, 120:160] += 400.0
    out_corr, frac_corr = asr.apply(corrupted)
    assert frac_corr > 0.0
    assert np.linalg.norm(out_corr) < np.linalg.norm(corrupted)


def test_spatial_artifact_pipeline_applies_ica_projection_and_qc_hud(qapp):
    pipe = SpatialArtifactPipeline(sfreq=160.0, enable_bad_ch_repair=False, enable_asr=False)
    proj = np.eye(8)
    proj[0, 0] = 0.0  # zero out ch 0
    pipe.set_ica_projection(proj, enabled=True)

    win = np.ones((8, 64), dtype=np.float64) * 1e-5
    cleaned = pipe.process(win, input_unit="V")
    assert np.allclose(cleaned[0], 0.0)
    assert np.allclose(cleaned[1:], 1e-5)

    # HUD smoke test
    est = SignalQualityEstimator(sfreq=160.0)
    report = est.evaluate(_clean_eeg(n_ch=64, n_t=320), channel_names=STANDARD_64_CHANNELS)
    hud = SignalQualityHUDWidget()
    hud.update_report(report)
    hud.update_latency(1.4, 2.3, asr_frac=0.1, asr_enabled=True)
    assert "SQI:" in hud.sqi_lbl.text()
    assert "ASR: 10% rej" in hud.latency_lbl.text()
    hud.close()
