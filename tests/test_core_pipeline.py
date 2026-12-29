"""Unit tests for the local Python Neuromap core DSP, parser, SQI, EA, decoder, drift, and advisor pipeline."""

from __future__ import annotations

import json
import numpy as np

from neuromap.config import DEFAULT_SELECTED_CHANNELS, ICA_PRESETS
from neuromap.decoder import decode_eeg_window
from neuromap.drift_guard import create_initial_drift_state, update_drift_guard_status
from neuromap.dsp import (
    DspFilterConfig,
    compute_filter_transfer_gain,
    compute_multi_channel_psd,
    zero_phase_filter_channel,
)
from neuromap.ea_calibration import fit_instant_open_loop_ea_calibration
from neuromap.engine import (
    create_physionet_procedural_recording,
    export_bids_metadata_json,
    export_filtered_csv_text,
    refilter_recording,
)
from neuromap.filter_advisor import TASK_GOALS, analyze_filters_locally
from neuromap.parsers import parse_csv_file
from neuromap.signal_quality import evaluate_signal_quality, interpolate_bad_channels


def test_dsp_filter_and_transfer_gain():
    sfreq = 160.0
    t = np.arange(800) / sfreq
    sig = 10.0 * np.sin(2 * np.pi * 10.0 * t) + 12.0 * np.sin(2 * np.pi * 60.0 * t)
    cfg = DspFilterConfig(low_hz=1.0, high_hz=40.0, notch_hz=60.0)
    filt = zero_phase_filter_channel(sig, sfreq, cfg)
    assert filt.shape == sig.shape
    freqs = np.array([10.0, 60.0], dtype=np.float32)
    gains = compute_filter_transfer_gain(freqs, sfreq, cfg)
    assert gains[0] > 0.7
    assert gains[1] < 0.05


def test_procedural_recording_and_refilter():
    rec = create_physionet_procedural_recording()
    assert rec.n_channels == 64
    assert rec.n_samples == 20000
    assert len(rec.events) > 10
    cleaned = refilter_recording(rec, DspFilterConfig(8.0, 30.0, 60.0), True, ICA_PRESETS[2])
    assert cleaned.ica_enabled is True
    assert cleaned.filter_config.low_hz == 8.0
    csv_txt = export_filtered_csv_text(cleaned, max_rows=20)
    assert "Sample_Index,Time_Sec" in csv_txt
    bids = json.loads(export_bids_metadata_json(cleaned, "riemannian_ts"))
    assert bids["EEGChannelCount"] == 64


def test_sqi_and_bad_channel_interpolation():
    sfreq = 160.0
    t = np.arange(320) / sfreq
    win = np.tile(10.0 * np.sin(2 * np.pi * 10.0 * t), (4, 1)).astype(np.float32)
    win[0] = 0.0  # FLATLINE
    names = ["C3", "Cz", "C4", "Pz"]
    report = evaluate_signal_quality(win, names, sfreq=sfreq)
    assert "C3" in report.bad_channels
    assert "FLATLINE" in report.active_flags
    repaired = interpolate_bad_channels(win, report.bad_channels, names)
    assert np.std(repaired[0]) > 1.0


def test_decoder_ea_calibration_drift_and_advisor():
    rec = create_physionet_procedural_recording()
    ea = fit_instant_open_loop_ea_calibration(
        rec.active_channels, rec.channel_names, rec.events, rec.sfreq
    )
    assert ea is not None
    assert ea.trial_count >= 4

    win = rec.active_channels[:, 1280:1600]
    sqi = evaluate_signal_quality(win, rec.channel_names, rec.sfreq)
    psd = compute_multi_channel_psd(win[:5], rec.sfreq)

    for dec_id in ("universal_brain", "riemannian_ts", "csp_lda", "fbcsp"):
        pred = decode_eeg_window(win, rec.channel_names, rec.sfreq, dec_id, 1, sqi, True, ea)
        assert pred.motor_label in ("Left Fist", "Rest", "Right Fist")
        assert pred.ea_aligned is True
        assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4

    drift = update_drift_guard_status(
        create_initial_drift_state(), 10.0, 0.4, sqi, psd, pred, "motor_erd", 62
    )
    assert len(drift.history) == 1

    for goal in TASK_GOALS:
        advice = analyze_filters_locally(rec.sfreq, rec.n_channels, goal, rec.filter_config, sqi, psd)
        assert len(advice.recommendations) == 3
        assert advice.diagnosis_summary


def test_csv_parser(tmp_path):
    csv_path = tmp_path / "sample.csv"
    lines = ["time,Fp1,C3,C4"]
    for i in range(64):
        t = i / 160.0
        lines.append(f"{t:.5f},{10*np.sin(t):.3f},{5*np.cos(t):.3f},{-5*np.sin(t):.3f}")
    csv_path.write_text("\n".join(lines), encoding="utf-8")
    parsed = parse_csv_file(csv_path)
    assert parsed.format_name == "CSV"
    assert parsed.channel_names == ["Fp1", "C3", "C4"]
    assert parsed.n_samples == 64
    assert DEFAULT_SELECTED_CHANNELS[0] == "Fp1"
