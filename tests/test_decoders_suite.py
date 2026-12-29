"""Tests for Upgrade #1: Pluggable decoders, FBCSP, Riemannian TS+EA, Rest abstention, and epoch gating."""

from __future__ import annotations

import numpy as np
import pytest

from neuromap.bci_worker import EEGRingBuffer
from neuromap.decoder import create_decoder, list_decoders, load_decoder
from neuromap.decoders.base import (
    PredictionResult,
    compute_calibration_metrics,
    compute_rest_fpr_per_min,
)
from neuromap.decoders.riemannian import (
    EuclideanAligner,
    compute_trial_covariances,
)
from neuromap.workstation import AnalysisPanelWidget


def _make_separable_epochs(
    n_per_class: int = 12,
    n_channels: int = 16,
    n_times: int = 320,
    sfreq: float = 160.0,
    include_rest: bool = False,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_times, dtype=np.float64) / sfreq
    mu_wave = np.sin(2.0 * np.pi * 10.5 * t) * 1.2e-5
    beta_wave = np.sin(2.0 * np.pi * 22.0 * t) * 0.8e-5
    n_classes = 3 if include_rest else 2
    X = rng.standard_normal((n_per_class * n_classes, n_channels, n_times)) * 2e-6
    y = np.repeat(np.arange(n_classes, dtype=np.int64), n_per_class)
    groups = np.tile(np.arange(3, dtype=np.int64), n_per_class * n_classes // 3 + 1)[: len(y)]

    # Left hemisphere (ch 0..3) ERD for class 1; Right hemisphere (ch 4..7) ERD for class 0
    for i, label in enumerate(y):
        if label == 0:
            X[i, : min(4, n_channels)] += mu_wave
        elif label == 1:
            X[i, min(4, n_channels) : min(8, n_channels)] += mu_wave + beta_wave
        else:
            X[i, : min(8, n_channels)] += 0.5 * mu_wave
    return X, y, groups


def test_registry_contains_all_decoders():
    ids = list_decoders()
    assert {"csp_lda", "fbcsp", "riemannian_ts"}.issubset(set(ids))


@pytest.mark.parametrize("decoder_id", ["csp_lda", "fbcsp", "riemannian_ts"])
@pytest.mark.parametrize("n_ch", [8, 16, 32])
def test_decoder_variable_channels_and_roundtrip(tmp_path, decoder_id, n_ch):
    X, y, groups = _make_separable_epochs(n_per_class=10, n_channels=n_ch, n_times=320)
    dec = create_decoder(decoder_id)
    metrics = dec.fit(X, y, sfreq=160.0, groups=groups, cv_protocol="runwise")
    assert metrics["n_channels"] == n_ch
    assert metrics["cv_accuracy"] >= 0.65

    res = dec.predict_result(X[0], sfreq=160.0, stream_epoch=7)
    assert isinstance(res, PredictionResult)
    assert res.stream_epoch == 7
    assert np.isclose(sum(res.probabilities.values()), 1.0, atol=1e-6)
    assert res.latency_ms < 50.0

    patterns = dec.get_spatial_patterns()
    assert patterns is not None and patterns.shape[-1] == n_ch

    path = tmp_path / f"{decoder_id}_{n_ch}.joblib"
    dec.save(path)
    loaded = load_decoder(path)
    assert loaded.decoder_id == decoder_id
    res2 = loaded.predict_result(X[0], sfreq=160.0)
    assert res2.label == res.label
    assert np.isclose(res2.confidence, res.confidence, atol=1e-9)


def test_riemannian_spd_and_euclidean_alignment_identity():
    X, _, _ = _make_separable_epochs(n_per_class=10, n_channels=12, n_times=320)
    covs = compute_trial_covariances(X, shrinkage="lw")
    for c in covs:
        assert np.allclose(c, c.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(c)
        assert np.all(eigvals > 0.0)

    ea = EuclideanAligner().fit(X)
    X_aligned = ea.transform(X)
    aligned_covs = compute_trial_covariances(X_aligned, shrinkage="none")
    mean_aligned = np.mean(aligned_covs, axis=0)
    # Off-diagonals vanish and diagonal converges near 1
    assert np.allclose(mean_aligned, np.eye(12), atol=0.15)


def test_3class_and_abstention_threshold():
    X, y, groups = _make_separable_epochs(n_per_class=10, n_channels=12, n_times=320, include_rest=True)
    dec = create_decoder("riemannian_ts", abstention_threshold=0.999)
    metrics = dec.fit(X, y, sfreq=160.0, groups=groups, cv_protocol="kfold")
    assert metrics["n_classes"] == 3
    res = dec.predict_result(X[0], sfreq=160.0)
    if res.confidence < 0.999:
        assert res.abstained is True
        assert res.label == "Rest"


def test_calibration_and_rest_fpr_metrics():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_prob = np.array([
        [0.9, 0.05, 0.05],
        [0.8, 0.1, 0.1],
        [0.1, 0.85, 0.05],
        [0.2, 0.7, 0.1],
        [0.1, 0.1, 0.8],
        [0.7, 0.1, 0.2],
    ])
    m = compute_calibration_metrics(y_true, y_prob)
    assert 0.0 <= m["balanced_accuracy"] <= 1.0
    assert -1.0 <= m["cohen_kappa"] <= 1.0
    assert 0.0 <= m["brier_score"] <= 2.0
    assert 0.0 <= m["ece"] <= 1.0

    rest_probs = np.array([[0.8, 0.1, 0.1], [0.2, 0.2, 0.6], [0.4, 0.4, 0.2]])
    fpr = compute_rest_fpr_per_min(rest_probs, np.array([2, 2, 2]), hop_sec=1.0, abstention_threshold=0.6)
    assert np.isclose(fpr, 20.0)


def test_workstation_drops_stale_stream_epoch_predictions(qapp):
    panel = AnalysisPanelWidget(model_path="/nonexistent/model.joblib")
    panel.bci_buffer.push(np.zeros((64, 320), dtype=np.float64))
    panel.bci_buffer.clear()
    panel.bci_buffer.push(np.zeros((64, 320), dtype=np.float64))
    panel.reset_display()
    cur_epoch = panel.bci_buffer.stream_epoch
    assert cur_epoch == 1

    # Stale result from epoch 0 must be ignored
    stale = PredictionResult(
        label="Right Fist",
        confidence=0.95,
        probabilities={"Left Fist": 0.05, "Right Fist": 0.95},
        latency_ms=1.5,
        stream_epoch=cur_epoch - 1,
    )
    panel._on_bci_result(stale)
    assert panel.pred_lbl.text() == "WAITING FOR STREAM"

    # Fresh result from current epoch must update UI
    fresh = PredictionResult(
        label="Left Fist",
        confidence=0.88,
        probabilities={"Left Fist": 0.88, "Right Fist": 0.12},
        latency_ms=1.2,
        stream_epoch=cur_epoch,
    )
    panel._on_bci_result(fresh)
    assert panel.pred_lbl.text() == "LEFT FIST"
    panel.close()


def test_ring_buffer_clear_advances_stream_epoch():
    buf = EEGRingBuffer(n_channels=8, window_samples=16)
    assert buf.stream_epoch == 0
    buf.push(np.ones((8, 16)))
    win, ep = buf.get_window_with_epoch()
    assert win.shape == (8, 16) and ep == 0
    buf.clear()
    assert buf.stream_epoch == 1
    assert buf.get_window_with_epoch() is None
