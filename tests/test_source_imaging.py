"""Tests for Upgrade #3: sLORETA InverseKernelBuilder, μ/β ERD/ERS, laterality index, and Haufe patterns."""

from __future__ import annotations

import time

import numpy as np

from neuromap.config import STANDARD_64_CHANNELS
from neuromap.source_imaging import (
    InverseKernelBuilder,
    BandPowerTracker,
    compute_haufe_patterns,
    compute_laterality_index,
)


def _fibonacci_sphere(n_points: int, radius: float = 0.085) -> np.ndarray:
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return np.stack([x, y, z], axis=1)


def test_sloreta_dipole_recovery_and_latency_budget():
    # Upper hemisphere sensors (64) and cortical grid (400 vertices)
    all_s = _fibonacci_sphere(128, radius=0.095)
    sensors = all_s[all_s[:, 2] >= -0.01][:64]
    cortex = _fibonacci_sphere(400, radius=0.075)

    builder = InverseKernelBuilder(lambda2=0.05)
    K = builder.build(sensors, cortex)
    assert K.shape == (400, 64)

    # Inject synthetic focal dipole at a superior cortical vertex
    sup_idx = np.where(cortex[:, 2] > 0.04)[0]
    true_idx = int(sup_idx[len(sup_idx) // 2])
    sensor_obs = builder.leadfield[:, true_idx]

    t0 = time.perf_counter()
    for _ in range(100):
        src = builder.project(sensor_obs)
    per_call_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
    assert per_call_ms < 0.5

    est_idx = int(np.argmax(np.abs(src)))
    loc_err_mm = float(np.linalg.norm(cortex[est_idx] - cortex[true_idx]) * 1000.0)
    assert loc_err_mm < 15.0  # < 15 mm localization error


def test_haufe_patterns_expose_frontal_blink_leakage():
    rng = np.random.default_rng(42)
    n_ch, n_t = 16, 2000
    X = rng.standard_normal((n_ch, n_t)) * 1.0
    # Inject strong frontal blink source on ch 0, 1
    blink = rng.standard_normal(n_t) * 10.0
    X[0] += blink
    X[1] += blink

    # Spatial filter picking frontal blink
    W = np.zeros((1, n_ch))
    W[0, 0] = 0.5
    W[0, 1] = 0.5
    A = compute_haufe_patterns(X, W)
    assert A.shape == (1, n_ch)
    top2 = set(np.argsort(np.abs(A[0]))[-2:].tolist())
    assert top2 == {0, 1}


def test_band_power_erd_ers_and_laterality_index():
    sfreq = 160.0
    t = np.arange(320) / sfreq
    rng = np.random.default_rng(0)

    rest = rng.standard_normal((64, 320)) * 2.0 + 10.0 * np.sin(2.0 * np.pi * 10.0 * t)
    tracker = BandPowerTracker(sfreq=sfreq)
    tracker.fit_baseline(rest)

    # Right Fist -> contralateral LEFT (C3/FC3/CP3/C1) mu ERD (power drop)
    right_fist = rest.copy()
    for ch in ("C3", "FC3", "CP3", "C1"):
        idx = STANDARD_64_CHANNELS.index(ch)
        right_fist[idx] = rng.standard_normal(320) * 2.0 + 3.0 * np.sin(2.0 * np.pi * 10.0 * t)

    erd_pct, li_right = tracker.compute_erd_ers(right_fist, band="mu", channel_names=STANDARD_64_CHANNELS)
    assert erd_pct[STANDARD_64_CHANNELS.index("C3")] < -50.0
    assert li_right < -0.5

    # Left Fist -> contralateral RIGHT (C4/FC4/CP4/C2) mu ERD -> positive LI
    left_fist = rest.copy()
    for ch in ("C4", "FC4", "CP4", "C2"):
        idx = STANDARD_64_CHANNELS.index(ch)
        left_fist[idx] = rng.standard_normal(320) * 2.0 + 3.0 * np.sin(2.0 * np.pi * 10.0 * t)

    _, li_left = tracker.compute_erd_ers(left_fist, band="mu", channel_names=STANDARD_64_CHANNELS)
    assert li_left > 0.5
    assert compute_laterality_index(np.zeros(64), STANDARD_64_CHANNELS) == 0.0
