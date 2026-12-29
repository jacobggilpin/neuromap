"""Shared pytest fixtures for the Neuromap test suite."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import mne
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from neuromap.config import STANDARD_64_CHANNELS


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Provide a single session-scoped QApplication for headless Qt tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest", "-platform", "offscreen"])
    return app


def wait_until(qapp: QApplication, predicate, timeout_s: float = 3.0, poll_s: float = 0.01) -> bool:
    """Process Qt events until predicate() returns True or timeout expires."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(poll_s)
    qapp.processEvents()
    return bool(predicate())


def make_synthetic_mi_raw(
    sfreq: float = 160.0,
    n_trials_per_class: int = 12,
    trial_duration_s: float = 4.0,
    seed: int = 0,
    separable: bool = True,
    snr: float = 2.0,
) -> mne.io.RawArray:
    """Create a 64-channel synthetic motor-imagery RawArray with T1/T2 annotations.

    When ``separable=True``, T1 (Left Fist) suppresses C4 mu (10 Hz) power and
    T2 (Right Fist) suppresses C3 mu (10 Hz) power, mimicking contralateral ERD.
    When ``separable=False``, T1 and T2 are drawn from the exact same distribution.
    """
    rng = np.random.default_rng(seed)
    n_ch = len(STANDARD_64_CHANNELS)
    total_trials = 2 * n_trials_per_class
    lead_s = 1.0
    tail_s = 1.0
    total_s = lead_s + total_trials * trial_duration_s + tail_s
    n_samples = int(round(total_s * sfreq))

    t = np.arange(n_samples, dtype=np.float64) / sfreq
    # Base noise in Volts (~10 uV RMS)
    data = rng.standard_normal((n_ch, n_samples)) * 1e-5
    # Add baseline mu rhythm (10.5 Hz) across all channels
    mu_wave = np.sin(2.0 * np.pi * 10.5 * t) * 1.2e-5
    data += mu_wave[np.newaxis, :]

    c3_idx = STANDARD_64_CHANNELS.index("C3")
    c4_idx = STANDARD_64_CHANNELS.index("C4")

    labels = np.array(["T1"] * n_trials_per_class + ["T2"] * n_trials_per_class)
    rng.shuffle(labels)

    onsets: list[float] = []
    durations: list[float] = []
    descriptions: list[str] = []

    for i, label in enumerate(labels):
        onset = lead_s + i * trial_duration_s
        s0 = int(round(onset * sfreq))
        s1 = int(round((onset + trial_duration_s) * sfreq))
        seg_t = t[s0:s1]
        carrier = np.sin(2.0 * np.pi * 11.0 * seg_t) * (snr * 1e-5)

        if separable:
            if label == "T1":
                data[c3_idx, s0:s1] += carrier
                data[c4_idx, s0:s1] -= 0.8 * mu_wave[s0:s1]
            else:
                data[c4_idx, s0:s1] += carrier
                data[c3_idx, s0:s1] -= 0.8 * mu_wave[s0:s1]

        onsets.append(onset)
        durations.append(trial_duration_s)
        descriptions.append(str(label))

    info = mne.create_info(ch_names=list(STANDARD_64_CHANNELS), sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    annotations = mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    raw.set_annotations(annotations, verbose=False)
    return raw


@pytest.fixture(scope="session")
def fitted_synthetic_decoder():
    """Return a fast, deterministically fitted MotorImageryDecoder for tests."""
    from neuromap.decoder import MotorImageryDecoder

    raw = make_synthetic_mi_raw(sfreq=160.0, n_trials_per_class=12, seed=123, separable=True, snr=3.0)
    decoder = MotorImageryDecoder(n_components=6)
    decoder.train(raw)
    return decoder
