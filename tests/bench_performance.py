"""Standalone streaming performance benchmark for Neuromap (160 Hz, 250 Hz, 500 Hz).

Measures:
- 2D and 3D IDW topomap matrix-multiply effective throughput (Hz / FPS)
- Single-window MotorImageryDecoder inference latency (p50, p95, p99 ms)
- Process CPU % and RSS RAM overhead (MB, baseline vs streaming) via psutil
- Worker queue lag (actual tick completion delta vs target 100 ms hop & overrun count)

Usage:
    QT_QPA_PLATFORM=offscreen /home/antigravity/.venvs/neuromap/bin/python tests/bench_performance.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import mne
import numpy as np
import psutil

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from neuromap.bci_worker import EEGRingBuffer
from neuromap.config import STANDARD_64_CHANNELS, UNIFIED_LUT_256
from neuromap.decoder import MotorImageryDecoder
from neuromap.engine import SharedInterpolationCache


def _make_synthetic_raw(sfreq: float, n_trials_per_class: int = 12, seed: int = 42) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    n_ch = len(STANDARD_64_CHANNELS)
    trial_s = 4.0
    total_trials = 2 * n_trials_per_class
    total_s = 1.0 + total_trials * trial_s + 1.0
    n_samples = int(round(total_s * sfreq))
    t = np.arange(n_samples, dtype=np.float64) / sfreq

    data = rng.standard_normal((n_ch, n_samples)) * 1e-5
    mu = np.sin(2.0 * np.pi * 10.5 * t) * 1.2e-5
    data += mu[np.newaxis, :]

    c3 = STANDARD_64_CHANNELS.index("C3")
    c4 = STANDARD_64_CHANNELS.index("C4")
    labels = np.array(["T1"] * n_trials_per_class + ["T2"] * n_trials_per_class)
    rng.shuffle(labels)

    onsets, durations, descs = [], [], []
    for i, lbl in enumerate(labels):
        onset = 1.0 + i * trial_s
        s0, s1 = int(round(onset * sfreq)), int(round((onset + trial_s) * sfreq))
        carrier = np.sin(2.0 * np.pi * 11.0 * t[s0:s1]) * 2.5e-5
        if lbl == "T1":
            data[c3, s0:s1] += carrier
            data[c4, s0:s1] -= 0.8 * mu[s0:s1]
        else:
            data[c4, s0:s1] += carrier
            data[c3, s0:s1] -= 0.8 * mu[s0:s1]
        onsets.append(onset)
        durations.append(trial_s)
        descs.append(str(lbl))

    info = mne.create_info(ch_names=list(STANDARD_64_CHANNELS), sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(mne.Annotations(onset=onsets, duration=durations, description=descs), verbose=False)
    return raw


def _build_synthetic_3d_idw_matrix(n_vertices: int = 3500, n_channels: int = 64) -> np.ndarray:
    """Create a realistic (3500, 64) float32 3D IDW interpolation matrix matching Brain3DWidget."""
    rng = np.random.default_rng(7)
    mesh_pts = rng.standard_normal((n_vertices, 3)).astype(np.float32)
    mesh_pts /= np.linalg.norm(mesh_pts, axis=1, keepdims=True) + 1e-6
    elec_pts = rng.standard_normal((n_channels, 3)).astype(np.float32)
    elec_pts /= np.linalg.norm(elec_pts, axis=1, keepdims=True) + 1e-6

    diff = mesh_pts[:, np.newaxis, :] - elec_pts[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1)) + 1e-4
    weights = 1.0 / (dist ** 2.5)
    weights /= np.sum(weights, axis=1, keepdims=True)
    return weights.astype(np.float32)


def benchmark_rate(sfreq: float, n_stream_seconds: float = 2.0, n_inf_calls: int = 120) -> dict[str, float]:
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    win_samples = int(round(2.0 * sfreq))
    raw = _make_synthetic_raw(sfreq=sfreq)
    decoder = MotorImageryDecoder()
    decoder.train(raw)

    ring = EEGRingBuffer(n_channels=64, window_samples=win_samples)
    cache = SharedInterpolationCache(STANDARD_64_CHANNELS)
    idw_2d = cache.idw_2d_matrix
    alpha_mask_2d = cache.alpha_mask_2d
    idw_3d = _build_synthetic_3d_idw_matrix(n_vertices=3500, n_channels=64)

    rng = np.random.default_rng(123)
    # 1) Single-window inference latency (p50, p95, p99)
    dummy_win = rng.standard_normal((64, win_samples)) * 1e-5
    decoder.predict_window(dummy_win, sfreq=sfreq)  # warm-up SOS cache

    lat_ms = np.empty(n_inf_calls, dtype=np.float64)
    for i in range(n_inf_calls):
        t0 = time.perf_counter()
        decoder.predict_window(dummy_win, sfreq=sfreq)
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0

    # 2) Topomap 2D & 3D IDW matrix multiply throughput (FPS / Hz)
    voltages = rng.standard_normal(64).astype(np.float32) * 20.0
    v_scale = 50.0
    n_render = 1000

    t0 = time.perf_counter()
    for _ in range(n_render):
        grid_flat = np.dot(idw_2d, voltages)
        v_norm = np.clip((grid_flat + v_scale) / (2.0 * v_scale), 0.0, 1.0)
        idx = (v_norm * 255.0).astype(np.uint8)
        rgba = UNIFIED_LUT_256[idx].reshape((128, 128, 4))
        rgba[:, :, 3] = (rgba[:, :, 3].astype(np.float32) * alpha_mask_2d).astype(np.uint8)
    dt_2d = time.perf_counter() - t0
    fps_2d = n_render / dt_2d

    t0 = time.perf_counter()
    for _ in range(n_render):
        _ = np.dot(idw_3d, voltages)
    dt_3d = time.perf_counter() - t0
    fps_3d = n_render / dt_3d

    # 3) Simulated real-time streaming loop (33 Hz chunk push + 10 Hz inference + 2D/3D IDW)
    hop_s = 0.100
    chunk_samples = max(1, int(round(sfreq * 0.030)))
    n_hops = int(round(n_stream_seconds / hop_s))
    stream_chunk = rng.standard_normal((64, chunk_samples)) * 1e-5
    # Pre-fill ring buffer
    ring.push(rng.standard_normal((64, win_samples)) * 1e-5)

    proc.cpu_percent(interval=None)  # prime CPU% counter
    t_stream_start = time.perf_counter()
    next_hop = t_stream_start + hop_s
    lags_ms: list[float] = []
    overruns = 0
    ticks_per_hop = max(1, int(round(hop_s / 0.030)))
    rss_peak_mb = rss_before_mb

    for h in range(n_hops):
        for _ in range(ticks_per_hop):
            ring.push(stream_chunk)
            _ = np.dot(idw_2d, voltages)
            _ = np.dot(idw_3d, voltages)

        sleep_s = next_hop - time.perf_counter()
        if sleep_s > 0:
            time.sleep(sleep_s)

        w = ring.get_window()
        assert w is not None
        decoder.predict_window(w, sfreq=sfreq)
        done_t = time.perf_counter()
        lag_ms = (done_t - next_hop) * 1000.0
        lags_ms.append(lag_ms)
        if lag_ms > hop_s * 1000.0:
            overruns += 1
        next_hop += hop_s
        rss_peak_mb = max(rss_peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))

    cpu_pct = proc.cpu_percent(interval=None)
    rss_delta_mb = rss_peak_mb - rss_before_mb

    return {
        "sfreq": sfreq,
        "window_samples": float(win_samples),
        "p50_ms": float(np.percentile(lat_ms, 50)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "p99_ms": float(np.percentile(lat_ms, 99)),
        "fps_2d": fps_2d,
        "fps_3d": fps_3d,
        "cpu_pct": cpu_pct,
        "rss_before_mb": rss_before_mb,
        "rss_peak_mb": rss_peak_mb,
        "rss_delta_mb": rss_delta_mb,
        "lag_p50_ms": float(np.percentile(lags_ms, 50)),
        "lag_max_ms": float(np.max(lags_ms)),
        "overruns": float(overruns),
        "n_hops": float(n_hops),
    }


def main() -> None:
    mne.set_log_level("WARNING")
    print("=" * 108)
    print("NEUROMAP 64-CHANNEL STREAMING PERFORMANCE BENCHMARK (10 Hz BCI Hop, 2.0 s Window)")
    print("=" * 108)
    header = (
        f"{'Rate':>7} | {'Win':>5} | {'Inf p50/p95/p99 (ms)':>22} | "
        f"{'2D IDW Hz':>10} | {'3D IDW Hz':>10} | {'CPU %':>6} | "
        f"{'RSS MB (dMB)':>16} | {'Lag p50/max (ms)':>17} | {'Overrun':>7}"
    )
    print(header)
    print("-" * len(header))

    for sfreq in (160.0, 250.0, 500.0):
        res = benchmark_rate(sfreq=sfreq)
        inf_str = f"{res['p50_ms']:5.2f} / {res['p95_ms']:5.2f} / {res['p99_ms']:5.2f}"
        rss_str = f"{res['rss_peak_mb']:6.1f} (+{res['rss_delta_mb']:4.1f})"
        lag_str = f"{res['lag_p50_ms']:5.2f} / {res['lag_max_ms']:5.2f}"
        ov_str = f"{int(res['overruns'])}/{int(res['n_hops'])}"
        print(
            f"{res['sfreq']:5.0f}Hz | {int(res['window_samples']):>5d} | {inf_str:>22} | "
            f"{res['fps_2d']:10.1f} | {res['fps_3d']:10.1f} | {res['cpu_pct']:6.1f} | "
            f"{rss_str:>16} | {lag_str:>17} | {ov_str:>7}"
        )

    print("=" * 108)


if __name__ == "__main__":
    main()
