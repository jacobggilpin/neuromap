"""Vectorized per-channel Signal Quality Index (SQI) estimator and IDW repair."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import MONTAGE_2D_COORDS, STANDARD_64_CHANNELS
from .dsp import compute_real_spectrum


@dataclass
class ChannelQuality:
    name: str
    status: str  # "GOOD" | "WARN" | "BAD"
    sqi: float
    rms_uv: float
    ptp_uv: float
    line_noise_ratio: float
    emg_ratio: float
    kurtosis: float
    flags: list[str]


@dataclass
class SignalQualityReport:
    channels: list[ChannelQuality]
    aggregate_sqi: float
    good_count: int
    warn_count: int
    bad_count: int
    bad_channels: list[str]
    warn_channels: list[str]
    active_flags: list[str]
    status_map: dict[str, str]
    max_line_noise_ratio: float
    max_emg_ratio: float
    max_blink_kurtosis: float


def evaluate_signal_quality(
    window_uv: np.ndarray,
    channel_names: list[str],
    sfreq: float = 160.0,
    line_freq: float = 60.0,
) -> SignalQualityReport:
    """Evaluate SQI (0..100) and detect flatlines, rail spikes, line noise, EMG, and blinks."""
    mat = np.asarray(window_uv, dtype=np.float64)
    n_ch, n_t = mat.shape
    channels: list[ChannelQuality] = []
    bad_channels: list[str] = []
    warn_channels: list[str] = []
    active_flag_set: set[str] = set()
    status_map: dict[str, str] = {}

    sqi_sum = 0.0
    max_line_ratio = 0.0
    max_emg_ratio = 0.0
    max_blink_kurt = 0.0
    line_bw = max(2.0, sfreq / max(1, n_t))
    max_broad = min(0.49 * sfreq, 70.0)
    emg_hi = min(50.0, 0.49 * sfreq)

    for i in range(n_ch):
        ch_data = mat[i]
        name = channel_names[i] if i < len(channel_names) else (STANDARD_64_CHANNELS[i] if i < len(STANDARD_64_CHANNELS) else f"Ch{i+1}")
        has_non_finite = not bool(np.all(np.isfinite(ch_data)))
        safe = np.where(np.isfinite(ch_data), ch_data, 0.0)

        mean = float(np.mean(safe))
        ptp = float(np.max(safe) - np.min(safe)) if n_t else 0.0
        peak_abs = float(np.max(np.abs(safe))) if n_t else 0.0
        diff = safe - mean
        var = float(np.mean(diff * diff))
        rms = float(np.sqrt(var))
        kurtosis = float(np.mean(diff**4) / (var * var) - 3.0) if var > 1e-9 else 0.0

        freqs, power = compute_real_spectrum(safe, sfreq)
        broad_pow = float(np.sum(power[(freqs >= 1.0) & (freqs <= max_broad)])) + 1e-12
        line_pow = float(np.sum(power[np.abs(freqs - line_freq) <= line_bw])) if line_freq < 0.5 * sfreq else 0.0
        mu_beta_pow = float(np.sum(power[(freqs >= 8.0) & (freqs <= min(30.0, 0.49 * sfreq))])) + 1e-12
        emg_pow = float(np.sum(power[(freqs >= 30.0) & (freqs <= emg_hi)]))

        line_ratio = line_pow / broad_pow
        emg_ratio = emg_pow / mu_beta_pow
        max_line_ratio = max(max_line_ratio, line_ratio)
        max_emg_ratio = max(max_emg_ratio, emg_ratio)
        max_blink_kurt = max(max_blink_kurt, kurtosis)

        flags: list[str] = []
        penalty = 0.0
        is_bad = False

        if has_non_finite:
            flags.append("NON_FINITE")
            penalty += 100.0
            is_bad = True
        if ptp < 0.5:
            flags.append("FLATLINE")
            penalty += 90.0
            is_bad = True
        if peak_abs >= 350.0:
            flags.append("RAIL")
            penalty += 85.0
            is_bad = True
        if line_ratio >= 0.45:
            flags.append("LINE_NOISE")
            penalty += 55.0
            is_bad = True
        elif line_ratio >= 0.22:
            flags.append("LINE_NOISE")
            penalty += 25.0
        if emg_ratio >= 2.0:
            flags.append("EMG")
            penalty += 45.0
            is_bad = True
        elif emg_ratio >= 0.85:
            flags.append("EMG")
            penalty += 20.0
        if kurtosis >= 5.2:
            flags.append("BLINK")
            penalty += 25.0

        sqi = max(0.0, min(100.0, 100.0 - penalty))
        if is_bad or sqi < 45.0:
            status = "BAD"
            bad_channels.append(name)
        elif flags or sqi < 80.0:
            status = "WARN"
            warn_channels.append(name)
        else:
            status = "GOOD"

        active_flag_set.update(flags)
        status_map[name] = status
        sqi_sum += sqi
        channels.append(
            ChannelQuality(
                name=name,
                status=status,
                sqi=sqi,
                rms_uv=rms,
                ptp_uv=ptp,
                line_noise_ratio=line_ratio,
                emg_ratio=emg_ratio,
                kurtosis=kurtosis,
                flags=flags,
            )
        )

    good_count = max(0, n_ch - len(bad_channels) - len(warn_channels))
    return SignalQualityReport(
        channels=channels,
        aggregate_sqi=sqi_sum / max(1, n_ch),
        good_count=good_count,
        warn_count=len(warn_channels),
        bad_count=len(bad_channels),
        bad_channels=bad_channels,
        warn_channels=warn_channels,
        active_flags=sorted(active_flag_set),
        status_map=status_map,
        max_line_noise_ratio=max_line_ratio,
        max_emg_ratio=max_emg_ratio,
        max_blink_kurtosis=max_blink_kurt,
    )


def interpolate_bad_channels(
    window_uv: np.ndarray, bad_names: list[str], channel_names: list[str]
) -> np.ndarray:
    """Repair bad channels via regularized inverse-distance weighting on the 2D montage."""
    out = np.array(window_uv, dtype=np.float32, copy=True)
    if not bad_names:
        return out
    bad_set = set(bad_names)
    good_idx = [i for i, ch in enumerate(channel_names) if ch not in bad_set and ch in MONTAGE_2D_COORDS]
    if not good_idx:
        return out

    good_coords = np.array([MONTAGE_2D_COORDS[channel_names[i]] for i in good_idx], dtype=np.float64)
    for i, ch in enumerate(channel_names):
        if ch not in bad_set or ch not in MONTAGE_2D_COORDS:
            continue
        tx, ty = MONTAGE_2D_COORDS[ch]
        dist_sq = (good_coords[:, 0] - tx) ** 2 + (good_coords[:, 1] - ty) ** 2 + 0.015
        w = 1.0 / (dist_sq ** 1.5)
        w /= float(np.sum(w))
        out[i] = w.astype(np.float32) @ window_uv[good_idx]
    return out
