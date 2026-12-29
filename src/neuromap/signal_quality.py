"""Real-time per-channel EEG signal quality estimator and bad-channel interpolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .config import MONTAGE_2D_COORDS, STANDARD_64_CHANNELS


@dataclass
class ChannelQuality:
    """Signal quality metrics and flags for a single EEG channel."""

    name: str
    status: str  # "GOOD" | "WARN" | "BAD"
    sqi: float  # 0.0 (worst) to 100.0 (best)
    rms_uv: float
    ptp_uv: float
    line_noise_ratio: float
    emg_ratio: float
    kurtosis: float
    flags: tuple[str, ...] = ()


@dataclass
class SignalQualityReport:
    """Aggregate SQI telemetry across all active EEG channels."""

    channels: list[ChannelQuality] = field(default_factory=list)
    aggregate_sqi: float = 100.0
    bad_channels: list[str] = field(default_factory=list)
    warn_channels: list[str] = field(default_factory=list)
    active_flags: set[str] = field(default_factory=set)
    status_map: dict[str, str] = field(default_factory=dict)


class SignalQualityEstimator:
    """Vectorized rolling SQI detector (flatline, rails, 50/60 Hz hum, blinks, EMG)."""

    def __init__(
        self,
        sfreq: float = 160.0,
        line_freq: float = 60.0,
        flatline_ptp_uv: float = 0.5,
        rail_uv: float = 350.0,
        line_ratio_warn: float = 0.25,
        line_ratio_bad: float = 0.45,
        emg_ratio_warn: float = 0.9,
        emg_ratio_bad: float = 2.0,
        kurtosis_blink_thresh: float = 6.0,
    ) -> None:
        self.sfreq = float(sfreq)
        self.line_freq = float(line_freq)
        self.flatline_ptp_uv = float(flatline_ptp_uv)
        self.rail_uv = float(rail_uv)
        self.line_ratio_warn = float(line_ratio_warn)
        self.line_ratio_bad = float(line_ratio_bad)
        self.emg_ratio_warn = float(emg_ratio_warn)
        self.emg_ratio_bad = float(emg_ratio_bad)
        self.kurtosis_blink_thresh = float(kurtosis_blink_thresh)

    def evaluate(
        self,
        window_uv: np.ndarray,
        channel_names: Sequence[str] | None = None,
        sfreq: float | None = None,
    ) -> SignalQualityReport:
        """Evaluate signal quality on a (C, T) window in microvolts (µV)."""
        arr = np.asarray(window_uv, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 4:
            raise ValueError(f"Expected window shape (C, T) with T >= 4, got {arr.shape}.")

        n_ch, n_t = arr.shape
        rate = self.sfreq if sfreq is None else float(sfreq)
        names = (
            list(channel_names)
            if channel_names is not None
            else (STANDARD_64_CHANNELS[:n_ch] if n_ch <= len(STANDARD_64_CHANNELS) else [f"Ch{i}" for i in range(n_ch)])
        )

        # Clean non-finite entries for metric computation while flagging them
        non_finite_mask = ~np.all(np.isfinite(arr), axis=1)
        safe = np.nan_to_num(arr, nan=0.0, posinf=self.rail_uv * 2.0, neginf=-self.rail_uv * 2.0)
        centered = safe - np.mean(safe, axis=1, keepdims=True)

        rms = np.sqrt(np.mean(centered ** 2, axis=1))
        ptp = np.ptp(safe, axis=1)
        peak_abs = np.max(np.abs(safe), axis=1)

        # Excess kurtosis (Gaussian ≈ 0; blinks/pops > 6)
        var = np.mean(centered ** 2, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            kurt = np.where(var > 1e-9, np.mean(centered ** 4, axis=1) / (var ** 2) - 3.0, 0.0)

        # Vectorized Hann-windowed rFFT power spectrum
        win = np.hanning(n_t)
        spec = np.abs(np.fft.rfft(centered * win, axis=1)) ** 2
        freqs = np.fft.rfftfreq(n_t, d=1.0 / rate)

        broad_mask = (freqs >= 1.0) & (freqs <= min(0.49 * rate, 70.0))
        broad_pow = np.sum(spec[:, broad_mask], axis=1) + 1e-12

        line_bw = max(2.0, rate / n_t)
        line_mask = np.abs(freqs - self.line_freq) <= line_bw
        if np.any(line_mask) and self.line_freq < 0.5 * rate:
            line_ratio = np.sum(spec[:, line_mask], axis=1) / broad_pow
        else:
            line_ratio = np.zeros(n_ch, dtype=np.float64)

        mu_beta_mask = (freqs >= 8.0) & (freqs <= min(30.0, 0.49 * rate))
        emg_hi = min(50.0, 0.49 * rate)
        emg_mask = (freqs >= 30.0) & (freqs <= emg_hi)
        if np.any(emg_mask) and np.any(mu_beta_mask):
            emg_ratio = np.sum(spec[:, emg_mask], axis=1) / (np.sum(spec[:, mu_beta_mask], axis=1) + 1e-12)
        else:
            emg_ratio = np.zeros(n_ch, dtype=np.float64)

        channels: list[ChannelQuality] = []
        bad_channels: list[str] = []
        warn_channels: list[str] = []
        active_flags: set[str] = set()
        status_map: dict[str, str] = {}
        sqi_vals: list[float] = []

        for i in range(n_ch):
            flags: list[str] = []
            penalty = 0.0
            is_bad = False

            if non_finite_mask[i]:
                flags.append("NON_FINITE")
                penalty += 100.0
                is_bad = True
            if ptp[i] < self.flatline_ptp_uv:
                flags.append("FLATLINE")
                penalty += 90.0
                is_bad = True
            if peak_abs[i] >= self.rail_uv:
                flags.append("RAIL")
                penalty += 85.0
                is_bad = True
            if line_ratio[i] >= self.line_ratio_bad:
                flags.append("LINE_NOISE")
                penalty += 55.0
                is_bad = True
            elif line_ratio[i] >= self.line_ratio_warn:
                flags.append("LINE_NOISE")
                penalty += 25.0
            if emg_ratio[i] >= self.emg_ratio_bad:
                flags.append("EMG")
                penalty += 45.0
                is_bad = True
            elif emg_ratio[i] >= self.emg_ratio_warn:
                flags.append("EMG")
                penalty += 20.0
            if kurt[i] >= self.kurtosis_blink_thresh:
                flags.append("BLINK")
                penalty += 25.0

            sqi = max(0.0, min(100.0, 100.0 - penalty))
            if is_bad or sqi < 45.0:
                status = "BAD"
                bad_channels.append(names[i])
            elif flags or sqi < 80.0:
                status = "WARN"
                warn_channels.append(names[i])
            else:
                status = "GOOD"

            active_flags.update(flags)
            status_map[names[i]] = status
            sqi_vals.append(sqi)
            channels.append(
                ChannelQuality(
                    name=names[i],
                    status=status,
                    sqi=sqi,
                    rms_uv=float(rms[i]),
                    ptp_uv=float(ptp[i]),
                    line_noise_ratio=float(line_ratio[i]),
                    emg_ratio=float(emg_ratio[i]),
                    kurtosis=float(kurt[i]),
                    flags=tuple(flags),
                )
            )

        return SignalQualityReport(
            channels=channels,
            aggregate_sqi=float(np.mean(sqi_vals)) if sqi_vals else 0.0,
            bad_channels=bad_channels,
            warn_channels=warn_channels,
            active_flags=active_flags,
            status_map=status_map,
        )


def interpolate_bad_channels(
    data: np.ndarray,
    bad_indices: Sequence[int],
    channel_names: Sequence[str] | None = None,
    coords_2d: dict[str, tuple[float, float]] | None = None,
) -> np.ndarray:
    """Repair bad channels via regularized inverse-distance spatial interpolation."""
    out = np.array(data, dtype=np.float64, copy=True)
    if not bad_indices:
        return out

    n_ch = out.shape[0]
    bad_set = {int(idx) for idx in bad_indices if 0 <= int(idx) < n_ch}
    good_idx = [i for i in range(n_ch) if i not in bad_set]
    if not bad_set or not good_idx:
        return out

    names = list(channel_names) if channel_names is not None else STANDARD_64_CHANNELS[:n_ch]
    cmap = MONTAGE_2D_COORDS if coords_2d is None else coords_2d

    good_pts = []
    valid_good_idx = []
    for i in good_idx:
        if i < len(names) and names[i] in cmap:
            good_pts.append(cmap[names[i]])
            valid_good_idx.append(i)

    if not valid_good_idx:
        # Fallback: replace bad channel with mean of good channels
        mean_good = np.mean(out[good_idx], axis=0)
        for bi in bad_set:
            out[bi] = mean_good
        return out

    good_arr = np.asarray(good_pts, dtype=np.float64)
    for bi in bad_set:
        if bi < len(names) and names[bi] in cmap:
            b_pt = np.asarray(cmap[names[bi]], dtype=np.float64)
            dist_sq = np.sum((good_arr - b_pt) ** 2, axis=1) + 0.015
            weights = 1.0 / (dist_sq ** 1.5)
            weights /= np.sum(weights)
            out[bi] = weights @ out[valid_good_idx]
        else:
            out[bi] = np.mean(out[valid_good_idx], axis=0)
    return out
