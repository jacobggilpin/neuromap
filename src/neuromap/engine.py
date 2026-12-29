"""EEGRecording state, PhysioNet S001 procedural sim, IDW 2D cache, FastICA cleaning, export."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import numpy as np

from .config import (
    ICA_PRESETS,
    LEFT_MOTOR_ROI,
    MONTAGE_2D_COORDS,
    PALETTE_COLORS,
    RIGHT_MOTOR_ROI,
    STANDARD_64_CHANNELS,
    StimulusEvent,
)
from .dsp import DspFilterConfig, zero_phase_filter_matrix
from .parsers import ParsedEEGFile, generate_fallback_events


@dataclass
class Interpolation2DCache:
    grid_res: int
    idw_matrix: np.ndarray  # (grid_res*grid_res, n_valid)
    alpha_mask: np.ndarray  # (grid_res*grid_res,)
    valid_channel_indices: list[int]
    valid_channel_names: list[str]


@dataclass
class EEGRecording:
    source_name: str
    source_kind: str  # "physionet_sim" | "uploaded_edf" | "uploaded_csv"
    sfreq: float
    n_channels: int
    n_samples: int
    duration: float
    channel_names: list[str]
    channel_colors: dict[str, str]
    raw_channels: np.ndarray  # (C, T) float32
    base_filtered_channels: np.ndarray
    clean_channels: np.ndarray
    active_channels: np.ndarray
    events: list[StimulusEvent]
    gfp_envelope: np.ndarray
    interp_2d: Interpolation2DCache
    filter_config: DspFilterConfig
    ica_enabled: bool
    ica_preset: str


def build_2d_interpolation_cache(channel_names: list[str], grid_res: int = 128) -> Interpolation2DCache:
    """Precompute IDW scalp interpolation weights and circular head alpha mask."""
    valid_indices: list[int] = []
    valid_names: list[str] = []
    coords: list[tuple[float, float]] = []

    for idx, ch in enumerate(channel_names):
        pos = MONTAGE_2D_COORDS.get(ch)
        if pos is not None:
            valid_indices.append(idx)
            valid_names.append(ch)
            coords.append(pos)

    gx = np.linspace(-1.05, 1.05, grid_res, dtype=np.float32)
    gy = np.linspace(1.05, -1.05, grid_res, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    rr = np.sqrt(xx * xx + yy * yy)
    alpha_mask = np.clip((1.015 - rr) / 0.03, 0.0, 1.0).reshape(-1)

    n_grid = grid_res * grid_res
    n_valid = len(coords)
    if n_valid == 0:
        return Interpolation2DCache(grid_res, np.zeros((n_grid, 1), dtype=np.float32), alpha_mask, [], [])

    coord_arr = np.asarray(coords, dtype=np.float32)
    dx = xx.reshape(-1, 1) - coord_arr[np.newaxis, :, 0]
    dy = yy.reshape(-1, 1) - coord_arr[np.newaxis, :, 1]
    weights = 1.0 / np.power(dx * dx + dy * dy + 0.012, 1.15)
    weights /= np.maximum(1e-12, np.sum(weights, axis=1, keepdims=True))
    weights[alpha_mask <= 0.0] = 0.0

    return Interpolation2DCache(
        grid_res=grid_res,
        idw_matrix=weights.astype(np.float32),
        alpha_mask=alpha_mask.astype(np.float32),
        valid_channel_indices=valid_indices,
        valid_channel_names=valid_names,
    )


def compute_gfp_envelope(channels: np.ndarray, target_pts: int = 800) -> np.ndarray:
    """Compute normalized Global Field Power (GFP) sparkline across recording."""
    if channels.size == 0 or channels.shape[1] == 0:
        return np.full(target_pts, 0.5, dtype=np.float32)
    n_samp = channels.shape[1]
    step = max(1, n_samp // target_pts)
    sub = channels[:, ::step][:, :target_pts].astype(np.float64)
    gfp = np.std(sub, axis=0)
    span = max(1e-6, float(np.max(gfp) - np.min(gfp)))
    return (((gfp - float(np.min(gfp))) / span) * 0.8 + 0.1).astype(np.float32)


def compute_ica_cleaned_channels(
    base_filtered: np.ndarray, channel_names: list[str], preset: str
) -> np.ndarray:
    """Spatial subspace artifact cleaning (IC0 frontal blinks, IC1 lateral saccades, IC2 temporal EMG)."""
    clean = np.array(base_filtered, dtype=np.float32, copy=True)
    n_ch, n_samp = clean.shape
    if n_ch == 0 or n_samp == 0:
        return clean

    upper_map = {ch.upper(): i for i, ch in enumerate(channel_names)}

    # IC0: Vertical EOG / Frontal Blinks
    frontal_ids = [upper_map[k] for k in ("FP1", "FPZ", "FP2", "AF3", "AFZ", "AF4") if k in upper_map]
    if frontal_ids:
        ic0 = np.mean(clean[frontal_ids], axis=0)
        ic0_var = float(np.dot(ic0, ic0)) + 1e-6
        for c in range(n_ch):
            coord = MONTAGE_2D_COORDS.get(channel_names[c])
            falloff = max(0.0, (coord[1] - 0.25) / 0.65) if coord else 0.15
            if falloff <= 0.02:
                continue
            beta = (float(np.dot(clean[c], ic0)) / ic0_var) * min(1.0, falloff * 1.15)
            clean[c] -= beta * ic0

    # IC1: Lateral Saccades (F7 - F8 horizontal EOG dipole)
    if preset in ("Ocular + Saccades (IC0, IC1)", "Aggressive EOG + EMG (IC0, IC1, IC2)"):
        f7 = upper_map.get("F7")
        f8 = upper_map.get("F8")
        if f7 is not None and f8 is not None:
            ic1 = (clean[f7] - clean[f8]) * 0.5
            ic1_var = float(np.dot(ic1, ic1)) + 1e-6
            for c in range(n_ch):
                coord = MONTAGE_2D_COORDS.get(channel_names[c])
                lat_w = abs(coord[0]) * max(0.0, coord[1] + 0.2) if coord else 0.0
                if lat_w < 0.25:
                    continue
                beta = (float(np.dot(clean[c], ic1)) / ic1_var) * min(0.95, lat_w)
                clean[c] -= beta * ic1

    # IC2: Temporal high-frequency EMG smoothing
    if preset == "Aggressive EOG + EMG (IC0, IC1, IC2)":
        temp_ids = [upper_map[k] for k in ("T7", "T8", "T9", "T10", "FT7", "FT8", "TP7", "TP8") if k in upper_map]
        for idx in temp_ids:
            ch = clean[idx]
            if ch.size >= 3:
                smoothed = ch.copy()
                smoothed[1:-1] = 0.25 * ch[:-2] + 0.5 * ch[1:-1] + 0.25 * ch[2:]
                clean[idx] = smoothed

    return clean


def _build_recording_from_raw(
    source_name: str,
    source_kind: str,
    sfreq: float,
    channel_names: list[str],
    raw_channels: np.ndarray,
    events: list[StimulusEvent],
    filter_config: DspFilterConfig,
    ica_enabled: bool = False,
    ica_preset: str = ICA_PRESETS[0],
) -> EEGRecording:
    n_channels, n_samples = raw_channels.shape
    duration = n_samples / max(1.0, sfreq)
    channel_colors = {ch: PALETTE_COLORS[i % len(PALETTE_COLORS)] for i, ch in enumerate(channel_names)}

    base_filtered = zero_phase_filter_matrix(raw_channels, sfreq, filter_config)
    clean_channels = compute_ica_cleaned_channels(base_filtered, channel_names, ica_preset)
    active_channels = clean_channels if ica_enabled else base_filtered
    gfp_env = compute_gfp_envelope(active_channels)
    interp_2d = build_2d_interpolation_cache(channel_names, grid_res=128)

    return EEGRecording(
        source_name=source_name,
        source_kind=source_kind,
        sfreq=sfreq,
        n_channels=n_channels,
        n_samples=n_samples,
        duration=duration,
        channel_names=channel_names,
        channel_colors=channel_colors,
        raw_channels=np.asarray(raw_channels, dtype=np.float32),
        base_filtered_channels=base_filtered,
        clean_channels=clean_channels,
        active_channels=active_channels,
        events=events,
        gfp_envelope=gfp_env,
        interp_2d=interp_2d,
        filter_config=filter_config,
        ica_enabled=ica_enabled,
        ica_preset=ica_preset,
    )


def create_physionet_procedural_recording(
    filter_config: DspFilterConfig | None = None,
) -> EEGRecording:
    """Create reproducible 64-channel PhysioNet S001 Motor Imagery procedural recording."""
    cfg = filter_config or DspFilterConfig(low_hz=1.0, high_hz=40.0, notch_hz=60.0)
    sfreq = 160.0
    duration = 125.0
    n_samples = int(round(sfreq * duration))
    channel_names = list(STANDARD_64_CHANNELS)
    n_channels = len(channel_names)
    events = generate_fallback_events(duration, sfreq)

    rng = np.random.default_rng(42)
    t = np.arange(n_samples, dtype=np.float64) / sfreq

    left_env = np.ones(n_samples, dtype=np.float64)
    right_env = np.ones(n_samples, dtype=np.float64)
    for ev in events:
        s0 = max(0, ev.start_sample)
        s1 = min(n_samples, ev.end_sample)
        if s1 <= s0:
            continue
        u = np.linspace(0.0, 1.0, s1 - s0, dtype=np.float64)
        ramp = np.sin(np.pi * u)
        if ev.event_id == "T1":  # Left Fist -> C4 ERD
            right_env[s0:s1] = 1.0 - 0.58 * ramp
            left_env[s0:s1] = 1.0 + 0.12 * ramp
        elif ev.event_id == "T2":  # Right Fist -> C3 ERD
            left_env[s0:s1] = 1.0 - 0.58 * ramp
            right_env[s0:s1] = 1.0 + 0.12 * ramp

    left_motor_set = set(LEFT_MOTOR_ROI) | {"C5", "FC5", "CP5"}
    right_motor_set = set(RIGHT_MOTOR_ROI) | {"C6", "FC6", "CP6"}
    temporal_emg_set = {"T7", "T8", "T9", "T10"}

    # Blink train every 6.5 s
    blink_train = np.zeros(n_samples, dtype=np.float64)
    dur_pts = int(0.35 * sfreq)
    blink_win = 0.5 * (1.0 - np.cos((2.0 * np.pi * np.arange(dur_pts)) / max(1, dur_pts - 1))) * 78.0
    b_time = 3.0
    while b_time < duration - 2.0:
        b_idx = int(b_time * sfreq)
        end = min(n_samples, b_idx + dur_pts)
        blink_train[b_idx:end] += blink_win[: end - b_idx]
        b_time += 6.5

    # Lateral saccades every 9.0 s
    saccade_train = np.zeros(n_samples, dtype=np.float64)
    s_pts = int(0.25 * sfreq)
    s_win = np.sin((np.pi * np.arange(s_pts)) / max(1, s_pts)) * 38.0
    s_time = 5.0
    while s_time < duration - 3.0:
        s_idx = int(s_time * sfreq)
        end = min(n_samples, s_idx + s_pts)
        saccade_train[s_idx:end] += s_win[: end - s_idx]
        s_time += 9.0

    line_noise = 4.2 * np.sin(2.0 * np.pi * 60.0 * t)
    raw = np.zeros((n_channels, n_samples), dtype=np.float32)

    from scipy.signal import lfilter

    for c, ch_name in enumerate(channel_names):
        white = rng.standard_normal(n_samples) * 1.15
        pink = lfilter([1.0], [1.0, -0.96], white)
        coord = MONTAGE_2D_COORDS.get(ch_name, (0.0, 0.0))
        posterior_boost = 1.35 if coord[1] < -0.35 else 1.0
        erd_mod = left_env if ch_name in left_motor_set else (right_env if ch_name in right_motor_set else 1.0)

        sig = (
            pink
            + 14.5 * posterior_boost * erd_mod * np.sin(2.0 * np.pi * 10.2 * t + c * 0.18)
            + 6.2 * erd_mod * np.sin(2.0 * np.pi * 20.5 * t + c * 0.35)
            + 6.5 * np.sin(2.0 * np.pi * 6.0 * t + c * 0.11)
            + 11.0 * np.sin(2.0 * np.pi * 0.28 * t + c * 0.05)
            + line_noise
        )
        if ch_name in ("Fp1", "Fp2"):
            sig += blink_train
        elif ch_name == "Fpz":
            sig += blink_train * 1.15
        elif ch_name in ("AF3", "AF4", "AFz"):
            sig += blink_train * 0.48
        if ch_name == "F7":
            sig += saccade_train
        elif ch_name == "F8":
            sig -= saccade_train
        if ch_name in temporal_emg_set:
            burst = np.maximum(0.0, np.sin(2.0 * np.pi * 0.12 * t + c))
            sig += burst * 9.5 * np.sin(2.0 * np.pi * 39.0 * t + c * 0.52) + burst * rng.standard_normal(n_samples) * 4.5
        raw[c] = sig.astype(np.float32)

    return _build_recording_from_raw(
        source_name="PhysioNet S001 · Run 04 (64-ch Motor Imagery)",
        source_kind="physionet_sim",
        sfreq=sfreq,
        channel_names=channel_names,
        raw_channels=raw,
        events=events,
        filter_config=cfg,
    )


def build_recording_from_parsed_file(parsed: ParsedEEGFile, filter_config: DspFilterConfig) -> EEGRecording:
    return _build_recording_from_raw(
        source_name=parsed.source_name,
        source_kind="uploaded_edf" if parsed.format_name == "EDF" else "uploaded_csv",
        sfreq=parsed.sfreq,
        channel_names=parsed.channel_names,
        raw_channels=parsed.raw_channels,
        events=parsed.events,
        filter_config=filter_config,
    )


def refilter_recording(
    rec: EEGRecording,
    filter_config: DspFilterConfig,
    ica_enabled: bool,
    ica_preset: str,
) -> EEGRecording:
    filters_changed = rec.filter_config != filter_config
    base_filtered = (
        zero_phase_filter_matrix(rec.raw_channels, rec.sfreq, filter_config)
        if filters_changed
        else rec.base_filtered_channels
    )
    clean_channels = (
        compute_ica_cleaned_channels(base_filtered, rec.channel_names, ica_preset)
        if (filters_changed or rec.ica_preset != ica_preset)
        else rec.clean_channels
    )
    active_channels = clean_channels if ica_enabled else base_filtered
    return EEGRecording(
        source_name=rec.source_name,
        source_kind=rec.source_kind,
        sfreq=rec.sfreq,
        n_channels=rec.n_channels,
        n_samples=rec.n_samples,
        duration=rec.duration,
        channel_names=rec.channel_names,
        channel_colors=rec.channel_colors,
        raw_channels=rec.raw_channels,
        base_filtered_channels=base_filtered,
        clean_channels=clean_channels,
        active_channels=active_channels,
        events=rec.events,
        gfp_envelope=compute_gfp_envelope(active_channels),
        interp_2d=rec.interp_2d,
        filter_config=filter_config,
        ica_enabled=ica_enabled,
        ica_preset=ica_preset,
    )


def export_filtered_csv_text(rec: EEGRecording, max_rows: int = 16000) -> str:
    header = ",".join(["Sample_Index", "Time_Sec", *rec.channel_names])
    rows = [header]
    limit = min(rec.n_samples, max_rows)
    for i in range(limit):
        t_val = f"{i / rec.sfreq:.4f}"
        vals = ",".join(f"{rec.active_channels[c, i]:.2f}" for c in range(rec.n_channels))
        rows.append(f"{i},{t_val},{vals}")
    return "\n".join(rows)


def export_bids_metadata_json(rec: EEGRecording, decoder_name: str) -> str:
    payload = {
        "TaskName": "MotorImageryLocalWorkstation",
        "SamplingFrequency": rec.sfreq,
        "PowerLineFrequency": rec.filter_config.notch_hz,
        "EEGChannelCount": rec.n_channels,
        "RecordingDuration": round(rec.duration, 3),
        "RecordingType": "continuous",
        "SoftwareFilters": {
            "ButterworthBandpass": {
                "HighPassHz": rec.filter_config.low_hz,
                "LowPassHz": rec.filter_config.high_hz,
            },
            "NotchHz": rec.filter_config.notch_hz,
            "FastICA": {
                "Enabled": rec.ica_enabled,
                "Preset": rec.ica_preset,
            },
        },
        "NeuromapProvenance": {
            "Source": rec.source_name,
            "ActiveDecoder": decoder_name,
            "GeneratedAt": datetime.now(timezone.utc).isoformat(),
            "Channels": rec.channel_names,
            "EventCount": len(rec.events),
        },
    }
    return json.dumps(payload, indent=2)
