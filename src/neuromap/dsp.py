"""Zero-phase IIR Biquad Butterworth bandpass/notch DSP and FFT PSD engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.signal import sosfiltfilt


@dataclass(frozen=True)
class DspFilterConfig:
    low_hz: float = 1.0
    high_hz: float = 40.0
    notch_hz: float = 60.0


@dataclass
class BandPowersPct:
    delta: float
    theta: float
    alpha_mu: float
    beta: float
    gamma: float


@dataclass
class PsdResult:
    freqs: np.ndarray
    power_db: np.ndarray
    power_linear: np.ndarray
    band_powers_pct: BandPowersPct
    peak_freq_hz: float


def _design_highpass_biquad(cutoff_hz: float, sfreq: float, q: float = math.sqrt(0.5)) -> np.ndarray:
    w0 = (2.0 * math.pi * cutoff_hz) / sfreq
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    a0 = 1.0 + alpha
    return np.array([(1.0 + cw) / 2.0 / a0, -(1.0 + cw) / a0, (1.0 + cw) / 2.0 / a0, 1.0, (-2.0 * cw) / a0, (1.0 - alpha) / a0], dtype=np.float64)


def _design_lowpass_biquad(cutoff_hz: float, sfreq: float, q: float = math.sqrt(0.5)) -> np.ndarray:
    w0 = (2.0 * math.pi * cutoff_hz) / sfreq
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    a0 = 1.0 + alpha
    return np.array([(1.0 - cw) / 2.0 / a0, (1.0 - cw) / a0, (1.0 - cw) / 2.0 / a0, 1.0, (-2.0 * cw) / a0, (1.0 - alpha) / a0], dtype=np.float64)


def _design_notch_biquad(notch_hz: float, sfreq: float, q: float = 22.0) -> np.ndarray:
    w0 = (2.0 * math.pi * notch_hz) / sfreq
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    a0 = 1.0 + alpha
    return np.array([1.0 / a0, (-2.0 * cw) / a0, 1.0 / a0, 1.0, (-2.0 * cw) / a0, (1.0 - alpha) / a0], dtype=np.float64)


def _build_sos(sfreq: float, cfg: DspFilterConfig) -> np.ndarray | None:
    nyq = sfreq * 0.5
    sections: list[np.ndarray] = []
    if 0.05 < cfg.low_hz < nyq - 0.5:
        sections.append(_design_highpass_biquad(cfg.low_hz, sfreq))
    if cfg.low_hz + 0.5 < cfg.high_hz < nyq - 0.5:
        sections.append(_design_lowpass_biquad(cfg.high_hz, sfreq))
    if 1.0 < cfg.notch_hz < nyq - 0.5:
        sections.append(_design_notch_biquad(cfg.notch_hz, sfreq, q=22.0))
    if not sections:
        return None
    return np.vstack(sections)


def zero_phase_filter_channel(raw: np.ndarray, sfreq: float, cfg: DspFilterConfig) -> np.ndarray:
    """Apply zero-phase forward-backward biquad filtering to a 1D signal."""
    x = np.asarray(raw, dtype=np.float64)
    if x.size < 16:
        return x.astype(np.float32, copy=True)
    finite = np.where(np.isfinite(x), x, 0.0)
    centered = finite - float(np.mean(finite))
    sos = _build_sos(sfreq, cfg)
    if sos is None:
        return centered.astype(np.float32)
    try:
        y = sosfiltfilt(sos, centered)
    except ValueError:
        y = centered
    return np.asarray(y, dtype=np.float32)


def zero_phase_filter_matrix(raw_matrix: np.ndarray, sfreq: float, cfg: DspFilterConfig) -> np.ndarray:
    """Vectorized zero-phase filtering across (C, T) channel matrix."""
    x = np.asarray(raw_matrix, dtype=np.float64)
    if x.ndim == 1:
        return zero_phase_filter_channel(x, sfreq, cfg)
    if x.shape[1] < 16:
        return x.astype(np.float32, copy=True)
    finite = np.where(np.isfinite(x), x, 0.0)
    centered = finite - np.mean(finite, axis=1, keepdims=True)
    sos = _build_sos(sfreq, cfg)
    if sos is None:
        return centered.astype(np.float32)
    try:
        y = sosfiltfilt(sos, centered, axis=1)
    except ValueError:
        y = centered
    return np.asarray(y, dtype=np.float32)


def compute_filter_transfer_gain(freqs: np.ndarray, sfreq: float, cfg: DspFilterConfig) -> np.ndarray:
    """Evaluate theoretical zero-phase power gain |H(f)|^4 for filter transfer preview."""
    f = np.asarray(freqs, dtype=np.float64)
    sos = _build_sos(sfreq, cfg)
    if sos is None or f.size == 0:
        return np.ones_like(f, dtype=np.float32)

    w = (2.0 * math.pi * f) / max(1.0, sfreq)
    z1 = np.exp(-1j * w)
    z2 = np.exp(-2j * w)
    gain = np.ones_like(f, dtype=np.float64)
    for sec in sos:
        b0, b1, b2, _a0, a1, a2 = sec
        num = b0 + b1 * z1 + b2 * z2
        den = 1.0 + a1 * z1 + a2 * z2
        mag_sq = (num.real**2 + num.imag**2) / np.maximum(1e-12, den.real**2 + den.imag**2)
        gain *= mag_sq * mag_sq  # zero-phase forward+backward squares magnitude-squared -> |H|^4
    return np.clip(gain, 1e-5, 1.5).astype(np.float32)


def compute_real_spectrum(signal: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed one-sided power spectrum using FFT."""
    x = np.asarray(signal, dtype=np.float64)
    length = x.size
    if length < 8:
        return np.array([0.0, 10.0, 20.0, 40.0], dtype=np.float32), np.full(4, 1e-3, dtype=np.float32)

    nfft = 64
    while nfft < length and nfft < 1024:
        nfft <<= 1
    count = min(length, nfft)
    seg = x[:count] - float(np.mean(x[:count]))
    win = np.hanning(count) if count > 1 else np.ones(1, dtype=np.float64)
    win_norm = float(np.sum(win * win))
    buf = np.zeros(nfft, dtype=np.float64)
    buf[:count] = seg * win
    spec = np.fft.rfft(buf)
    scale = 2.0 / max(1e-9, sfreq * win_norm)
    power = (spec.real**2 + spec.imag**2) * scale
    freqs = np.fft.rfftfreq(nfft, d=1.0 / max(1.0, sfreq))
    return freqs.astype(np.float32), power.astype(np.float32)


def compute_multi_channel_psd(channels: np.ndarray | list[np.ndarray], sfreq: float) -> PsdResult:
    """Compute averaged PSD and canonical EEG band percentages across channels."""
    if isinstance(channels, list):
        if not channels or len(channels[0]) < 8:
            return PsdResult(
                freqs=np.array([0.0, 10.0, 20.0, 40.0], dtype=np.float32),
                power_db=np.full(4, -20.0, dtype=np.float32),
                power_linear=np.full(4, 0.01, dtype=np.float32),
                band_powers_pct=BandPowersPct(20.0, 20.0, 25.0, 25.0, 10.0),
                peak_freq_hz=10.0,
            )
        mat = np.asarray(channels, dtype=np.float64)
    else:
        mat = np.asarray(channels, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[np.newaxis, :]
        if mat.shape[0] == 0 or mat.shape[1] < 8:
            return PsdResult(
                freqs=np.array([0.0, 10.0, 20.0, 40.0], dtype=np.float32),
                power_db=np.full(4, -20.0, dtype=np.float32),
                power_linear=np.full(4, 0.01, dtype=np.float32),
                band_powers_pct=BandPowersPct(20.0, 20.0, 25.0, 25.0, 10.0),
                peak_freq_hz=10.0,
            )

    accum: np.ndarray | None = None
    freqs: np.ndarray | None = None
    for row in mat:
        f, p = compute_real_spectrum(row, sfreq)
        if accum is None:
            freqs = f
            accum = p.astype(np.float64)
        else:
            accum += p
    assert freqs is not None and accum is not None
    mean_p = accum / max(1, mat.shape[0])
    power_db = (10.0 * np.log10(np.maximum(1e-6, mean_p))).astype(np.float32)

    delta = float(np.sum(mean_p[(freqs >= 0.5) & (freqs < 4.0)]))
    theta = float(np.sum(mean_p[(freqs >= 4.0) & (freqs < 8.0)]))
    alpha_mu = float(np.sum(mean_p[(freqs >= 8.0) & (freqs <= 12.5)]))
    beta = float(np.sum(mean_p[(freqs > 12.5) & (freqs <= 30.0)]))
    gamma = float(np.sum(mean_p[(freqs > 30.0) & (freqs <= 50.0)]))
    total = max(1e-9, delta + theta + alpha_mu + beta + gamma)

    band_mask = (freqs >= 1.5) & (freqs <= 45.0)
    if np.any(band_mask):
        sub_p = mean_p[band_mask]
        sub_f = freqs[band_mask]
        peak_freq_hz = float(sub_f[int(np.argmax(sub_p))])
    else:
        peak_freq_hz = 10.0

    return PsdResult(
        freqs=freqs,
        power_db=power_db,
        power_linear=mean_p.astype(np.float32),
        band_powers_pct=BandPowersPct(
            delta=(delta / total) * 100.0,
            theta=(theta / total) * 100.0,
            alpha_mu=(alpha_mu / total) * 100.0,
            beta=(beta / total) * 100.0,
            gamma=(gamma / total) * 100.0,
        ),
        peak_freq_hz=peak_freq_hz,
    )
