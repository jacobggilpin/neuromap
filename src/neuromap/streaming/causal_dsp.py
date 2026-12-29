"""Stateful causal SOS filtering (exact zi continuity), filterbanks, and resampling."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfilt, tf2sos


class CausalSOSFilter:
    """Strictly causal stateful SOS bandpass + optional notch filter preserving exact zi."""

    def __init__(
        self,
        n_channels: int,
        sfreq: float,
        l_freq: float | None = 8.0,
        h_freq: float | None = 30.0,
        notch_freq: float | None = None,
        notch_q: float = 30.0,
        order: int = 4,
    ) -> None:
        if n_channels < 1:
            raise ValueError(f"n_channels must be >= 1, got {n_channels}.")
        if sfreq <= 0.0:
            raise ValueError(f"sfreq must be > 0, got {sfreq}.")

        self.n_channels = int(n_channels)
        self.sfreq = float(sfreq)
        nyq = 0.5 * self.sfreq

        sos_parts: list[np.ndarray] = []
        if l_freq is not None and h_freq is not None:
            if not (0.0 < l_freq < h_freq < nyq):
                raise ValueError(f"Bandpass ({l_freq}, {h_freq}) must satisfy 0 < low < high < {nyq}.")
            sos_parts.append(butter(order, [l_freq, h_freq], btype="bandpass", fs=self.sfreq, output="sos"))
        elif l_freq is not None:
            if not (0.0 < l_freq < nyq):
                raise ValueError(f"Highpass {l_freq} must satisfy 0 < f < {nyq}.")
            sos_parts.append(butter(order, l_freq, btype="highpass", fs=self.sfreq, output="sos"))
        elif h_freq is not None:
            if not (0.0 < h_freq < nyq):
                raise ValueError(f"Lowpass {h_freq} must satisfy 0 < f < {nyq}.")
            sos_parts.append(butter(order, h_freq, btype="lowpass", fs=self.sfreq, output="sos"))

        if notch_freq is not None:
            if not (0.0 < notch_freq < nyq):
                raise ValueError(f"Notch {notch_freq} must satisfy 0 < f < {nyq}.")
            b_n, a_n = iirnotch(notch_freq / nyq, Q=notch_q)
            sos_parts.append(tf2sos(b_n, a_n))

        if not sos_parts:
            raise ValueError("Specify at least one of l_freq, h_freq, or notch_freq.")

        self.sos: np.ndarray = np.vstack(sos_parts)
        self._zi: np.ndarray = np.zeros((self.sos.shape[0], self.n_channels, 2), dtype=np.float64)

    def reset(self) -> None:
        """Zero internal filter delay state (call on seek/loop/stream reconnect)."""
        self._zi.fill(0.0)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Filter a (C, T) chunk carrying exact zi state across chunk boundaries."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != self.n_channels:
            raise ValueError(f"Expected chunk shape ({self.n_channels}, T), got {arr.shape}.")
        if arr.shape[1] == 0:
            return arr.copy()
        out, self._zi = sosfilt(self.sos, arr, axis=-1, zi=self._zi)
        return np.asarray(out, dtype=np.float64)


class CausalFilterBank:
    """Multi-band stateful causal filterbank emitting (n_bands, C, T)."""

    def __init__(
        self,
        n_channels: int,
        sfreq: float,
        bands: Sequence[tuple[float, float]],
        order: int = 4,
    ) -> None:
        nyq = 0.5 * float(sfreq)
        self.bands = [(float(lo), float(hi)) for lo, hi in bands if 0.0 < lo < hi < nyq]
        if not self.bands:
            raise ValueError(f"No bands fit below Nyquist ({nyq} Hz).")
        self.filters = [
            CausalSOSFilter(n_channels=n_channels, sfreq=sfreq, l_freq=lo, h_freq=hi, order=order)
            for lo, hi in self.bands
        ]

    def reset(self) -> None:
        for flt in self.filters:
            flt.reset()

    def process(self, chunk: np.ndarray) -> np.ndarray:
        return np.stack([flt.process(chunk) for flt in self.filters], axis=0)


def resample_chunk(chunk: np.ndarray, src_sfreq: float, dst_sfreq: float) -> np.ndarray:
    """Polyphase anti-aliased resampling along time axis for arbitrary headset rates."""
    if math.isclose(src_sfreq, dst_sfreq, rel_tol=1e-6):
        return np.asarray(chunk, dtype=np.float64)
    src_i = int(round(src_sfreq * 100))
    dst_i = int(round(dst_sfreq * 100))
    g = math.gcd(src_i, dst_i)
    return np.asarray(resample_poly(chunk, dst_i // g, src_i // g, axis=-1), dtype=np.float64)
