"""Abstract real-time EEG streaming spine contracts and dynamic montage mapping."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..config import STANDARD_64_CHANNELS

_UNIT_SCALE_TO_VOLTS = {
    "v": 1.0,
    "mv": 1e-3,
    "uv": 1e-6,
    "µv": 1e-6,
}


@dataclass
class EEGChunk:
    """Canonical timestamped EEG packet passed through the streaming spine."""

    samples_v: np.ndarray  # shape (C, T), float64, Volts
    timestamps: np.ndarray  # shape (T,), float64, monotonic seconds
    sfreq: float
    channel_names: list[str]
    markers: list[tuple[float, str]] = field(default_factory=list)
    stream_epoch: int = 0


@dataclass
class StreamMetrics:
    """Live telemetry for any EEGStreamSource backend."""

    source_name: str
    nominal_sfreq: float
    effective_sfreq: float = 0.0
    samples_received: int = 0
    packets_dropped: int = 0
    clock_offset_ms: float = 0.0
    connected: bool = False


class ChannelMapper:
    """Maps arbitrary headset channels (8-128 ch) and units into canonical Volts arrays."""

    def __init__(
        self,
        source_channels: Sequence[str],
        target_channels: Sequence[str] | None = None,
        input_unit: str = "uv",
    ) -> None:
        unit_key = input_unit.strip().lower()
        if unit_key not in _UNIT_SCALE_TO_VOLTS:
            raise ValueError(f"Unsupported input_unit={input_unit!r}. Use one of {list(_UNIT_SCALE_TO_VOLTS)}.")
        self.scale_to_volts: float = _UNIT_SCALE_TO_VOLTS[unit_key]
        self.source_channels = [ch.strip(".") for ch in source_channels]
        self.target_channels = (
            list(target_channels) if target_channels is not None else list(STANDARD_64_CHANNELS)
        )

        src_lookup = {ch.upper(): i for i, ch in enumerate(self.source_channels)}
        self.mapping: list[tuple[int, int]] = []
        for dst_idx, dst_ch in enumerate(self.target_channels):
            src_idx = src_lookup.get(dst_ch.strip(".").upper())
            if src_idx is not None:
                self.mapping.append((src_idx, dst_idx))
        self.missing_channels = [
            dst_ch for dst_idx, dst_ch in enumerate(self.target_channels)
            if all(d != dst_idx for _, d in self.mapping)
        ]

    def map_chunk(self, raw_samples: np.ndarray) -> np.ndarray:
        """Reorder and scale (C_src, T) samples to canonical (C_dst, T) Volts."""
        arr = np.asarray(raw_samples, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        out = np.zeros((len(self.target_channels), arr.shape[1]), dtype=np.float64)
        for src_idx, dst_idx in self.mapping:
            if src_idx < arr.shape[0]:
                out[dst_idx] = arr[src_idx] * self.scale_to_volts
        return out


class EEGStreamSource(ABC):
    """Unified interface for Replay, LSL, and BrainFlow EEG stream backends."""

    @property
    @abstractmethod
    def sfreq(self) -> float:
        """Nominal sampling rate (Hz)."""

    @property
    @abstractmethod
    def channel_names(self) -> list[str]:
        """Ordered channel names emitted by this source."""

    @abstractmethod
    def connect(self) -> None:
        """Open the stream source and initialize acquisition state."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the stream source cleanly."""

    @abstractmethod
    def pull_chunk(self, max_samples: int | None = None) -> EEGChunk | None:
        """Non-blocking pull returning the next EEGChunk or None if nothing is ready."""

    @abstractmethod
    def metrics(self) -> StreamMetrics:
        """Return current StreamMetrics telemetry snapshot."""
