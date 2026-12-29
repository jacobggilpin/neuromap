"""Replay EEGStreamSource wrapping EEGDataLoader with pacing, markers, and fault injection."""

from __future__ import annotations

import time

import numpy as np

from .base import EEGChunk, EEGStreamSource, StreamMetrics


class ReplayStreamSource(EEGStreamSource):
    """Emits raw-Volt EEGChunks from an EEGDataLoader with optional simulated dropouts."""

    def __init__(
        self,
        data_loader,
        speed: float = 1.0,
        dropout_prob: float = 0.0,
        noise_std_v: float = 0.0,
        seed: int = 42,
    ) -> None:
        self._loader = data_loader
        self._speed = max(0.05, float(speed))
        self._dropout_prob = max(0.0, min(1.0, float(dropout_prob)))
        self._noise_std_v = max(0.0, float(noise_std_v))
        self._rng = np.random.default_rng(seed)

        self._cursor: int = 0
        self._stream_epoch: int = 0
        self._connected: bool = False
        self._last_pull_t: float = 0.0
        self._sample_accum: float = 0.0
        self._samples_received: int = 0
        self._packets_dropped: int = 0
        self._start_t: float = 0.0

    @property
    def sfreq(self) -> float:
        return float(self._loader.sfreq)

    @property
    def channel_names(self) -> list[str]:
        return list(self._loader.channel_names)

    def connect(self) -> None:
        self._connected = True
        now = time.perf_counter()
        self._last_pull_t = now
        self._start_t = now
        self._sample_accum = 0.0

    def disconnect(self) -> None:
        self._connected = False

    def seek(self, sample_idx: int) -> None:
        n_samp = self._loader.n_samples
        self._cursor = 0 if n_samp <= 0 else max(0, min(n_samp - 1, int(sample_idx)))
        self._sample_accum = 0.0
        self._stream_epoch += 1

    def pull_chunk(self, max_samples: int | None = None) -> EEGChunk | None:
        if not self._connected or self._loader.raw_data is None or self._loader.n_samples <= 0:
            return None

        now = time.perf_counter()
        if max_samples is not None:
            n_new = max(0, int(max_samples))
        else:
            dt = max(0.0, now - self._last_pull_t)
            self._last_pull_t = now
            self._sample_accum += dt * self.sfreq * self._speed
            n_new = int(self._sample_accum)
            self._sample_accum -= n_new

        if n_new == 0:
            return None

        if self._dropout_prob > 0.0 and self._rng.random() < self._dropout_prob:
            self._packets_dropped += 1
            self._cursor = (self._cursor + n_new) % self._loader.n_samples
            return None

        start = self._cursor
        end = start + n_new
        n_total = self._loader.n_samples
        wrapped = end >= n_total

        if not wrapped:
            raw_uv = self._loader.raw_data[:, start:end]
            self._cursor = end
        else:
            tail = n_total - start
            head = end % n_total
            raw_uv = np.concatenate(
                (self._loader.raw_data[:, start:], self._loader.raw_data[:, :head]),
                axis=1,
            ) if head > 0 else self._loader.raw_data[:, start:]
            self._cursor = head
            self._stream_epoch += 1

        samples_v = np.asarray(raw_uv, dtype=np.float64) * 1e-6
        if self._noise_std_v > 0.0:
            samples_v = samples_v + self._rng.standard_normal(samples_v.shape) * self._noise_std_v

        t0 = start / self.sfreq
        timestamps = t0 + np.arange(samples_v.shape[1], dtype=np.float64) / self.sfreq

        # Project stimulus markers intersecting [start, start + n_new)
        markers: list[tuple[float, str]] = []
        t_end = t0 + samples_v.shape[1] / self.sfreq
        for ev in self._loader.events:
            if t0 <= ev.start_time < t_end:
                markers.append((ev.start_time, ev.event_id))

        self._samples_received += samples_v.shape[1]
        return EEGChunk(
            samples_v=samples_v,
            timestamps=timestamps,
            sfreq=self.sfreq,
            channel_names=self.channel_names,
            markers=markers,
            stream_epoch=self._stream_epoch,
        )

    def metrics(self) -> StreamMetrics:
        elapsed = max(time.perf_counter() - self._start_t, 1e-6) if self._connected else 1e-6
        eff = (self._samples_received / elapsed) if self._connected else 0.0
        return StreamMetrics(
            source_name="replay",
            nominal_sfreq=self.sfreq,
            effective_sfreq=eff,
            samples_received=self._samples_received,
            packets_dropped=self._packets_dropped,
            clock_offset_ms=0.0,
            connected=self._connected,
        )
