"""Optional LabStreamingLayer (pylsl) EEG + Marker stream source."""

from __future__ import annotations

import time

import numpy as np

from .base import ChannelMapper, EEGChunk, EEGStreamSource, StreamMetrics


def is_pylsl_available() -> bool:
    try:
        import pylsl  # noqa: F401
        return True
    except ImportError:
        return False


class LSLStreamSource(EEGStreamSource):
    """Auto-discovers LSL EEG and Marker inlets with clock-offset correction."""

    def __init__(
        self,
        stream_name: str | None = None,
        marker_stream_type: str = "Markers",
        input_unit: str = "uv",
        resolve_timeout_sec: float = 3.0,
    ) -> None:
        self._stream_name = stream_name
        self._marker_stream_type = marker_stream_type
        self._input_unit = input_unit
        self._resolve_timeout = float(resolve_timeout_sec)

        self._inlet = None
        self._marker_inlet = None
        self._mapper: ChannelMapper | None = None
        self._sfreq: float = 160.0
        self._ch_names: list[str] = []
        self._connected: bool = False
        self._samples_received: int = 0
        self._packets_dropped: int = 0
        self._clock_offset_ms: float = 0.0
        self._last_corr_t: float = 0.0
        self._start_t: float = 0.0

    @property
    def sfreq(self) -> float:
        return self._sfreq

    @property
    def channel_names(self) -> list[str]:
        return list(self._ch_names)

    def connect(self) -> None:
        try:
            import pylsl
        except ImportError as exc:
            raise ImportError(
                "pylsl is required for LSLStreamSource. Install with: pip install 'neuromap[bci]'"
            ) from exc

        if self._stream_name:
            streams = pylsl.resolve_byprop("name", self._stream_name, timeout=self._resolve_timeout)
        else:
            streams = pylsl.resolve_byprop("type", "EEG", timeout=self._resolve_timeout)
        if not streams:
            raise RuntimeError("No matching LSL EEG stream found on the network.")

        self._inlet = pylsl.StreamInlet(streams[0], max_buflen=10, recover=True)
        info = self._inlet.info()
        self._sfreq = float(info.nominal_srate()) or 160.0

        # Parse channel labels from LSL XML description
        labels: list[str] = []
        ch = info.desc().child("channels").child("channel")
        while not ch.empty():
            lbl = ch.child_value("label")
            labels.append(lbl if lbl else f"Ch{len(labels)}")
            ch = ch.next_sibling()
        if not labels:
            labels = [f"Ch{i}" for i in range(info.channel_count())]
        self._ch_names = labels
        self._mapper = ChannelMapper(labels, target_channels=labels, input_unit=self._input_unit)

        marker_streams = pylsl.resolve_byprop("type", self._marker_stream_type, timeout=0.5)
        if marker_streams:
            self._marker_inlet = pylsl.StreamInlet(marker_streams[0], recover=True)

        self._connected = True
        self._start_t = time.perf_counter()
        self._last_corr_t = self._start_t

    def disconnect(self) -> None:
        if self._inlet is not None:
            try:
                self._inlet.close_stream()
            except Exception:
                pass
        if self._marker_inlet is not None:
            try:
                self._marker_inlet.close_stream()
            except Exception:
                pass
        self._inlet = None
        self._marker_inlet = None
        self._connected = False

    def pull_chunk(self, max_samples: int | None = None) -> EEGChunk | None:
        if not self._connected or self._inlet is None or self._mapper is None:
            return None

        now = time.perf_counter()
        if now - self._last_corr_t >= 5.0:
            try:
                self._clock_offset_ms = float(self._inlet.time_correction()) * 1000.0
            except Exception:
                pass
            self._last_corr_t = now

        samples, timestamps = self._inlet.pull_chunk(
            timeout=0.0, max_samples=max_samples or 512
        )
        if not samples:
            return None

        raw = np.asarray(samples, dtype=np.float64).T  # (C, T)
        ts = np.asarray(timestamps, dtype=np.float64) + (self._clock_offset_ms * 1e-3)
        samples_v = self._mapper.map_chunk(raw)

        markers: list[tuple[float, str]] = []
        if self._marker_inlet is not None:
            while True:
                sample, m_ts = self._marker_inlet.pull_sample(timeout=0.0)
                if sample is None:
                    break
                markers.append((float(m_ts), str(sample[0])))

        self._samples_received += samples_v.shape[1]
        return EEGChunk(
            samples_v=samples_v,
            timestamps=ts,
            sfreq=self._sfreq,
            channel_names=self._ch_names,
            markers=markers,
        )

    def metrics(self) -> StreamMetrics:
        elapsed = max(time.perf_counter() - self._start_t, 1e-6) if self._connected else 1e-6
        eff = (self._samples_received / elapsed) if self._connected else 0.0
        return StreamMetrics(
            source_name="lsl",
            nominal_sfreq=self._sfreq,
            effective_sfreq=eff,
            samples_received=self._samples_received,
            packets_dropped=self._packets_dropped,
            clock_offset_ms=self._clock_offset_ms,
            connected=self._connected,
        )
