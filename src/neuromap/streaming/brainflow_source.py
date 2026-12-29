"""Optional BrainFlow hardware/synthetic board EEGStreamSource."""

from __future__ import annotations

import time

import numpy as np

from .base import ChannelMapper, EEGChunk, EEGStreamSource, StreamMetrics


def is_brainflow_available() -> bool:
    try:
        import brainflow  # noqa: F401
        return True
    except ImportError:
        return False


class BrainFlowStreamSource(EEGStreamSource):
    """Wraps BrainFlow BoardShim (defaults to SYNTHETIC_BOARD=-1) emitting Volts."""

    def __init__(
        self,
        board_id: int = -1,
        serial_port: str = "",
        input_unit: str = "uv",
    ) -> None:
        self._board_id = int(board_id)
        self._serial_port = serial_port
        self._input_unit = input_unit

        self._board = None
        self._eeg_channels: list[int] = []
        self._ts_channel: int | None = None
        self._ch_names: list[str] = []
        self._mapper: ChannelMapper | None = None
        self._sfreq: float = 250.0
        self._connected: bool = False
        self._samples_received: int = 0
        self._start_t: float = 0.0

    @property
    def sfreq(self) -> float:
        return self._sfreq

    @property
    def channel_names(self) -> list[str]:
        return list(self._ch_names)

    def connect(self) -> None:
        try:
            from brainflow.board_shim import BoardShim, BrainFlowInputParams
        except ImportError as exc:
            raise ImportError(
                "brainflow is required for BrainFlowStreamSource. Install with: pip install 'neuromap[bci]'"
            ) from exc

        params = BrainFlowInputParams()
        if self._serial_port:
            params.serial_port = self._serial_port

        self._board = BoardShim(self._board_id, params)
        self._board.prepare_session()
        self._board.start_stream()

        self._sfreq = float(BoardShim.get_sampling_rate(self._board_id))
        self._eeg_channels = list(BoardShim.get_eeg_channels(self._board_id))
        self._ts_channel = BoardShim.get_timestamp_channel(self._board_id)
        try:
            names = list(BoardShim.get_eeg_names(self._board_id))
        except Exception:
            names = [f"Ch{i}" for i in range(len(self._eeg_channels))]
        self._ch_names = names
        self._mapper = ChannelMapper(names, target_channels=names, input_unit=self._input_unit)
        self._connected = True
        self._start_t = time.perf_counter()

    def disconnect(self) -> None:
        if self._board is not None:
            try:
                self._board.stop_stream()
            except Exception:
                pass
            try:
                self._board.release_session()
            except Exception:
                pass
        self._board = None
        self._connected = False

    def pull_chunk(self, max_samples: int | None = None) -> EEGChunk | None:
        if not self._connected or self._board is None or self._mapper is None:
            return None
        data = self._board.get_board_data(max_samples) if max_samples else self._board.get_board_data()
        if data is None or data.shape[1] == 0:
            return None

        raw = data[self._eeg_channels, :]
        samples_v = self._mapper.map_chunk(raw)
        if self._ts_channel is not None and self._ts_channel < data.shape[0]:
            ts = np.asarray(data[self._ts_channel, :], dtype=np.float64)
        else:
            ts = time.perf_counter() + np.arange(samples_v.shape[1], dtype=np.float64) / self.sfreq

        self._samples_received += samples_v.shape[1]
        return EEGChunk(
            samples_v=samples_v,
            timestamps=ts,
            sfreq=self._sfreq,
            channel_names=self._ch_names,
        )

    def metrics(self) -> StreamMetrics:
        elapsed = max(time.perf_counter() - self._start_t, 1e-6) if self._connected else 1e-6
        eff = (self._samples_received / elapsed) if self._connected else 0.0
        return StreamMetrics(
            source_name=f"brainflow:{self._board_id}",
            nominal_sfreq=self._sfreq,
            effective_sfreq=eff,
            samples_received=self._samples_received,
            packets_dropped=0,
            clock_offset_ms=0.0,
            connected=self._connected,
        )
