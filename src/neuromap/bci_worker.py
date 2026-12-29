"""Thread-safe EEG ring buffer and PyQt5 QThread worker for real-time MI decoding."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot

from .decoder import BaseBCIDecoder, load_decoder


class EEGRingBuffer:
    """Thread-safe circular buffer for (n_channels, window_samples) EEG streams."""

    def __init__(self, n_channels: int = 64, window_samples: int = 320) -> None:
        if n_channels < 1:
            raise ValueError(f"n_channels must be >= 1, got {n_channels}.")
        if window_samples < 1:
            raise ValueError(f"window_samples must be >= 1, got {window_samples}.")
        self._n_channels = int(n_channels)
        self._window_samples = int(window_samples)
        self._buffer = np.zeros((self._n_channels, self._window_samples), dtype=np.float64)
        self._write_idx = 0
        self._total_written = 0
        self._stream_epoch = 0
        self._lock = threading.Lock()

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def window_samples(self) -> int:
        return self._window_samples

    @property
    def stream_epoch(self) -> int:
        with self._lock:
            return self._stream_epoch

    @property
    def is_ready(self) -> bool:
        """True once at least one full window has been ingested."""
        with self._lock:
            return self._total_written >= self._window_samples

    def push(self, chunk: np.ndarray) -> None:
        """Append a (n_channels, N) or (n_channels,) finite EEG chunk in O(N)."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.ndim != 2 or arr.shape[0] != self._n_channels:
            raise ValueError(
                f"Expected chunk shape ({self._n_channels}, N), got {arr.shape}."
            )

        n_new = arr.shape[1]
        if n_new == 0:
            return
        if not np.all(np.isfinite(arr)):
            raise ValueError("EEG chunk contains non-finite (NaN/Inf) samples.")

        with self._lock:
            if n_new >= self._window_samples:
                self._buffer[:, :] = arr[:, -self._window_samples :]
                self._write_idx = 0
            else:
                end_idx = self._write_idx + n_new
                if end_idx <= self._window_samples:
                    self._buffer[:, self._write_idx : end_idx] = arr
                else:
                    first_part = self._window_samples - self._write_idx
                    self._buffer[:, self._write_idx :] = arr[:, :first_part]
                    self._buffer[:, : n_new - first_part] = arr[:, first_part:]
                self._write_idx = end_idx % self._window_samples

            self._total_written += n_new

    def get_window(self) -> np.ndarray | None:
        """Return a contiguous, chronologically ordered (C, T) copy, or None if not full."""
        with self._lock:
            if self._total_written < self._window_samples:
                return None
            if self._write_idx == 0:
                return self._buffer.copy()
            return np.concatenate(
                (self._buffer[:, self._write_idx :], self._buffer[:, : self._write_idx]),
                axis=1,
            )

    def get_window_with_epoch(self) -> tuple[np.ndarray, int] | None:
        """Atomically snapshot the current window and its stream_epoch."""
        with self._lock:
            if self._total_written < self._window_samples:
                return None
            if self._write_idx == 0:
                win = self._buffer.copy()
            else:
                win = np.concatenate(
                    (self._buffer[:, self._write_idx :], self._buffer[:, : self._write_idx]),
                    axis=1,
                )
            return win, self._stream_epoch

    def clear(self) -> None:
        """Reset buffer state and advance stream_epoch (invalidating in-flight predictions)."""
        with self._lock:
            self._buffer.fill(0.0)
            self._write_idx = 0
            self._total_written = 0
            self._stream_epoch += 1


class BCIDecoderWorker(QObject):
    """Background worker that polls EEGRingBuffer and runs any BaseBCIDecoder."""

    # Legacy signal: (predicted_label, confidence_0_to_1, inference_latency_ms)
    prediction_ready = pyqtSignal(str, float, float)
    # Extended signal carrying PredictionResult (probabilities, abstention, stream_epoch)
    prediction_result_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        ring_buffer: EEGRingBuffer,
        model_path: str | Path | None = None,
        decoder: BaseBCIDecoder | None = None,
        sfreq: float = 160.0,
        hop_ms: int = 100,
        artifact_pipeline=None,
    ) -> None:
        super().__init__()
        self._ring_buffer = ring_buffer
        self._model_path = Path(model_path) if model_path is not None else None
        self._decoder: BaseBCIDecoder | None = decoder
        self._sfreq = float(sfreq)
        self._hop_ms = max(1, int(hop_ms))
        self._artifact_pipeline = artifact_pipeline
        self._timer: QTimer | None = None
        self._stop_event = threading.Event()
        self._last_error_msg: str | None = None

    def set_artifact_pipeline(self, pipeline) -> None:
        self._artifact_pipeline = pipeline

    @property
    def decoder(self) -> BaseBCIDecoder | None:
        return self._decoder

    def request_stop(self) -> None:
        """Thread-safe flag to prevent new timer creation or inference work."""
        self._stop_event.set()

    @pyqtSlot()
    def start(self) -> None:
        """Initialize decoder (if loaded from disk) and start polling timer in worker thread."""
        if self._stop_event.is_set():
            return
        if self._timer is not None:
            if not self._timer.isActive():
                self._timer.start()
            return

        try:
            if self._decoder is None:
                if self._model_path is None:
                    raise ValueError("Provide either a fitted decoder or a model_path.")
                self._decoder = load_decoder(self._model_path)
            if self._decoder.sfreq > 0.0:
                self._sfreq = float(self._decoder.sfreq)
        except Exception as exc:
            self.error_occurred.emit(f"Failed to load BCI decoder: {exc}")
            return

        if self._stop_event.is_set():
            return

        # QTimer must be instantiated inside start() so it belongs to the worker's QThread
        self._timer = QTimer(self)
        self._timer.setInterval(self._hop_ms)
        self._timer.timeout.connect(self._run_inference)
        self._timer.start()

    @pyqtSlot()
    def stop(self) -> None:
        """Stop the polling timer cleanly from within the worker thread."""
        self._stop_event.set()
        if self._timer is None:
            return
        if QThread.currentThread() is self.thread():
            if self._timer.isActive():
                self._timer.stop()
            self._timer.deleteLater()
            self._timer = None

    @pyqtSlot()
    def _run_inference(self) -> None:
        if self._stop_event.is_set() or self._decoder is None:
            return

        snap = self._ring_buffer.get_window_with_epoch()
        if snap is None:
            return
        window, epoch = snap

        try:
            t0 = time.perf_counter()
            if self._artifact_pipeline is not None:
                window = self._artifact_pipeline.process(window, input_unit="V")
            result = self._decoder.predict_result(window, sfreq=self._sfreq, stream_epoch=epoch)
            result.latency_ms = (time.perf_counter() - t0) * 1000.0
            if not (math.isfinite(result.confidence) and math.isfinite(result.latency_ms)):
                raise RuntimeError("Inference returned non-finite confidence or latency.")
            self._last_error_msg = None
            if not self._stop_event.is_set() and self._ring_buffer.stream_epoch == epoch:
                self.prediction_result_ready.emit(result)
                self.prediction_ready.emit(result.label, result.confidence, result.latency_ms)
        except Exception as exc:
            msg = f"BCI inference error: {exc}"
            if msg != self._last_error_msg:
                self._last_error_msg = msg
                self.error_occurred.emit(msg)