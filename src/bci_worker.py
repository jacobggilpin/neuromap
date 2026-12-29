"""Thread-safe EEG ring buffer and PyQt5 QThread worker for real-time MI decoding."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot

from src.decoder import MotorImageryDecoder


class EEGRingBuffer:
    """Thread-safe circular buffer for (n_channels, window_samples) EEG streams."""

    def __init__(self, n_channels: int = 64, window_samples: int = 320) -> None:
        self.n_channels = n_channels
        self.window_samples = window_samples
        self._buffer = np.zeros((n_channels, window_samples), dtype=np.float64)
        self._write_idx = 0
        self._total_written = 0
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        """True once at least one full window has been ingested."""
        with self._lock:
            return self._total_written >= self.window_samples

    def push(self, chunk: np.ndarray) -> None:
        """Append a (64, N) or (64,) EEG sample chunk in O(N) without reallocating."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.ndim != 2 or arr.shape[0] != self.n_channels:
            raise ValueError(
                f"Expected chunk shape ({self.n_channels}, N), got {arr.shape}."
            )

        n_new = arr.shape[1]
        if n_new == 0:
            return

        with self._lock:
            if n_new >= self.window_samples:
                self._buffer[:, :] = arr[:, -self.window_samples :]
                self._write_idx = 0
            else:
                end_idx = self._write_idx + n_new
                if end_idx <= self.window_samples:
                    self._buffer[:, self._write_idx : end_idx] = arr
                else:
                    first_part = self.window_samples - self._write_idx
                    self._buffer[:, self._write_idx :] = arr[:, :first_part]
                    self._buffer[:, : n_new - first_part] = arr[:, first_part:]
                self._write_idx = end_idx % self.window_samples

            self._total_written += n_new

    def get_window(self) -> np.ndarray | None:
        """Return a contiguous, chronologically ordered (64, T) copy, or None if not full."""
        with self._lock:
            if self._total_written < self.window_samples:
                return None
            if self._write_idx == 0:
                return self._buffer.copy()
            return np.concatenate(
                (self._buffer[:, self._write_idx :], self._buffer[:, : self._write_idx]),
                axis=1,
            )

    def clear(self) -> None:
        """Reset buffer state (e.g., on playback seek or stream restart)."""
        with self._lock:
            self._buffer.fill(0.0)
            self._write_idx = 0
            self._total_written = 0


class BCIDecoderWorker(QObject):
    """Background worker that polls EEGRingBuffer and runs MotorImageryDecoder."""

    # Emits (predicted_label, confidence_0_to_1, inference_latency_ms)
    prediction_ready = pyqtSignal(str, float, float)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        ring_buffer: EEGRingBuffer,
        model_path: str | Path | None = None,
        decoder: MotorImageryDecoder | None = None,
        sfreq: float = 160.0,
        hop_ms: int = 100,
    ) -> None:
        super().__init__()
        self._ring_buffer = ring_buffer
        self._model_path = Path(model_path) if model_path is not None else None
        self._decoder = decoder
        self._sfreq = sfreq
        self._hop_ms = hop_ms
        self._timer: QTimer | None = None

    @pyqtSlot()
    def start(self) -> None:
        """Initialize decoder (if loaded from disk) and start polling timer in worker thread."""
        try:
            if self._decoder is None:
                if self._model_path is None:
                    raise ValueError("Provide either a fitted decoder or a model_path.")
                self._decoder = MotorImageryDecoder.load(self._model_path)
        except Exception as exc:
            self.error_occurred.emit(f"Failed to load BCI decoder: {exc}")
            return

        # QTimer must be instantiated inside start() so it belongs to the worker's QThread
        self._timer = QTimer(self)
        self._timer.setInterval(self._hop_ms)
        self._timer.timeout.connect(self._run_inference)
        self._timer.start()

    @pyqtSlot()
    def stop(self) -> None:
        """Stop the polling timer cleanly from within the worker thread."""
        if self._timer is not None and self._timer.isActive():
            self._timer.stop()

    @pyqtSlot()
    def _run_inference(self) -> None:
        if self._decoder is None:
            return

        window = self._ring_buffer.get_window()
        if window is None:
            return

        try:
            t0 = time.perf_counter()
            label, confidence = self._decoder.predict_window(window, sfreq=self._sfreq)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.prediction_ready.emit(label, confidence, latency_ms)
        except Exception as exc:
            self.error_occurred.emit(f"BCI inference error: {exc}")