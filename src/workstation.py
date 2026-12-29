"""
neuromap - Analysis Workstation Panel (Phase 4.03 + Real-Time BCI Decoder & Phase 3 UI)
Targeted for 1920x1200 Display | High-DPI | Dark Modern Theme

Components:
- AnalysisPanelWidget: Live Motor Imagery BCI decoder panel (Top-Left section)
  with EMA-smoothed bipolar confidence gauge and optional 3D C3/C4 ERD feedback hook.
"""

import sys
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt, QThread, QMetaObject
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame
)

# ==============================================================================
# AUTOMATIC PATH BOOTSTRAP (Supports root execution, src/neuromap layout & VS Code)
# ==============================================================================
_root = Path(__file__).resolve().parent
for _cand in [
    _root / 'src' / 'neuromap',
    _root / 'src',
    _root,
    _root.parent / 'src' / 'neuromap',
    _root.parent / 'src',
    _root.parent,
]:
    _cand_str = str(_cand)
    if _cand.is_dir() and _cand_str not in sys.path:
        sys.path.insert(0, _cand_str)

try:
    from neuromap.bci_worker import EEGRingBuffer, BCIDecoderWorker
    from neuromap.ui_components import MotorImageryConfidenceWidget
except (ImportError, ModuleNotFoundError):
    from bci_worker import EEGRingBuffer, BCIDecoderWorker
    from ui_components import MotorImageryConfidenceWidget


# ==============================================================================
# ANALYSIS WORKSTATION PANEL (TOP-LEFT SECTION - REAL-TIME MI BCI DECODER)
# ==============================================================================

class AnalysisPanelWidget(QWidget):
    """
    Analysis Workstation Panel (Top-Left Section):
    Hosts the Phase 2 EEGRingBuffer + BCIDecoderWorker QThread, displays the
    Phase 3 MotorImageryConfidenceWidget (bipolar C4/C3 EMA-smoothed gauge),
    and optionally forwards predictions to TopomapContainerWidget for 3D ERD highlighting.
    """
    def __init__(
        self,
        engine=None,
        topomap_container=None,
        model_path: str | Path = "models/mi_csp_lda.joblib",
        sfreq: float = 160.0,
        hop_ms: int = 100,
        ema_alpha: float = 0.35,
        parent=None,
    ):
        super().__init__(parent)
        self.engine = engine
        self.topomap_container = topomap_container
        self._model_path = Path(model_path)
        self._sfreq = sfreq
        self._hop_ms = hop_ms
        self._ema_alpha = ema_alpha

        self.bci_buffer = EEGRingBuffer(n_channels=64, window_samples=320)
        self.bci_thread: Optional[QThread] = None
        self.bci_worker: Optional[BCIDecoderWorker] = None

        self._init_ui()

        if self.engine is not None:
            self.attach_engine(self.engine)

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header Bar
        header = QFrame()
        header.setFixedHeight(34)
        header.setStyleSheet("""
            QFrame {
                background: #0B0C10;
                border-bottom: 1px solid #1A1F2C;
            }
        """)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(10, 2, 10, 2)
        h_layout.setSpacing(10)

        title_lbl = QLabel("<span style='color: #00E5FF;'>●</span> ANALYSIS WORKSTATION")
        title_lbl.setStyleSheet(
            "color: #E2E8F0; font-size: 10px; font-weight: bold; letter-spacing: 0.5px;"
        )
        h_layout.addWidget(title_lbl)

        h_layout.addStretch()

        self.status_lbl = QLabel("BCI Decoder • Standby")
        self.status_lbl.setStyleSheet("color: #7A889B; font-size: 10px;")
        h_layout.addWidget(self.status_lbl)

        layout.addWidget(header)

        # Body Canvas
        canvas = QFrame()
        canvas.setStyleSheet("background: #0E0F14; border: none;")
        c_layout = QVBoxLayout(canvas)
        c_layout.setContentsMargins(24, 16, 24, 16)
        c_layout.setAlignment(Qt.AlignCenter)
        c_layout.setSpacing(12)

        self.pred_lbl = QLabel("WAITING FOR STREAM")
        self.pred_lbl.setStyleSheet(
            "color: #E2E8F0; font-size: 18px; font-weight: 800; letter-spacing: 2px;"
        )
        self.pred_lbl.setAlignment(Qt.AlignCenter)

        # Phase 3: Centered Bipolar EMA-Smoothed Confidence Gauge
        self.mi_widget = MotorImageryConfidenceWidget(
            ema_alpha=self._ema_alpha, parent=self
        )
        self.mi_widget.setMaximumWidth(360)

        self.metrics_lbl = QLabel("Confidence: --%  •  Latency: -- ms  •  10 Hz (2.0 s window)")
        self.metrics_lbl.setStyleSheet("color: #7A889B; font-size: 11px;")
        self.metrics_lbl.setAlignment(Qt.AlignCenter)

        c_layout.addWidget(self.pred_lbl)
        c_layout.addWidget(self.mi_widget, alignment=Qt.AlignCenter)
        c_layout.addWidget(self.metrics_lbl)

        layout.addWidget(canvas, stretch=1)

    def attach_engine(self, engine) -> None:
        """Bind EEGRingBuffer to PlaybackEngine and start the decoder thread."""
        self.engine = engine
        self.engine.ring_buffer = self.bci_buffer
        self.start_decoder()

    def attach_topomap(self, topomap_container) -> None:
        """Bind TopomapContainerWidget so live MI predictions drive 3D C3/C4 ERD."""
        self.topomap_container = topomap_container

    def start_decoder(self) -> None:
        """Launch BCIDecoderWorker on a dedicated QThread."""
        if self.bci_thread is not None and self.bci_thread.isRunning():
            return

        self.bci_thread = QThread(self)
        self.bci_worker = BCIDecoderWorker(
            ring_buffer=self.bci_buffer,
            model_path=self._model_path,
            sfreq=self._sfreq,
            hop_ms=self._hop_ms,
        )
        self.bci_worker.moveToThread(self.bci_thread)

        self.bci_thread.started.connect(self.bci_worker.start)
        self.bci_worker.prediction_ready.connect(self._on_bci_prediction)
        self.bci_worker.error_occurred.connect(self._on_bci_error)

        self.status_lbl.setText("BCI Decoder • Running (10 Hz)")
        self.status_lbl.setStyleSheet("color: #00E5FF; font-size: 10px;")
        self.bci_thread.start()

    def stop_decoder(self) -> None:
        """Cleanly stop the worker timer and shut down the QThread."""
        if self.bci_worker is not None and self.bci_thread is not None:
            if self.bci_thread.isRunning():
                QMetaObject.invokeMethod(
                    self.bci_worker, "stop", Qt.BlockingQueuedConnection
                )
                self.bci_thread.quit()
                self.bci_thread.wait(2000)

        self.mi_widget.reset()
        if self.topomap_container is not None:
            self.topomap_container.reset_erd()

        self.status_lbl.setText("BCI Decoder • Stopped")
        self.status_lbl.setStyleSheet("color: #7A889B; font-size: 10px;")

    def _on_bci_prediction(self, label: str, confidence: float, latency_ms: float) -> None:
        color = "#38BDF8" if label == "Left Fist" else "#F59E0B"

        self.pred_lbl.setText(label.upper())
        self.pred_lbl.setStyleSheet(
            f"color: {color}; font-size: 18px; font-weight: 800; letter-spacing: 2px;"
        )
        self.mi_widget.update_prediction(label, confidence, latency_ms)
        self.metrics_lbl.setText(
            f"Confidence: {confidence * 100:.1f}%  •  Latency: {latency_ms:.2f} ms  •  10 Hz"
        )

        if self.topomap_container is not None:
            self.topomap_container.update_erd(label, confidence)

    def _on_bci_error(self, message: str) -> None:
        self.status_lbl.setText("BCI Decoder • Error")
        self.status_lbl.setStyleSheet("color: #FF6B6B; font-size: 10px;")
        self.pred_lbl.setText("DECODER ERROR")
        self.metrics_lbl.setText(message)
        self.mi_widget.reset()
        if self.topomap_container is not None:
            self.topomap_container.reset_erd()

    def closeEvent(self, event) -> None:
        self.stop_decoder()
        super().closeEvent(event)