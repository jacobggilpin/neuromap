"""
neuromap - Analysis Workstation Panel (Pluggable MI BCI Decoder + Stale-Epoch Gating)
Targeted for 1920x1200 Display | High-DPI | Dark Modern Theme

Components:
- AnalysisPanelWidget: Live Motor Imagery BCI decoder panel (Top-Left section)
  with EMA-smoothed bipolar confidence gauge, decoder selector, probability breakdown,
  and 3D C3/C4 ERD feedback hook.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt, QThread, QMetaObject, QTimer
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QComboBox

from .artifact_rejection import SpatialArtifactPipeline
from .bci_worker import EEGRingBuffer, BCIDecoderWorker
from .decoders.base import PredictionResult
from .qc_hud import SignalQualityHUDWidget
from .ui_components import MotorImageryConfidenceWidget

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = _REPO_ROOT / "models"
_DEFAULT_MODEL_PATH = _MODELS_DIR / "mi_csp_lda.joblib"


class AnalysisPanelWidget(QWidget):
    """
    Analysis Workstation Panel (Top-Left Section):
    Hosts the EEGRingBuffer + BCIDecoderWorker QThread, displays the
    MotorImageryConfidenceWidget (bipolar C4/C3 EMA-smoothed gauge),
    and optionally forwards predictions to TopomapContainerWidget for 3D ERD highlighting.
    """

    def __init__(
        self,
        engine=None,
        topomap_container=None,
        model_path: str | Path = _DEFAULT_MODEL_PATH,
        sfreq: float = 160.0,
        hop_ms: int = 100,
        ema_alpha: float = 0.35,
        n_channels: int = 64,
        parent=None,
    ):
        super().__init__(parent)
        self.engine = None
        self.topomap_container = topomap_container
        self._model_path = Path(model_path)
        self._sfreq = float(sfreq)
        self._hop_ms = int(hop_ms)
        self._ema_alpha = float(ema_alpha)

        win_samples = max(1, int(round(2.0 * self._sfreq)))
        self.bci_buffer = EEGRingBuffer(n_channels=n_channels, window_samples=win_samples)
        self.artifact_pipeline = SpatialArtifactPipeline(
            sfreq=self._sfreq,
            enable_asr=False,
            enable_bad_ch_repair=True,
            enable_ica_proj=False,
            apply_to_decoder=True,
        )
        self.bci_thread: Optional[QThread] = None
        self.bci_worker: Optional[BCIDecoderWorker] = None
        self._stream_epoch: int = 0
        self._last_result: Optional[PredictionResult] = None
        self._latency_history: deque[float] = deque(maxlen=50)

        self._init_ui()

        self._qc_timer = QTimer(self)
        self._qc_timer.setInterval(400)  # 2.5 Hz low-overhead SQI HUD update
        self._qc_timer.timeout.connect(self._update_qc_hud)
        self._qc_timer.start()

        if engine is not None:
            self.attach_engine(engine)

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
        h_layout.setSpacing(8)

        title_lbl = QLabel("<span style='color: #00E5FF;'>●</span> ANALYSIS WORKSTATION")
        title_lbl.setStyleSheet(
            "color: #E2E8F0; font-size: 10px; font-weight: bold; letter-spacing: 0.5px;"
        )
        h_layout.addWidget(title_lbl)

        h_layout.addStretch()

        self.decoder_combo = QComboBox()
        self.decoder_combo.setToolTip("Select trained BCI decoder artifact")
        self.decoder_combo.addItem("CSP+LDA", str(_MODELS_DIR / "mi_csp_lda.joblib"))
        self.decoder_combo.addItem("FBCSP", str(_MODELS_DIR / "mi_fbcsp.joblib"))
        self.decoder_combo.addItem("Riemannian TS+EA", str(_MODELS_DIR / "mi_riemannian_ts.joblib"))
        # Ensure explicit model_path matches combo selection
        custom_str = str(self._model_path)
        idx = self.decoder_combo.findData(custom_str)
        if idx >= 0:
            self.decoder_combo.setCurrentIndex(idx)
        self.decoder_combo.currentIndexChanged.connect(self._on_decoder_combo_changed)
        h_layout.addWidget(self.decoder_combo)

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
        c_layout.setSpacing(10)

        self.pred_lbl = QLabel("WAITING FOR STREAM")
        self.pred_lbl.setStyleSheet(
            "color: #E2E8F0; font-size: 18px; font-weight: 800; letter-spacing: 2px;"
        )
        self.pred_lbl.setAlignment(Qt.AlignCenter)

        # Centered Bipolar EMA-Smoothed Confidence Gauge
        self.mi_widget = MotorImageryConfidenceWidget(
            ema_alpha=self._ema_alpha, parent=self
        )
        self.mi_widget.setMinimumWidth(280)
        self.mi_widget.setMaximumWidth(360)

        self.prob_lbl = QLabel("L: --%  •  Rest: --%  •  R: --%")
        self.prob_lbl.setStyleSheet("color: #94A3B8; font-size: 10px;")
        self.prob_lbl.setAlignment(Qt.AlignCenter)

        self.metrics_lbl = QLabel("Confidence: --%  •  Latency: -- ms  •  10 Hz (2.0 s window)")
        self.metrics_lbl.setStyleSheet("color: #7A889B; font-size: 11px;")
        self.metrics_lbl.setAlignment(Qt.AlignCenter)
        self.metrics_lbl.setWordWrap(True)

        c_layout.addWidget(self.pred_lbl)
        c_layout.addWidget(self.mi_widget, alignment=Qt.AlignCenter)
        c_layout.addWidget(self.prob_lbl)
        c_layout.addWidget(self.metrics_lbl)

        layout.addWidget(canvas, stretch=1)

        self.qc_hud = SignalQualityHUDWidget(self)
        layout.addWidget(self.qc_hud)

    def set_ica_projection(self, proj_matrix, enabled: bool) -> None:
        self.artifact_pipeline.set_ica_projection(proj_matrix, enabled=enabled)

    def _update_qc_hud(self) -> None:
        win = self.bci_buffer.get_window()
        if win is not None:
            report = self.artifact_pipeline.sqi_estimator.evaluate(
                win * 1e6,
                channel_names=self.artifact_pipeline.channel_names,
                sfreq=self._sfreq,
            )
            self.qc_hud.update_report(report)
            if self.topomap_container is not None and hasattr(self.topomap_container.widget_2d, "set_channel_quality"):
                self.topomap_container.widget_2d.set_channel_quality(report.status_map)
        if self._latency_history:
            arr = sorted(self._latency_history)
            p50 = arr[len(arr) // 2]
            p95 = arr[min(len(arr) - 1, int(len(arr) * 0.95))]
            self.qc_hud.update_latency(
                p50,
                p95,
                asr_frac=self.artifact_pipeline.last_artifact_fraction,
                asr_enabled=self.artifact_pipeline.enable_asr,
            )

    def _on_decoder_combo_changed(self, idx: int) -> None:
        target = self.decoder_combo.itemData(idx)
        if not target:
            return
        new_path = Path(str(target))
        if new_path == self._model_path:
            return
        was_running = self.bci_thread is not None and self.bci_thread.isRunning()
        self.switch_model(new_path, restart=was_running)

    def switch_model(self, model_path: str | Path, restart: bool = True) -> None:
        """Hot-swap the active decoder model artifact cleanly."""
        self.stop_decoder()
        self._model_path = Path(model_path)
        if restart:
            self.start_decoder()

    def attach_engine(self, engine) -> None:
        """Bind EEGRingBuffer to PlaybackEngine and start the decoder thread."""
        if self.engine is not None and hasattr(self.engine, "buffer_reset"):
            try:
                self.engine.buffer_reset.disconnect(self.reset_display)
            except TypeError:
                pass

        self.engine = engine
        self.engine.ring_buffer = self.bci_buffer
        if hasattr(self.engine, "buffer_reset"):
            self.engine.buffer_reset.connect(self.reset_display)
        self.start_decoder()

    def attach_topomap(self, topomap_container) -> None:
        """Bind TopomapContainerWidget so live MI predictions drive 3D C3/C4 ERD."""
        self.topomap_container = topomap_container

    def reset_display(self) -> None:
        """Reset smoother, labels, and 3D ERD highlight after seek/loop/filter reset."""
        self._stream_epoch = self.bci_buffer.stream_epoch
        self._last_result = None
        self.mi_widget.reset()
        self.pred_lbl.setText("WAITING FOR STREAM")
        self.pred_lbl.setStyleSheet(
            "color: #E2E8F0; font-size: 18px; font-weight: 800; letter-spacing: 2px;"
        )
        self.prob_lbl.setText("L: --%  •  Rest: --%  •  R: --%")
        self.metrics_lbl.setText("Confidence: --%  •  Latency: -- ms  •  10 Hz (2.0 s window)")
        if self.topomap_container is not None:
            self.topomap_container.reset_erd()

    def start_decoder(self) -> None:
        """Launch BCIDecoderWorker on a dedicated QThread."""
        if self.bci_thread is not None and self.bci_thread.isRunning():
            return

        self._stream_epoch = self.bci_buffer.stream_epoch
        thread = QThread(self)
        worker = BCIDecoderWorker(
            ring_buffer=self.bci_buffer,
            model_path=self._model_path,
            sfreq=self._sfreq,
            hop_ms=self._hop_ms,
            artifact_pipeline=self.artifact_pipeline,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.start)
        worker.prediction_result_ready.connect(self._on_bci_result, Qt.QueuedConnection)
        worker.error_occurred.connect(self._on_bci_error, Qt.QueuedConnection)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)

        self.bci_thread = thread
        self.bci_worker = worker

        self.status_lbl.setText("BCI Decoder • Running (10 Hz)")
        self.status_lbl.setStyleSheet("color: #00E5FF; font-size: 10px;")
        thread.start()

    def stop_decoder(self) -> None:
        """Cleanly stop the worker timer and shut down the QThread without leaks or races."""
        worker = self.bci_worker
        thread = self.bci_thread

        if worker is not None:
            worker.request_stop()
            for sig, slot in (
                (worker.prediction_result_ready, self._on_bci_result),
                (worker.error_occurred, self._on_bci_error),
            ):
                try:
                    sig.disconnect(slot)
                except TypeError:
                    pass

        if thread is not None:
            if worker is not None:
                try:
                    thread.started.disconnect(worker.start)
                except TypeError:
                    pass
            if thread.isRunning():
                if worker is not None:
                    QMetaObject.invokeMethod(worker, "stop", Qt.QueuedConnection)
                thread.quit()
                if not thread.wait(2000):
                    print("[WARN] BCI decoder thread did not stop within 2000 ms; forcing terminate.")
                    thread.terminate()
                    thread.wait(1000)

        self.bci_worker = None
        self.bci_thread = None

        self.mi_widget.reset()
        if self.topomap_container is not None:
            self.topomap_container.reset_erd()

        self.status_lbl.setText("BCI Decoder • Stopped")
        self.status_lbl.setStyleSheet("color: #7A889B; font-size: 10px;")

    def _on_bci_result(self, result: PredictionResult) -> None:
        """Handle structured PredictionResult with strict stream_epoch stale-prediction gating."""
        if result.stream_epoch != self.bci_buffer.stream_epoch:
            return
        self._last_result = result
        probs = result.probabilities or {}
        l_p = probs.get("Left Fist", 0.0) * 100.0
        r_p = probs.get("Right Fist", 0.0) * 100.0
        rest_p = probs.get("Rest", 0.0) * 100.0
        self.prob_lbl.setText(f"L: {l_p:.1f}%  •  Rest: {rest_p:.1f}%  •  R: {r_p:.1f}%")
        self._on_bci_prediction(result.label, result.confidence, result.latency_ms)

    def _on_bci_prediction(self, label: str, confidence: float, latency_ms: float) -> None:
        if not self.bci_buffer.is_ready:
            return
        if self._stream_epoch != self.bci_buffer.stream_epoch:
            return
        if not (math.isfinite(confidence) and math.isfinite(latency_ms)):
            return

        self._latency_history.append(float(latency_ms))
        conf = max(0.0, min(1.0, float(confidence)))
        if label == "Left Fist":
            color = "#38BDF8"
        elif label == "Right Fist":
            color = "#F59E0B"
        else:
            color = "#7A889B"

        self.pred_lbl.setText(label.upper())
        self.pred_lbl.setStyleSheet(
            f"color: {color}; font-size: 18px; font-weight: 800; letter-spacing: 2px;"
        )
        self.mi_widget.update_prediction(label, conf, latency_ms)
        self.metrics_lbl.setText(
            f"Confidence: {conf * 100:.1f}%  •  Latency: {latency_ms:.2f} ms  •  10 Hz"
        )

        if self.topomap_container is not None:
            self.topomap_container.update_erd(label, conf)

    def _on_bci_error(self, message: str) -> None:
        self.status_lbl.setText("BCI Decoder • Error")
        self.status_lbl.setStyleSheet("color: #FF6B6B; font-size: 10px;")
        self.pred_lbl.setText("DECODER ERROR")
        self.pred_lbl.setStyleSheet(
            "color: #FF6B6B; font-size: 18px; font-weight: 800; letter-spacing: 2px;"
        )
        self.metrics_lbl.setText(message)
        self.mi_widget.set_error(message)
        if self.topomap_container is not None:
            self.topomap_container.reset_erd()

    def closeEvent(self, event) -> None:
        if hasattr(self, "_qc_timer") and self._qc_timer.isActive():
            self._qc_timer.stop()
        self.stop_decoder()
        super().closeEvent(event)