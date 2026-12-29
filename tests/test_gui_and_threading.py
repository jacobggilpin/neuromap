"""Headless PyQt5 GUI & threading tests (requires QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtCore import QMetaObject, Qt, QThread

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from conftest import wait_until
from main import NeuromapMainWindow
from neuromap.bci_worker import BCIDecoderWorker, EEGRingBuffer
from neuromap.engine import EEGDataLoader, PlaybackEngine
from neuromap.ui_components import MotorImageryConfidenceWidget
from neuromap.workstation import AnalysisPanelWidget


# ==============================================================================
# BCIDecoderWorker QThread stress tests
# ==============================================================================


class TestBCIDecoderWorkerThreading:
    def test_rapid_start_stop_stress_cycles(self, qapp, fitted_synthetic_decoder):
        ring = EEGRingBuffer(n_channels=64, window_samples=320)
        rng = np.random.default_rng(1)
        ring.push(rng.standard_normal((64, 320)) * 1e-5)

        preds_total = 0
        errors_total: list[str] = []

        for _ in range(12):
            preds = []
            thread = QThread()
            worker = BCIDecoderWorker(
                ring_buffer=ring,
                decoder=fitted_synthetic_decoder,
                sfreq=160.0,
                hop_ms=20,
            )
            worker.moveToThread(thread)
            thread.started.connect(worker.start)
            worker.prediction_ready.connect(
                lambda lbl, conf, lat: preds.append((lbl, conf, lat)),
                Qt.QueuedConnection,
            )
            worker.error_occurred.connect(
                lambda msg: errors_total.append(msg),
                Qt.QueuedConnection,
            )
            thread.finished.connect(worker.deleteLater)
            thread.start()

            wait_until(qapp, lambda: len(preds) >= 1, timeout_s=1.0)
            preds_total += len(preds)

            worker.request_stop()
            QMetaObject.invokeMethod(worker, "stop", Qt.QueuedConnection)
            thread.quit()
            assert thread.wait(2000), "BCIDecoderWorker QThread failed to stop cleanly!"
            qapp.processEvents()

        assert not errors_total, f"Unexpected worker errors: {errors_total}"
        assert preds_total >= 12


# ==============================================================================
# MotorImageryConfidenceWidget tests
# ==============================================================================


class TestMotorImageryConfidenceWidget:
    @pytest.mark.parametrize("bad_conf", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_confidence_resets_cleanly(self, qapp, bad_conf):
        w = MotorImageryConfidenceWidget(ema_alpha=1.0)
        w.update_prediction("Right Fist", 0.9, 2.5)
        assert w._smoothed_score > 0.5

        w.update_prediction("Right Fist", bad_conf, 2.5)
        assert w._smoothed_score == 0.0
        assert w._gauge._signed_score == 0.0
        assert w._title_label.text() == "MI Decoder: Idle"
        assert "100" not in w._title_label.text()

    def test_non_finite_latency_resets_cleanly(self, qapp):
        w = MotorImageryConfidenceWidget(ema_alpha=1.0)
        w.update_prediction("Left Fist", 0.85, 2.0)
        assert w._smoothed_score < -0.5

        w.update_prediction("Left Fist", 0.85, float("nan"))
        assert w._smoothed_score == 0.0
        assert w._title_label.text() == "MI Decoder: Idle"

    def test_clamping_and_polarity_mapping(self, qapp):
        w = MotorImageryConfidenceWidget(ema_alpha=1.0)

        # Out-of-range finite confidence clamps to [0%, 100%]
        w.update_prediction("Right Fist", 2.5, 1.0)
        assert "(100.0%)" in w._title_label.text()
        assert w._smoothed_score == pytest.approx(1.0)
        assert w._gauge._signed_score == pytest.approx(1.0)

        w.update_prediction("Left Fist", -0.5, 1.0)
        assert "(0.0%)" in w._title_label.text()
        assert w._smoothed_score == pytest.approx(0.0)

        # Left Fist -> negative, Right Fist -> positive
        w.update_prediction("Left Fist", 0.9, 1.2)
        assert w._smoothed_score < 0.0
        assert w._gauge._signed_score == pytest.approx(-0.8)

        w.update_prediction("Right Fist", 0.9, 1.2)
        assert w._smoothed_score > 0.0
        assert w._gauge._signed_score == pytest.approx(0.8)

        # Neutral labels must map to 0.0 (NOT Right Fist amber!)
        for neutral in ("Rest", "T0", "Unknown"):
            w.reset()
            w.update_prediction(neutral, 0.95, 1.0)
            assert w._smoothed_score == 0.0
            assert w._gauge._signed_score == 0.0


# ==============================================================================
# AnalysisPanelWidget tests
# ==============================================================================


class TestAnalysisPanelWidget:
    def test_start_stop_cycles_and_seek_reset_while_streaming(
        self, qapp, tmp_path: Path, fitted_synthetic_decoder
    ):
        model_path = tmp_path / "test_model.joblib"
        fitted_synthetic_decoder.save(model_path)

        loader = EEGDataLoader()
        loader._generate_procedural_eeg()
        loader.filtered_data = loader.raw_data.copy()
        engine = PlaybackEngine(loader)

        panel = AnalysisPanelWidget(model_path=model_path, hop_ms=25)
        try:
            # 10 rapid start/stop cycles
            for _ in range(10):
                panel.start_decoder()
                assert panel.bci_thread is not None and panel.bci_thread.isRunning()
                qapp.processEvents()
                panel.stop_decoder()
                assert panel.bci_thread is None
                assert panel.bci_worker is None

            # Attach engine and stream + rapid seek_sample / buffer_reset
            panel.attach_engine(engine)
            assert engine.ring_buffer is panel.bci_buffer

            # Fill buffer so predictions fire
            panel.bci_buffer.push(loader.raw_data[:, :320].astype(np.float64) * 1e-6)
            assert wait_until(
                qapp,
                lambda: panel.pred_lbl.text() in ("LEFT FIST", "RIGHT FIST"),
                timeout_s=2.0,
            ), f"Expected prediction label update, got {panel.pred_lbl.text()!r}"

            # Rapid seeks while streaming
            for idx in (100, 400, 800, 1200, 0):
                engine.seek_sample(idx)
                qapp.processEvents()
                assert not panel.bci_buffer.is_ready
                assert panel.pred_lbl.text() == "WAITING FOR STREAM"
                assert panel.mi_widget._smoothed_score == 0.0
        finally:
            panel.stop_decoder()
            panel.close()
            qapp.processEvents()

    def test_missing_model_error_propagation(self, qapp, tmp_path: Path):
        missing = tmp_path / "does_not_exist.joblib"
        panel = AnalysisPanelWidget(model_path=missing, hop_ms=50)
        try:
            panel.start_decoder()
            assert wait_until(
                qapp,
                lambda: panel.pred_lbl.text() == "DECODER ERROR",
                timeout_s=2.0,
            ), f"Expected DECODER ERROR, got {panel.pred_lbl.text()!r}"

            assert "Error" in panel.status_lbl.text()
            assert "Error" in panel.mi_widget._title_label.text()
            assert panel.mi_widget._smoothed_score == 0.0
        finally:
            panel.stop_decoder()
            panel.close()
            qapp.processEvents()


# ==============================================================================
# NeuromapMainWindow smoke test
# ==============================================================================


class TestNeuromapMainWindowSmoke:
    def test_wiring_mode_toggle_channel_selection_and_clean_close(self, qapp):
        win = NeuromapMainWindow()
        try:
            # Critical object identity wiring
            assert win.engine.ring_buffer is win.analysis_panel.bci_buffer
            assert win.analysis_panel.topomap_container is win.topomap_container

            # 2D mode active by default
            assert win.topomap_container.current_mode == "2D"
            assert win.topomap_container.widget_3d is None

            # Toggle to 3D and back to 2D
            win.topomap_container.set_mode("3D")
            qapp.processEvents()
            assert win.topomap_container.current_mode == "3D"
            assert win.topomap_container.widget_3d is not None
            assert win.topomap_container.widget_3d.is_active

            # Select C3 and C4 via centralized channel state
            win.data_loader.channel_state.toggle_channel("C3")
            win.data_loader.channel_state.toggle_channel("C4")
            qapp.processEvents()
            assert win.data_loader.channel_state.selected_channels == {"C3", "C4"}
            assert "2 / 64" in win.topomap_container.active_badge.text()
            assert set(win.waveforms_widget.active_channels) == {"C3", "C4"}

            # Toggle back to 2D pauses 3D engine
            win.topomap_container.set_mode("2D")
            qapp.processEvents()
            assert win.topomap_container.current_mode == "2D"
            assert not win.topomap_container.widget_3d.is_active

            # Advance a frame cleanly in 2D mode
            win._on_frame_update(100, 100 / win.data_loader.sfreq)
            qapp.processEvents()
        finally:
            win.close()
            qapp.processEvents()

        assert win.analysis_panel.bci_thread is None
        assert win.analysis_panel.bci_worker is None
        if win.topomap_container.widget_3d is not None:
            assert not win.topomap_container.widget_3d.is_active
            assert win.topomap_container.widget_3d.plotter is None
