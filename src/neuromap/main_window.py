"""Main PyQt5 Workstation Window — Open-Loop Imported EEG + Unified Meta UniversalBrain + Auto-Tune AI Filter.

Closed-loop hardware streaming, drift guard, and live 10-trial calibration modules are archived
under `src/neuromap/future_closed_loop/` for a planned future update.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import time
import numpy as np

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QDragEnterEvent, QDropEvent, QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QShortcut,
    QVBoxLayout,
    QWidget,
)

from .config import DEFAULT_SELECTED_CHANNELS
from .decoder import (
    DecodedOutputEntry,
    PredictionResult,
    decode_eeg_window,
    extract_ubm_recording_embeddings,
)
from .dsp import DspFilterConfig, compute_multi_channel_psd
from .engine import (
    EEGRecording,
    build_recording_from_parsed_file,
    create_physionet_procedural_recording,
    export_bids_metadata_json,
    export_filtered_csv_text,
    refilter_recording,
)
from .filter_advisor import FilterRecommendation, analyze_filters_locally
from .parsers import parse_eeg_file
from .signal_quality import SignalQualityReport, evaluate_signal_quality
from .theme import build_qss, get_palette
from .widgets.brain_viewport import BrainViewport
from .widgets.left_control_rail import LeftControlRail
from .widgets.right_panel import RightIntelligencePanel
from .widgets.signals_tray import SignalsTray
from .widgets.top_bar import TopBar
from .widgets.transport_dock import TransportDock


def _extract_window(channels: np.ndarray, end_sample: int, win_samples: int) -> np.ndarray:
    n_ch, n_samp = channels.shape
    end = max(1, min(n_samp, int(end_sample)))
    start = max(0, end - win_samples)
    if end - start >= win_samples:
        return channels[:, start:end]
    out = np.zeros((n_ch, max(16, win_samples)), dtype=np.float32)
    avail = end - start
    if avail > 0:
        out[:, -avail:] = channels[:, start:end]
    return out


class _UbmEmbedWorker(QThread):
    """Background worker extracting real frozen Meta UniversalBrain 768-D embeddings."""

    finished_ok = pyqtSignal(object, object, int)  # centers, embeddings, n_tokens
    failed = pyqtSignal(str)

    def __init__(self, raw_uv: np.ndarray, channel_names: list[str], sfreq: float) -> None:
        super().__init__()
        self._raw_uv = raw_uv.copy()
        self._channel_names = list(channel_names)
        self._sfreq = float(sfreq)

    def run(self) -> None:
        try:
            centers, embs, n_tokens = extract_ubm_recording_embeddings(
                self._raw_uv, self._channel_names, self._sfreq, window_sec=3.0, stride_sec=2.0, size="base"
            )
            self.finished_ok.emit(centers, embs, n_tokens)
        except Exception as exc:
            self.failed.emit(str(exc))


class NeuromapMainWindow(QMainWindow):
    def __init__(self, is_dark: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("Neuromap — Local EEG & UniversalBrain Workstation")
        self.resize(1440, 880)
        self.setMinimumSize(1080, 680)
        self.setAcceptDrops(True)

        self._is_dark = is_dark
        self._is_playing = True
        self._speed = 1.0
        self._gain_uv = 65.0
        self._window_sec = 5.0
        self._vmax_uv = 55.0
        self._show_raw_overlay = False
        self._artifact_gating = True

        self._recording: EEGRecording = create_physionet_procedural_recording(
            DspFilterConfig(low_hz=1.0, high_hz=40.0, notch_hz=60.0)
        )
        self._selected_channels: list[str] = list(DEFAULT_SELECTED_CHANNELS)
        self._current_sample: int = 320
        self._sample_float: float = 320.0
        self._stream_epoch: int = 1

        self._prediction: PredictionResult | None = None
        self._decoded_log: list[DecodedOutputEntry] = []
        self._sqi_report: SignalQualityReport | None = None
        self._psd = compute_multi_channel_psd(self._recording.active_channels[:5, :320], self._recording.sfreq)

        # Cached UniversalBrain embeddings for the active recording
        self._ubm_centers: np.ndarray | None = None
        self._ubm_embs: np.ndarray | None = None
        self._ubm_tokens: int = 0
        self._ubm_worker: _UbmEmbedWorker | None = None

        # Last AI auto-tune recommendation for optional PSD preview toggle
        self._last_ai_rec: FilterRecommendation | None = None
        self._preview_cfg: DspFilterConfig | None = None
        self._preview_title = ""

        self._last_tick = time.perf_counter()
        self._last_decode = 0.0
        self._last_sqi = 0.0
        self._last_log = 0.0
        self._last_log_state = ""

        self._build_ui()
        self._setup_shortcuts()
        self._apply_theme()
        self._sync_meta()
        self._run_pipeline(force=True)
        self._refresh_views()

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 FPS UI loop
        self._timer.timeout.connect(self._on_frame_tick)
        self._timer.start()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.top_bar = TopBar(is_dark=self._is_dark)
        self.top_bar.open_file_requested.connect(self._open_file_dialog)
        self.top_bar.theme_toggle_requested.connect(self.toggle_theme)
        root.addWidget(self.top_bar)

        self._error_banner = QFrame()
        self._error_banner.setObjectName("ErrorBanner")
        eb_lay = QHBoxLayout(self._error_banner)
        eb_lay.setContentsMargins(16, 6, 16, 6)
        self._error_lbl = QLabel("")
        self._error_lbl.setWordWrap(True)
        eb_close = QPushButton("✕")
        eb_close.setObjectName("GhostBtn")
        eb_close.clicked.connect(lambda: self._error_banner.setVisible(False))
        eb_lay.addWidget(self._error_lbl, 1)
        eb_lay.addWidget(eb_close)
        self._error_banner.setVisible(False)
        root.addWidget(self._error_banner)

        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(12, 12, 12, 12)
        body_lay.setSpacing(12)

        zones = QHBoxLayout()
        zones.setSpacing(12)

        self.left_rail = LeftControlRail()
        self.left_rail.open_file_requested.connect(self._open_file_dialog)
        self.left_rail.load_physionet_requested.connect(self._load_physionet)
        self.left_rail.gain_uv_changed.connect(lambda v: self._set_attr("_gain_uv", float(v)))
        self.left_rail.window_sec_changed.connect(lambda v: self._set_attr("_window_sec", float(v)))
        self.left_rail.vmax_uv_changed.connect(lambda v: self._set_attr("_vmax_uv", float(v)))
        self.left_rail.apply_filter_requested.connect(self._apply_filter_config)
        self.left_rail.auto_tune_ai_requested.connect(self._run_auto_tune_ai)
        self.left_rail.preview_toggle_requested.connect(self._on_preview_toggle)
        self.left_rail.raw_overlay_toggled.connect(lambda v: self._set_attr("_show_raw_overlay", bool(v)))
        self.left_rail.ica_toggled.connect(self._toggle_ica)
        self.left_rail.ica_preset_changed.connect(self._change_ica_preset)
        self.left_rail.artifact_gating_toggled.connect(lambda v: self._set_attr("_artifact_gating", bool(v)))
        self.left_rail.export_csv_requested.connect(self._export_csv)
        self.left_rail.export_bids_requested.connect(self._export_bids)
        zones.addWidget(self.left_rail)

        center = QVBoxLayout()
        center.setSpacing(12)
        self.brain_viewport = BrainViewport()
        self.brain_viewport.channel_toggled.connect(self._toggle_channel)
        self.brain_viewport.select_all_requested.connect(self._select_all_channels)
        self.brain_viewport.clear_selection_requested.connect(self._clear_channels)
        center.addWidget(self.brain_viewport, 1)

        self.signals_tray = SignalsTray()
        self.signals_tray.clear_preview_requested.connect(self._clear_preview)
        center.addWidget(self.signals_tray)
        zones.addLayout(center, 1)

        self.right_panel = RightIntelligencePanel()
        self.right_panel.run_ubm_requested.connect(self._start_ubm_analysis)
        self.right_panel.clear_log_requested.connect(self._clear_log)
        zones.addWidget(self.right_panel)

        body_lay.addLayout(zones, 1)

        self.transport_dock = TransportDock()
        self.transport_dock.toggle_play_requested.connect(self._toggle_play)
        self.transport_dock.step_requested.connect(self._step_sample)
        self.transport_dock.seek_requested.connect(self._seek_sample)
        self.transport_dock.speed_changed.connect(lambda v: self._set_attr("_speed", float(v)))
        body_lay.addWidget(self.transport_dock)

        root.addWidget(body, 1)
        self.setCentralWidget(central)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._toggle_play)
        QShortcut(QKeySequence(Qt.Key_F4), self, activated=self.left_rail.toggle_collapse)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self._step_sample(-16))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self._step_sample(16))

    def _apply_theme(self) -> None:
        p = get_palette(self._is_dark)
        self.setStyleSheet(build_qss(p))
        self.top_bar.apply_theme(self._is_dark)
        self._refresh_views()

    def toggle_theme(self) -> None:
        self._is_dark = not self._is_dark
        self._apply_theme()

    def _set_attr(self, name: str, val) -> None:
        setattr(self, name, val)
        self._refresh_views()

    def _sync_meta(self) -> None:
        self.left_rail.set_recording_meta(self._recording.source_name, self._recording.n_channels, self._recording.sfreq)
        self.left_rail.sync_filter_state(
            self._recording.filter_config, self._recording.ica_enabled, self._recording.ica_preset
        )

    def _nearest_ubm_embedding(self, sample_idx: int) -> np.ndarray | None:
        if self._ubm_centers is None or self._ubm_embs is None or self._ubm_centers.size == 0:
            return None
        idx = int(np.argmin(np.abs(self._ubm_centers - sample_idx)))
        return self._ubm_embs[idx]

    def _on_frame_tick(self) -> None:
        now = time.perf_counter()
        dt = min(0.1, max(0.0, now - self._last_tick))
        self._last_tick = now

        if self._is_playing:
            nxt = self._sample_float + dt * self._recording.sfreq * self._speed
            if nxt >= self._recording.n_samples:
                nxt = min(self._recording.n_samples - 1, round(self._recording.sfreq * 2.0))
            self._sample_float = nxt
            self._current_sample = int(nxt)

        self._run_pipeline(force=False)
        self._refresh_views()

    def _run_pipeline(self, force: bool = False) -> None:
        now = time.perf_counter()
        do_decode = force or (now - self._last_decode >= 0.1) or self._prediction is None
        do_sqi = force or (now - self._last_sqi >= 0.4) or self._sqi_report is None
        if not do_decode and not do_sqi:
            return

        win_samples = max(64, int(round(self._recording.sfreq * 2.0)))
        win = _extract_window(self._recording.active_channels, self._current_sample, win_samples)

        if do_sqi:
            self._last_sqi = now
            self._sqi_report = evaluate_signal_quality(
                win, self._recording.channel_names, self._recording.sfreq, self._recording.filter_config.notch_hz or 60.0
            )

        if do_decode:
            self._last_decode = now
            name_map = {ch: i for i, ch in enumerate(self._recording.channel_names)}
            sel_idx = [name_map[ch] for ch in self._selected_channels if ch in name_map]
            if not sel_idx:
                sel_idx = list(range(min(8, self._recording.n_channels)))
            self._psd = compute_multi_channel_psd(win[sel_idx], self._recording.sfreq)

            ubm_emb = self._nearest_ubm_embedding(self._current_sample)
            pred = decode_eeg_window(
                window_uv=win,
                channel_names=self._recording.channel_names,
                sfreq=self._recording.sfreq,
                stream_epoch=self._stream_epoch,
                sqi_report=self._sqi_report,
                artifact_gating_enabled=self._artifact_gating,
                ubm_embedding=ubm_emb,
                ubm_tokens_per_window=self._ubm_tokens,
            )
            self._prediction = pred

            if pred.primary_state != self._last_log_state or (now - self._last_log >= 1.8):
                self._last_log = now
                self._last_log_state = pred.primary_state
                entry = DecodedOutputEntry(
                    entry_id=f"{now:.3f}-{self._current_sample}",
                    timestamp_sec=self._current_sample / max(1.0, self._recording.sfreq),
                    wall_time=datetime.now().strftime("%H:%M:%S"),
                    primary_state=pred.primary_state,
                    category=pred.category,
                    summary_text=pred.summary_text,
                    confidence=pred.confidence,
                    laterality_index=pred.laterality_index,
                    dominant_lobe=pred.dominant_lobe,
                    latency_ms=pred.latency_ms,
                    ubm_active=pred.ubm_active,
                )
                self._decoded_log = [entry, *self._decoded_log][:36]

    def _refresh_views(self) -> None:
        s_idx = max(0, min(self._recording.n_samples - 1, self._current_sample))
        volts = self._recording.active_channels[:, s_idx]
        sqi_map = self._sqi_report.status_map if self._sqi_report else {}

        self.brain_viewport.update_state(
            self._recording, volts, self._prediction, self._selected_channels, self._vmax_uv, sqi_map, self._is_dark
        )
        self.signals_tray.update_state(
            self._recording,
            s_idx,
            self._selected_channels,
            self._gain_uv,
            self._window_sec,
            self._show_raw_overlay,
            self._psd,
            self._preview_cfg,
            self._preview_title,
            self._is_dark,
        )
        self.right_panel.update_state(self._prediction, self._decoded_log, self._sqi_report, self._is_dark)
        self.transport_dock.update_state(self._recording, s_idx, self._is_playing, self._is_dark, "open_loop")

    # --- Event Handlers ---
    def _show_error(self, msg: str) -> None:
        self._error_lbl.setText(msg)
        self._error_banner.setVisible(True)

    def _open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open EEG Recording",
            "",
            "EEG Files (*.edf *.edf+ *.bdf *.set *.vhdr *.fif *.csv *.txt);;All Files (*)",
        )
        if path:
            self.load_eeg_path(Path(path))

    def _reset_ubm_cache(self) -> None:
        self._ubm_centers = None
        self._ubm_embs = None
        self._ubm_tokens = 0
        self.right_panel.set_ubm_badge("Ready", False)
        self.right_panel.set_ubm_busy(
            False,
            "Zero-shot frozen transformer encoder (768-D tokens) — no training required. "
            "Run on imported recording to fuse real neural embeddings.",
        )

    def load_eeg_path(self, path: Path) -> None:
        self._error_banner.setVisible(False)
        try:
            parsed = parse_eeg_file(path)
            self._recording = build_recording_from_parsed_file(parsed, self._recording.filter_config)
            self._stream_epoch += 1
            start_s = min(self._recording.n_samples - 1, int(round(self._recording.sfreq * 2.0)))
            self._sample_float = float(start_s)
            self._current_sample = start_s
            present = [ch for ch in DEFAULT_SELECTED_CHANNELS if ch in self._recording.channel_names]
            self._selected_channels = present or self._recording.channel_names[:6]
            self._decoded_log = []
            self._preview_cfg = None
            self._preview_title = ""
            self._reset_ubm_cache()
            self._sync_meta()
            self._run_pipeline(force=True)
            self._refresh_views()
        except Exception as exc:
            self._show_error(str(exc))

    def _load_physionet(self) -> None:
        self._error_banner.setVisible(False)
        self._recording = create_physionet_procedural_recording(self._recording.filter_config)
        self._stream_epoch += 1
        self._sample_float = 320.0
        self._current_sample = 320
        self._selected_channels = list(DEFAULT_SELECTED_CHANNELS)
        self._decoded_log = []
        self._preview_cfg = None
        self._reset_ubm_cache()
        self._sync_meta()
        self._run_pipeline(force=True)
        self._refresh_views()

    def _run_auto_tune_ai(self, task_goal: str) -> None:
        """Suggest optimal local DSP + FastICA parameters and immediately auto-apply them."""
        advice = analyze_filters_locally(
            sfreq=self._recording.sfreq,
            n_channels=self._recording.n_channels,
            task_goal=task_goal,
            current_filters=self._recording.filter_config,
            sqi=self._sqi_report,
            psd=self._psd,
        )
        best = advice.recommendations[0]
        self._last_ai_rec = best
        self._stream_epoch += 1
        cfg = DspFilterConfig(low_hz=best.low_hz, high_hz=best.high_hz, notch_hz=best.notch_hz)
        self._recording = refilter_recording(self._recording, cfg, best.ica_enabled, best.ica_preset)
        self._preview_cfg = None
        self._preview_title = ""
        self._sync_meta()
        self.left_rail.show_ai_result(best, self._is_dark)
        self._run_pipeline(force=True)
        self._refresh_views()

    def _on_preview_toggle(self, enabled: bool) -> None:
        if enabled and self._last_ai_rec is not None:
            r = self._last_ai_rec
            self._preview_cfg = DspFilterConfig(low_hz=r.low_hz, high_hz=r.high_hz, notch_hz=r.notch_hz)
            self._preview_title = r.title
            self.signals_tray.show_psd_tab()
        else:
            self._preview_cfg = None
            self._preview_title = ""
        self._refresh_views()

    def _clear_preview(self) -> None:
        self._preview_cfg = None
        self._preview_title = ""
        self.left_rail.clear_preview_marker()
        self._refresh_views()

    def _apply_filter_config(self, cfg: DspFilterConfig) -> None:
        self._stream_epoch += 1
        self._recording = refilter_recording(self._recording, cfg, self._recording.ica_enabled, self._recording.ica_preset)
        self._preview_cfg = None
        self._preview_title = ""
        self.left_rail.clear_preview_marker()
        self._run_pipeline(force=True)
        self._refresh_views()

    def _toggle_ica(self, enabled: bool) -> None:
        self._stream_epoch += 1
        self._recording = refilter_recording(self._recording, self._recording.filter_config, enabled, self._recording.ica_preset)
        self._run_pipeline(force=True)
        self._refresh_views()

    def _change_ica_preset(self, preset: str) -> None:
        self._stream_epoch += 1
        self._recording = refilter_recording(self._recording, self._recording.filter_config, self._recording.ica_enabled, preset)
        self._run_pipeline(force=True)
        self._refresh_views()

    def _start_ubm_analysis(self) -> None:
        if self._ubm_worker is not None and self._ubm_worker.isRunning():
            return
        self.right_panel.set_ubm_busy(True, "Loading Meta FAIR UniversalBrain (base) & extracting 768-D tokens…")
        self.right_panel.set_ubm_badge("Running…", False)
        self._ubm_worker = _UbmEmbedWorker(
            self._recording.raw_channels, self._recording.channel_names, self._recording.sfreq
        )
        self._ubm_worker.finished_ok.connect(self._on_ubm_done)
        self._ubm_worker.failed.connect(self._on_ubm_failed)
        self._ubm_worker.start()

    def _on_ubm_done(self, centers: np.ndarray, embs: np.ndarray, n_tokens: int) -> None:
        self._ubm_centers = centers
        self._ubm_embs = embs
        self._ubm_tokens = n_tokens
        self.right_panel.set_ubm_badge("UBM Active", True)
        self.right_panel.set_ubm_busy(
            False,
            f"Fused {embs.shape[0]} windows × {embs.shape[1]}-D frozen UniversalBrain embeddings "
            f"({n_tokens} tokens/window). Scrub timeline to inspect.",
        )
        self._run_pipeline(force=True)
        self._refresh_views()

    def _on_ubm_failed(self, err: str) -> None:
        self.right_panel.set_ubm_badge("Fallback", False)
        self.right_panel.set_ubm_busy(False, f"UniversalBrain unavailable ({err}). Using local spectral decoder.")

    def _clear_log(self) -> None:
        self._decoded_log = []
        self._refresh_views()

    def _toggle_channel(self, ch: str) -> None:
        if ch in self._selected_channels:
            self._selected_channels = [c for c in self._selected_channels if c != ch]
        else:
            self._selected_channels = [*self._selected_channels, ch]
        self._run_pipeline(force=True)
        self._refresh_views()

    def _select_all_channels(self) -> None:
        self._selected_channels = list(self._recording.channel_names[:12])
        self._run_pipeline(force=True)
        self._refresh_views()

    def _clear_channels(self) -> None:
        self._selected_channels = []
        self._refresh_views()

    def _toggle_play(self) -> None:
        self._is_playing = not self._is_playing
        self._refresh_views()

    def _step_sample(self, delta: int) -> None:
        nxt = max(0, min(self._recording.n_samples - 1, int(self._sample_float) + delta))
        self._sample_float = float(nxt)
        self._current_sample = nxt
        self._run_pipeline(force=True)
        self._refresh_views()

    def _seek_sample(self, sample: int) -> None:
        nxt = max(0, min(self._recording.n_samples - 1, sample))
        self._sample_float = float(nxt)
        self._current_sample = nxt
        self._run_pipeline(force=True)
        self._refresh_views()

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Filtered CSV", "neuromap_filtered_eeg.csv", "CSV (*.csv)")
        if path:
            Path(path).write_text(export_filtered_csv_text(self._recording), encoding="utf-8")

    def _export_bids(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export BIDS Metadata JSON", "sub-01_task-eeg.json", "JSON (*.json)"
        )
        if path:
            Path(path).write_text(export_bids_metadata_json(self._recording, "universal_brain_base"), encoding="utf-8")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            self.load_eeg_path(Path(urls[0].toLocalFile()))

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self._ubm_worker is not None and self._ubm_worker.isRunning():
            self._ubm_worker.wait(2000)
        super().closeEvent(event)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Neuromap")
    win = NeuromapMainWindow(is_dark=True)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
