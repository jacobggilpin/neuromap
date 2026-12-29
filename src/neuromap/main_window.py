"""Main PyQt5 Workstation Window tying together DSP, 2D/3D maps, Decoder, Drift Guard, and Local Advisor."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import time
import numpy as np

from PyQt5.QtCore import Qt, QTimer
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

from .config import DEFAULT_SELECTED_CHANNELS, ICA_PRESETS
from .decoder import DecodedOutputEntry, PredictionResult, decode_eeg_window
from .drift_guard import (
    NEUROFEEDBACK_PROTOCOLS,
    create_initial_drift_state,
    update_drift_guard_status,
)
from .dsp import DspFilterConfig, compute_multi_channel_psd
from .ea_calibration import EaCalibrationModel, fit_instant_open_loop_ea_calibration
from .engine import (
    EEGRecording,
    build_recording_from_parsed_file,
    create_physionet_procedural_recording,
    export_bids_metadata_json,
    export_filtered_csv_text,
    refilter_recording,
)
from .filter_advisor import FilterRecommendation
from .parsers import parse_eeg_file
from .signal_quality import SignalQualityReport, evaluate_signal_quality
from .theme import build_qss, get_palette
from .widgets.brain_viewport import BrainViewport
from .widgets.calibration_modal import RapidCalibrationDialog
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


class NeuromapMainWindow(QMainWindow):
    def __init__(self, is_dark: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("Neuromap — Local EEG & BCI Workstation")
        self.resize(1440, 880)
        self.setMinimumSize(1080, 680)
        self.setAcceptDrops(True)

        self._is_dark = is_dark
        self._loop_mode = "open_loop"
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

        self._decoder_id = "universal_brain"
        self._prediction: PredictionResult | None = None
        self._smoothed_score = 0.0
        self._decoded_log: list[DecodedOutputEntry] = []
        self._sqi_report: SignalQualityReport | None = None
        self._psd = compute_multi_channel_psd(self._recording.active_channels[:5, :320], self._recording.sfreq)

        self._preview_cfg: DspFilterConfig | None = None
        self._preview_title = ""
        self._ea_model: EaCalibrationModel | None = None

        self._nf_protocol = NEUROFEEDBACK_PROTOCOLS[0].id
        self._nf_threshold = NEUROFEEDBACK_PROTOCOLS[0].default_threshold
        self._auto_refit_ica = False
        self._drift_status = create_initial_drift_state()
        self._drift_dismissed = False

        self._last_tick = time.perf_counter()
        self._last_decode = 0.0
        self._last_sqi = 0.0
        self._last_log = 0.0
        self._last_log_label = ""
        self._last_auto_refit = 0.0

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

        # Top Bar
        self.top_bar = TopBar(is_dark=self._is_dark)
        self.top_bar.open_file_requested.connect(self._open_file_dialog)
        self.top_bar.theme_toggle_requested.connect(self.toggle_theme)
        root.addWidget(self.top_bar)

        # Error Banner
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

        # Drift Guard Banner
        self._drift_banner = QFrame()
        self._drift_banner.setObjectName("DriftBanner")
        db_lay = QHBoxLayout(self._drift_banner)
        db_lay.setContentsMargins(16, 5, 16, 5)
        self._drift_lbl = QLabel("")
        db_refit = QPushButton("Refit FastICA")
        db_refit.clicked.connect(self._manual_refit_ica)
        db_tune = QPushButton("Local Filter Re-Tune")
        db_tune.setObjectName("PrimaryBtn")
        db_tune.clicked.connect(lambda: self.right_panel.show_advisor_and_analyze())
        db_close = QPushButton("✕")
        db_close.setObjectName("GhostBtn")
        db_close.clicked.connect(self._dismiss_drift_banner)
        db_lay.addWidget(self._drift_lbl, 1)
        db_lay.addWidget(db_refit)
        db_lay.addWidget(db_tune)
        db_lay.addWidget(db_close)
        self._drift_banner.setVisible(False)
        root.addWidget(self._drift_banner)

        # Main 3-Zone Workstation Body
        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(12, 12, 12, 12)
        body_lay.setSpacing(12)

        zones = QHBoxLayout()
        zones.setSpacing(12)

        # Left Rail
        self.left_rail = LeftControlRail()
        self.left_rail.loop_mode_changed.connect(self._on_loop_mode)
        self.left_rail.open_file_requested.connect(self._open_file_dialog)
        self.left_rail.load_physionet_requested.connect(self._load_physionet)
        self.left_rail.gain_uv_changed.connect(lambda v: self._set_attr("_gain_uv", float(v)))
        self.left_rail.window_sec_changed.connect(lambda v: self._set_attr("_window_sec", float(v)))
        self.left_rail.vmax_uv_changed.connect(lambda v: self._set_attr("_vmax_uv", float(v)))
        self.left_rail.apply_filter_requested.connect(self._apply_filter_config)
        self.left_rail.raw_overlay_toggled.connect(lambda v: self._set_attr("_show_raw_overlay", bool(v)))
        self.left_rail.ica_toggled.connect(self._toggle_ica)
        self.left_rail.ica_preset_changed.connect(self._change_ica_preset)
        self.left_rail.artifact_gating_toggled.connect(lambda v: self._set_attr("_artifact_gating", bool(v)))
        self.left_rail.export_csv_requested.connect(self._export_csv)
        self.left_rail.export_bids_requested.connect(self._export_bids)
        zones.addWidget(self.left_rail)

        # Center Stage (BrainViewport + SignalsTray)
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

        # Right Panel
        self.right_panel = RightIntelligencePanel()
        self.right_panel.decoder_changed.connect(self._on_decoder_changed)
        self.right_panel.clear_log_requested.connect(self._clear_log)
        self.right_panel.open_calibration_requested.connect(self._open_calibration_modal)
        self.right_panel.nf_protocol_changed.connect(self._on_nf_protocol)
        self.right_panel.nf_threshold_changed.connect(lambda v: self._set_attr("_nf_threshold", int(v)))
        self.right_panel.auto_refit_ica_toggled.connect(lambda v: self._set_attr("_auto_refit_ica", bool(v)))
        self.right_panel.manual_refit_ica_requested.connect(self._manual_refit_ica)
        self.right_panel.reset_drift_baseline_requested.connect(self._reset_drift_baseline)
        self.right_panel.preview_filter_requested.connect(self._on_preview_filter)
        self.right_panel.apply_recommendation_requested.connect(self._apply_recommendation)
        zones.addWidget(self.right_panel)

        body_lay.addLayout(zones, 1)

        # Bottom Transport Dock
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
        self.left_rail.sync_filter_state(self._recording.filter_config, self._recording.ica_enabled, self._recording.ica_preset)
        self.left_rail.set_loop_mode(self._loop_mode)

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

        prev_sqi_ts = self._last_sqi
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

            pred = decode_eeg_window(
                window_uv=win,
                channel_names=self._recording.channel_names,
                sfreq=self._recording.sfreq,
                decoder_id=self._decoder_id,
                stream_epoch=self._stream_epoch,
                sqi_report=self._sqi_report,
                artifact_gating_enabled=self._artifact_gating,
                ea_calibration=self._ea_model,
            )
            self._prediction = pred
            raw_bipolar = pred.probabilities["Left Fist"] - pred.probabilities["Right Fist"]
            self._smoothed_score = self._smoothed_score * 0.72 + raw_bipolar * 0.28

            if pred.motor_label != self._last_log_label or (now - self._last_log >= 1.6):
                self._last_log = now
                self._last_log_label = pred.motor_label
                entry = DecodedOutputEntry(
                    entry_id=f"{now:.3f}-{self._current_sample}",
                    timestamp_sec=self._current_sample / max(1.0, self._recording.sfreq),
                    wall_time=datetime.now().strftime("%H:%M:%S"),
                    decoder_id=pred.decoder_id,
                    motor_label=pred.motor_label,
                    cognitive_state=pred.cognitive_state,
                    decoded_text=pred.decoded_text,
                    confidence=pred.confidence,
                    laterality_index=pred.laterality_index,
                    latency_ms=pred.latency_ms,
                    artifact_gated=pred.artifact_gated,
                )
                self._decoded_log = [entry, *self._decoded_log][:36]

        if do_sqi and self._sqi_report is not None:
            dt_sec = min(1.5, now - prev_sqi_ts) if prev_sqi_ts > 0 else 0.4
            self._drift_status = update_drift_guard_status(
                prev=self._drift_status,
                time_sec=self._current_sample / max(1.0, self._recording.sfreq),
                dt_sec=dt_sec,
                sqi_report=self._sqi_report,
                psd=self._psd,
                prediction=self._prediction,
                protocol=self._nf_protocol,
                threshold=self._nf_threshold,
            )
            show_banner = self._drift_status.sqi_alert_active and not self._drift_dismissed and bool(self._drift_status.alert_message)
            self._drift_banner.setVisible(show_banner)
            if show_banner and self._drift_status.alert_message:
                self._drift_lbl.setText(f"Drift Guard: {self._drift_status.alert_message}")

            if self._auto_refit_ica and self._sqi_report.aggregate_sqi < 70.0 and (now - self._last_auto_refit > 15.0):
                self._last_auto_refit = now
                self._stream_epoch += 1
                self._recording = refilter_recording(
                    self._recording, self._recording.filter_config, True, ICA_PRESETS[1]
                )
                self._sync_meta()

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
        self.right_panel.update_state(
            self._prediction,
            self._smoothed_score,
            self._decoded_log,
            self._sqi_report,
            self._psd,
            self._recording.sfreq,
            self._recording.n_channels,
            self._recording.filter_config,
            self._ea_model,
            self._drift_status,
            self._is_dark,
        )
        self.transport_dock.update_state(
            self._recording, s_idx, self._is_playing, self._is_dark, self._loop_mode
        )

    # --- Event handlers ---
    def _show_error(self, msg: str) -> None:
        self._error_lbl.setText(msg)
        self._error_banner.setVisible(True)

    def _open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open EEG Recording", "", "EEG Files (*.edf *.edf+ *.bdf *.csv *.txt *.tsv);;All Files (*)"
        )
        if path:
            self.load_eeg_path(Path(path))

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
            self._loop_mode = "open_loop"
            self._decoded_log = []
            self._preview_cfg = None
            self._preview_title = ""
            self._ea_model = None
            self._drift_status = create_initial_drift_state()
            self._drift_dismissed = False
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
        self._loop_mode = "open_loop"
        self._decoded_log = []
        self._preview_cfg = None
        self._ea_model = None
        self._drift_status = create_initial_drift_state()
        self._drift_dismissed = False
        self._sync_meta()
        self._run_pipeline(force=True)
        self._refresh_views()

    def _on_loop_mode(self, mode: str) -> None:
        self._loop_mode = mode
        if mode == "closed_loop_sim":
            self._is_playing = True
        self._refresh_views()

    def _apply_filter_config(self, cfg: DspFilterConfig) -> None:
        self._stream_epoch += 1
        self._recording = refilter_recording(self._recording, cfg, self._recording.ica_enabled, self._recording.ica_preset)
        self._preview_cfg = None
        self._preview_title = ""
        self.right_panel.clear_preview_marker()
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

    def _manual_refit_ica(self) -> None:
        self._stream_epoch += 1
        preset = self._recording.ica_preset if self._recording.ica_enabled else ICA_PRESETS[1]
        self._recording = refilter_recording(self._recording, self._recording.filter_config, True, preset)
        self._drift_dismissed = False
        self._sync_meta()
        self._run_pipeline(force=True)
        self._refresh_views()

    def _dismiss_drift_banner(self) -> None:
        self._drift_dismissed = True
        self._drift_banner.setVisible(False)

    def _reset_drift_baseline(self) -> None:
        self._drift_status = create_initial_drift_state()
        self._drift_dismissed = False
        self._drift_banner.setVisible(False)
        self._run_pipeline(force=True)
        self._refresh_views()

    def _on_preview_filter(self, rec: FilterRecommendation | None) -> None:
        if rec is None:
            self._preview_cfg = None
            self._preview_title = ""
        else:
            self._preview_cfg = DspFilterConfig(low_hz=rec.low_hz, high_hz=rec.high_hz, notch_hz=rec.notch_hz)
            self._preview_title = rec.title
            self.signals_tray.show_psd_tab()
        self._refresh_views()

    def _clear_preview(self) -> None:
        self._preview_cfg = None
        self._preview_title = ""
        self.right_panel.clear_preview_marker()
        self._refresh_views()

    def _apply_recommendation(self, rec: FilterRecommendation) -> None:
        self._stream_epoch += 1
        cfg = DspFilterConfig(low_hz=rec.low_hz, high_hz=rec.high_hz, notch_hz=rec.notch_hz)
        self._recording = refilter_recording(self._recording, cfg, rec.ica_enabled, rec.ica_preset)
        self._preview_cfg = None
        self._preview_title = ""
        self._drift_dismissed = False
        self.right_panel.clear_preview_marker()
        self._sync_meta()
        self._run_pipeline(force=True)
        self._refresh_views()

    def _on_decoder_changed(self, dec_id: str) -> None:
        self._decoder_id = dec_id
        self._run_pipeline(force=True)
        self._refresh_views()

    def _clear_log(self) -> None:
        self._decoded_log = []
        self._refresh_views()

    def _on_nf_protocol(self, pid: str) -> None:
        self._nf_protocol = pid
        meta = next((x for x in NEUROFEEDBACK_PROTOCOLS if x.id == pid), NEUROFEEDBACK_PROTOCOLS[0])
        self._nf_threshold = meta.default_threshold
        self._refresh_views()

    def _open_calibration_modal(self) -> None:
        win_samples = max(64, int(round(self._recording.sfreq * 2.0)))
        dlg = RapidCalibrationDialog(
            channel_names=self._recording.channel_names,
            sfreq=self._recording.sfreq,
            has_recording_events=len(self._recording.events) >= 4,
            current_model=self._ea_model,
            get_live_window=lambda: _extract_window(self._recording.active_channels, self._current_sample, win_samples),
            on_run_instant=lambda: fit_instant_open_loop_ea_calibration(
                self._recording.active_channels,
                self._recording.channel_names,
                self._recording.events,
                self._recording.sfreq,
            ),
            is_dark=self._is_dark,
            parent=self,
        )
        dlg.setStyleSheet(build_qss(get_palette(self._is_dark)))
        dlg.exec_()
        if dlg.model_changed:
            self._stream_epoch += 1
            self._ea_model = dlg.result_model
            self._run_pipeline(force=True)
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
        if self._loop_mode != "open_loop":
            return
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
            self, "Export BIDS Metadata JSON", "sub-01_task-motorimagery_eeg.json", "JSON (*.json)"
        )
        if path:
            Path(path).write_text(export_bids_metadata_json(self._recording, self._decoder_id), encoding="utf-8")

    # Drag & drop EDF/CSV
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            self.load_eeg_path(Path(urls[0].toLocalFile()))

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Neuromap")
    win = NeuromapMainWindow(is_dark=True)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
