"""Cross-subject Euclidean Alignment & 10-trial few-shot rapid calibration dialog."""

from __future__ import annotations

from typing import Callable
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..ea_calibration import (
    GUIDED_10_TRIAL_SEQUENCE,
    EaCalibrationModel,
    fit_ea_calibration_model,
    resolve_roi_channels,
)
from ..theme import get_palette


TRIAL_DURATION_MS = 4000


class RapidCalibrationDialog(QDialog):
    def __init__(
        self,
        channel_names: list[str],
        sfreq: float,
        has_recording_events: bool,
        current_model: EaCalibrationModel | None,
        get_live_window: Callable[[], np.ndarray],
        on_run_instant: Callable[[], EaCalibrationModel | None],
        is_dark: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Euclidean Alignment & 10-Trial Few-Shot Calibration")
        self.setModal(True)
        self.setMinimumWidth(540)

        self._channel_names = channel_names
        self._sfreq = sfreq
        self._get_live_window = get_live_window
        self._on_run_instant = on_run_instant
        self._is_dark = is_dark
        self.result_model: EaCalibrationModel | None = current_model
        self.model_changed = False

        self._running = False
        self._trial_idx = 0
        self._elapsed_ms = 0
        self._collected: list[tuple[str, np.ndarray]] = []
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._on_tick)

        p = get_palette(is_dark)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        title = QLabel("Euclidean Alignment & 10-Trial Few-Shot Calibration")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        root.addWidget(title)

        sub = QLabel("Whitens spatial covariance (R⁻¹/²) and fits a lightweight 3-class head locally in under 60 s.")
        sub.setObjectName("Muted")
        sub.setWordWrap(True)
        root.addWidget(sub)

        # Active model summary card
        self._summary_card = QFrame()
        self._summary_card.setObjectName("SubCard")
        sc_lay = QVBoxLayout(self._summary_card)
        sc_lay.setContentsMargins(12, 10, 12, 10)
        sc_lay.setSpacing(6)
        sc_hdr = QHBoxLayout()
        self._sc_title = QLabel("")
        self._sc_title.setStyleSheet(f"color: {p.good}; font-weight: 600;")
        sc_hdr.addWidget(self._sc_title)
        sc_hdr.addStretch(1)
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._reset_model)
        sc_hdr.addWidget(reset_btn)
        sc_lay.addLayout(sc_hdr)

        self._sc_metrics = QLabel("")
        self._sc_metrics.setObjectName("MonoMuted")
        self._sc_metrics.setWordWrap(True)
        sc_lay.addWidget(self._sc_metrics)
        root.addWidget(self._summary_card)

        # Guided trial stage
        self._stage = QFrame()
        self._stage.setObjectName("SubCard")
        st_lay = QVBoxLayout(self._stage)
        st_lay.setContentsMargins(18, 16, 18, 16)
        st_lay.setSpacing(8)
        self._trial_lbl = QLabel("Trial 1 of 10")
        self._trial_lbl.setAlignment(Qt.AlignCenter)
        self._trial_lbl.setObjectName("MonoMuted")
        st_lay.addWidget(self._trial_lbl)

        self._cue_lbl = QLabel("Relax · Eyes Open")
        self._cue_lbl.setAlignment(Qt.AlignCenter)
        self._cue_lbl.setStyleSheet("font-size: 22px; font-weight: 700;")
        st_lay.addWidget(self._cue_lbl)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        st_lay.addWidget(self._progress)

        cancel_btn = QPushButton("Cancel Calibration")
        cancel_btn.clicked.connect(self._cancel_guided)
        st_lay.addWidget(cancel_btn, alignment=Qt.AlignCenter)
        self._stage.setVisible(False)
        root.addWidget(self._stage)

        # Options grid
        self._options = QWidget()
        grid = QGridLayout(self._options)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)

        card_a = QFrame()
        card_a.setObjectName("SubCard")
        ca_lay = QVBoxLayout(card_a)
        ca_lay.setContentsMargins(14, 12, 14, 12)
        ca_title = QLabel("⚡ Instant Open-Loop Fit")
        ca_title.setStyleSheet("font-weight: 600;")
        ca_lay.addWidget(ca_title)
        ca_desc = QLabel(
            "Extracts up to 10 balanced T0/T1/T2 cue epochs from the loaded recording to fit EA whitening and the few-shot head immediately."
        )
        ca_desc.setObjectName("Muted")
        ca_desc.setWordWrap(True)
        ca_lay.addWidget(ca_desc, 1)
        self._instant_btn = QPushButton("Fit from Recording Events")
        self._instant_btn.setObjectName("PrimaryBtn")
        self._instant_btn.setEnabled(has_recording_events)
        self._instant_btn.clicked.connect(self._run_instant)
        ca_lay.addWidget(self._instant_btn)
        grid.addWidget(card_a, 0, 0)

        card_b = QFrame()
        card_b.setObjectName("SubCard")
        cb_lay = QVBoxLayout(card_b)
        cb_lay.setContentsMargins(14, 12, 14, 12)
        cb_title = QLabel("▶ Live 10-Trial Guided (40s)")
        cb_title.setStyleSheet("font-weight: 600;")
        cb_lay.addWidget(cb_title)
        cb_desc = QLabel(
            "Follow 10 short visual cues on your active EEG stream to align session covariance and adapt the decoder head."
        )
        cb_desc.setObjectName("Muted")
        cb_desc.setWordWrap(True)
        cb_lay.addWidget(cb_desc, 1)
        self._guided_btn = QPushButton("Start 40s Guided Trials")
        self._guided_btn.clicked.connect(self._start_guided)
        cb_lay.addWidget(self._guided_btn)
        grid.addWidget(card_b, 0, 1)
        root.addWidget(self._options)

        self._status_lbl = QLabel("")
        self._status_lbl.setObjectName("Muted")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setVisible(False)
        root.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Done")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

        self._refresh_summary()

    def _refresh_summary(self) -> None:
        m = self.result_model
        if m is None:
            self._summary_card.setVisible(False)
            return
        self._summary_card.setVisible(True)
        self._sc_title.setText(f"✓ EA Whitening + Few-Shot Head Active ({m.trial_count} trials)")
        self._sc_metrics.setText(
            f"LOO Accuracy: {m.loo_accuracy_pct}%   |   "
            f"Condition: {m.ea_condition_before} → {m.ea_condition_after}   |   "
            f"ROI: {', '.join(m.roi_channel_names)}"
        )

    def _set_status(self, msg: str) -> None:
        self._status_lbl.setText(msg)
        self._status_lbl.setVisible(True)

    def _reset_model(self) -> None:
        self.result_model = None
        self.model_changed = True
        self._refresh_summary()
        self._set_status("Cleared EA calibration. Reverted to zero-shot decoder.")

    def _run_instant(self) -> None:
        model = self._on_run_instant()
        if model is None:
            self._set_status("No T0/T1/T2 cue events found. Use the 40-second guided calibration instead.")
            return
        self.result_model = model
        self.model_changed = True
        self._refresh_summary()
        self._set_status(
            f"Instant EA + 10-trial head fitted · LOO accuracy {model.loo_accuracy_pct}% · "
            f"EA cond {model.ea_condition_before} → {model.ea_condition_after}"
        )

    def _start_guided(self) -> None:
        names, indices = resolve_roi_channels(self._channel_names)
        if len(indices) < 2:
            self._set_status("At least 2 EEG channels are required for Euclidean Alignment.")
            return
        self._collected = []
        self._trial_idx = 0
        self._elapsed_ms = 0
        self._running = True
        self._options.setVisible(False)
        self._stage.setVisible(True)
        self._update_cue_ui()
        self._timer.start()

    def _cancel_guided(self) -> None:
        self._timer.stop()
        self._running = False
        self._stage.setVisible(False)
        self._options.setVisible(True)

    def _update_cue_ui(self) -> None:
        p = get_palette(self._is_dark)
        cue = GUIDED_10_TRIAL_SEQUENCE[self._trial_idx]
        self._trial_lbl.setText(f"TRIAL {self._trial_idx + 1} OF {len(GUIDED_10_TRIAL_SEQUENCE)}")
        if cue == "Left Fist":
            self._cue_lbl.setText("Imagine Left Fist")
            self._cue_lbl.setStyleSheet(f"color: {p.good}; font-size: 22px; font-weight: 700;")
        elif cue == "Right Fist":
            self._cue_lbl.setText("Imagine Right Fist")
            self._cue_lbl.setStyleSheet(f"color: {p.warn}; font-size: 22px; font-weight: 700;")
        else:
            self._cue_lbl.setText("Relax · Eyes Open")
            self._cue_lbl.setStyleSheet(f"color: {p.accent}; font-size: 22px; font-weight: 700;")
        self._progress.setValue(int(min(100, (self._elapsed_ms / TRIAL_DURATION_MS) * 100)))

    def _on_tick(self) -> None:
        self._elapsed_ms += 60
        self._progress.setValue(int(min(100, (self._elapsed_ms / TRIAL_DURATION_MS) * 100)))
        if self._elapsed_ms < TRIAL_DURATION_MS:
            return
        self._elapsed_ms = 0
        names, indices = resolve_roi_channels(self._channel_names)
        full_win = self._get_live_window()
        roi_win = full_win[indices]
        self._collected.append((GUIDED_10_TRIAL_SEQUENCE[self._trial_idx], roi_win.copy()))
        self._trial_idx += 1
        if self._trial_idx >= len(GUIDED_10_TRIAL_SEQUENCE):
            self._timer.stop()
            self._running = False
            fitted = fit_ea_calibration_model(self._collected, names, indices, self._sfreq, mode="guided_live")
            self.result_model = fitted
            self.model_changed = True
            self._stage.setVisible(False)
            self._options.setVisible(True)
            self._refresh_summary()
            self._set_status(
                f"Calibrated across 10 live trials · LOO accuracy {fitted.loo_accuracy_pct}% · "
                f"EA condition {fitted.ea_condition_before} → {fitted.ea_condition_after}"
            )
        else:
            self._update_cue_ui()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)
