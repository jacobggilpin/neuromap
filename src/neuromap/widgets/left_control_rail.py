"""Left collapsible Signal Controls rail with built-in one-click Auto-Tune AI Filter."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..config import ICA_PRESETS
from ..dsp import DspFilterConfig
from ..filter_advisor import TASK_GOALS, FilterRecommendation
from ..theme import get_palette


class LeftControlRail(QFrame):
    open_file_requested = pyqtSignal()
    load_physionet_requested = pyqtSignal()
    gain_uv_changed = pyqtSignal(int)
    window_sec_changed = pyqtSignal(float)
    vmax_uv_changed = pyqtSignal(int)
    apply_filter_requested = pyqtSignal(object)  # DspFilterConfig
    auto_tune_ai_requested = pyqtSignal(str)  # task_goal
    preview_toggle_requested = pyqtSignal(bool)
    raw_overlay_toggled = pyqtSignal(bool)
    ica_toggled = pyqtSignal(bool)
    ica_preset_changed = pyqtSignal(str)
    artifact_gating_toggled = pyqtSignal(bool)
    export_csv_requested = pyqtSignal()
    export_bids_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._collapsed = False
        self._sfreq = 160.0
        self._is_dark = True
        self._preview_active = False
        self.setFixedWidth(296)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header
        header = QWidget()
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(14, 10, 10, 10)
        self._title_lbl = QLabel("SIGNAL CONTROLS")
        self._title_lbl.setObjectName("HeaderTitle")
        h_lay.addWidget(self._title_lbl)
        h_lay.addStretch(1)
        self._collapse_btn = QPushButton("‹")
        self._collapse_btn.setObjectName("GhostBtn")
        self._collapse_btn.setFixedSize(26, 26)
        self._collapse_btn.setToolTip("Collapse / Expand Signal Controls (F4)")
        self._collapse_btn.clicked.connect(self.toggle_collapse)
        h_lay.addWidget(self._collapse_btn)
        outer.addWidget(header)

        div_top = QFrame()
        div_top.setObjectName("Divider")
        outer.addWidget(div_top)

        # Scrollable content
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("ScrollContent")
        lay = QVBoxLayout(content)
        lay.setContentsMargins(12, 12, 14, 12)
        lay.setSpacing(13)

        # 1. Imported EEG Dataset
        sec1 = QVBoxLayout()
        sec1.setSpacing(8)
        row1 = QHBoxLayout()
        t1 = QLabel("EEG Dataset")
        t1.setObjectName("SectionTitle")
        row1.addWidget(t1)
        row1.addStretch(1)
        self._meta_lbl = QLabel("64ch · 160Hz")
        self._meta_lbl.setObjectName("MonoMuted")
        row1.addWidget(self._meta_lbl)
        sec1.addLayout(row1)

        self._source_lbl = QLabel("PhysioNet S001 · Run 04")
        self._source_lbl.setObjectName("Muted")
        sec1.addWidget(self._source_lbl)

        file_row = QHBoxLayout()
        file_row.setSpacing(6)
        btn_open = QPushButton("EDF / CSV")
        btn_open.clicked.connect(self.open_file_requested.emit)
        btn_s001 = QPushButton("Reset S001")
        btn_s001.clicked.connect(self.load_physionet_requested.emit)
        file_row.addWidget(btn_open, 1)
        file_row.addWidget(btn_s001)
        sec1.addLayout(file_row)
        lay.addLayout(sec1)

        lay.addWidget(self._make_divider())

        # 2. Display Scaling
        sec2 = QVBoxLayout()
        sec2.setSpacing(10)
        t2 = QLabel("Display Scaling")
        t2.setObjectName("SectionTitle")
        sec2.addWidget(t2)

        self._gain_val, self._gain_slider = self._add_slider_row(sec2, "Trace Gain", 20, 200, 65, "65 µV/div")
        self._gain_slider.valueChanged.connect(self._on_gain_changed)

        self._win_val, self._win_slider = self._add_slider_row(sec2, "Time Window", 4, 20, 10, "5.0 s")
        self._win_slider.valueChanged.connect(self._on_win_changed)

        self._vmax_val, self._vmax_slider = self._add_slider_row(sec2, "Brain Map Scale", 15, 150, 55, "±55 µV")
        self._vmax_slider.valueChanged.connect(self._on_vmax_changed)
        lay.addLayout(sec2)

        lay.addWidget(self._make_divider())

        # 3. Zero-Phase DSP Filters + Built-in Auto-Tune AI Filter
        sec3 = QVBoxLayout()
        sec3.setSpacing(8)
        t3 = QLabel("DSP Filters & AI Auto-Tune")
        t3.setObjectName("SectionTitle")
        sec3.addWidget(t3)

        self._goal_combo = QComboBox()
        self._goal_combo.addItems(list(TASK_GOALS))
        self._goal_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        sec3.addWidget(self._goal_combo)

        self._auto_tune_btn = QPushButton("✨  Auto-Tune AI Filter")
        self._auto_tune_btn.setObjectName("PrimaryBtn")
        self._auto_tune_btn.setToolTip(
            "Analyzes live SQI & PSD locally, suggests optimal parameters, and auto-applies them immediately."
        )
        self._auto_tune_btn.clicked.connect(
            lambda: self.auto_tune_ai_requested.emit(self._goal_combo.currentText())
        )
        sec3.addWidget(self._auto_tune_btn)

        # Inline suggestion summary card (shown after pressing Auto-Tune)
        self._ai_card = QFrame()
        self._ai_card.setObjectName("SubCard")
        ac_lay = QVBoxLayout(self._ai_card)
        ac_lay.setContentsMargins(9, 7, 9, 7)
        ac_lay.setSpacing(4)
        self._ai_title_lbl = QLabel("")
        self._ai_title_lbl.setStyleSheet("font-weight: 600; font-size: 11px;")
        self._ai_title_lbl.setWordWrap(True)
        ac_lay.addWidget(self._ai_title_lbl)
        self._ai_detail_lbl = QLabel("")
        self._ai_detail_lbl.setObjectName("Muted")
        self._ai_detail_lbl.setWordWrap(True)
        ac_lay.addWidget(self._ai_detail_lbl)
        self._ai_prev_btn = QPushButton("Show Transfer Preview on PSD")
        self._ai_prev_btn.clicked.connect(self._toggle_preview)
        ac_lay.addWidget(self._ai_prev_btn)
        self._ai_card.setVisible(False)
        sec3.addWidget(self._ai_card)

        grid = QGridLayout()
        grid.setSpacing(6)
        grid.addWidget(self._muted_lbl("HPF (Hz)"), 0, 0)
        grid.addWidget(self._muted_lbl("LPF (Hz)"), 0, 1)
        grid.addWidget(self._muted_lbl("Notch"), 0, 2)

        self._hpf_spin = QDoubleSpinBox()
        self._hpf_spin.setRange(0.1, 70.0)
        self._hpf_spin.setSingleStep(0.5)
        self._hpf_spin.setDecimals(1)
        self._hpf_spin.setValue(1.0)
        self._lpf_spin = QDoubleSpinBox()
        self._lpf_spin.setRange(2.0, 79.0)
        self._lpf_spin.setSingleStep(1.0)
        self._lpf_spin.setDecimals(1)
        self._lpf_spin.setValue(40.0)
        self._notch_spin = QDoubleSpinBox()
        self._notch_spin.setRange(0.0, 79.0)
        self._notch_spin.setSingleStep(5.0)
        self._notch_spin.setDecimals(1)
        self._notch_spin.setValue(60.0)

        grid.addWidget(self._hpf_spin, 1, 0)
        grid.addWidget(self._lpf_spin, 1, 1)
        grid.addWidget(self._notch_spin, 1, 2)
        sec3.addLayout(grid)

        apply_btn = QPushButton("Apply Manual Filter")
        apply_btn.clicked.connect(self._emit_filter)
        sec3.addWidget(apply_btn)

        self._raw_chk = QCheckBox("Show unfiltered A/B ghost trace")
        self._raw_chk.toggled.connect(self.raw_overlay_toggled.emit)
        sec3.addWidget(self._raw_chk)
        lay.addLayout(sec3)

        lay.addWidget(self._make_divider())

        # 4. FastICA & Artifact Gating
        sec4 = QVBoxLayout()
        sec4.setSpacing(8)
        t4 = QLabel("FastICA Artifact Cleaning")
        t4.setObjectName("SectionTitle")
        sec4.addWidget(t4)

        self._ica_chk = QCheckBox("Enable FastICA Subspace Cleaning")
        self._ica_chk.toggled.connect(self.ica_toggled.emit)
        sec4.addWidget(self._ica_chk)

        self._ica_combo = QComboBox()
        self._ica_combo.addItems(list(ICA_PRESETS))
        self._ica_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self._ica_combo.currentTextChanged.connect(self.ica_preset_changed.emit)
        sec4.addWidget(self._ica_combo)

        self._gate_chk = QCheckBox("Artifact-gated decoding")
        self._gate_chk.setChecked(True)
        self._gate_chk.toggled.connect(self.artifact_gating_toggled.emit)
        sec4.addWidget(self._gate_chk)
        lay.addLayout(sec4)

        lay.addWidget(self._make_divider())

        # 5. Export Session
        sec5 = QVBoxLayout()
        sec5.setSpacing(8)
        t5 = QLabel("Export Session")
        t5.setObjectName("SectionTitle")
        sec5.addWidget(t5)
        exp_row = QHBoxLayout()
        exp_row.setSpacing(6)
        csv_btn = QPushButton("Clean CSV")
        csv_btn.clicked.connect(self.export_csv_requested.emit)
        bids_btn = QPushButton("BIDS JSON")
        bids_btn.clicked.connect(self.export_bids_requested.emit)
        exp_row.addWidget(csv_btn, 1)
        exp_row.addWidget(bids_btn, 1)
        sec5.addLayout(exp_row)
        lay.addLayout(sec5)

        lay.addStretch(1)
        self._scroll.setWidget(content)
        outer.addWidget(self._scroll, 1)

    @staticmethod
    def _make_divider() -> QFrame:
        d = QFrame()
        d.setObjectName("Divider")
        return d

    @staticmethod
    def _muted_lbl(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("Muted")
        return lbl

    @staticmethod
    def _add_slider_row(
        parent_lay: QVBoxLayout, label: str, lo: int, hi: int, val: int, fmt: str
    ) -> tuple[QLabel, QSlider]:
        row = QHBoxLayout()
        l_lbl = QLabel(label)
        l_lbl.setObjectName("Muted")
        v_lbl = QLabel(fmt)
        v_lbl.setObjectName("Mono")
        row.addWidget(l_lbl)
        row.addStretch(1)
        row.addWidget(v_lbl)
        parent_lay.addLayout(row)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(val)
        parent_lay.addWidget(slider)
        return v_lbl, slider

    def toggle_collapse(self) -> None:
        self._collapsed = not self._collapsed
        self._scroll.setVisible(not self._collapsed)
        self._title_lbl.setVisible(not self._collapsed)
        self._collapse_btn.setText("›" if self._collapsed else "‹")
        self.setFixedWidth(44 if self._collapsed else 296)

    def _on_gain_changed(self, v: int) -> None:
        self._gain_val.setText(f"{v} µV/div")
        self.gain_uv_changed.emit(v)

    def _on_win_changed(self, v: int) -> None:
        sec = v * 0.5
        self._win_val.setText(f"{sec:.1f} s")
        self.window_sec_changed.emit(sec)

    def _on_vmax_changed(self, v: int) -> None:
        self._vmax_val.setText(f"±{v} µV")
        self.vmax_uv_changed.emit(v)

    def _emit_filter(self) -> None:
        nyq = self._sfreq * 0.5
        low = max(0.1, min(nyq - 3.0, self._hpf_spin.value()))
        high = max(low + 1.0, min(nyq - 1.0, self._lpf_spin.value()))
        notch = max(0.0, min(nyq - 1.0, self._notch_spin.value()))
        self.apply_filter_requested.emit(
            DspFilterConfig(low_hz=round(low, 1), high_hz=round(high, 1), notch_hz=round(notch, 1))
        )

    def _toggle_preview(self) -> None:
        self._preview_active = not self._preview_active
        self._ai_prev_btn.setText("Hide PSD Preview" if self._preview_active else "Show Transfer Preview on PSD")
        self.preview_toggle_requested.emit(self._preview_active)

    def show_ai_result(self, rec: FilterRecommendation, is_dark: bool) -> None:
        self._is_dark = is_dark
        p = get_palette(is_dark)
        self._ai_title_lbl.setText(f"✓ Applied: {rec.title} (+{rec.expected_snr_gain_db:.1f} dB)")
        self._ai_title_lbl.setStyleSheet(f"color: {p.good}; font-weight: 600; font-size: 11px;")
        self._ai_detail_lbl.setText(
            f"{rec.low_hz}–{rec.high_hz} Hz · Notch {rec.notch_hz} Hz · "
            f"FastICA {'ON' if rec.ica_enabled else 'OFF'}. {rec.rationale}"
        )
        self._ai_card.setVisible(True)
        self._preview_active = False
        self._ai_prev_btn.setText("Show Transfer Preview on PSD")

    def clear_preview_marker(self) -> None:
        self._preview_active = False
        self._ai_prev_btn.setText("Show Transfer Preview on PSD")

    def set_recording_meta(self, source_name: str, n_channels: int, sfreq: float) -> None:
        self._sfreq = sfreq
        self._meta_lbl.setText(f"{n_channels}ch · {round(sfreq)}Hz")
        self._source_lbl.setText(source_name)
        self._source_lbl.setToolTip(source_name)
        nyq = max(40.0, sfreq * 0.5)
        self._hpf_spin.setMaximum(nyq - 3.0)
        self._lpf_spin.setMaximum(nyq - 1.0)
        self._notch_spin.setMaximum(nyq - 1.0)

    def sync_filter_state(self, cfg: DspFilterConfig, ica_enabled: bool, ica_preset: str) -> None:
        self._hpf_spin.setValue(cfg.low_hz)
        self._lpf_spin.setValue(cfg.high_hz)
        self._notch_spin.setValue(cfg.notch_hz)
        self._ica_chk.blockSignals(True)
        self._ica_chk.setChecked(ica_enabled)
        self._ica_chk.blockSignals(False)
        self._ica_combo.blockSignals(True)
        idx = self._ica_combo.findText(ica_preset)
        if idx >= 0:
            self._ica_combo.setCurrentIndex(idx)
        self._ica_combo.blockSignals(False)
