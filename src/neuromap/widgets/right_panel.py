"""Right Intelligence Panel: Decoder | Neurofeedback & Drift | Local Filter Advisor (no API key)."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..decoder import DECODER_OPTIONS, DecodedOutputEntry, PredictionResult
from ..drift_guard import NEUROFEEDBACK_PROTOCOLS, DriftGuardStatus
from ..dsp import DspFilterConfig, PsdResult
from ..ea_calibration import EaCalibrationModel
from ..filter_advisor import (
    TASK_GOALS,
    FilterRecommendation,
    analyze_filters_locally,
)
from ..signal_quality import SignalQualityReport
from ..theme import get_palette


class _BipolarGauge(QWidget):
    """Left Fist <-> Rest <-> Right Fist live motor imagery gauge."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(26)
        self._score = 0.0  # -1 (Right) .. +1 (Left)
        self._is_dark = True

    def set_score(self, score: float, is_dark: bool) -> None:
        self._score = max(-1.0, min(1.0, score))
        self._is_dark = is_dark
        self.update()

    def paintEvent(self, _event) -> None:
        p = get_palette(self._is_dark)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cy = h // 2
        cx = w / 2.0

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(p.surface_hover))
        painter.drawRoundedRect(0, cy - 5, w, 10, 5, 5)

        # Center marker
        painter.setPen(QPen(QColor(p.border), 1.5))
        painter.drawLine(int(cx), cy - 8, int(cx), cy + 8)

        # Active bar from center
        span = self._score * (w * 0.48)
        if abs(span) > 2:
            bar_col = QColor(p.good) if self._score > 0 else QColor(p.warn)
            painter.setPen(Qt.NoPen)
            painter.setBrush(bar_col)
            if span > 0:
                painter.drawRoundedRect(int(cx - span), cy - 5, int(span), 10, 5, 5)
            else:
                painter.drawRoundedRect(int(cx), cy - 5, int(-span), 10, 5, 5)

        # Knob
        knob_x = cx - span
        painter.setPen(QPen(QColor(p.surface), 2))
        painter.setBrush(QColor(p.accent))
        painter.drawEllipse(int(knob_x - 6), cy - 6, 12, 12)


class _DriftSparkline(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(86)
        self._status: DriftGuardStatus | None = None
        self._threshold = 62
        self._is_dark = True

    def update_state(self, status: DriftGuardStatus, threshold: int, is_dark: bool) -> None:
        self._status = status
        self._threshold = threshold
        self._is_dark = is_dark
        self.update()

    def paintEvent(self, _event) -> None:
        p = get_palette(self._is_dark)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        painter.setPen(QPen(QColor(p.border_subtle), 1))
        painter.setBrush(QColor(p.bg))
        painter.drawRoundedRect(0, 0, w - 1, h - 1, 8, 8)

        # Threshold dashed line
        ty = h - 6 - (self._threshold / 100.0) * (h - 12)
        painter.setPen(QPen(QColor(p.warn), 1.0, Qt.DashLine))
        painter.drawLine(4, int(ty), w - 4, int(ty))

        if self._status is None or len(self._status.history) < 2:
            return
        hist = self._status.history

        # SQI curve
        sqi_path = QPainterPath()
        nf_path = QPainterPath()
        for i, pt in enumerate(hist):
            x = 4 + (i / (len(hist) - 1)) * (w - 8)
            y_sqi = h - 6 - (max(0.0, min(100.0, pt.sqi)) / 100.0) * (h - 12)
            y_nf = h - 6 - (max(0.0, min(100.0, pt.neurofeedback_score)) / 100.0) * (h - 12)
            if i == 0:
                sqi_path.moveTo(x, y_sqi)
                nf_path.moveTo(x, y_nf)
            else:
                sqi_path.lineTo(x, y_sqi)
                nf_path.lineTo(x, y_nf)

        painter.setPen(QPen(QColor(p.good), 1.6))
        painter.drawPath(sqi_path)
        painter.setPen(QPen(QColor(p.accent), 1.6))
        painter.drawPath(nf_path)


class RightIntelligencePanel(QFrame):
    decoder_changed = pyqtSignal(str)
    clear_log_requested = pyqtSignal()
    open_calibration_requested = pyqtSignal()
    nf_protocol_changed = pyqtSignal(str)
    nf_threshold_changed = pyqtSignal(int)
    auto_refit_ica_toggled = pyqtSignal(bool)
    manual_refit_ica_requested = pyqtSignal()
    reset_drift_baseline_requested = pyqtSignal()
    preview_filter_requested = pyqtSignal(object)  # FilterRecommendation | None
    apply_recommendation_requested = pyqtSignal(object)  # FilterRecommendation

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setFixedWidth(332)

        self._is_dark = True
        self._sfreq = 160.0
        self._n_channels = 64
        self._filter_cfg = DspFilterConfig()
        self._sqi_report: SignalQualityReport | None = None
        self._psd: PsdResult | None = None
        self._preview_rec_id: str | None = None
        self._recommendations: list[FilterRecommendation] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Tab header
        hdr = QWidget()
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(10, 8, 10, 8)
        seg = QFrame()
        seg.setObjectName("SegContainer")
        s_lay = QHBoxLayout(seg)
        s_lay.setContentsMargins(2, 2, 2, 2)
        s_lay.setSpacing(2)
        self._tab_grp = QButtonGroup(self)
        self._btn_dec = QPushButton("Decoder")
        self._btn_nf = QPushButton("Drift && NF")
        self._btn_adv = QPushButton("Filter Advisor")
        for idx, btn in enumerate((self._btn_dec, self._btn_nf, self._btn_adv)):
            btn.setObjectName("SegBtn")
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.clicked.connect(lambda _c, i=idx: self._stack.setCurrentIndex(i))
            self._tab_grp.addButton(btn)
            s_lay.addWidget(btn)
        h_lay.addWidget(seg)
        outer.addWidget(hdr)

        div = QFrame()
        div.setObjectName("Divider")
        outer.addWidget(div)

        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_decoder_tab())
        self._stack.addWidget(self._build_nf_tab())
        self._stack.addWidget(self._build_advisor_tab())
        outer.addWidget(self._stack, 1)

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        widget.setObjectName("ScrollContent")
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sa.setWidget(widget)
        return sa

    def _build_decoder_tab(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(12)

        # Decoder selector
        lbl = QLabel("Active Local Decoder")
        lbl.setObjectName("SectionTitle")
        lay.addWidget(lbl)

        self._dec_combo = QComboBox()
        for opt in DECODER_OPTIONS:
            self._dec_combo.addItem(opt.label, opt.id)
        self._dec_combo.currentIndexChanged.connect(self._on_decoder_combo)
        lay.addWidget(self._dec_combo)

        self._dec_arch_lbl = QLabel(DECODER_OPTIONS[0].architecture)
        self._dec_arch_lbl.setObjectName("Muted")
        self._dec_arch_lbl.setWordWrap(True)
        lay.addWidget(self._dec_arch_lbl)

        # EA Calibration Card
        cal_card = QFrame()
        cal_card.setObjectName("SubCard")
        c_lay = QHBoxLayout(cal_card)
        c_lay.setContentsMargins(10, 8, 10, 8)
        cv = QVBoxLayout()
        ct = QLabel("EA + 10-Trial Calibration")
        ct.setObjectName("SectionTitle")
        self._ea_status_lbl = QLabel("Zero-shot mode (not calibrated)")
        self._ea_status_lbl.setObjectName("Muted")
        cv.addWidget(ct)
        cv.addWidget(self._ea_status_lbl)
        c_lay.addLayout(cv, 1)
        cal_btn = QPushButton("Calibrate")
        cal_btn.setObjectName("PrimaryBtn")
        cal_btn.clicked.connect(self.open_calibration_requested.emit)
        c_lay.addWidget(cal_btn)
        lay.addWidget(cal_card)

        # Live prediction card
        pred_card = QFrame()
        pred_card.setObjectName("SubCard")
        p_lay = QVBoxLayout(pred_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(8)
        top_row = QHBoxLayout()
        self._pred_label = QLabel("Rest")
        self._pred_label.setStyleSheet("font-size: 18px; font-weight: 700;")
        self._pred_conf = QLabel("50.0%")
        self._pred_conf.setObjectName("Mono")
        top_row.addWidget(self._pred_label)
        top_row.addStretch(1)
        top_row.addWidget(self._pred_conf)
        p_lay.addLayout(top_row)

        self._gauge = _BipolarGauge()
        p_lay.addWidget(self._gauge)

        g_lbls = QHBoxLayout()
        g_lbls.addWidget(self._muted("◀ Left Fist"))
        g_lbls.addStretch(1)
        g_lbls.addWidget(self._muted("Rest"))
        g_lbls.addStretch(1)
        g_lbls.addWidget(self._muted("Right Fist ▶"))
        p_lay.addLayout(g_lbls)

        # Probabilities
        self._bar_left = QProgressBar()
        self._bar_rest = QProgressBar()
        self._bar_right = QProgressBar()
        for name, bar in [("Left Fist", self._bar_left), ("Rest", self._bar_rest), ("Right Fist", self._bar_right)]:
            r = QHBoxLayout()
            nl = self._muted(name)
            nl.setFixedWidth(66)
            r.addWidget(nl)
            r.addWidget(bar, 1)
            p_lay.addLayout(r)

        self._cog_lbl = QLabel("Resting Baseline (Alpha Dominant)")
        self._cog_lbl.setStyleSheet("font-weight: 600; font-size: 11px;")
        self._cog_lbl.setWordWrap(True)
        p_lay.addWidget(self._cog_lbl)

        self._text_lbl = QLabel("Idle · Maintaining resting sensorimotor rhythm")
        self._text_lbl.setObjectName("Muted")
        self._text_lbl.setWordWrap(True)
        p_lay.addWidget(self._text_lbl)

        # Telemetry metrics row
        m_grid = QGridLayout()
        self._lat_lbl = QLabel("LI: +0.00")
        self._lat_lbl.setObjectName("MonoMuted")
        self._erd_lbl = QLabel("μ ERD L/R: 0 / 0%")
        self._erd_lbl.setObjectName("MonoMuted")
        self._ms_lbl = QLabel("1.0 ms")
        self._ms_lbl.setObjectName("MonoMuted")
        m_grid.addWidget(self._lat_lbl, 0, 0)
        m_grid.addWidget(self._ms_lbl, 0, 1, Qt.AlignRight)
        m_grid.addWidget(self._erd_lbl, 1, 0, 1, 2)
        p_lay.addLayout(m_grid)
        lay.addWidget(pred_card)

        # Decoded Stream Log
        log_hdr = QHBoxLayout()
        lt = QLabel("Decoded Event Log")
        lt.setObjectName("SectionTitle")
        log_hdr.addWidget(lt)
        log_hdr.addStretch(1)
        clr = QPushButton("Clear")
        clr.setObjectName("GhostBtn")
        clr.clicked.connect(self.clear_log_requested.emit)
        log_hdr.addWidget(clr)
        lay.addLayout(log_hdr)

        self._log_list = QListWidget()
        self._log_list.setMinimumHeight(140)
        self._log_list.setMaximumHeight(220)
        lay.addWidget(self._log_list, 1)

        return self._wrap_scroll(w)

    def _build_nf_tab(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(12)

        # Protocol selector
        pt = QLabel("Neurofeedback Protocol")
        pt.setObjectName("SectionTitle")
        lay.addWidget(pt)
        self._nf_combo = QComboBox()
        for pr in NEUROFEEDBACK_PROTOCOLS:
            self._nf_combo.addItem(pr.label, pr.id)
        self._nf_combo.currentIndexChanged.connect(self._on_nf_proto)
        lay.addWidget(self._nf_combo)

        self._nf_desc_lbl = QLabel(NEUROFEEDBACK_PROTOCOLS[0].target_description)
        self._nf_desc_lbl.setObjectName("Muted")
        self._nf_desc_lbl.setWordWrap(True)
        lay.addWidget(self._nf_desc_lbl)

        # Live NF score card
        nf_card = QFrame()
        nf_card.setObjectName("SubCard")
        n_lay = QVBoxLayout(nf_card)
        n_lay.setContentsMargins(12, 10, 12, 10)
        n_lay.setSpacing(6)
        r = QHBoxLayout()
        self._nf_score_lbl = QLabel("Score: 50 / 100")
        self._nf_score_lbl.setStyleSheet("font-size: 16px; font-weight: 700;")
        self._nf_zone_lbl = QLabel("Below Target")
        self._nf_zone_lbl.setObjectName("Muted")
        r.addWidget(self._nf_score_lbl)
        r.addStretch(1)
        r.addWidget(self._nf_zone_lbl)
        n_lay.addLayout(r)

        self._nf_bar = QProgressBar()
        self._nf_bar.setRange(0, 100)
        self._nf_bar.setValue(50)
        n_lay.addWidget(self._nf_bar)

        th_row = QHBoxLayout()
        th_row.addWidget(self._muted("Target Threshold"))
        th_row.addStretch(1)
        self._th_val = QLabel("62")
        self._th_val.setObjectName("Mono")
        th_row.addWidget(self._th_val)
        n_lay.addLayout(th_row)

        self._th_slider = QSlider(Qt.Horizontal)
        self._th_slider.setRange(25, 90)
        self._th_slider.setValue(62)
        self._th_slider.valueChanged.connect(self._on_th_changed)
        n_lay.addWidget(self._th_slider)

        self._streak_lbl = QLabel("Target streak: 0.0 s")
        self._streak_lbl.setObjectName("MonoMuted")
        n_lay.addWidget(self._streak_lbl)
        lay.addWidget(nf_card)

        # SQI & Drift metrics
        st = QLabel("Session Drift Guard & SQI")
        st.setObjectName("SectionTitle")
        lay.addWidget(st)

        sqi_card = QFrame()
        sqi_card.setObjectName("SubCard")
        sq_lay = QVBoxLayout(sqi_card)
        sq_lay.setContentsMargins(12, 10, 12, 10)
        sq_lay.setSpacing(6)
        self._sqi_summary_lbl = QLabel("SQI: 100 / 100  (64 GOOD · 0 WARN · 0 BAD)")
        self._sqi_summary_lbl.setObjectName("Mono")
        sq_lay.addWidget(self._sqi_summary_lbl)
        self._drift_metrics_lbl = QLabel("Electrode Drift: 0%   |   μ/β Shift: 0%")
        self._drift_metrics_lbl.setObjectName("MonoMuted")
        sq_lay.addWidget(self._drift_metrics_lbl)
        self._sparkline = _DriftSparkline()
        sq_lay.addWidget(self._sparkline)
        legend = self._muted("Green: SQI  ·  Blue: NF Score  ·  Dashed: Threshold")
        sq_lay.addWidget(legend)
        lay.addWidget(sqi_card)

        self._auto_ica_chk = QCheckBox("Auto-refit FastICA when SQI < 70")
        self._auto_ica_chk.toggled.connect(self.auto_refit_ica_toggled.emit)
        lay.addWidget(self._auto_ica_chk)

        btn_row = QHBoxLayout()
        refit_btn = QPushButton("Refit FastICA")
        refit_btn.clicked.connect(self.manual_refit_ica_requested.emit)
        rst_btn = QPushButton("Reset Baseline")
        rst_btn.clicked.connect(self.reset_drift_baseline_requested.emit)
        btn_row.addWidget(refit_btn, 1)
        btn_row.addWidget(rst_btn, 1)
        lay.addLayout(btn_row)

        lay.addStretch(1)
        return self._wrap_scroll(w)

    def _build_advisor_tab(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        t = QLabel("Local DSP & FastICA Advisor")
        t.setObjectName("SectionTitle")
        lay.addWidget(t)
        sub = QLabel("Analyzes live PSD band powers, line hum, EMG, and blink kurtosis entirely locally — no API key required.")
        sub.setObjectName("Muted")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        self._goal_combo = QComboBox()
        self._goal_combo.addItems(list(TASK_GOALS))
        lay.addWidget(self._goal_combo)

        run_btn = QPushButton("Analyze Live EEG Locally")
        run_btn.setObjectName("PrimaryBtn")
        run_btn.clicked.connect(self.run_local_analysis)
        lay.addWidget(run_btn)

        self._diag_lbl = QLabel("")
        self._diag_lbl.setObjectName("Muted")
        self._diag_lbl.setWordWrap(True)
        self._diag_lbl.setVisible(False)
        lay.addWidget(self._diag_lbl)

        self._rec_container = QVBoxLayout()
        self._rec_container.setSpacing(8)
        lay.addLayout(self._rec_container)
        lay.addStretch(1)
        return self._wrap_scroll(w)

    @staticmethod
    def _muted(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("Muted")
        return lbl

    def _on_decoder_combo(self) -> None:
        dec_id = str(self._dec_combo.currentData())
        opt = next((o for o in DECODER_OPTIONS if o.id == dec_id), DECODER_OPTIONS[0])
        self._dec_arch_lbl.setText(opt.architecture)
        self.decoder_changed.emit(dec_id)

    def _on_nf_proto(self) -> None:
        pid = str(self._nf_combo.currentData())
        meta = next((x for x in NEUROFEEDBACK_PROTOCOLS if x.id == pid), NEUROFEEDBACK_PROTOCOLS[0])
        self._nf_desc_lbl.setText(meta.target_description)
        self._th_slider.setValue(meta.default_threshold)
        self.nf_protocol_changed.emit(pid)

    def _on_th_changed(self, val: int) -> None:
        self._th_val.setText(str(val))
        self.nf_threshold_changed.emit(val)

    def show_advisor_and_analyze(self) -> None:
        self._btn_adv.setChecked(True)
        self._stack.setCurrentIndex(2)
        self.run_local_analysis()

    def run_local_analysis(self) -> None:
        if self._psd is None:
            return
        advice = analyze_filters_locally(
            sfreq=self._sfreq,
            n_channels=self._n_channels,
            task_goal=self._goal_combo.currentText(),
            current_filters=self._filter_cfg,
            sqi=self._sqi_report,
            psd=self._psd,
        )
        self._diag_lbl.setText(advice.diagnosis_summary)
        self._diag_lbl.setVisible(True)
        self._recommendations = advice.recommendations
        self._rebuild_recommendation_cards()

    def _rebuild_recommendation_cards(self) -> None:
        while self._rec_container.count():
            item = self._rec_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        p = get_palette(self._is_dark)
        for rec in self._recommendations:
            card = QFrame()
            card.setObjectName("SubCard")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(11, 9, 11, 9)
            c_lay.setSpacing(5)

            hdr = QHBoxLayout()
            title = QLabel(rec.title)
            title.setStyleSheet("font-weight: 600; font-size: 11.5px;")
            snr = QLabel(f"+{rec.expected_snr_gain_db:.1f} dB")
            snr.setStyleSheet(f"color: {p.good}; font-family: monospace; font-size: 11px; font-weight: 700;")
            hdr.addWidget(title, 1)
            hdr.addWidget(snr)
            c_lay.addLayout(hdr)

            params = QLabel(
                f"HPF {rec.low_hz} Hz · LPF {rec.high_hz} Hz · Notch {rec.notch_hz} Hz · "
                f"FastICA: {'ON' if rec.ica_enabled else 'OFF'}"
            )
            params.setObjectName("MonoMuted")
            params.setWordWrap(True)
            c_lay.addWidget(params)

            rat = QLabel(rec.rationale)
            rat.setObjectName("Muted")
            rat.setWordWrap(True)
            c_lay.addWidget(rat)

            btns = QHBoxLayout()
            prev_btn = QPushButton("Hide Preview" if self._preview_rec_id == rec.id else "Preview on PSD")
            prev_btn.clicked.connect(lambda _c, r=rec: self._toggle_preview(r))
            apply_btn = QPushButton("Apply")
            apply_btn.setObjectName("PrimaryBtn")
            apply_btn.clicked.connect(lambda _c, r=rec: self.apply_recommendation_requested.emit(r))
            btns.addWidget(prev_btn, 1)
            btns.addWidget(apply_btn)
            c_lay.addLayout(btns)
            self._rec_container.addWidget(card)

    def _toggle_preview(self, rec: FilterRecommendation) -> None:
        if self._preview_rec_id == rec.id:
            self._preview_rec_id = None
            self.preview_filter_requested.emit(None)
        else:
            self._preview_rec_id = rec.id
            self.preview_filter_requested.emit(rec)
        self._rebuild_recommendation_cards()

    def clear_preview_marker(self) -> None:
        self._preview_rec_id = None
        if self._recommendations:
            self._rebuild_recommendation_cards()

    def update_state(
        self,
        prediction: PredictionResult | None,
        smoothed_score: float,
        decoded_log: list[DecodedOutputEntry],
        sqi_report: SignalQualityReport | None,
        psd: PsdResult,
        sfreq: float,
        n_channels: int,
        filter_cfg: DspFilterConfig,
        ea_model: EaCalibrationModel | None,
        drift_status: DriftGuardStatus,
        is_dark: bool,
    ) -> None:
        self._is_dark = is_dark
        self._sfreq = sfreq
        self._n_channels = n_channels
        self._filter_cfg = filter_cfg
        self._sqi_report = sqi_report
        self._psd = psd

        p = get_palette(is_dark)

        # EA status
        if ea_model is not None:
            self._ea_status_lbl.setText(f"Active ({ea_model.trial_count} trials · LOO {ea_model.loo_accuracy_pct}%)")
            self._ea_status_lbl.setStyleSheet(f"color: {p.good}; font-size: 11px;")
        else:
            self._ea_status_lbl.setText("Zero-shot mode (not calibrated)")
            self._ea_status_lbl.setStyleSheet(f"color: {p.text_muted}; font-size: 11px;")

        # Decoder predictions
        if prediction is not None:
            self._pred_label.setText(prediction.motor_label)
            col = p.good if prediction.motor_label == "Left Fist" else (p.warn if prediction.motor_label == "Right Fist" else p.accent)
            self._pred_label.setStyleSheet(f"color: {col}; font-size: 18px; font-weight: 700;")
            self._pred_conf.setText(f"{prediction.confidence * 100:.1f}%")
            self._gauge.set_score(smoothed_score, is_dark)
            self._bar_left.setValue(int(round(prediction.probabilities["Left Fist"] * 100)))
            self._bar_rest.setValue(int(round(prediction.probabilities["Rest"] * 100)))
            self._bar_right.setValue(int(round(prediction.probabilities["Right Fist"] * 100)))
            self._cog_lbl.setText(prediction.cognitive_state)
            self._text_lbl.setText(prediction.decoded_text)
            self._lat_lbl.setText(f"LI: {prediction.laterality_index:+.2f}")
            self._ms_lbl.setText(f"{prediction.latency_ms:.1f} ms")
            self._erd_lbl.setText(f"μ ERD L/R: {prediction.mu_erd_left_pct:+.0f}% / {prediction.mu_erd_right_pct:+.0f}%")

        # Update event log (only top 24 entries)
        if self._log_list.count() != len(decoded_log) or (
            decoded_log and self._log_list.count() > 0 and self._log_list.item(0).data(Qt.UserRole) != decoded_log[0].entry_id
        ):
            self._log_list.clear()
            for entry in decoded_log[:24]:
                item = QListWidgetItem(
                    f"[{entry.wall_time}] {entry.motor_label} ({entry.confidence * 100:.0f}%) — {entry.cognitive_state}"
                )
                item.setData(Qt.UserRole, entry.entry_id)
                self._log_list.addItem(item)

        # Drift & Neurofeedback tab
        self._nf_score_lbl.setText(f"Score: {drift_status.neurofeedback_score} / 100")
        self._nf_bar.setValue(drift_status.neurofeedback_score)
        if drift_status.in_target_zone:
            self._nf_zone_lbl.setText("● In Target Zone")
            self._nf_zone_lbl.setStyleSheet(f"color: {p.good}; font-size: 11px; font-weight: 600;")
        else:
            self._nf_zone_lbl.setText("Below Target")
            self._nf_zone_lbl.setStyleSheet(f"color: {p.text_muted}; font-size: 11px;")
        self._streak_lbl.setText(f"Target streak: {drift_status.target_streak_sec:.1f} s")

        if sqi_report is not None:
            self._sqi_summary_lbl.setText(
                f"SQI: {sqi_report.aggregate_sqi:.0f}/100  "
                f"({sqi_report.good_count}G · {sqi_report.warn_count}W · {sqi_report.bad_count}B)"
            )
        self._drift_metrics_lbl.setText(
            f"Electrode Drift: {drift_status.electrode_drift_pct}%  |  μ/β Shift: {drift_status.non_stationarity_pct}%"
        )
        self._sparkline.update_state(drift_status, self._th_slider.value(), is_dark)
