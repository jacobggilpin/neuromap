"""Streamlined Right Intelligence Panel for the unified open-ended UniversalBrain decoder."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..decoder import DecodedOutputEntry, PredictionResult, is_ubm_available
from ..signal_quality import SignalQualityReport
from ..theme import get_palette


class RightIntelligencePanel(QFrame):
    run_ubm_requested = pyqtSignal()
    clear_log_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setFixedWidth(342)
        self._is_dark = True

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header
        hdr = QWidget()
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(14, 10, 14, 10)
        title = QLabel("UNIVERSALBRAIN DECODER")
        title.setObjectName("HeaderTitle")
        h_lay.addWidget(title)
        h_lay.addStretch(1)
        self._sqi_pill = QLabel("SQI --")
        self._sqi_pill.setObjectName("MonoMuted")
        h_lay.addWidget(self._sqi_pill)
        outer.addWidget(hdr)

        div = QFrame()
        div.setObjectName("Divider")
        outer.addWidget(div)

        # Scrollable body
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        w = QWidget()
        w.setObjectName("ScrollContent")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(12)

        # 1. Meta FAIR UniversalBrain Local Engine Card
        ubm_card = QFrame()
        ubm_card.setObjectName("SubCard")
        u_lay = QVBoxLayout(ubm_card)
        u_lay.setContentsMargins(11, 9, 11, 9)
        u_lay.setSpacing(6)
        u_top = QHBoxLayout()
        u_title = QLabel("Meta FAIR UniversalBrain (base)")
        u_title.setStyleSheet("font-weight: 600; font-size: 11.5px;")
        u_top.addWidget(u_title)
        u_top.addStretch(1)
        self._ubm_badge = QLabel("Ready" if is_ubm_available() else "Unavailable")
        self._ubm_badge.setObjectName("MonoMuted")
        u_top.addWidget(self._ubm_badge)
        u_lay.addLayout(u_top)

        self._ubm_status_lbl = QLabel(
            "Zero-shot frozen transformer encoder (768-D tokens) — no training required. "
            "Run on imported recording to fuse real neural embeddings."
        )
        self._ubm_status_lbl.setObjectName("Muted")
        self._ubm_status_lbl.setWordWrap(True)
        u_lay.addWidget(self._ubm_status_lbl)

        self._run_ubm_btn = QPushButton("Analyze Recording with UniversalBrain")
        self._run_ubm_btn.setObjectName("PrimaryBtn")
        self._run_ubm_btn.setEnabled(is_ubm_available())
        self._run_ubm_btn.clicked.connect(self.run_ubm_requested.emit)
        u_lay.addWidget(self._run_ubm_btn)
        lay.addWidget(ubm_card)

        # 2. Primary Open-Ended Neural State Card
        pred_card = QFrame()
        pred_card.setObjectName("SubCard")
        p_lay = QVBoxLayout(pred_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(7)

        cat_row = QHBoxLayout()
        self._cat_lbl = QLabel("VIGILANCE")
        self._cat_lbl.setObjectName("HeaderTitle")
        self._conf_lbl = QLabel("0.0%")
        self._conf_lbl.setObjectName("Mono")
        cat_row.addWidget(self._cat_lbl)
        cat_row.addStretch(1)
        cat_row.addWidget(self._conf_lbl)
        p_lay.addLayout(cat_row)

        self._state_lbl = QLabel("Calm Resting Alpha")
        self._state_lbl.setStyleSheet("font-size: 16px; font-weight: 700;")
        self._state_lbl.setWordWrap(True)
        p_lay.addWidget(self._state_lbl)

        self._summary_lbl = QLabel("Waiting for EEG window…")
        self._summary_lbl.setObjectName("Muted")
        self._summary_lbl.setWordWrap(True)
        p_lay.addWidget(self._summary_lbl)

        # Cortical signature grid
        m_grid = QGridLayout()
        m_grid.setSpacing(4)
        self._lobe_lbl = QLabel("Lobe: Central (Motor)")
        self._lobe_lbl.setObjectName("MonoMuted")
        self._hemi_lbl = QLabel("Hemisphere: Bilateral")
        self._hemi_lbl.setObjectName("MonoMuted")
        self._lat_lbl = QLabel("LI: +0.00")
        self._lat_lbl.setObjectName("MonoMuted")
        self._erd_lbl = QLabel("μ ERD L/R: 0 / 0%")
        self._erd_lbl.setObjectName("MonoMuted")
        self._peak_lbl = QLabel("Peak: 10.0 Hz")
        self._peak_lbl.setObjectName("MonoMuted")
        self._ms_lbl = QLabel("1.0 ms")
        self._ms_lbl.setObjectName("MonoMuted")
        m_grid.addWidget(self._lobe_lbl, 0, 0)
        m_grid.addWidget(self._ms_lbl, 0, 1, Qt.AlignRight)
        m_grid.addWidget(self._hemi_lbl, 1, 0, 1, 2)
        m_grid.addWidget(self._lat_lbl, 2, 0)
        m_grid.addWidget(self._peak_lbl, 2, 1, Qt.AlignRight)
        m_grid.addWidget(self._erd_lbl, 3, 0, 1, 2)
        p_lay.addLayout(m_grid)
        lay.addWidget(pred_card)

        # 3. Open-Ended Top Neural Hypotheses (ranked across 8 states)
        ht = QLabel("Top Neural State Hypotheses")
        ht.setObjectName("SectionTitle")
        lay.addWidget(ht)

        self._hyp_rows: list[tuple[QLabel, QLabel, QProgressBar]] = []
        hyp_card = QFrame()
        hyp_card.setObjectName("SubCard")
        hc_lay = QVBoxLayout(hyp_card)
        hc_lay.setContentsMargins(10, 8, 10, 8)
        hc_lay.setSpacing(6)
        for _ in range(4):
            r_top = QHBoxLayout()
            n_lbl = QLabel("—")
            n_lbl.setStyleSheet("font-size: 11px; font-weight: 500;")
            p_lbl = QLabel("0%")
            p_lbl.setObjectName("MonoMuted")
            r_top.addWidget(n_lbl, 1)
            r_top.addWidget(p_lbl)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            hc_lay.addLayout(r_top)
            hc_lay.addWidget(bar)
            self._hyp_rows.append((n_lbl, p_lbl, bar))
        lay.addWidget(hyp_card)

        # 4. Decoded Event Log
        log_hdr = QHBoxLayout()
        lt = QLabel("Decoded Timeline Log")
        lt.setObjectName("SectionTitle")
        log_hdr.addWidget(lt)
        log_hdr.addStretch(1)
        clr = QPushButton("Clear")
        clr.setObjectName("GhostBtn")
        clr.clicked.connect(self.clear_log_requested.emit)
        log_hdr.addWidget(clr)
        lay.addLayout(log_hdr)

        self._log_list = QListWidget()
        self._log_list.setMinimumHeight(130)
        self._log_list.setMaximumHeight(200)
        lay.addWidget(self._log_list, 1)

        sa.setWidget(w)
        outer.addWidget(sa, 1)

    def set_ubm_busy(self, busy: bool, status_text: str) -> None:
        self._run_ubm_btn.setEnabled(not busy and is_ubm_available())
        self._run_ubm_btn.setText("Running UniversalBrain…" if busy else "Analyze Recording with UniversalBrain")
        self._ubm_status_lbl.setText(status_text)

    def set_ubm_badge(self, text: str, is_active: bool) -> None:
        p = get_palette(self._is_dark)
        self._ubm_badge.setText(text)
        col = p.good if is_active else p.text_muted
        self._ubm_badge.setStyleSheet(f"color: {col}; font-family: monospace; font-size: 11px; font-weight: 700;")

    def update_state(
        self,
        prediction: PredictionResult | None,
        decoded_log: list[DecodedOutputEntry],
        sqi_report: SignalQualityReport | None,
        is_dark: bool,
    ) -> None:
        self._is_dark = is_dark
        p = get_palette(is_dark)

        if sqi_report is not None:
            col = p.good if sqi_report.aggregate_sqi >= 80 else (p.warn if sqi_report.aggregate_sqi >= 65 else p.bad)
            self._sqi_pill.setText(f"SQI {sqi_report.aggregate_sqi:.0f}/100")
            self._sqi_pill.setStyleSheet(f"color: {col}; font-family: monospace; font-size: 11px; font-weight: 700;")

        if prediction is not None:
            cat_col = {
                "Motor": p.good,
                "Cognitive": p.accent,
                "Sensory": p.warn,
                "Vigilance": p.accent,
                "Artifact": p.bad,
            }.get(prediction.category, p.accent)
            self._cat_lbl.setText(prediction.category.upper())
            self._cat_lbl.setStyleSheet(f"color: {cat_col}; font-weight: 700; font-size: 10px; letter-spacing: 0.6px;")
            self._conf_lbl.setText(f"{prediction.confidence * 100:.1f}%")
            self._state_lbl.setText(prediction.primary_state)
            self._state_lbl.setStyleSheet(f"color: {cat_col}; font-size: 16px; font-weight: 700;")
            self._summary_lbl.setText(prediction.summary_text)
            self._lobe_lbl.setText(f"Lobe: {prediction.dominant_lobe}")
            self._hemi_lbl.setText(f"Bias: {prediction.hemisphere_bias}")
            self._lat_lbl.setText(f"LI: {prediction.laterality_index:+.2f}")
            self._peak_lbl.setText(f"Peak: {prediction.peak_freq_hz:.1f} Hz")
            self._erd_lbl.setText(f"μ ERD L/R: {prediction.mu_erd_left_pct:+.0f}% / {prediction.mu_erd_right_pct:+.0f}%")
            self._ms_lbl.setText(f"{prediction.latency_ms:.1f} ms")

            for i, (n_lbl, p_lbl, bar) in enumerate(self._hyp_rows):
                if i < len(prediction.hypotheses):
                    h = prediction.hypotheses[i]
                    n_lbl.setText(h.label)
                    p_lbl.setText(f"{h.score * 100:.0f}%")
                    bar.setValue(int(round(h.score * 100)))
                else:
                    n_lbl.setText("—")
                    p_lbl.setText("0%")
                    bar.setValue(0)

        if self._log_list.count() != len(decoded_log) or (
            decoded_log
            and self._log_list.count() > 0
            and self._log_list.item(0).data(Qt.UserRole) != decoded_log[0].entry_id
        ):
            self._log_list.clear()
            for entry in decoded_log[:24]:
                tag = "UBM" if entry.ubm_active else "Local"
                item = QListWidgetItem(
                    f"[{entry.wall_time}] {entry.primary_state} ({entry.confidence * 100:.0f}%) · {tag}"
                )
                item.setData(Qt.UserRole, entry.entry_id)
                self._log_list.addItem(item)
