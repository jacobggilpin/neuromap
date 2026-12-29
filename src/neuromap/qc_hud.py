"""Compact PyQt5 Signal Quality & Artifact Telemetry HUD."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .config import MONTAGE_2D_COORDS, STANDARD_64_CHANNELS
from .signal_quality import SignalQualityReport

_STATUS_COLORS = {
    "GOOD": QColor("#1DB954"),
    "WARN": QColor("#F59E0B"),
    "BAD": QColor("#EF4444"),
}


class _MiniCapStatusWidget(QWidget):
    """Tiny 64-channel cap displaying live per-channel SQI dots."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._status_map: dict[str, str] = {ch: "GOOD" for ch in STANDARD_64_CHANNELS}
        self.setFixedSize(76, 76)

    def set_status_map(self, status_map: dict[str, str]) -> None:
        self._status_map = dict(status_map)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        cx, cy = rect.center().x(), rect.center().y()
        rad = min(rect.width(), rect.height()) * 0.46

        painter.setPen(QPen(QColor("#2A3242"), 1.0))
        painter.setBrush(QColor("#11141B"))
        painter.drawEllipse(QRectF(cx - rad, cy - rad, 2 * rad, 2 * rad))

        for ch, (mx, my) in MONTAGE_2D_COORDS.items():
            px = cx + mx * rad * 0.88
            py = cy - my * rad * 0.88
            color = _STATUS_COLORS.get(self._status_map.get(ch, "GOOD"), _STATUS_COLORS["GOOD"])
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QRectF(px - 2.3, py - 2.3, 4.6, 4.6))
        painter.end()


class SignalQualityHUDWidget(QFrame):
    """Compact telemetry strip showing aggregate SQI, mini-cap, artifact badges, and latency."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("""
            SignalQualityHUDWidget {
                background: #0B0C10;
                border-top: 1px solid #1A1F2C;
                border-bottom: 1px solid #1A1F2C;
            }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(10)

        self.mini_cap = _MiniCapStatusWidget(self)
        layout.addWidget(self.mini_cap)

        info = QVBoxLayout()
        info.setSpacing(2)

        top_row = QHBoxLayout()
        self.sqi_lbl = QLabel("SQI: -- / 100")
        self.sqi_lbl.setStyleSheet("color: #1DB954; font-size: 11px; font-weight: bold;")
        self.counts_lbl = QLabel("Good: 64 • Warn: 0 • Bad: 0")
        self.counts_lbl.setStyleSheet("color: #8C9BAE; font-size: 10px;")
        top_row.addWidget(self.sqi_lbl)
        top_row.addWidget(self.counts_lbl)
        top_row.addStretch()

        self.flags_lbl = QLabel("Artifacts: None")
        self.flags_lbl.setStyleSheet("color: #94A3B8; font-size: 10px;")
        self.latency_lbl = QLabel("Decode: -- ms (p50/p95)  •  ASR: off")
        self.latency_lbl.setStyleSheet("color: #64748B; font-size: 10px;")

        info.addLayout(top_row)
        info.addWidget(self.flags_lbl)
        info.addWidget(self.latency_lbl)
        layout.addLayout(info, stretch=1)

    def update_report(self, report: SignalQualityReport) -> None:
        sqi = report.aggregate_sqi
        if sqi >= 80.0:
            color = "#1DB954"
        elif sqi >= 50.0:
            color = "#F59E0B"
        else:
            color = "#EF4444"
        n_bad = len(report.bad_channels)
        n_warn = len(report.warn_channels)
        n_good = max(0, len(report.channels) - n_bad - n_warn)

        self.sqi_lbl.setText(f"SQI: {sqi:.0f} / 100")
        self.sqi_lbl.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: bold;")
        self.counts_lbl.setText(f"Good: {n_good} • Warn: {n_warn} • Bad: {n_bad}")
        if report.active_flags:
            flags_str = ", ".join(sorted(report.active_flags))
            self.flags_lbl.setText(f"Artifacts: {flags_str}")
            self.flags_lbl.setStyleSheet("color: #F59E0B; font-size: 10px; font-weight: bold;")
        else:
            self.flags_lbl.setText("Artifacts: None")
            self.flags_lbl.setStyleSheet("color: #94A3B8; font-size: 10px;")
        self.mini_cap.set_status_map(report.status_map)

    def update_latency(self, p50_ms: float, p95_ms: float, asr_frac: float = 0.0, asr_enabled: bool = False) -> None:
        asr_str = f"ASR: {asr_frac * 100:.0f}% rej" if asr_enabled else "ASR: off"
        self.latency_lbl.setText(f"Decode: {p50_ms:.2f}/{p95_ms:.2f} ms (p50/p95)  •  {asr_str}")
