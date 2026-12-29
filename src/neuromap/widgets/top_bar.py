"""Top navigation bar matching the Neuromap workstation (Workstation only, local mode)."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from ..theme import get_palette


class TopBar(QFrame):
    open_file_requested = pyqtSignal()
    theme_toggle_requested = pyqtSignal()

    def __init__(self, is_dark: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setFixedHeight(54)
        self._is_dark = is_dark

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(12)

        # Brand badge + wordmark
        self._badge = QLabel("N")
        self._badge.setAlignment(Qt.AlignCenter)
        self._badge.setFixedSize(30, 30)
        layout.addWidget(self._badge)

        title = QLabel("Neuromap")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        layout.addWidget(title)

        subtitle = QLabel("Local EEG & BCI Workstation")
        subtitle.setObjectName("Muted")
        layout.addWidget(subtitle)

        layout.addStretch(1)

        # Active local workstation badge
        self._mode_pill = QLabel("●  Local Compute · No API Key")
        self._mode_pill.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._mode_pill)

        layout.addStretch(1)

        # File import CTA + Theme toggle
        self._open_btn = QPushButton("Open EEG File")
        self._open_btn.setObjectName("PrimaryBtn")
        self._open_btn.setCursor(Qt.PointingHandCursor)
        self._open_btn.clicked.connect(self.open_file_requested.emit)
        layout.addWidget(self._open_btn)

        self._theme_btn = QPushButton()
        self._theme_btn.setFixedSize(34, 34)
        self._theme_btn.setCursor(Qt.PointingHandCursor)
        self._theme_btn.setToolTip("Toggle Light / Dark Theme")
        self._theme_btn.clicked.connect(self.theme_toggle_requested.emit)
        layout.addWidget(self._theme_btn)

        self.apply_theme(is_dark)

    def apply_theme(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        p = get_palette(is_dark)
        self._badge.setStyleSheet(
            f"background-color: {p.accent}; color: {p.accent_text}; "
            f"border-radius: 8px; font-weight: 800; font-size: 14px;"
        )
        self._mode_pill.setStyleSheet(
            f"background-color: {p.good_soft}; color: {p.good}; "
            f"border-radius: 10px; padding: 4px 12px; font-size: 11px; font-weight: 600;"
        )
        self._theme_btn.setText("☀" if is_dark else "☾")
