"""Bottom Transport Dock with play/pause, stepping, speed, and interactive GFP event scrubber."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from ..config import EVENT_COLOR_MAP
from ..engine import EEGRecording
from ..theme import get_palette


def _format_sec(sec: float) -> str:
    s = max(0.0, sec)
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins}:{rem:04.1f}"


class _GfpTimelineCanvas(QWidget):
    seek_requested = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._recording: EEGRecording | None = None
        self._current_sample = 0
        self._is_dark = True
        self._loop_mode = "open_loop"
        self._dragging = False
        self.setFixedHeight(32)
        self.setCursor(Qt.SizeHorCursor)

    def update_state(
        self, recording: EEGRecording, current_sample: int, is_dark: bool, loop_mode: str
    ) -> None:
        self._recording = recording
        self._current_sample = current_sample
        self._is_dark = is_dark
        self._loop_mode = loop_mode
        self.setCursor(Qt.SizeHorCursor if loop_mode == "open_loop" else Qt.ArrowCursor)
        self.update()

    def _seek_at_x(self, x: float) -> None:
        if self._recording is None or self._loop_mode != "open_loop":
            return
        frac = max(0.0, min(1.0, x / max(1.0, float(self.width()))))
        sample = int(round(frac * max(1, self._recording.n_samples - 1)))
        self.seek_requested.emit(sample)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._loop_mode == "open_loop":
            self._dragging = True
            self._seek_at_x(event.x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._loop_mode == "open_loop":
            self._seek_at_x(event.x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False

    def paintEvent(self, _event) -> None:
        p = get_palette(self._is_dark)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = self.height()

        painter.setPen(QPen(QColor(p.border_subtle), 1))
        painter.setBrush(QColor(p.bg))
        painter.drawRoundedRect(0, 0, w - 1, h - 1, 7, 7)

        rec = self._recording
        if rec is None:
            return

        dur = max(0.1, rec.duration)
        # 1. Event blocks (T0/T1/T2)
        for ev in rec.events:
            style = EVENT_COLOR_MAP.get(ev.event_id)
            if not style:
                continue
            x0 = (ev.start_time / dur) * w
            x1 = (ev.end_time / dur) * w
            bw = max(1.0, x1 - x0)
            fill = QColor(style.border)
            fill.setAlpha(46 if self._is_dark else 34)
            painter.fillRect(int(x0), 2, int(bw), h - 4, fill)
            painter.fillRect(int(x0), h - 4, int(bw), 2, QColor(style.border))

        # 2. GFP sparkline
        gfp = rec.gfp_envelope
        if gfp.size > 2:
            path = QPainterPath()
            for i in range(gfp.size):
                x = (i / (gfp.size - 1)) * w
                y = h - 5 - float(gfp[i]) * (h - 10)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            line_col = QColor(227, 227, 227, 140) if self._is_dark else QColor(31, 31, 31, 120)
            painter.setPen(QPen(line_col, 1.3))
            painter.drawPath(path)

        # 3. Playhead cursor
        frac = max(0.0, min(1.0, self._current_sample / max(1, rec.n_samples - 1)))
        px = frac * w
        painter.setPen(QPen(QColor(p.accent), 2.0))
        painter.drawLine(int(px), 1, int(px), h - 1)


class TransportDock(QFrame):
    toggle_play_requested = pyqtSignal()
    step_requested = pyqtSignal(int)
    seek_requested = pyqtSignal(int)
    speed_changed = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TransportDock")
        self.setFixedHeight(52)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 14, 0)
        lay.setSpacing(10)

        self._play_btn = QPushButton("❚❚")
        self._play_btn.setObjectName("PrimaryBtn")
        self._play_btn.setFixedSize(34, 32)
        self._play_btn.setToolTip("Play / Pause (Space)")
        self._play_btn.clicked.connect(self.toggle_play_requested.emit)
        lay.addWidget(self._play_btn)

        self._back_btn = QPushButton("‹")
        self._back_btn.setObjectName("GhostBtn")
        self._back_btn.setFixedSize(26, 30)
        self._back_btn.setToolTip("Step Back 0.1s (←)")
        self._back_btn.clicked.connect(lambda: self.step_requested.emit(-16))
        lay.addWidget(self._back_btn)

        self._fwd_btn = QPushButton("›")
        self._fwd_btn.setObjectName("GhostBtn")
        self._fwd_btn.setFixedSize(26, 30)
        self._fwd_btn.setToolTip("Step Forward 0.1s (→)")
        self._fwd_btn.clicked.connect(lambda: self.step_requested.emit(16))
        lay.addWidget(self._fwd_btn)

        self._speed_combo = QComboBox()
        for label, val in [("0.1x", 0.1), ("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0)]:
            self._speed_combo.addItem(label, val)
        self._speed_combo.setCurrentIndex(3)
        self._speed_combo.setFixedWidth(68)
        self._speed_combo.currentIndexChanged.connect(
            lambda: self.speed_changed.emit(float(self._speed_combo.currentData()))
        )
        lay.addWidget(self._speed_combo)

        self._timeline = _GfpTimelineCanvas()
        self._timeline.seek_requested.connect(self.seek_requested.emit)
        lay.addWidget(self._timeline, 1)

        self._time_lbl = QLabel("0:00.0 / 2:05.0")
        self._time_lbl.setObjectName("Mono")
        lay.addWidget(self._time_lbl)

        self._cue_lbl = QLabel("")
        self._cue_lbl.setStyleSheet("font-size: 11px; font-weight: 600;")
        lay.addWidget(self._cue_lbl)

    def update_state(
        self,
        recording: EEGRecording,
        current_sample: int,
        is_playing: bool,
        is_dark: bool,
        loop_mode: str,
    ) -> None:
        self._play_btn.setText("❚❚" if is_playing else "▶")
        self._back_btn.setVisible(loop_mode == "open_loop")
        self._fwd_btn.setVisible(loop_mode == "open_loop")
        self._timeline.update_state(recording, current_sample, is_dark, loop_mode)

        cur_sec = current_sample / max(1.0, recording.sfreq)
        self._time_lbl.setText(f"{_format_sec(cur_sec)} / {_format_sec(recording.duration)}")

        p = get_palette(is_dark)
        if loop_mode != "open_loop":
            self._cue_lbl.setText("● Live Sim")
            self._cue_lbl.setStyleSheet(f"color: {p.good}; font-size: 11px; font-weight: 600;")
        else:
            active_ev = next((ev for ev in recording.events if ev.start_time <= cur_sec < ev.end_time), None)
            if active_ev and active_ev.event_id in EVENT_COLOR_MAP:
                st = EVENT_COLOR_MAP[active_ev.event_id]
                self._cue_lbl.setText(f"Cue: {active_ev.event_id} · {st.name}")
                self._cue_lbl.setStyleSheet(f"color: {st.border}; font-size: 11px; font-weight: 600;")
            else:
                self._cue_lbl.setText("")
